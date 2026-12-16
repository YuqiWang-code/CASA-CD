# -*- coding: utf-8 -*-
"""S1: geometric identities of the midpoint tangent field (design doc 4-5).

Independent closed-form checks in float64 against the production layer
``model.layers.midpoint_tar.fields`` / ``increments``:

  * midpoint M = (X_A + X_B)/sqrt([X_A+X_B, X_A+X_B]) is the unique minimiser
    of d^2(X_A, X) + d^2(X_B, X) on the hyperboloid, with minimum d^2/2;
  * reconstructability X_A = sqrt(1+s) M - V, X_B = sqrt(1+s) M + V,
    [M, V] = 0 and s = [V, V] with |V|^2 = s;
  * sinh(d/2) = |v| and (weight I) D_H = 4 asinh^2(|v|) = d^2;
  * swap symmetry: M, r, |r| and the full stage output are phase-symmetric,
    while R (the tangent half displacement) changes sign;
  * intervention (doc 4.1): fix M and scale V -> tV (M fixed, distance
    2 asinh(|t| sqrt(s))); move M -> M' via parallel transport (distance kept);
  * hyperbolic neighbour weight w_ij = 2/(1+[M_i,M_j]) = sech^2(d_ij/2) and the
    transported increment of ``increments`` equals the closed-form expression;
  * local scale-sharing: multiplying both dates by a constant keeps the
    locally normalised features identical;
  * the gate at identical inputs: D = 0, G = 1 and T(P,P) = block(content).
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from common import FIGURES, RESULTS, check, max_abs, write_csv, write_json

from model.layers.lgr_geometry import boost_spatial  # noqa: E402
from model.layers.midpoint_tar import (  # noqa: E402
    MID_FAMILIES,
    MidpointTARStage,
    fields,
    increments,
)

ORDER = ((0, 0), (0, 1), (0,2), (1, 0), (2, 2), (2, 1), (2, 0), (1, 2))


def pair_lor(x, y):
    """Lorentz inner product over group dim=2 for [n,g,c,h,w] tensors."""
    return x[:, :, :1] * y[:, :, :1] - (x[:, :, 1:] * y[:, :, 1:]).sum(2, keepdim=True)


def lift(z):
    return torch.cat(((1.0 + z.square().sum(2, keepdim=True)).sqrt(), z), 2)


def d_from_cosh(c):
    """Stable Lorentz geodesic distance 2 asinh(sqrt((cosh d - 1)/2))."""
    return 2.0 * torch.asinh(((c - 1.0) * 0.5).clamp_min(0.0).sqrt())


def my_offsets(x):
    n, g, d, h, w = x.shape
    z = F.pad(x.reshape(n, g * d, h, w), (1, 1, 1, 1), mode="replicate").reshape(n, g, d, h + 2, w + 2)
    return [z[:, :, :, i:i + h, j:j + w] for i, j in ORDER]


def independent_increments(m, r, R, family):
    x = R if family == "h" else r
    out = []
    for y, v in zip(my_offsets(m), my_offsets(x)):
        if family == "e":
            wgt = 1.0 / (1.0 + (y - m).square().sum(2, keepdim=True) / 4.0)
            out.append(wgt * (v - x))
        else:
            den = 1.0 + pair_lor(y, m)
            wgt = 2.0 / den
            if family == "h":
                v = v - pair_lor(m, v) / den * (y + m)
            out.append(wgt * (v - x))
    return out


def local_norm(x):
    return x / F.avg_pool2d(x.abs(), 7, 1, 3).clamp_min(1e-3)


def make_batch(seed, n=2, c=32, size=8, scale_jitter=0.7):
    gen = torch.Generator().manual_seed(seed)
    p = torch.randn(n, c, size, size, dtype=torch.float64, generator=gen)
    q = p + scale_jitter * torch.randn(n, c, size, size, dtype=torch.float64, generator=gen)
    return p, q


def run_checks(rows, lam_values=(0.25, 0.5, 1.0, 2.0)):
    p, q = make_batch(2333)
    pn, qn = local_norm(p), local_norm(q)

    # Local-normalisation scale sharing (both dates multiplied by the same c).
    sp, sq = local_norm(10.0 * p), local_norm(10.0 * q)
    check(rows, "scale_share", "norm_invariance_c10", max(max_abs(sp, pn), max_abs(sq, qn)), 1e-12)

    for lam in lam_values:
        scale = torch.tensor(lam, dtype=torch.float64)
        z_a = (pn * lam).reshape(2, 4, 8, 8, 8)
        z_b = (qn * lam).reshape(2, 4, 8, 8, 8)
        xa, xb = lift(z_a), lift(z_b)

        # Independent closed-form midpoint / half difference.
        ssum = xa + xb
        den = pair_lor(ssum, ssum).clamp_min(1e-30).sqrt()
        M = ssum / den
        V = (xb - xa) / 2.0
        s = -pair_lor(V, V)

        # --- production fields agree with the independent closed forms
        m, mid, r, R = fields(pn, qn, scale, "h")
        tag = f"lam{lam:g}"
        check(rows, tag, "tp_mid_mt", max_abs(m[:, :, :1], M[:, :, :1]), 1e-12)
        check(rows, tag, "z_mid_mz", max_abs(m[:, :, 1:], M[:, :, 1:]), 1e-12)
        check(rows, tag, "tangent_R_equals_V_over_den",
              max_abs(R * (scale.square() + s).sqrt(), V), 1e-12)
        check(rows, tag, "mid_mz_over_scale_equals_fields_mid",
              max_abs(M[:, :, 1:] / scale, mid), 1e-12)
        check(rows, tag, "legality_hyperboloid", max_abs(pair_lor(M, M), torch.ones_like(s)), 1e-12)
        check(rows, tag, "tangency_MV", float(pair_lor(M, V).abs().max()), 1e-12)

        # --- reconstruction identities
        recon_a = (1.0 + s).sqrt() * M - V
        recon_b = (1.0 + s).sqrt() * M + V
        check(rows, tag, "reconstruct_A", max_abs(recon_a, xa), 1e-12)
        check(rows, tag, "reconstruct_B", max_abs(recon_b, xb), 1e-12)

        # --- distance / weight identity
        cosh_d = pair_lor(xa, xb).clamp_min(1.0)
        d2 = d_from_cosh(cosh_d).square()
        d2_s = (4.0 * torch.asinh(s.clamp_min(0.0).sqrt()).square())
        check(rows, tag, "distance_identity_asinh", max_abs(d2, d2_s), 1e-12)
        check(rows, tag, "cosh_d_equals_1_plus_2s", max_abs((1.0 + 2.0 * s), cosh_d), 1e-12)

        # midpoint-frame half displacement v from doc line 98 and |v|^2 = s
        t_a, z_a9 = xa[:, :, :1], xa[:, :, 1:]
        t_b, z_b9 = xb[:, :, :1], xb[:, :, 1:]
        v = 0.5 * (z_b9 - z_a9 - M[:, :, 1:] * (t_b - t_a) / (1.0 + M[:, :, :1]))
        q_v = v.square().sum(2, keepdim=True)
        check(rows, tag, "v_sq_equals_s", max_abs(q_v, s), 1e-12)
        v_from_r = r * (scale.square() + s).sqrt()
        check(rows, tag, "r_scaled_equals_v", max_abs(v_from_r, v), 1e-12)
        dh_wI = 4.0 * torch.asinh(q_v.sqrt()).square()
        check(rows, tag, "DH_WI_equals_d2", max_abs(dh_wI, d2), 1e-12)

        # --- midpoint minimiser: F(X) = d^2(X_A,X) + d^2(X_B,X), min at M = d^2/2
        def f_candidates(X):
            c1 = torch.acosh(pair_lor(xa, X).clamp_min(1.0)).square()
            c2 = torch.acosh(pair_lor(xb, X).clamp_min(1.0)).square()
            return c1 + c2

        f_m = f_candidates(M)
        check(rows, tag, "F_M_equals_d2_over_2", max_abs(f_m, d2 * 0.5), 1e-12)
        gen = torch.Generator().manual_seed(99)
        traw = torch.randn(M.shape, dtype=torch.float64, generator=gen)
        T = traw - pair_lor(M, traw) * M
        gap = float("inf")
        for step in (0.05, 0.1, 0.2, 0.35):
            cand = M + step * T
            cand = cand / pair_lor(cand, cand).clamp_min(1e-30).sqrt()
            gap = min(gap, float((f_candidates(cand) - f_m).min()))
        check(rows, tag, "midpoint_strict_minimum_gap", -gap, 0.0, passed=gap > 0.0)

        # --- weight w_ij = 2/(1+[M_i,M_j]) = sech^2(d/2)
        y = my_offsets(M)[0]
        w = 2.0 / (1.0 + pair_lor(y, M))
        d_ij = torch.acosh(pair_lor(y, M).clamp_min(1.0))
        w_sech = 1.0 / torch.cosh(d_ij * 0.5).square()
        check(rows, tag, "weight_sech2", max_abs(w, w_sech), 1e-12)

        # --- increments equal independent transported formula (all three families)
        for family in MID_FAMILIES:
            mf, _, rf, Rf = fields(pn, qn, scale, family)
            got = list(increments(mf, rf, Rf, family))
            want = independent_increments(mf, rf, Rf, family)
            diff = max(max_abs(a, b) for a, b in zip(got, want))
            check(rows, tag, f"increments_{family}", diff, 1e-12)

        # --- swap symmetry of fields
        m2, mid2, r2, R2 = fields(qn, pn, scale, "h")
        check(rows, tag, "swap_M", max_abs(m2, m), 1e-12)
        check(rows, tag, "swap_r_negates", max_abs(r2, -r), 1e-12)
        check(rows, tag, "swap_R_negates", max_abs(R2, -R), 1e-12)
        check(rows, tag, "swap_abs_r", max_abs(r2.abs(), r.abs()), 1e-12)

        # --- intervention 1: M fixed, V -> t V (doc 4.1)
        worst_mid, worst_dist = 0.0, 0.0
        for tv in (0.0, 0.5, 1.0):
            xp = (1.0 + (tv * tv) * s).sqrt() * M + tv * V
            xm = (1.0 + (tv * tv) * s).sqrt() * M - tv * V
            # midpoint of the intervened pair must stay at M
            ss = xp + xm
            m_int = ss / pair_lor(ss, ss).clamp_min(1e-30).sqrt()
            worst_mid = max(worst_mid, max_abs(m_int, M))
            if tv > 0.0:  # at tv=0 the cosh roundoff (~1e-15) is sqrt-amplified
                dd = d_from_cosh(pair_lor(xp, xm).clamp_min(1.0))
                want_d = 2.0 * torch.asinh(tv * s.clamp_min(0.0).sqrt())
                worst_dist = max(worst_dist, float((dd - want_d).abs().max()))
        check(rows, tag, "intervention_t_midpoint_fixed", worst_mid, 1e-12)
        check(rows, tag, "intervention_t_distance", worst_dist, 1e-12)

        # --- intervention 2: move M -> M' by parallel transport, keep distance
        gen = torch.Generator().manual_seed(77)
        Wraw = torch.randn(M.shape, dtype=torch.float64, generator=gen)
        W = Wraw - pair_lor(M, Wraw) * M
        # the exp map uses the Lorentz norm sqrt(-<W,W>) of the tangent vector
        wn = (-pair_lor(W, W)).clamp_min(1e-30).sqrt()
        W = W * (0.3 / wn)
        wn = (-pair_lor(W, W)).clamp_min(1e-30).sqrt()
        M2 = torch.cosh(wn) * M + torch.sinh(wn) / wn.clamp_min(1e-30) * W
        V2 = V - pair_lor(M2, V) / (1.0 + pair_lor(M, M2)) * (M + M2)
        xp = (1.0 + s).sqrt() * M2 + V2
        xm = (1.0 + s).sqrt() * M2 - V2
        ss = xp + xm
        m_int = ss / pair_lor(ss, ss).clamp_min(1e-30).sqrt()
        check(rows, tag, "intervention_M_midpoint_moves", max_abs(m_int, M2), 1e-12)
        check(rows, tag, "intervention_M_tangency_V2", float(pair_lor(M2, V2).abs().max()), 1e-12)
        check(rows, tag, "intervention_M_distance_kept",
              max_abs(pair_lor(xp, xm).clamp_min(1.0), pair_lor(xa, xb).clamp_min(1.0)), 1e-12)
        check(rows, tag, "intervention_M_norm_V2_kept",
              max_abs(-pair_lor(V2, V2), s), 1e-12)

    # --- stage-level checks: stage swap symmetry, identical-input gate
    torch.manual_seed(2333)
    stage = MidpointTARStage(0.25, "h", True).double().eval()
    with torch.no_grad():
        y_pq, d_pq = stage(p, q)
        y_qp, d_qp = stage(q, p)
        y_pp, d_pp = stage(p, p)
    check(rows, "stage", "swap_output", max_abs(y_pq, y_qp), 1e-12)
    check(rows, "stage", "swap_difference_head", max_abs(d_pq, d_qp), 1e-12)
    check(rows, "stage", "identical_inputs_D_zero", float(d_pp.abs().max()), 0.0)
    # T(P,P) = block(content([P, mid])) with G = 1
    with torch.no_grad():
        pn2 = local_norm(p)
        mid = (pn2.view(2, 4, 8, 8, 8) * 0.25)
        ms = torch.cat(((1.0 + mid.square().sum(2, keepdim=True)).sqrt(), mid), 2)
        m_mid = ms / pair_lor(ms, ms).clamp_min(1e-30).sqrt()
        C0 = stage.content(torch.cat((p, (m_mid[:, :, 1:] / 0.25).flatten(1, 2)), 1))
        T0 = stage.block(C0)
    check(rows, "stage", "identical_inputs_T_equals_block_content", max_abs(y_pp, T0), 1e-12)

    return rows


def plot(rows):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from collections import defaultdict
    except Exception as exc:  # pragma: no cover
        print("plot skipped:", exc)
        return
    by_item = defaultdict(list)
    for r in rows:
        if r["group"].startswith("lam"):
            by_item[r["item"]].append(r["value"])
    keys = ["reconstruct_A", "distance_identity_asinh", "midpoint_strict_minimum_gap",
            "v_sq_equals_s"]
    labels = ["reconstruct |err|", "asinh distance identity", "midpoint min gap",
              "|v|^2 - s"]
    fig, ax = plt.subplots(1, 1, figsize=(7, 4))
    for k, lab in zip(keys, labels):
        vals = by_item.get(k, [])
        if vals:
            ax.semilogy([0.25, 0.5, 1, 2][:len(vals)], [max(v, 1e-18) for v in vals], "o-", label=lab)
    ax.set_xlabel("scale lambda")
    ax.set_title("S1 midpoint geometry residuals (float64)")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES / "s1_geometry.png", dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=RESULTS)
    args = parser.parse_args()
    rows = run_checks([])
    failures = [r for r in rows if not r["passed"]]
    write_csv(args.out / "S1_geometry.csv", rows)
    write_json(args.out / "S1_summary.json", dict(
        checks=len(rows), failures=len(failures), failed_items=[
            dict(group=r["group"], item=r["item"], value=r["value"]) for r in failures],
        max_value={k: max(r["value"] for r in rows if r["item"] == k)
                   for k in ("reconstruct_A", "reconstruct_B", "distance_identity_asinh",
                             "swap_output", "identical_inputs_T_equals_block_content")},
    ))
    plot(rows)
    print(f"S1 checks={len(rows)} failures={len(failures)}")
    for r in failures:
        print("  FAIL", r["group"], r["item"], r["value"], ">", r["tolerance"])
    raise SystemExit(0 if not failures else 1)


if __name__ == "__main__":
    main()
