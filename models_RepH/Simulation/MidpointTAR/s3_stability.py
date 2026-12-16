"""S3: numerical stability of the midpoint geometry and the fold (simulation).

Three suites:
  A. analytic identities on the feature grid rho in {0.3, 1, 3} and
     lambda in {0.05, 0.25, 0.5, 1, 2, 4, 8}: legality, reconstruction with
     the stable midpoint, naive midpoint (observation only), and the weight
     identity 2/(1+cosh d) == sech^2(d/2).
  B. precision of the quantities v8 actually computes (M, s, w, B, D, and the
     full stage output y): the SAME float32-rounded inputs and the SAME
     float32-rounded stage weights are evaluated once in float32 and once in
     float64; both absolute and normalised errors are reported.  Regimes
     cover equal radii, different radii for the two dates, near-coincident
     dates, one date with near-zero norm, and feature radii at the merged
     Q95/Q99 of the training features (real values when a calibration JSON
     is available, otherwise synthetic quantiles marked as such).
  C. formula checks (Taylor branch continuity at q0=1e-4 and the small-q
     expansion of the hyperbolic distance).

Failure rules (all rows with a `passed` flag):
  * any non-finite value fails;
  * float64 identity errors must satisfy the absolute tolerance <= 1e-12;
  * float32 identity/precision errors fail when neither the absolute error
    is <= 2e-5 nor the normalised error |a-b|/(1+|b|) is <= 2e-5.  The
    normalised criterion is the meaningful one for s at large radius/scale
    (the raw absolute s error can exceed 2e-5 there while its normalised
    error is ~1e-7); both are reported.
  * naive-midpoint errors are observations, not pass/fail criteria.
"""
import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[1] / "Code"
import sys

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(CODE))
from common import FIGURES, RESULTS, write_csv, write_json  # noqa: E402
from s1_geometry import lift, pair_lor, d_from_cosh  # noqa: E402
from model.layers.mcs_geometry import midpoint_half_displacement  # noqa: E402
from model.layers.midpoint_tar import (  # noqa: E402
    MidpointTARStage, fields, increments, offsets,
)
from model.layers.lgr_geometry import boost_spatial  # noqa: E402

TOL64 = 1e-12
TOL32 = 2e-5


# ----------------------------------------------------------------------------
# feature generators
# ----------------------------------------------------------------------------
def make_features(seed, rho_a, rho_b=None, dtype=torch.float64):
    """Two feature maps [2, 4, 8, 8, 8] whose 8-vectors have norms rho_a/rho_b."""
    if rho_b is None:
        rho_b = rho_a
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(2, 4, 8, 8, 8, generator=g, dtype=torch.float64)
    b = a + 0.7 * torch.randn(2, 4, 8, 8, 8, generator=g, dtype=torch.float64)
    for t, r in ((a, rho_a), (b, rho_b)):
        m = t.square().sum(2, keepdim=True).sqrt().clamp_min(1e-12)
        t.copy_(t * (r / m))
    return a.to(dtype), b.to(dtype)


def make_near(seed, rho=1.0, gap=1e-5, dtype=torch.float64):
    """Two dates whose feature vectors differ by O(gap)."""
    a, _ = make_features(seed, rho, rho, torch.float64)
    g = torch.Generator().manual_seed(seed + 101)
    noise = torch.randn(a.shape, generator=g, dtype=torch.float64)
    nrm = noise.square().sum(2, keepdim=True).sqrt().clamp_min(1e-12)
    b = a + gap * (noise / nrm)
    return a.to(dtype), b.to(dtype)


# ----------------------------------------------------------------------------
# v8 field helpers (same operations as model/layers/midpoint_tar.py)
# ----------------------------------------------------------------------------
def _split(p):
    n, g, d, h, w = p.shape
    return p.reshape(n, g * d, h, w)


def geometry_v8(p, q, lam, dtype):
    """M, s, w (neighbour Lorentz weights), r, R on the v8 scale/family path."""
    p = p.to(dtype)
    q = q.to(dtype)
    n, g, d, h, w = p.shape
    P, Q = _split(p), _split(q)
    scale = torch.tensor(float(lam), dtype=dtype)
    m, _mid, r, R = fields(P, Q, scale, "h")
    a, b = [x.reshape(n, g, d, h, w) * scale for x in (P, Q)]
    v, _ = midpoint_half_displacement(a, b, return_diag=True)
    s = v.square().sum(2, keepdim=True)
    wts = [2.0 / (1.0 + pair_lor(y, m)) for y in offsets(m)]
    w = torch.stack(wts, dim=2)
    return m, s, w


def terms_v8(stage, p, q, lam, dtype):
    """M, B and D through the actual v8 modules (no local norm; direct features)."""
    p = p.to(dtype)
    q = q.to(dtype)
    n, g, d, h, w = p.shape
    P, Q = _split(p), _split(q)
    scale = torch.tensor(float(lam), dtype=dtype)
    m, _mid, r, R = fields(P, Q, scale, "h")
    z = stage.pt(increments(m, r, R, "h"))
    z = boost_spatial(m, z)
    A = r.abs().flatten(1, 2)
    B = (-r * z).flatten(1, 2)
    D = stage.difference(torch.cat((A, B), 1))
    return m, B, D


def build_stage(lam):
    """Deterministic canonical float32 stage (small init like the tests)."""
    torch.manual_seed(2333)
    st = MidpointTARStage(lam, "h", True).float().eval()
    with torch.no_grad():
        st.pt.k.uniform_(0.02 / 8, 0.08 / 8)
        st.pt.eta.uniform_(-0.01, 0.01)
        st.pt.alpha.uniform_(-0.01, 0.01)
    return st


def compare(ref, test):
    """(abs_err, norm_err, finite) of test vs float64 reference ref."""
    if not (torch.isfinite(ref).all() and torch.isfinite(test).all()):
        return math.inf, math.inf, False
    diff = (test.double() - ref.double()).abs()
    abs_err = float(diff.max())
    norm_err = float((diff / (1.0 + ref.double().abs())).max())
    return abs_err, norm_err, True


# ----------------------------------------------------------------------------
# calibration / quantile radii
# ----------------------------------------------------------------------------
def load_calibration(paths):
    out = []
    for spec in paths:
        path = Path(spec)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"calibration file unreadable: {path}: {exc}") from exc
        required = ("dataset", "split", "layer", "feature_index", "norm",
                    "calibration", "eps", "scales", "stats")
        missing = [k for k in required if k not in payload]
        if missing:
            raise ValueError(f"calibration file {path} lacks required fields: {missing}")
        if payload["split"] != "train" or payload["layer"] != 2 or payload["feature_index"] != 2:
            raise ValueError(f"calibration file {path} is not the train/layer2/feature2 payload")
        if payload["calibration"] != "merged_q95":
            raise ValueError(f"calibration file {path} is not merged_q95")
        scale = float(payload["scales"]["2"])
        eps = float(payload["eps"])
        stats = payload["stats"]
        p95 = float(stats["global_p95"])
        p99 = float(stats["global_p99"])
        for name, value in (("scale", scale), ("eps", eps), ("global_p95", p95),
                            ("global_p99", p99)):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"calibration file {path}: {name} must be finite and positive")
        if abs(scale - 1.0 / (p95 + eps)) > 1e-6 * max(1.0, abs(scale)):
            raise ValueError(f"calibration file {path}: scale != 1/(global_p95+eps)")
        if p99 < p95:
            raise ValueError(f"calibration file {path}: global_p99 < global_p95")
        out.append(dict(name=str(payload["dataset"]), path=str(path), p95=p95, p99=p99,
                        scale=scale, eps=eps))
    return out


def synthetic_quantiles(seed=7):
    """Merged-Q95/Q99 of synthetic locally-normalised features (same recipe)."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(512, 32, 8, 8, generator=g, dtype=torch.float64)
    xn = x / F.avg_pool2d(x.abs(), 7, 1, 3).clamp_min(1e-3)
    z = xn.reshape(512, 4, 8, 8, 8)
    norms = z.square().sum(2).sqrt().flatten()
    q = torch.quantile(norms, torch.tensor([0.95, 0.99], dtype=torch.float64))
    return float(q[0]), float(q[1])


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=RESULTS)
    ap.add_argument("--calibration", nargs="*", default=[],
                    help="calibration JSON(s) from tools/calibrate_midtar.py; "
                         "if omitted, Code/scales/*.json is used when present")
    args = ap.parse_args()

    fields_out = ["suite", "regime", "dtype", "rho_a", "rho_b", "lam", "item",
                  "abs_err", "norm_err", "abs_tol", "norm_tol", "passed", "note"]
    rows = []

    def add(suite, regime, dtype, rho_a, rho_b, lam, item, abs_err, norm_err,
            abs_tol, norm_tol, passed, note=""):
        rows.append(dict(suite=suite, regime=regime, dtype=dtype, rho_a=rho_a,
                         rho_b=rho_b, lam=lam, item=item, abs_err=abs_err,
                         norm_err=norm_err, abs_tol=abs_tol, norm_tol=norm_tol,
                         passed=passed, note=note))

    # ---------- suite C: formula checks ----------
    q = torch.tensor([1e-8, 1e-6, 1e-4, 1e-2, 0.1, 1.0, 10.0, 100.0], dtype=torch.float64)
    direct = 4.0 * torch.asinh(q.sqrt()).square()
    taylor = 4.0 * q - (4.0 / 3.0) * q * q + (32.0 / 45.0) * q.pow(3)
    at_q0 = float((direct[q == 1e-4] - taylor[q == 1e-4]).abs().max())
    add("formula", "formula", "float64", "formula", "formula", "formula",
        "taylor_vs_direct_at_q0_1e-4", at_q0, at_q0, 1e-6, 1e-6,
        math.isfinite(at_q0) and at_q0 < 1e-6)
    rel_he = direct / (4.0 * q) - 1.0
    expect = -(1.0 / 3.0) * q + (8.0 / 45.0) * q * q
    # the second-order truncated series is only meaningful in the small-q
    # regime; q >= 0.1 needs higher-order terms and is out of scope here.
    small = q <= 1e-2
    row_q = float((rel_he - expect)[small].abs().max())
    add("formula", "formula", "float64", "formula", "formula", "formula",
        "DH_over_4q_series_residual_q_le_1e-2", row_q, row_q, 1e-6, 1e-6,
        math.isfinite(row_q) and row_q < 1e-6)
    val_1e2 = float((rel_he - expect)[q == 1e-2].abs().max())
    add("formula", "formula", "float64", "formula", "formula", "formula",
        "DH_over_4q_minus_expect_at_1e-2", val_1e2, val_1e2, 1e-6, 1e-6,
        math.isfinite(val_1e2) and val_1e2 < 1e-6)

    # ---------- suite A: analytic grid ----------
    for lam in (0.05, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0):
        for rho in (0.3, 1.0, 3.0):
            p64, q64 = make_features(11, rho, rho)
            a64, b64 = p64 * lam, q64 * lam
            XA64, XB64 = lift(a64), lift(b64)
            Ssum = XA64 + XB64
            Mref = Ssum / pair_lor(Ssum, Ssum).sqrt()
            Vref = (XB64 - XA64) / 2.0
            for dtype in (torch.float64, torch.float32):
                name = str(dtype).replace("torch.", "")
                tol = TOL64 if dtype == torch.float64 else TOL32
                p = p64.to(dtype)
                qq = q64.to(dtype)
                a, b = p * lam, qq * lam
                v, aux = midpoint_half_displacement(a, b, return_diag=True)
                m = torch.cat((aux["mt"], aux["mz"]), 2)
                s_hat = v.square().sum(2, keepdim=True)
                den = (lam * lam + s_hat).sqrt()
                R = torch.cat((aux["dt"], b - a), 2) / (2 * den)
                V = R * den
                s = -pair_lor(V, V)
                M = m.double()
                Vd = V.double()
                sd = s.double()
                sref = -pair_lor(Vref, Vref)
                XA = lift(a.double())
                leg = (pair_lor(M, M) - 1.0).abs().max()
                rec_t = (1.0 + sd).sqrt() * M - Vd - XA
                rec_ref = Vd + XA
                recon = rec_t.abs().max()
                recon_n = (rec_t.abs() / (1.0 + rec_ref.abs())).max()
                S = lift(a) + lift(b)
                Mn = (S / pair_lor(S, S).sqrt()).double()
                naive_m = float((Mn - Mref).abs().max())
                naive_rec = float(((1.0 + sd).sqrt() * Mn - Vd - XA).abs().max())
                m_shift = torch.roll(M, shifts=1, dims=3)
                c = pair_lor(M, m_shift).clamp_min(1.0)
                w1 = 2.0 / (1.0 + c)
                w2 = 1.0 / torch.cosh(d_from_cosh(c) * 0.5).square()
                w_formula = (w1 - w2).abs().max()
                w_norm = ((w1 - w2).abs() / (1.0 + w2.abs())).max()
                m_err = (M - Mref).abs().max()
                m_norm = ((M - Mref).abs() / (1.0 + Mref.abs())).max()
                s_err = (sd - sref).abs().max()
                s_norm = ((sd - sref).abs() / (1.0 + sref.abs())).max()
                checked = (
                    ("legality", float(leg), float(leg / 2.0)),
                    ("recon", float(recon), float(recon_n)),
                    ("weight_formula_identity", float(w_formula), float(w_norm)),
                    ("M_err", float(m_err), float(m_norm)),
                    ("s_err", float(s_err), float(s_norm)),
                )
                for item, value, norm_value in checked:
                    finite = math.isfinite(value) and math.isfinite(norm_value)
                    ok = finite and (value <= tol or norm_value <= tol)
                    add("analytic", "equal", name, rho, rho, lam, item,
                        value, norm_value, tol, tol, bool(ok))
                for item, value in (("naive_midpoint_err", naive_m),
                                    ("naive_recon", naive_rec)):
                    add("analytic", "equal", name, rho, rho, lam, item,
                        value, value, tol, tol, "", "observation only")

    # ---------- suite B: precision of v8 quantities ----------
    precise = []

    def precision_cell(regime, rho_a, rho_b, lam, p, q, note=""):
        """Compare fp32 vs fp64 forward on the SAME fp32-rounded inputs."""
        p = p.double()
        q = q.double()
        p32 = p.float()
        q32 = q.float()
        p64 = p32.double()
        q64 = q32.double()
        st32 = build_stage(lam)
        import copy
        st64 = copy.deepcopy(st32).double().eval()

        M32, s32, w32 = geometry_v8(p32, q32, lam, torch.float32)
        M64, s64, w64 = geometry_v8(p64, q64, lam, torch.float64)
        with torch.no_grad():
            m32b, B32, D32 = terms_v8(st32, p32, q32, lam, torch.float32)
            m64b, B64, D64 = terms_v8(st64, p64, q64, lam, torch.float64)
            Pn = _split(p32.reshape(p32.shape))
            Qn = _split(q32.reshape(q32.shape))
            y32, Dh32 = st32(Pn, Qn)
            y64, Dh64 = st64(Pn.double(), Qn.double())
        pairs = [("M", M64, M32), ("s", s64, s32), ("w", w64, w32),
                 ("B", B64, B32), ("D", D64, D32),
                 ("stage_y", y64, y32), ("stage_D", Dh64, Dh32)]
        for item, ref, test in pairs:
            abs_e, norm_e, finite = compare(ref, test)
            ok = finite and norm_e <= TOL32
            add("precision", regime, "float32_vs_float64", rho_a, rho_b, lam, item,
                abs_e, norm_e, TOL32 * (1.0 + float(ref.abs().max())), TOL32,
                bool(ok), note)
            precise.append(dict(regime=regime, item=item, lam=lam, rho_a=rho_a,
                                rho_b=rho_b, norm_err=norm_e, abs_err=abs_e,
                                passed=bool(ok), note=note))

    for lam in (0.05, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0):
        for rho in (0.3, 1.0, 3.0):
            p, q = make_features(11, rho, rho)
            precision_cell("equal", rho, rho, lam, p, q)

    for ra, rb in ((0.3, 3.0), (3.0, 0.3), (0.1, 2.0)):
        p, q = make_features(11, ra, rb)
        for lam in (0.25, 8.0):
            precision_cell("hetero_radius", ra, rb, lam, p, q)

    p, q = make_near(11, 1.0, 1e-5)
    for lam in (0.25, 8.0):
        precision_cell("near_coincident", 1.0, 1.0, lam, p, q, note="gap=1e-5")

    for ra, rb in ((1.0, 1e-6), (1e-6, 1.0)):
        p, q = make_features(11, ra, rb)
        for lam in (0.25, 8.0):
            precision_cell("single_near_zero", ra, rb, lam, p, q)

    # quantile radii: real calibration payloads if available, else synthetic
    calib_specs = list(args.calibration)
    if not calib_specs:
        scale_dir = CODE / "scales"
        if scale_dir.is_dir():
            calib_specs = sorted(str(p) for p in scale_dir.glob("*.json"))
    calibrations = load_calibration(calib_specs) if calib_specs else []
    q_meta = []
    if calibrations:
        for entry in calibrations:
            q_meta.append(dict(source="real_train", dataset=entry["name"],
                               p95=entry["p95"], p99=entry["p99"], scale=entry["scale"]))
            lams = sorted({entry["scale"], 0.25, 8.0})
            for (ra, rb, tag) in ((entry["p95"], entry["p95"], "q95_q95"),
                                  (entry["p99"], entry["p99"], "q99_q99"),
                                  (entry["p95"], entry["p99"], "q95_q99")):
                p, q = make_features(11, ra, rb)
                for lam in lams:
                    precision_cell(f"q_quantile_real:{entry['name']}:{tag}", ra, rb,
                                   lam, p, q)
    else:
        q95, q99 = synthetic_quantiles()
        syn_scale = 1.0 / (q95 + 1e-8)
        q_meta.append(dict(source="synthetic", p95=q95, p99=q99, scale=syn_scale))
        for (ra, rb, tag) in ((q95, q95, "q95_q95"), (q99, q99, "q99_q99"),
                              (q95, q99, "q95_q99")):
            p, q = make_features(11, ra, rb)
            for lam in sorted({syn_scale, 0.25, 8.0}):
                precision_cell(f"q_quantile_synthetic:{tag}", ra, rb, lam, p, q,
                               note="no real calibration JSON; synthetic quantiles")

    # ---------- write CSV ----------
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "S3_stability.csv", rows)

    # ---------- summary ----------
    summary = {"analytic": {}, "precision": {}, "quantiles": q_meta}
    for r in rows:
        if r["suite"] == "analytic" and r["passed"] != "":
            key = f"{r['dtype']}:{r['item']}"
            cur = summary["analytic"].get(key)
            if cur is None:
                summary["analytic"][key] = dict(worst_lam=r["lam"], value=r["abs_err"],
                                                passed=r["passed"])
            else:
                cur["passed"] = bool(cur["passed"] and r["passed"])
                if r["abs_err"] > cur["value"]:
                    cur["worst_lam"] = r["lam"]
                    cur["value"] = r["abs_err"]
        elif r["suite"] == "precision":
            key = f"{r['regime']}:{r['item']}"
            cur = summary["precision"].get(key)
            if cur is None:
                summary["precision"][key] = dict(
                    worst_norm=r["norm_err"], worst_abs=r["abs_err"], lam=r["lam"],
                    rho_a=r["rho_a"], rho_b=r["rho_b"], passed=r["passed"])
            else:
                cur["passed"] = bool(cur["passed"] and r["passed"])
                if not math.isfinite(cur["worst_norm"]) or \
                        r["norm_err"] > cur["worst_norm"]:
                    cur.update(worst_norm=r["norm_err"], worst_abs=r["abs_err"],
                               lam=r["lam"], rho_a=r["rho_a"], rho_b=r["rho_b"])
    # overall precision failure
    prec_pass = all(v["passed"] is True for v in summary["precision"].values())
    summary["precision_passed"] = bool(prec_pass)
    write_json(out / "S3_summary.json", summary)

    # ---------- figure (analytic identities, rho=1 + normalised precision) ----------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for dtype, ls in (("float64", "-"), ("float32", "--")):
        for item, marker in (("recon", "o"), ("naive_recon", "s")):
            xs, ys = [], []
            for r in rows:
                if r["suite"] == "analytic" and r["dtype"] == dtype and \
                        r["item"] == item and r["rho_a"] == 1.0:
                    xs.append(r["lam"])
                    ys.append(max(r["abs_err"], 1e-18))
            if xs:
                ax[0].plot(xs, ys, ls, marker=marker, label=f"{dtype} {item}")
    ax[0].set_xscale("log")
    ax[0].set_yscale("log")
    ax[0].set_xlabel("lambda")
    ax[0].set_ylabel("error (max abs)")
    ax[0].set_title("Reconstruction error vs lambda (rho=1)")
    ax[0].grid(True, which="both", alpha=0.3)
    ax[0].legend(fontsize=7)
    for item, marker in (("M", "o"), ("s", "s"), ("w", "^"), ("D", "v")):
        xs, ys = [], []
        for p in precise:
            if p["regime"] == "equal" and item == p["item"] and p["rho_a"] == 1.0:
                xs.append(p["lam"])
                ys.append(max(p["norm_err"], 1e-18))
        if xs:
            ax[1].plot(xs, ys, marker=marker, label=item)
    ax[1].set_xscale("log")
    ax[1].set_yscale("log")
    ax[1].axhline(TOL32, color="gray", ls=":", label="2e-5")
    ax[1].set_xlabel("lambda")
    ax[1].set_ylabel("normalised fp32-vs-fp64 error")
    ax[1].set_title("v8 precision (same rounded fp32 input, rho=1)")
    ax[1].grid(True, which="both", alpha=0.3)
    ax[1].legend(fontsize=7)
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES / "s3_stability.png", dpi=130)
    plt.close(fig)

    # ---------- failures ----------
    failures = [r for r in rows if r["passed"] is False]
    print(f"S3 rows={len(rows)} precision_cells={len(precise)} failures={len(failures)}")
    if q_meta:
        for m in q_meta:
            print("  quantile source:", m)
    for f in failures[:30]:
        print("  FAIL", f["suite"], f["regime"], f["dtype"], f["item"],
              "abs", f["abs_err"], "norm", f["norm_err"],
              "lam", f["lam"], "rho", f["rho_a"], f["rho_b"])
    raise SystemExit(0 if not failures else 1)


if __name__ == "__main__":
    main()
