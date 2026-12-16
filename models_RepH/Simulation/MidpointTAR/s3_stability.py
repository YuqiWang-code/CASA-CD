"""S3: numerical stability of the midpoint geometry and the fold (simulation).

Simulation grid: feature magnitude rho in {0.3, 1, 3}, scale lam in
{0.05, 0.25, 0.5, 1, 2, 4, 8}, dtype in {float32, float64}.
Reference is always float64 computed from the same (cast) inputs.

Measured per cell:
  - legality  max |<M,M> - 1|
  - recon     max |sqrt(1+s) M - V - X_A|  (V = R * sqrt(lam^2+s))
  - naive     the same reconstruction with the naive midpoint
              (X_A+X_B)/sqrt(<X_A+X_B, X_A+X_B>) in that dtype
  - weight    |2/(1+cosh d) - sech^2(d/2)| for a neighbor pair
  - stage_fold  max |y(expand) - y(deploy)| for a random stage
Plus formula checks: Taylor branch continuity at q0=1e-4, small-q
D_H/(4q) -> 1 with coefficient -q/3, and a fold equivalence check.
"""
import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import FIGURES, RESULTS, write_csv, write_json, max_abs  # noqa: E402
from s1_geometry import lift, local_norm, pair_lor, d_from_cosh  # noqa: E402
from model.layers.mcs_geometry import midpoint_half_displacement  # noqa: E402
from model.layers.midpoint_tar import MidpointTARStage  # noqa: E402


def make_features(seed, rho, dtype):
    g = torch.Generator().manual_seed(seed)
    h = w = 8
    a = torch.randn(2, 4, 8, h, w, generator=g, dtype=torch.float64)
    b = a + 0.7 * torch.randn(2, 4, 8, h, w, generator=g, dtype=torch.float64)
    # normalize each 8-vector to magnitude ~rho
    for t in (a, b):
        m = (t.square().sum(2, keepdim=True)).sqrt().clamp_min(1e-8)
        t.copy_(t * (rho / m))
    return a.to(dtype), b.to(dtype)


def geometry_errors(za, zb, dtype, ref):
    """Return M, V (Lorentz), s and the stable quantities for one dtype."""
    v, aux = midpoint_half_displacement(za, zb, return_diag=True)
    m = torch.cat((aux["mt"], aux["mz"]), 2)
    lam = ref["lam"]
    s_hat = v.square().sum(2, keepdim=True)
    den = (lam * lam + s_hat).sqrt()
    R = torch.cat((aux["dt"], zb - za), 2) / (2 * den)
    V = R * den
    s = -pair_lor(V, V)
    return m, V, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=RESULTS)
    args = ap.parse_args()

    rows = []
    # ---------- formula checks ----------
    q = torch.tensor([1e-8, 1e-6, 1e-4, 1e-2, 0.1, 1.0, 10.0, 100.0], dtype=torch.float64)
    direct = 4.0 * torch.asinh(q.sqrt()).square()
    taylor = 4.0 * q - (4.0 / 3.0) * q * q + (32.0 / 45.0) * q.pow(3)
    at_q0 = float((direct[q == 1e-4] - taylor[q == 1e-4]).abs().max())
    rows.append(dict(dtype="float64", rho="formula", lam="formula",
                     item="taylor_vs_direct_at_q0_1e-4", value=at_q0))
    rel_he = (direct / (4.0 * q) - 1.0)
    expect = -(1.0 / 3.0) * q + (8.0 / 45.0) * q * q
    row_q = float((rel_he - expect).abs().max())
    rows.append(dict(dtype="float64", rho="formula", lam="formula",
                     item="DH_over_4q_series_residual", value=row_q))
    rows.append(dict(dtype="float64", rho="formula", lam="formula",
                     item="DH_over_4q_minus_expect_at_1e-2",
                     value=float((rel_he - expect)[q == 1e-2].abs().max())))

    # ---------- grid ----------
    stage_g = torch.Generator().manual_seed(7)
    for lam in (0.05, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0):
        for rho in (0.3, 1.0, 3.0):
            p64, q64 = make_features(11, rho, torch.float64)
            a64 = p64 * lam
            b64 = q64 * lam
            XA64, XB64 = lift(a64), lift(b64)
            Ssum = XA64 + XB64
            Mref = Ssum / pair_lor(Ssum, Ssum).sqrt()
            Vref = (XB64 - XA64) / 2.0
            sref = -pair_lor(Vref, Vref)
            for dtype in (torch.float64, torch.float32):
                name = str(dtype).replace("torch.", "")
                p = p64.to(dtype)
                qq = q64.to(dtype)
                a = p * lam
                b = qq * lam
                m, V, s = geometry_errors(a, b, dtype, dict(lam=lam))
                M = m.double()
                Vd = V.double()
                sd = s.double()
                XA = lift(a.double())
                leg = float((pair_lor(M, M) - 1.0).abs().max())
                recon = max_abs((1.0 + sd).sqrt() * M - Vd, XA)
                S = lift(a) + lift(b)
                Mn = (S / pair_lor(S, S).sqrt()).double()
                naive_m = max_abs(Mn, Mref)
                naive_rec = max_abs((1.0 + sd).sqrt() * Mn - Vd, XA)
                # neighbor weight with a shifted midpoint
                m_shift = torch.roll(M, shifts=1, dims=3)
                c = pair_lor(M, m_shift).clamp_min(1.0)
                w1 = 2.0 / (1.0 + c)
                w2 = 1.0 / torch.cosh(d_from_cosh(c) * 0.5).square()
                w_err = float((w1 - w2).abs().max())
                rows.extend([
                    dict(dtype=name, rho=rho, lam=lam, item="legality", value=leg),
                    dict(dtype=name, rho=rho, lam=lam, item="recon", value=recon),
                    dict(dtype=name, rho=rho, lam=lam, item="naive_midpoint_err", value=naive_m),
                    dict(dtype=name, rho=rho, lam=lam, item="naive_recon", value=naive_rec),
                    dict(dtype=name, rho=rho, lam=lam, item="M_err", value=max_abs(M, Mref)),
                    dict(dtype=name, rho=rho, lam=lam, item="s_err", value=max_abs(sd, sref)),
                    dict(dtype=name, rho=rho, lam=lam, item="weight_err", value=w_err),
                ])

    # ---------- stage fold ----------
    p64, q64 = make_features(11, 1.0, torch.float64)
    for lam in (0.05, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0):
        for dtype in (torch.float64, torch.float32):
            name = str(dtype).replace("torch.", "")
            torch.manual_seed(2333)
            st = MidpointTARStage(lam, "h", True).to(dtype)
            with torch.no_grad():
                st.pt.k.uniform_(0.02 / 8, 0.08 / 8)
                st.pt.eta.uniform_(-0.01, 0.01)
                st.pt.alpha.uniform_(-0.01, 0.01)
            st.eval()
            p = p64.reshape(2, 32, 8, 8).to(dtype)
            q = q64.reshape(2, 32, 8, 8).to(dtype)
            with torch.no_grad():
                y, D = st(p, q)
                # ideal fold in the same dtype: plain stage with the folded kernel
                kstar = (st.pt.k + st.pt.eta.repeat(1, 2) / 2.0 ** 0.5 +
                         st.pt.alpha / 8.0 ** 0.5)
                dep = MidpointTARStage(lam, "h", False).to(dtype)
                dep.load_state_dict({k: v for k, v in st.state_dict().items()
                                     if k in dep.state_dict()})
                dep.pt.k.copy_(kstar)
                dep.eval()
                y2, D2 = dep(p, q)
            rows.append(dict(dtype=name, rho=1.0, lam=lam, item="stage_fold_y",
                             value=max_abs(y, y2)))
            rows.append(dict(dtype=name, rho=1.0, lam=lam, item="stage_fold_D",
                             value=max_abs(D, D2)))

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "S3_stability.csv", rows)

    # key maxima per dtype and lam
    summary = {}
    for dtype in ("float64", "float32"):
        for item in ("legality", "recon", "naive_midpoint_err", "naive_recon",
                     "stage_fold_y", "stage_fold_D", "weight_err"):
            vals = [(r["lam"], r["value"]) for r in rows
                    if r["dtype"] == dtype and r["item"] == item and isinstance(r["lam"], float)]
            if vals:
                worst = max(vals, key=lambda t: t[1])
                summary[f"{dtype}:{item}"] = dict(worst_lam=worst[0], value=worst[1])
    write_json(out / "S3_summary.json", summary)

    # figure: error vs lam
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for dtype, ls in (("float64", "-"), ("float32", "--")):
        for item, marker in (("recon", "o"), ("naive_recon", "s"), ("stage_fold_y", "^")):
            xs, ys = [], []
            for r in rows:
                if r["dtype"] == dtype and r["item"] == item and isinstance(r["lam"], float) and r["rho"] == 1.0:
                    xs.append(r["lam"])
                    ys.append(max(r["value"], 1e-18))
            if xs:
                ax[0].plot(xs, ys, ls, marker=marker, label=f"{dtype} {item}")
    ax[0].set_xscale("log")
    ax[0].set_yscale("log")
    ax[0].set_xlabel("lambda")
    ax[0].set_ylabel("error (max abs)")
    ax[0].set_title("Reconstruction / fold error vs lambda (rho=1)")
    ax[0].grid(True, which="both", alpha=0.3)
    ax[0].legend(fontsize=7)
    for dtype, ls in (("float64", "-"), ("float32", "--")):
        xs, ys = [], []
        for r in rows:
            if r["dtype"] == dtype and r["item"] == "legality" and isinstance(r["lam"], float) and r["rho"] == 1.0:
                xs.append(r["lam"])
                ys.append(max(r["value"], 1e-18))
        if xs:
            ax[1].plot(xs, ys, ls, marker="o", label=f"{dtype} legality")
    ax[1].set_xscale("log")
    ax[1].set_yscale("log")
    ax[1].set_xlabel("lambda")
    ax[1].set_title("|<M,M>-1| vs lambda")
    ax[1].grid(True, which="both", alpha=0.3)
    ax[1].legend(fontsize=7)
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES / "s3_stability.png", dpi=130)
    plt.close(fig)

    # checks (tolerances from the doc: FP64 <= 1e-12, FP32 <= 2e-5)
    failures = []
    for key, val in summary.items():
        dtype = key.split(":")[0]
        item = key.split(":")[1]
        tol = 1e-12 if dtype == "float64" else 2e-5
        if item in ("naive_midpoint_err", "naive_recon"):
            continue
        if item == "weight_err":
            tol = 1e-12 if dtype == "float64" else 2e-5
        if val["value"] > tol:
            failures.append((key, val["value"], tol))
    print(f"S3 rows={len(rows)} failures={len(failures)}")
    for f in failures:
        print("  FAIL", f)
    raise SystemExit(0 if not failures else 1)


if __name__ == "__main__":
    main()
