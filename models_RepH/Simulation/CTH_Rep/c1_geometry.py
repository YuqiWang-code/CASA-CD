"""C1 -- Lorentz geometry validity, retraction and distance checks."""
import sys
from pathlib import Path

import torch

CODE = Path(__file__).resolve().parents[2] / "Code"
sys.path.insert(0, str(CODE))

from _common import check, random_features, report, write_csv  # noqa: E402
from model.layers.cth_geometry import (  # noqa: E402
    CTHGeometryLevel,
    algebra_from_parts,
    apply_spatial_kernel,
    lift_grouped,
    local_update,
    local_update_dense,
    mink_inner,
    squared_distance_stable,
)


def apply_ambient(M, X):
    B, G, C, H, W = X.shape
    flat = X.permute(1, 0, 2, 3, 4).reshape(G, B, C, H * W)
    out = torch.einsum("gij,gbjn->gbin", M, flat)
    return out.reshape(G, B, C, H, W).permute(1, 0, 2, 3, 4)


def main():
    torch.manual_seed(0)
    rows, checks = [], []
    G, d, H, W, B = 4, 8, 8, 6, 2
    z = random_features(G, d, H, W, batch=B, scale=0.6, dtype=torch.float64)

    X = lift_grouped(z)
    inner = mink_inner(X, X).squeeze(2)
    err = float((inner - 1).abs().max())
    check(checks, "lift stays on hyperboloid (fp64)", err, 1e-12)

    X32 = lift_grouped(z.float())
    inner32 = mink_inner(X32, X32).squeeze(2)
    err32 = float((inner32 - 1).abs().max())
    check(checks, "lift stays on hyperboloid (fp32)", err32, 1e-4)

    level = CTHGeometryLevel(groups=G, family="h", spatial="rep").double()
    with torch.no_grad():
        for name, param in level.named_parameters():
            if name == "f":
                continue
            param.add_(0.05 * torch.randn_like(param))
    kernel = level.spatial_kernel()
    b, om = level.parts()
    sp = apply_spatial_kernel(X, kernel)
    Y = local_update(X, sp, b, om)
    Yd = local_update_dense(X, sp, b, om)
    err_y = float((mink_inner(Y.detach(), Y.detach()).squeeze(2) - 1).abs().max())
    check(checks, "local_update retraction stays on manifold (fp64)", err_y, 1e-10)
    rel = float((Y - Yd).abs().max() / Y.abs().max())
    check(checks, "closed form vs dense reference (relative)", rel, 1e-8)

    level_e = CTHGeometryLevel(groups=G, family="e", spatial="plain").double()
    ze = random_features(G, d, H, W, batch=B, scale=0.3, dtype=torch.float64)
    d2e, _, _ = level_e(ze, ze + 0.01, torch.tensor(1.0, dtype=torch.float64))
    check(checks, "euclidean level finite", float(torch.isfinite(d2e).float().mean()), 1.0,
          passed=bool(torch.isfinite(d2e).all()))

    z2 = z + 0.05 * torch.randn_like(z)
    Xb = lift_grouped(z2)
    d2 = squared_distance_stable(X, Xb).squeeze(2)
    check(checks, "distance non-negative", float(d2.min()), 0.0,
          passed=bool((d2 >= 0).all()))
    d2_self = squared_distance_stable(X, X).squeeze(2)
    check(checks, "d(x,x)=0", float(d2_self.abs().max()), 1e-12)

    d2_rev = squared_distance_stable(Xb, X).squeeze(2)
    check(checks, "distance symmetry", float((d2 - d2_rev).abs().max()), 1e-12)

    # shared pseudo-orthogonal isometry exp(A), A in so(1,d)
    b0 = torch.randn(G, d, dtype=torch.float64) * 0.3
    om0 = torch.randn(G, d, d, dtype=torch.float64) * 0.1
    om0 = om0 - om0.transpose(1, 2)
    A = algebra_from_parts(b0, om0)
    M = torch.matrix_exp(A)
    Xiso, Xb_iso = apply_ambient(M, X), apply_ambient(M, Xb)
    d2_iso = squared_distance_stable(Xiso, Xb_iso).squeeze(2)
    rel_iso = float((d2 - d2_iso).abs().max() / d2.abs().max())
    check(checks, "shared-isometry invariance", rel_iso, 1e-9)

    tiny = z + 1e-3 * torch.randn_like(z)
    Xt = lift_grouped(tiny)
    ds = ((X[:, :, 1:] - Xt[:, :, 1:]) ** 2).sum(dim=2, keepdim=True)
    dt = (X[:, :, :1] - Xt[:, :, :1]) ** 2
    h = (0.5 * (ds - dt)).clamp_min(0)
    direct = 4 * torch.asinh((0.5 * h).sqrt()) ** 2
    stable = squared_distance_stable(X, Xt)
    rel_taylor = float((direct - stable).abs().max() / direct.abs().max())
    check(checks, "small-h branch accuracy", rel_taylor, 1e-9)

    for name, value in (("lift_fp64_err", err), ("lift_fp32_err", err32),
                        ("retraction_err", err_y), ("dense_rel", rel),
                        ("iso_rel", rel_iso), ("taylor_rel", rel_taylor)):
        rows.append(dict(metric=name, value=float(value)))

    ok = report("C1 geometry", checks)
    write_csv("c1_geometry.csv", rows)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
