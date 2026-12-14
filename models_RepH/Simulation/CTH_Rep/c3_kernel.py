"""C3 -- zero-sum branch kernels and their single-convolution equivalence."""
import sys
from pathlib import Path

import torch

CODE = Path(__file__).resolve().parents[2] / "Code"
sys.path.insert(0, str(CODE))

from _common import check, report, write_csv  # noqa: E402
from model.layers.cth_geometry import (  # noqa: E402
    CTHGeometryLevel,
    apply_spatial_kernel,
    kernel_from_branches,
)
from model.layers.lgr_geometry import diag_kernel, h_kernel, main_kernel, shared_group_conv, v_kernel  # noqa: E402


def branch_sum_kernel(kind, groups, main, h, v, diag):
    """Sum of the individual branch kernels (each [G,1,3,3])."""
    k = main_kernel(main)
    if kind == "rep":
        k = k + h_kernel(h) + v_kernel(v) + diag_kernel(diag)
    return k


def main():
    torch.manual_seed(0)
    rows, checks = [], []
    for kind in ("plain", "rep"):
        for seed in range(3):
            g = 4
            gen = torch.Generator().manual_seed(seed)
            main_p = torch.randn(g, 8, generator=gen) * 0.2
            h = torch.randn(g, 2, generator=gen) * 0.2 if kind == "rep" else None
            v = torch.randn(g, 2, generator=gen) * 0.2 if kind == "rep" else None
            diag = torch.randn(g, 4, generator=gen) * 0.2 if kind == "rep" else None
            kernel = kernel_from_branches(kind, main_p, h, v, diag, g)
            zero_sum = float(kernel.sum(dim=(1, 2, 3)).abs().max())
            checks.append(dict(label=f"{kind} kernel zero-sum/{seed}", value=zero_sum,
                               threshold=1e-6, passed=zero_sum <= 1e-6))
            neighbours = kernel.sum(dim=(1, 2, 3)) - kernel[:, :, 1, 1]
            centre = float((kernel[:, :, 1, 1] + neighbours).abs().max())
            checks.append(dict(label=f"{kind} centre = -sum(neighbours)/{seed}",
                               value=centre, threshold=1e-6,
                               passed=centre <= 1e-6))
            expected = branch_sum_kernel(kind, g, main_p, h, v, diag)
            gap = float((kernel - expected).abs().max())
            checks.append(dict(label=f"{kind} branch-sum identity/{seed}", value=gap,
                               threshold=1e-7, passed=gap <= 1e-7))
            rows.append(dict(kind=kind, seed=seed, zero_sum=zero_sum, centre=centre,
                             branch_gap=gap))
    # a level with zero branches must produce a zero spatial field (identity arm)
    level = CTHGeometryLevel(groups=4, family="h", spatial="plain")
    z = torch.randn(2, 4, 8, 8, 8) * 0.5
    from model.layers.lgr_geometry import lift_grouped
    X = lift_grouped(z)
    sp = apply_spatial_kernel(X, level.spatial_kernel())
    err = float(sp.detach().abs().max())
    checks.append(dict(label="fixed spatial field is zero", value=err, threshold=1e-9,
                       passed=err <= 1e-9))
    rows.append(dict(kind="fixed", seed=0, zero_sum=0.0, centre=0.0, branch_gap=err))

    # convolution equivalence: folded conv == sum of branch convs
    g, channels = 4, 32
    a = torch.randn(2, channels, 12, 12).reshape(2, 4, 8, 12, 12)
    k1 = kernel_from_branches("plain", torch.randn(g, 8) * 0.1, None, None, None, g)
    k2 = kernel_from_branches("rep", torch.zeros(g, 8), torch.randn(g, 2) * 0.1,
                              torch.randn(g, 2) * 0.1, torch.randn(g, 4) * 0.1, g)
    total = k1 + k2
    y_total = shared_group_conv(a, total)
    y_branch = shared_group_conv(a, k1) + shared_group_conv(a, k2)
    gap = float((y_total - y_branch).abs().max())
    checks.append(dict(label="conv linearity of folded kernels", value=gap,
                       threshold=1e-5, passed=gap <= 1e-5))
    rows.append(dict(kind="conv", seed=0, zero_sum=0.0, centre=0.0, branch_gap=gap))

    ok = report("C3 kernel", checks)
    write_csv("c3_kernel.csv", rows)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
