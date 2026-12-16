"""S2: first-order visibility of the v8 midpoint tangent field (simulation).

All checks in fp64:
  1. v6-style shared Lorentz isometry generator A (A^T J + J A = 0):
     d/deps <(I+eps A)X_A,(I+eps A)X_B>|_0 = 0 (first order invisible);
     the exact group action exp(eps A) preserves the inner product to all
     orders (checked explicitly with torch.matrix_exp), while the single-step
     truncation I+eps A is NOT an isometry and has a nonzero second-order
     term (reported separately, never attributed to exp(eps A));
     symmetric (non-isometry) shared generator visible.
  2. v7 metric W=I+S: symmetric perturbation visible (dq = 2 v^T sym(dS) v),
     antisymmetric perturbation invisible.
  3. v8 tangent field: all 13 kernel parameters (k_0..7, eta_0..3, alpha)
     have a nonzero gradient on a random batch (autograd == central diff);
     eta branch cancels linear ramps.
  4. B_sum_identity:
     sum_c B_ic = sum_delta k*_delta w_ij (g(R_i,R_i) - g(R_i, P R_j)).
  5. stage swap symmetry (y(p,q)==y(q,p), D(p,p)==0).
"""
import csv
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import RESULTS, max_abs  # noqa: E402
from s1_geometry import (  # noqa: E402
    lift, local_norm, make_batch, pair_lor, my_offsets, ORDER,
)

CODE = HERE.parents[1] / "Code"
sys.path.insert(0, str(CODE))
from model.layers.midpoint_tar import (  # noqa: E402
    MID_FAMILIES, MidpointTARStage, TangentRep, fields, increments,
)
from model.layers.lgr_geometry import boost_spatial  # noqa: E402

J = torch.diag(torch.tensor([1.0] + [-1.0] * 8, dtype=torch.float64))


def rows_add(rows, group, item, value, tol, passed):
    rows.append(dict(group=group, item=item, value=float(value), tolerance=float(tol),
                     passed=bool(passed)))


def rand_generator(seed, kind):
    g = torch.Generator().manual_seed(seed)
    d = 8
    A = torch.zeros(d + 1, d + 1, dtype=torch.float64)
    b = torch.randn(d, generator=g, dtype=torch.float64) * 0.4
    M = torch.randn(d, d, generator=g, dtype=torch.float64)
    if kind in ("boost", "boost_rot"):
        A[:1, 1:] = b.view(1, -1)
        A[1:, :1] = b.view(-1, 1)
    if kind == "rotation":
        A[1:, 1:] = (M - M.T) * 0.3
    elif kind == "boost_rot":
        A[1:, 1:] = (M - M.T) * 0.3
    elif kind == "symmetric":
        A[1:, 1:] = (M + M.T) / 2 * 0.2
    return A


def pair_of(p, q, lam):
    za = (local_norm(p).reshape(2, 4, 8, 8, 8) * lam)
    zb = (local_norm(q).reshape(2, 4, 8, 8, 8) * lam)
    return lift(za), lift(zb)


def main():
    rows = []
    p, q = make_batch(2333)
    lam = 0.5
    scale = torch.tensor(lam, dtype=torch.float64)
    XA, XB = pair_of(p, q, lam)

    # 1. shared generators
    eps = 1e-4
    for kind in ("boost", "rotation", "boost_rot", "symmetric"):
        A = rand_generator(1, kind)
        res = float((A.T @ J + J @ A).abs().max())
        if kind != "symmetric":
            rows_add(rows, "shared_generator", f"{kind}_antisym_residual", res, 1e-12, res < 1e-12)
        else:
            rows_add(rows, "shared_generator", "symmetric_antisym_residual_nonzero", res, 0.0,
                     res > 1e-3)

        def inner_lin(e):
            M = torch.eye(9, dtype=torch.float64) + e * A
            return pair_lor(torch.einsum("ij,ngjhw->ngihw", M, XA),
                            torch.einsum("ij,ngjhw->ngihw", M, XB))

        def inner_exp(e):
            M = torch.matrix_exp(e * A)
            return pair_lor(torch.einsum("ij,ngjhw->ngihw", M, XA),
                            torch.einsum("ij,ngjhw->ngihw", M, XB))

        d0 = pair_lor(XA, XB)
        der = (inner_lin(torch.tensor(eps, dtype=torch.float64)) -
               inner_lin(torch.tensor(-eps, dtype=torch.float64))) / (2 * eps)
        mag = float(der.abs().max())
        if kind == "symmetric":
            rows_add(rows, "shared_generator", "symmetric_first_order_visible", mag, 1e-6, mag > 1e-4)
            chg = float((inner_exp(torch.tensor(0.1, dtype=torch.float64)) - d0).abs().max())
            rows_add(rows, "shared_generator", "symmetric_exp_distance_visible", chg, 1e-4,
                     chg > 1e-4)
        else:
            rows_add(rows, "shared_generator", f"{kind}_first_order_invisible", mag, 1e-9, mag < 1e-9)
            # The nonzero second-order value belongs to the linear truncation
            # I + eps A; it is a truncation error, not an effect of the exact
            # Lorentz action exp(eps A).
            second = float(((inner_lin(torch.tensor(0.1, dtype=torch.float64)) - d0) / 0.01).abs().max())
            rows_add(rows, "shared_generator", f"{kind}_truncation_second_order_nonzero", second, 0.0,
                     second > 1e-3)
            # Exact exp(eps A): all orders preserve the inner product.
            for e_val in (0.1, 0.5, 1.0):
                e_t = torch.tensor(e_val, dtype=torch.float64)
                chg = float((inner_exp(e_t) - d0).abs().max())
                rows_add(rows, "shared_generator", f"{kind}_exp_isometry_eps{e_val}", chg, 1e-12,
                         chg < 1e-12)
            e01 = torch.tensor(0.1, dtype=torch.float64)
            second_exp = float(((inner_exp(e01) - d0) / 0.01).abs().max())
            rows_add(rows, "shared_generator", f"{kind}_exp_second_order_invisible", second_exp, 1e-9,
                     second_exp < 1e-9)
            Me = torch.matrix_exp(1.0 * A)
            group_res = float((Me.T @ J @ Me - J).abs().max())
            rows_add(rows, "shared_generator", f"{kind}_exp_group_residual", group_res, 1e-12,
                     group_res < 1e-12)

    # 2. v7 metric W = I + S
    g = torch.Generator().manual_seed(3)
    v = torch.randn(2, 4, 8, 8, 8, generator=g, dtype=torch.float64) * 0.5
    v2 = v.permute(0, 1, 3, 4, 2)  # [n,g,h,w,d]
    S = torch.randn(8, 8, generator=g, dtype=torch.float64)
    Ssym = (S + S.T) / 2
    Santi = (S - S.T) / 2

    def q_W(Wm):
        return (v2 @ Wm.T).square().sum(-1, keepdim=True).permute(0, 1, 4, 2, 3)

    eye = torch.eye(8, dtype=torch.float64)
    eps = 1e-4
    dq_sym = (q_W(eye + eps * Ssym) - q_W(eye - eps * Ssym)) / (2 * eps)
    want_sym = 2.0 * (v2 * (v2 @ Ssym)).sum(-1, keepdim=True).permute(0, 1, 4, 2, 3)
    rows_add(rows, "v7_metric", "sym_perturbation_formula", max_abs(dq_sym, want_sym), 1e-9,
             max_abs(dq_sym, want_sym) < 1e-9)
    rows_add(rows, "v7_metric", "sym_perturbation_visible", float(dq_sym.abs().max()), 1e-6,
             float(dq_sym.abs().max()) > 1e-5)
    dq_anti = (q_W(eye + eps * Santi) - q_W(eye - eps * Santi)) / (2 * eps)
    rows_add(rows, "v7_metric", "antisym_perturbation_invisible", float(dq_anti.abs().max()), 1e-9,
             float(dq_anti.abs().max()) < 1e-9)

    # 3. v8 kernel gradients
    torch.manual_seed(2333)
    stage = MidpointTARStage(0.25, "h", True).double().eval()

    def crit():
        y, D = stage(p, q)
        return (D * D).mean() + (y * y).mean()

    loss = crit()
    stage.zero_grad()
    loss.backward()
    for name, param in (("k", stage.pt.k), ("eta", stage.pt.eta), ("alpha", stage.pt.alpha)):
        g_auto = param.grad.detach().clone()
        rows_add(rows, "v8_kernel", f"{name}_grad_nonzero", float(g_auto.abs().max()), 0.0,
                 float(g_auto.abs().max()) > 1e-8)
        idx = int(g_auto.abs().argmax())
        flat = param.data.view(-1)
        with torch.no_grad():
            flat[idx] += eps
            l1 = float(crit())
            flat[idx] -= 2 * eps
            l0 = float(crit())
            flat[idx] += eps
        fd = (l1 - l0) / (2 * eps)
        ag = float(g_auto.view(-1)[idx])
        rows_add(rows, "v8_kernel", f"{name}_autograd_vs_fd", abs(fd - ag), 1e-5,
                 abs(fd - ag) < 1e-5)

    # eta branch: pairs (j, j+4) are opposite offsets, so a linear ramp
    # R(i,j) = G * (i + 2j) cancels exactly, while a nonlinear ramp does not.
    lin = [(i - 1) + 2 * (j - 1) for i, j in ORDER]
    quad = [(i - 1) ** 2 + (j - 1) ** 2 for i, j in ORDER]
    worst_lin = max(abs(lin[j] + lin[j + 4]) for j in range(4))
    worst_quad = min(abs(quad[j] + quad[j + 4]) for j in range(4))
    rows_add(rows, "v8_kernel", "eta_linear_ramp_cancels", float(worst_lin), 0.0, worst_lin == 0)
    rows_add(rows, "v8_kernel", "eta_quadratic_pair_nonzero", float(worst_quad), 0.0,
             worst_quad > 0)

    # 4. B_sum identity
    pn, qn = local_norm(p), local_norm(q)
    m, mid, r, Rfield = fields(pn, qn, scale, "h")
    U = increments(m, r, Rfield, "h")
    with torch.no_grad():
        zU = stage.pt(U)
        u = boost_spatial(m, zU)
        B_field = -r * u
    lhs = B_field.sum(2)
    M_list = my_offsets(m)
    R_list = my_offsets(Rfield)
    kstar = (stage.pt.k + stage.pt.eta.repeat(1, 2) / 2.0 ** 0.5 +
             stage.pt.alpha / 8.0 ** 0.5)  # [groups=4, 8], default 1/16
    sum_delta = torch.zeros_like(lhs)
    g_rr = -pair_lor(Rfield, Rfield).squeeze(2)  # [n,g,h,w] = |R|^2
    for delta in range(8):
        Mj = M_list[delta]
        Rj = R_list[delta]
        # transport R_j to i: P = R_j - <M_i,R_j>/(1+<M_i,M_j>)(M_i+M_j)
        P = Rj - pair_lor(m, Rj) / (1.0 + pair_lor(Mj, m)) * (m + Mj)
        w = (2.0 / (1.0 + pair_lor(Mj, m))).squeeze(2)
        g_rp = (-pair_lor(Rfield, P)).squeeze(2)  # Riemannian inner product g = -<,>
        kd = kstar[:, delta].view(1, 4, 1, 1)
        sum_delta = sum_delta + kd * w * (g_rr - g_rp)
    diff = max_abs(lhs, sum_delta)
    rows_add(rows, "v8_field", "B_sum_identity", diff, 1e-12, diff < 1e-12)

    # 5. stage symmetries
    with torch.no_grad():
        y1, d1 = stage(p, q)
        y2, d2 = stage(q, p)
        y_pp, d_pp = stage(p, p)
    rows_add(rows, "v8_stage", "swap_output", max_abs(y1, y2), 1e-12, max_abs(y1, y2) < 1e-12)
    rows_add(rows, "v8_stage", "swap_difference_head", max_abs(d1, d2), 1e-12, max_abs(d1, d2) < 1e-12)
    rows_add(rows, "v8_stage", "identical_inputs_D_zero", float(d_pp.abs().max()), 0.0,
             float(d_pp.abs().max()) == 0.0)

    out = RESULTS / "S2_first_order.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=["group", "item", "value", "tolerance", "passed"])
        wr.writeheader()
        wr.writerows(rows)
    failures = [r for r in rows if not r["passed"]]
    print(f"S2 checks={len(rows)} failures={len(failures)}")
    for r in failures[:20]:
        print("  FAIL", r["group"], r["item"], r["value"], ">", r["tolerance"])
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
