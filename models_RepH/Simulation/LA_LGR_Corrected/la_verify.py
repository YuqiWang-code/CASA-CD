"""LA-LGR-Corrected standalone verification (self-contained math checks).

LA1 exact algebra vs ambient projection+retraction reference;
LA2 batch independence; LA3 manifold stay; LA4 low-rank auxiliary generator.
No training, no network: imports the production closed form and compares.
Writes results/la_checks.csv and results/la_summary.txt.
"""
import csv
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "Code"))

from model.layers.la_lgr_corrected import corrected_h, low_rank_parts  # noqa: E402
from model.layers.lgr_geometry import mink_inner  # noqa: E402

torch.set_default_dtype(torch.float64)
torch.manual_seed(0)
RES = os.path.join(HERE, "results")
os.makedirs(RES, exist_ok=True)
D = 8


def mink(y):
    m = torch.zeros(y.shape[-1])
    m[0] = -1.0
    m[1:] = 1.0
    return (y * y * m).sum(-1)


def normalize(x):
    return x / torch.sqrt((-mink(x)).unsqueeze(-1).clamp_min(1e-30))


def spaced(g, d=D):
    z = torch.randn(g, d + 1)
    z[..., 0] = 1.5 + z[..., 0].abs()
    z[..., 1:] *= 0.3
    return normalize(z)


def ambient_ref(X, S, b, om):
    """S = S_sp + A X, V = P_X(S), Y = R_X(V) = normalize(sqrt(1+|V|^2) X + V)."""
    G = X.shape[0]
    A = X.new_zeros(G, D + 1, D + 1)
    A[:, 1:, 1:] = om
    A[:, 1:, 0] = b
    A[:, 0, 1:] = b
    S = S + torch.einsum("gij,gj->gi", A, X)
    V = S - mink_inner(as5(X), as5(S)).view(S.shape[0], 1) * X
    r = torch.sqrt(1 + (V * V * torch.cat([-torch.ones_like(V[:, :1]), torch.ones_like(V[:, 1:])], -1)).sum(-1))
    Y = r.unsqueeze(-1) * X + V
    return normalize(Y)


def as5(x, c=D + 1):
    return x.view(x.shape[0], 1, c, 1, 1)


def main():
    rows = []

    # LA1: identity at u = 0 and agreement with the ambient reference.
    g = 5
    X = spaced(g)
    zero = as5(X.new_zeros(g, D + 1), c=D + 1)
    Y0 = corrected_h(as5(X), zero, torch.zeros(g, D), torch.zeros(g, D, D))
    rows.append(["LA1_identity", float((Y0 - as5(X)).abs().max()), "1e-12"])

    S_sp = as5(torch.randn(g, 1, D + 1) * 0.05, c=D + 1) if False else as5(torch.randn(g, D + 1) * 0.05, c=D + 1)
    b = torch.randn(1, D) * 0.05
    om = torch.randn(1, D, D) * 0.03
    om = om - om.transpose(-1, -2)
    Y = corrected_h(as5(X), S_sp, b, om)
    S = S_sp.view(g, D + 1)
    Xr = X
    Y_ref = ambient_ref(Xr, S, b, om)
    rows.append(["LA1_ambient_ref", float((Y.view(g, D + 1) - Y_ref).abs().max()), "1e-12"])

    # LA2: batch independence.
    Yb = corrected_h(as5(X), S_sp, b, om)
    Y1 = torch.stack([corrected_h(as5(X[i:i + 1]), S_sp[i:i + 1], b, om).view(1, D + 1) for i in range(g)]).view(g, D + 1)
    rows.append(["LA2_batch_diff", float((Yb.view(g, D + 1) - Y1).abs().max()), "1e-13"])

    # LA3: manifold stay.
    q = mink(Y.view(g, D + 1)) + 1.0
    rows.append(["LA3_q_resid", float(q.abs().max()), "1e-12"])

    # LA4: low-rank generator antisymmetry (b, Omega) for nonzero f, g.
    f = torch.randn(g, D + 1) * 0.1 + torch.tensor([1.0] + [0.0] * D)
    gg = torch.randn(g, D + 1) * 0.1
    b_aux, om_aux = low_rank_parts(f, gg)
    A = torch.zeros(g, D + 1, D + 1)
    A[:, 1:, 1:] = om_aux
    A[:, 1:, 0] = b_aux
    A[:, 0, 1:] = b_aux
    J = torch.diag(torch.tensor([-1.0] + [1.0] * D))
    resid = A.transpose(-1, -2) @ J + J @ A
    rows.append(["LA4_metric_antisym", float(resid.abs().max()), "1e-14"])

    path = os.path.join(RES, "la_checks.csv")
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["check", "value", "threshold"])
        w.writerows(rows)
    with open(os.path.join(RES, "la_summary.txt"), "w") as fh:
        for r in rows:
            fh.write("%s %.3e (threshold %s)\n" % (r[0], r[1], r[2]))
    for r in rows:
        print("%s %.3e" % (r[0], r[1]))


if __name__ == "__main__":
    main()
