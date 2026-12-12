# -*- coding: utf-8 -*-
"""LA-LGR: exact re-parameterization in the Lorentz Lie algebra (RepH v3).

The local update is the exponential of one ambient generator

    A = [[Omega, b], [b^T, 0]] in so(1, d),     exp(A) in SO+(1, d),

followed by an optional additive spatial field S_sp projected at the new point:

    Xe = exp(A) X,   V = P_Xe(S_sp),   Y = R_Xe(V) = sqrt(1+|V|^2) Xe + V.

The generator is written as  A = A_b + A_Omega (+ A_aux for Rep); the spatial
kernel folds by K = sum_b K_b.  Both sums happen *inside* the training graph
(a single exp and a single retraction), so the deployed module recomputes the
same map from the summed coefficients: folding is exact, not approximate.

E counterpart (E-LA):  z' = z + K z + b + Omega z (linear composition).
"""
import torch
from torch import nn

from model.layers.lgr_geometry import (
    diag_kernel,
    fold_kernels,
    h_kernel,
    lift_grouped,
    main_kernel,
    mink_inner,
    shared_group_conv,
    spatial_readout,
    v_kernel,
)

_D = 8
_UPPER = [(i, j) for i in range(_D) for j in range(i + 1, _D)]   # 28 rotation entries


def omega_from_upper(upper: torch.Tensor) -> torch.Tensor:
    """[G,28] upper-triangular rotation weights -> [G,8,8] skew matrix."""
    G = upper.shape[0]
    omega = upper.new_zeros(G, _D, _D)
    for k, (i, j) in enumerate(_UPPER):
        omega[:, i, j] = upper[:, k]
        omega[:, j, i] = -upper[:, k]
    return omega


def algebra_from_parts(upper: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """[G,28] + [G,8] -> ambient [G,9,9] generator [[Omega,b],[b^T,0]]."""
    G = upper.shape[0]
    A = upper.new_zeros(G, _D + 1, _D + 1)
    A[:, 1:, 1:] = omega_from_upper(upper)   # time is the first coordinate
    A[:, 1:, 0] = b
    A[:, 0, 1:] = b
    return A


def lorentz_exp_apply(X: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
    """Y = exp(A) X with the ambient generator A [G,9,9] (exact matrix exp)."""
    expA = torch.matrix_exp(A)
    return torch.einsum("gij,bgjhw->bgihw", expA, X)


def _retract(Xe: torch.Tensor, S: torch.Tensor) -> torch.Tensor:
    """Project the ambient field S to T_Xe and retract; keeps q(Y)=1."""
    V = S - mink_inner(Xe, S) * Xe
    vv = -mink_inner(V, V)
    return torch.sqrt((1.0 + vv).clamp_min(1e-12)) * Xe + V


class LAModule(nn.Module):
    """One LA-LGR level (64 channels, G groups of d=8 + time)."""

    def __init__(self, d: int = 8, groups: int = 8, family: str = "h",
                 kind: str = "plain"):
        super().__init__()
        assert d == _D, "LA-LGR is implemented for d=8 spatial groups"
        assert family in ("h", "e")
        assert kind in ("plain", "rep", "channel", "diag")
        self.family = family
        self.kind = kind
        self.groups = groups
        self.has_spatial = kind in ("plain", "rep", "diag")
        if self.has_spatial:
            self.free = nn.ParameterDict()
            self.free["main"] = nn.Parameter(torch.zeros(groups, 8))
            if kind == "rep":
                self.free["h"] = nn.Parameter(torch.zeros(groups, 2))
                self.free["v"] = nn.Parameter(torch.zeros(groups, 2))
                self.free["diag"] = nn.Parameter(torch.zeros(groups, 4))
        self.b = nn.Parameter(torch.zeros(groups, d))
        self.upper = nn.Parameter(torch.zeros(groups, len(_UPPER)))
        if kind == "rep":
            self.u = nn.Parameter(torch.zeros(groups, d + 1))
            self.v = nn.Parameter(torch.zeros(groups, d + 1))

    # -- compact coefficients ---------------------------------------------
    def spatial_kernel(self):
        if not self.has_spatial:
            return None
        kernels = [main_kernel(self.free["main"])]
        if self.kind == "rep":
            kernels += [h_kernel(self.free["h"]), v_kernel(self.free["v"]),
                        diag_kernel(self.free["diag"])]
        return fold_kernels(kernels)

    def generator(self):
        b = self.b
        upper = self.upper
        if self.kind == "rep":
            A_aux = (torch.einsum("gi,gj->gij", self.u, self.v)
                     - torch.einsum("gi,gj->gij", self.v, self.u))
            b = b + A_aux[:, :_D, _D]
            upper = upper + torch.stack([A_aux[:, i, j] for (i, j) in _UPPER], dim=1)
        return upper, b

    # -- forward ------------------------------------------------------------
    def forward(self, X: torch.Tensor) -> torch.Tensor:
        kernel = self.spatial_kernel()
        upper, b = self.generator()
        A = algebra_from_parts(upper, b)
        if self.family == "h":
            Xe = lorentz_exp_apply(X, A)
            if kernel is None:
                Y = Xe
            else:
                Y = _retract(Xe, shared_group_conv(X, kernel))
            return spatial_readout(Y)
        z = X[:, :, 1:]
        S = torch.einsum("gij,bgjhw->bgihw", omega_from_upper(upper), z) \
            + b.view(1, -1, _D, 1, 1)
        if kernel is not None:
            S = S + shared_group_conv(z, kernel)
        out = z + S
        return out.reshape(out.shape[0], -1, out.shape[3], out.shape[4])

    # -- deploy -------------------------------------------------------------
    def to_deploy(self) -> "LADeploy":
        kernel = self.spatial_kernel()
        upper, b = self.generator()
        return LADeploy(None if kernel is None else kernel.detach().clone(),
                        upper.detach().clone(), b.detach().clone(),
                        family=self.family)


class LADeploy(nn.Module):
    """Exact single application with the folded generator (no trainable params)."""

    def __init__(self, kernel, upper, b, family="h"):
        super().__init__()
        if kernel is None:
            self.kernel = None
        else:
            self.register_buffer("kernel", kernel.clone())
        self.register_buffer("upper", upper.clone())
        self.register_buffer("b", b.clone())
        self.family = family

    def forward(self, X):
        upper, b = self.upper, self.b
        if self.family == "h":
            Xe = lorentz_exp_apply(X, algebra_from_parts(upper, b))
            Y = Xe if self.kernel is None else _retract(Xe, shared_group_conv(X, self.kernel))
            return spatial_readout(Y)
        z = X[:, :, 1:]
        S = torch.einsum("gij,bgjhw->bgihw", omega_from_upper(upper), z) \
            + b.view(1, -1, _D, 1, 1)
        if self.kernel is not None:
            S = S + shared_group_conv(z, self.kernel)
        out = z + S
        return out.reshape(out.shape[0], -1, out.shape[3], out.shape[4])


class MultiScaleLA(nn.Module):
    """LA-LGR appended to the TAR outputs of levels 2 and 3 (dims 64)."""

    def __init__(self, encoder_dims=(24, 32, 96, 320), dim=64, groups=8,
                 family="h", kind="plain"):
        super().__init__()
        assert dim == groups * _D
        self.groups = groups
        self.layers = nn.ModuleList([
            nn.Identity(),
            LAModule(_D, groups, family, kind),
            LAModule(_D, groups, family, kind),
            nn.Identity(),
        ])

    def _lifted(self, feature):
        b, c, h, w = feature.shape
        z = feature.reshape(b, self.groups, c // self.groups, h, w)
        return lift_grouped(z)

    def forward(self, features):
        out = []
        for layer, feature in zip(self.layers, features):
            if isinstance(layer, nn.Identity):
                out.append(feature)
            else:
                out.append(layer(self._lifted(feature)))
        return out

    def switch_to_deploy(self):
        for index, layer in enumerate(self.layers):
            if isinstance(layer, LAModule):
                self.layers[index] = layer.to_deploy()
        return self


def la_parameter_count(model: nn.Module) -> int:
    total = 0
    for module in model.modules():
        if isinstance(module, LAModule):
            total += sum(p.numel() for p in module.parameters() if p.requires_grad)
    return total


# --------------------------------------------------------------------------- #
# RepH v3 arm table (explicit; no string heuristics)
# --------------------------------------------------------------------------- #
LA_ARMS = {
    "none": None,
    "e-la-plain": dict(family="e", kind="plain"),
    "h-la-plain": dict(family="h", kind="plain"),
    "h-la-rep": dict(family="h", kind="rep"),
    "h-la-channel": dict(family="h", kind="channel"),
    "h-la-diag": dict(family="h", kind="diag"),
}
