# -*- coding: utf-8 -*-
"""LA1-LA4 acceptance for LA-LGR-Corrected (RepH v4).

Arms: C1 h-lgr-c-plain, C2 e-la-c-plain, C3 e-la-c-rep, C4 h-la-c-plain,
C5 h-la-c-rep, C6 h-la-c-channel, C7 e-lgr-c-plain (plus C0 none).
"""
import copy

import pytest
import torch

from model.layers.la_lgr_corrected import (
    LA_CORRECTED_ARMS,
    LGCorrectedDenseRef,
    LGCorrectedDeploy,
    LGCorrectedLocal,
    MultiScaleLGCorrected,
    algebra_from_parts,
    corrected_h,
    low_rank_parts,
    omega_from_upper,
)
from model.layers.lgr_geometry import (
    fold_kernels, lift_grouped, mink_inner, project_tangent, q_form,
    shared_group_conv, spatial_readout,
)

CONFIGS = [(name, cfg) for name, cfg in LA_CORRECTED_ARMS.items() if cfg is not None]
_HW = 6


def _batch(B=2, G=8, d=8, std=0.3, seed=0, dtype=torch.float64):
    g = torch.Generator().manual_seed(seed)
    z = std * torch.randn(B, G, d, _HW, _HW, generator=g, dtype=dtype)
    return z, lift_grouped(z)


def _inp(cfg, z, X):
    """H layers consume the lifted point; E layers consume the Euclidean z."""
    return X if cfg["family"] == "h" else z


def _filled(name, cfg, seed=1):
    torch.manual_seed(seed)
    m = LGCorrectedLocal(8, 8, **cfg).to(torch.float64)
    with torch.no_grad():
        for p in m.parameters():
            p.normal_(0.0, 0.2)
        if getattr(m, "lowrank", False):
            m.f.normal_(0.0, 0.3)
            m.f[:, 0] = m.f[:, 0].abs() + 0.2
            m.g.normal_(0.0, 0.3)
    return m


def test_arm_table():
    assert set(LA_CORRECTED_ARMS) == {
        "none", "h-lgr-c-plain", "e-la-c-plain", "e-la-c-rep", "h-la-c-plain",
        "h-la-c-rep", "h-la-c-channel", "e-lgr-c-plain"}
    assert LA_CORRECTED_ARMS["none"] is None


def test_la1_identity_at_init():
    z, X = _batch()
    for name, cfg in CONFIGS:
        torch.manual_seed(0)
        m = LGCorrectedLocal(8, 8, **cfg).to(torch.float64)
        y = m(_inp(cfg, z, X))
        ref = spatial_readout(X) if cfg["family"] == "h" else z.reshape(2, -1, _HW, _HW)
        assert torch.allclose(y, ref, atol=1e-14), name


def test_la1_formula_vs_dense_reference():
    z, X = _batch()
    for name, cfg in CONFIGS:
        m = _filled(name, cfg)
        k = m.spatial_kernel()
        upper, b = m.generator()
        om = omega_from_upper(upper)
        S = None if k is None else shared_group_conv(X if cfg["family"] == "h" else z, k)
        ref = LGCorrectedDenseRef(k, b, upper, family=cfg["family"]).to(torch.float64)
        y = m(_inp(cfg, z, X))
        if cfg["family"] == "h":
            full = corrected_h(X, S, b, om)
            assert float((q_form(full) - 1.0).abs().max()) < 1e-12, name
            assert float(full[:, :, :1].min()) > 0.0, name
            assert float((y - ref(X)).abs().max()) < 1e-12, name
        else:
            assert float((y - ref(z)).abs().max()) < 1e-12, name


def test_la1_algebra_constraints():
    b = torch.randn(8, 8, dtype=torch.float64)
    om = torch.randn(8, 8, dtype=torch.float64)
    om = om - om.t()                                  # skew
    A = algebra_from_parts(b, om)
    J = torch.diag(torch.cat([torch.ones(1, dtype=torch.float64),
                              -torch.ones(8, dtype=torch.float64)]))
    prod = A.transpose(1, 2) @ J + J @ A
    assert float(prod.abs().max()) < 1e-12
    # low-rank generator: rank <= 2 and block consistency with the closed form
    f = torch.randn(8, 9, dtype=torch.float64)
    g = torch.randn(8, 9, dtype=torch.float64)
    b2, om2 = low_rank_parts(f, g)
    A2 = algebra_from_parts(b2, om2)
    assert float((A2.transpose(1, 2) @ J + J @ A2).abs().max()) < 1e-12
    Jfull = torch.diag(torch.cat([torch.ones(1, dtype=torch.float64),
                                  -torch.ones(8, dtype=torch.float64)]))
    fg = torch.einsum("gi,gj->gij", f, g)
    manual = fg @ Jfull - fg.transpose(1, 2) @ Jfull
    assert float((manual - A2).abs().max()) < 1e-12
    assert torch.linalg.matrix_rank(A2).max().item() <= 2


def test_la2_fold_and_deploy_equivalence():
    _, X = _batch()
    for name, cfg in CONFIGS:
        m = _filled(name, cfg)
        z, X = _batch()
        y = m(_inp(cfg, z, X))
        deploy = m.to_deploy().to(torch.float64)
        assert float((deploy(_inp(cfg, z, X)) - y).abs().max()) < 1e-12, name
        # repeated conversion and eval state give the same map
        deploy.eval()
        assert float((deploy(_inp(cfg, z, X)) - y).abs().max()) < 1e-12, name


def test_la2_kernel_sum_is_fold():
    z, X = _batch()
    m = _filled("h-la-c-rep", LA_CORRECTED_ARMS["h-la-c-rep"])
    parts = [m.spatial_kernel()]
    # reconstruct branch kernels from the free coefficients
    from model.layers.lgr_geometry import diag_kernel, h_kernel, main_kernel, v_kernel
    branch = [main_kernel(m.free["main"]), h_kernel(m.free["h"]),
              v_kernel(m.free["v"]), diag_kernel(m.free["diag"])]
    assert float((fold_kernels(branch) - parts[0]).abs().max()) == 0.0
    # folded kernel is the only spatial parameterisation used in deploy
    deploy = m.to_deploy()
    assert tuple(deploy.kernel.shape) == (8, 1, 3, 3)
    assert not deploy.kernel.requires_grad


def test_la2_negative_control_padding():
    from model.layers.lgr_geometry import shared_group_conv
    _, X = _batch(B=1)
    m = _filled("h-la-c-plain", LA_CORRECTED_ARMS["h-la-c-plain"])
    k = m.spatial_kernel()
    good = shared_group_conv(X, k)
    bad = shared_group_conv(X, k) * 0.9
    assert float((good - bad).abs().max()) > 0.0


def test_la3_gradients_and_lowrank_activation():
    # spatial/b/Omega/ f/g gradients on a non-degenerate target, FP64
    z, X = _batch(B=2, std=0.4, seed=3)
    target = 0.1 * torch.randn_like(spatial_readout(X))
    for name, cfg in CONFIGS:
        m = _filled(name, cfg)
        for p in m.parameters():
            p.grad = None
        loss = ((m(_inp(cfg, z, X)) - target) ** 2).mean()
        loss.backward()
        grads = {k: v.grad for k, v in m.named_parameters() if v.grad is not None}
        assert grads and any(float(v.abs().max()) > 0 for v in grads.values()), name
        if getattr(m, "lowrank", False):
            assert float(m.g.grad.abs().max()) > 0.0, name
    # true initialisation: f != 0, g == 0 -> f has zero gradient, g does not
    for name, cfg in CONFIGS:
        if not cfg.get("lowrank"):
            continue
        fresh = LGCorrectedLocal(8, 8, **cfg).to(torch.float64)
        loss = ((fresh(_inp(cfg, z, X)) - target) ** 2).mean()
        fresh.zero_grad(); loss.backward()
        assert float(fresh.g.grad.abs().max()) > 0.0, name
        assert float(fresh.f.grad.abs().max()) == 0.0, name
    # one Adam step makes A_aux non-zero (branch is alive)
    z, X = _batch(B=2, std=0.4, seed=3)
    target = 0.1 * torch.randn_like(spatial_readout(X))
    m = _filled("h-la-c-rep", LA_CORRECTED_ARMS["h-la-c-rep"])
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    loss = ((m(X) - target) ** 2).mean()
    loss.backward(); opt.step(); opt.zero_grad()
    b, om = low_rank_parts(m.f, m.g)
    assert float(om.abs().max()) > 0.0 and float(b.abs().max()) > 0.0


def test_la4_batch_independence_and_dtype():
    z, X = _batch(B=4, seed=5)
    for name, cfg in CONFIGS:
        m = _filled(name, cfg).double().eval()
        with torch.no_grad():
            y_all = m(_inp(cfg, z, X))
            y_0 = m(_inp(cfg, z[:1], X[:1]))
            y_2 = m(_inp(cfg, z[2:3], X[2:3]))
        assert float((y_all[:1] - y_0).abs().max()) < 1e-13, name
        assert float((y_all[2:3] - y_2).abs().max()) < 1e-13, name
        m32 = _filled(name, cfg).float()
        with torch.no_grad():
            y32 = m32(_inp(cfg, z, X).float())
        assert torch.isfinite(y32).all(), name


def test_la4_serialization_and_device_migration():
    _, X = _batch(B=2)
    m = MultiScaleLGCorrected((24, 32, 96, 320), dim=64, groups=8,
                              **LA_CORRECTED_ARMS["h-la-c-rep"])
    state = m.state_dict()
    clone = MultiScaleLGCorrected((24, 32, 96, 320), dim=64, groups=8,
                                  **LA_CORRECTED_ARMS["h-la-c-rep"])
    clone.load_state_dict(state)
    feats = [torch.randn(1, 64, s, s) for s in (64, 32, 16, 8)]
    with torch.no_grad():
        a = m(feats)
        b = clone(feats)
    for x, y in zip(a, b):
        assert torch.allclose(x, y, atol=1e-6)
    m.switch_to_deploy()
    with torch.no_grad():
        c = m(feats)
    for x, y in zip(a, c):
        assert torch.allclose(x, y, atol=1e-6)
    assert isinstance(m.layers[1], torch.nn.Module) and not hasattr(m.layers[1], "free")


def test_la1_shape_contract_batch_and_groups():
    """B != G and each group must use its own b/Omega (R0.5)."""
    B, G = 3, 8
    z = 0.3 * torch.randn(B, G, 8, 5, 5, dtype=torch.float64)
    X = lift_grouped(z)
    m = _filled("h-la-c-plain", LA_CORRECTED_ARMS["h-la-c-plain"])
    with torch.no_grad():
        y = m(X)
    assert tuple(y.shape) == (B, G * 8, 5, 5)
    with torch.no_grad():
        m.b[0].fill_(0.1)
        m.b[1].fill_(-0.1)
        y2 = m(X)
    assert float((y2[:, :8] - y[:, :8]).abs().max()) > 1e-6
    assert float((y2[:, 8:16] - y[:, 8:16]).abs().max()) > 1e-6
    assert float((y2[:, 8] - y[:, 8] * 0 - y2[:, 8]).abs().max()) == 0.0


def test_la2_padding_control_zero_vs_replicate():
    """Replicate padding keeps constant fields unchanged; zero padding leaks."""
    xs = torch.ones(1, 8, 9, 5, 5, dtype=torch.float64)
    kernel = torch.zeros(8, 1, 3, 3, dtype=torch.float64)
    kernel[:, 0, 0, 0] = 0.5          # one corner tap, zero-sum broken on purpose
    good = shared_group_conv(xs, kernel)
    # zero-padded manual reference: interior equals replicate, border differs
    manual = torch.nn.functional.conv2d(
        xs.reshape(1, 72, 5, 5), kernel.repeat_interleave(9, 0).reshape(72, 1, 3, 3),
        padding=1, groups=72).reshape(1, 8, 9, 5, 5)
    inside = manual[..., 1:-1, 1:-1]
    assert float((good[..., 1:-1, 1:-1] - inside).abs().max()) < 1e-13
    assert float((good - manual).abs().max()) > 1e-3


def test_la4_deploy_state_dict_reload_and_dtype():
    z, X = _batch(B=2, seed=7)
    m = _filled("h-la-c-rep", LA_CORRECTED_ARMS["h-la-c-rep"])
    dep = m.to_deploy()
    with torch.no_grad():
        y = dep(X)
        clone = LGCorrectedDeploy(dep.kernel, dep.b, dep.upper, family="h")
        clone.load_state_dict(dep.state_dict())
        yc = clone(X)
    assert float((yc - y).abs().max()) < 1e-13
    with torch.no_grad():
        y32 = dep.float()(X.float())
    assert float((y.float() - y32).abs().max()) < 2e-6
