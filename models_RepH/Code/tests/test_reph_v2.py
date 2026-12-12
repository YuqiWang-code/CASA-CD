"""RepH v2 acceptance: R1-R7 topology/property tests and T1 grad/fold checks.

Run with:  python -m pytest tests/test_reph_v2.py -q
"""
import copy
import math

import pytest
import torch

from model.layers.lgr_geometry import (
    LGRDeploy, LGRLocal, REPH_ARMS, build_local, h_kernel, diag_kernel, main_kernel,
    shared_group_conv, v_kernel,
    boost_spatial, inverse_boost, lift_grouped, normalize_future, project_tangent,
    q_form, retract, shared_group_conv as _sgc)
from model.str_hyper_tar import HyperTARScale, MultiScaleHyperTAR


# --------------------------------------------------------------------------- #
# R1 parameter topology
# --------------------------------------------------------------------------- #
def test_r1_parameter_topology():
    plain = LGRLocal(8, 8, kind="plain")
    rep = LGRLocal(8, 8, kind="rep")
    assert sum(p.numel() for p in plain.parameters()) == 8 * 8
    assert sum(p.numel() for p in rep.parameters()) == 16 * 8
    assert build_local("h", "id") is None and build_local("e", "id") is None
    rms = LGRLocal(8, 8, kind="rep", rms="dynamic")
    assert sum(p.numel() for p in rms.parameters()) == 16 * 8 + 4 * 8
    frozen = LGRLocal(8, 8, kind="rep", rms="frozen")
    assert sum(p.numel() for p in frozen.parameters()) == 16 * 8 + 4 * 8
    dc = LGRLocal(8, 8, kind="plain", dc=True)
    assert sum(p.numel() for p in dc.parameters()) == 8 * 8 + 8
    # deploy modules hold buffers, not parameters
    d = rep.to_deploy()
    assert isinstance(d, LGRDeploy)
    assert sum(p.numel() for p in d.parameters()) == 0
    assert d.kernel.shape == (8, 1, 3, 3)
    # every arm in the table builds; legacy is the only None
    for arm, cfg in REPH_ARMS.items():
        if cfg is None:
            assert build_local("h", "plain") is not None
            continue
        local = build_local(cfg["family"], cfg["kind"], rms=cfg["rms"], dc=cfg["dc"])
        assert (local is None) == (cfg["kind"] == "id")


def test_r1_no_id_local_parameters():
    tar = MultiScaleHyperTAR((16, 16, 16, 16), dim=16, groups=2, family="h", kind="id")
    proj = sum(p.numel() for n, p in tar.named_parameters() if ".proj." in n)
    gates = 4 * (2 * (16 // 2 + 2) + 2)      # weight (G, d+2) + bias per scale
    assert sum(p.numel() for p in tar.parameters()) == proj + gates


# --------------------------------------------------------------------------- #
# R2 kernel positions (centre aligned, zero sum)
# --------------------------------------------------------------------------- #
def test_r2_kernel_positions_zero_sum():
    torch.manual_seed(0)
    G = 3
    main = main_kernel(torch.ones(G, 8))
    assert torch.allclose(main[:, 0, 1, 1], torch.full((G,), -8.0))
    assert main.sum(dim=(2, 3)).abs().max() < 1e-6
    h = h_kernel(torch.ones(G, 2))
    assert h[0, 0, 1, 0] == 1 and h[0, 0, 1, 2] == 1 and h[0, 0, 1, 1] == -2
    v = v_kernel(torch.ones(G, 2))
    assert v[0, 0, 0, 1] == 1 and v[0, 0, 2, 1] == 1 and v[0, 0, 1, 1] == -2
    d = diag_kernel(torch.ones(G, 4))
    assert d[0, 0, 0, 0] == 1 and d[0, 0, 0, 2] == 1 and d[0, 0, 2, 0] == 1 and d[0, 0, 2, 2] == 1
    assert d[0, 0, 1, 1] == -4
    assert not bool(h[0, 0, 0].any()) and not bool(v[0, 0, :, 0].any())


def test_r2_conv_slot_mapping():
    # one kernel coefficient 1 at (i,j) returns the value at that neighbour.
    X = torch.zeros(1, 1, 2, 5, 5, dtype=torch.float64)
    X[0, 0, 0, 1, 1] = 7.0
    X[0, 0, 1, 3, 2] = 5.0
    k = torch.zeros(1, 1, 3, 3, dtype=torch.float64)
    k[0, 0, 0, 0] = 1.0
    S = shared_group_conv(X, k)
    assert S[0, 0, 0, 2, 2] == 7.0
    k.zero_(); k[0, 0, 2, 1] = 1.0
    assert shared_group_conv(X, k)[0, 0, 1, 2, 2] == 5.0


# --------------------------------------------------------------------------- #
# R4 H-TAR v2 swap symmetry and A == B identity
# --------------------------------------------------------------------------- #
def test_r4_swap_symmetry():
    torch.manual_seed(1)
    for family in ("h", "e"):
        s = HyperTARScale(16, 16, 2, euclid=(family == "e")).double()
        a = torch.randn(2, 16, 8, 8, dtype=torch.float64)
        b = torch.randn(2, 16, 8, 8, dtype=torch.float64)
        Y1 = s(a, b)
        Y2 = s(b, a)
        assert torch.allclose(Y1, Y2, atol=1e-10, rtol=0)


def test_r4_equal_inputs_identity():
    torch.manual_seed(2)
    s = HyperTARScale(16, 16, 2).double()
    a = torch.randn(2, 16, 8, 8, dtype=torch.float64)
    Y = s(a, a)
    # A == B: M == A and v == 0, so the full point is the shared content point.
    za = s.proj(a).reshape(2, 2, 8, 8, 8)
    assert torch.allclose(Y, lift_grouped(za), atol=1e-9, rtol=0)


def test_r4_gate_per_position():
    torch.manual_seed(3)
    s = HyperTARScale(16, 16, 2).double()
    a = torch.randn(2, 16, 8, 8, dtype=torch.float64)
    b = torch.randn(2, 16, 8, 8, dtype=torch.float64)
    with torch.no_grad():
        s.gate.weight.normal_(0.0, 0.5)
    za, zb = s.proj(a).reshape(2, 2, 8, 8, 8), s.proj(b).reshape(2, 2, 8, 8, 8)
    XA, XB = lift_grouped(za), lift_grouped(zb)
    M = normalize_future(XA + XB)
    v = boost_spatial(M, 0.5 * (XB - XA))
    aa = v.norm(dim=2)
    g = s.gate(M[:, :, 1:], aa)
    assert g.shape == (2, 2, 1, 8, 8)
    assert float(g.min()) >= 1.0 and float(g.max()) <= 2.0001
    # gate must vary across positions, not collapse to per-image scalars
    assert float(g.std(dim=(0, 2, 3, 4)).max()) > 1e-4


def test_r5_batch_independence_eval():
    torch.manual_seed(4)
    for family in ("h", "e"):
        s = HyperTARScale(16, 16, 2, euclid=(family == "e"),
                          local=build_local(family, "rep", groups=2, d=8,
                                            rms="dynamic")).double()
        s.eval()
        a = torch.randn(4, 16, 8, 8, dtype=torch.float64)
        b = torch.randn(4, 16, 8, 8, dtype=torch.float64)
        full = s(a, b)
        single = s(a[:1], b[:1])
        assert torch.allclose(full[:1], single, atol=1e-12, rtol=0)


# --------------------------------------------------------------------------- #
# R6 RMS dynamic / frozen
# --------------------------------------------------------------------------- #
def test_r6_dynamic_energy_updates_and_fold():
    torch.manual_seed(5)
    m = LGRLocal(2, 1, kind="plain", rms="dynamic").double()
    with torch.no_grad():
        m.free["main"].add_(torch.randn_like(m.free["main"]) * 0.2)
    m.train()
    X = lift_grouped(torch.randn(2, 1, 2, 6, 6, dtype=torch.float64))
    _ = m(X)
    assert float(m.running_e.detach().abs().max()) > 0
    # dynamic alpha uses the *current* e and participates in autograd
    m2 = copy.deepcopy(m)
    m2.train()
    out = m2(X)
    out.sum().backward()
    assert m2.log_gamma.grad is not None and float(m2.log_gamma.grad.abs().sum()) > 0
    assert m2.free["main"].grad is not None
    # eval uses running_e; deploy folds running_e and matches exactly
    m.eval()
    Y = m(X)
    d = m.to_deploy()
    assert torch.allclose(Y, d(X), atol=1e-11, rtol=0)


def test_r6_frozen_reference_is_fixed():
    torch.manual_seed(6)
    m = LGRLocal(2, 1, kind="plain", rms="frozen").double()
    with torch.no_grad():
        m.free["main"].add_(torch.randn_like(m.free["main"]) * 0.2)
    m.train()
    X1 = lift_grouped(torch.randn(2, 1, 2, 6, 6, dtype=torch.float64))
    _ = m(X1)
    ref = m.e_ref.detach().clone()
    X2 = lift_grouped(torch.randn(2, 1, 2, 6, 6, dtype=torch.float64) * 3.0)
    _ = m(X2)
    assert torch.equal(m.e_ref, ref), "frozen reference must not track the batch"
    m.eval()
    assert torch.allclose(m(X2), m.to_deploy()(X2), atol=1e-11, rtol=0)


# --------------------------------------------------------------------------- #
# R7 DC branch on constant fields
# --------------------------------------------------------------------------- #
def test_r7_dc_moves_constant_field():
    torch.manual_seed(7)
    z = torch.full((1, 1, 2, 6, 6), 2.0, dtype=torch.float64)
    X = lift_grouped(z)
    plain = LGRLocal(2, 1, kind="plain", dc=False).double()
    m = LGRLocal(2, 1, kind="plain", dc=True).double()
    with torch.no_grad():
        m.dc_b.fill_(0.5)
    Y0 = plain(X)
    Y1 = m(X)
    assert torch.allclose(Y0, X, atol=1e-12)
    assert float((Y1 - X).abs().max()) > 1e-3
    # the bias has a non-zero gradient
    Y1.sum().backward()
    assert m.dc_b.grad is not None and float(m.dc_b.grad.abs().sum()) > 0


# --------------------------------------------------------------------------- #
# T1 gradient + fold precision
# --------------------------------------------------------------------------- #
def test_t1_gradcheck_groups():
    torch.manual_seed(8)
    for kind in ("plain", "rep"):
        m = LGRLocal(2, 1, kind=kind).double()
        with torch.no_grad():
            for p in m.parameters():
                p.add_(torch.randn_like(p) * 0.1)
        for p in m.parameters():
            p.requires_grad_(True)
        X = lift_grouped(torch.randn(1, 1, 2, 5, 5, dtype=torch.float64))
        X.requires_grad_(True)
        assert torch.autograd.gradcheck(m, (X,), eps=1e-6, atol=1e-6, rtol=1e-4)


def test_t1_fold_precision_and_zero_grad_at_identity():
    torch.manual_seed(9)
    for family in ("h", "e"):
        m = build_local(family, "plain", groups=1, d=8).double()
        X = (lift_grouped(torch.randn(1, 1, 8, 6, 6, dtype=torch.float64) * 0.5)
             if family == "h" else torch.randn(1, 1, 8, 6, 6, dtype=torch.float64) * 0.5)
        Y = m(X)
        ref = X
        assert torch.allclose(Y, ref, atol=1e-12)  # zero kernels are identity
        loss = Y.square().sum()
        loss.backward()
        assert m.free["main"].grad is not None
        assert float(m.free["main"].grad.abs().sum()) > 0, "non-zero task gradient at identity"
    # FP32 fold accuracy for realistic radii (<= 2e-4 target)
    torch.manual_seed(10)
    m = LGRLocal(8, 2, kind="rep").float()
    with torch.no_grad():
        for p in m.parameters():
            p.add_(torch.randn_like(p) * 0.3)
    X = lift_grouped(torch.randn(1, 2, 8, 8, 8).float() * 1.0)
    m.eval()
    with torch.no_grad():
        Y = m(X)
        d = m.to_deploy()
        Y2 = d(X)
    assert torch.allclose(Y, Y2, atol=2e-4, rtol=0) or \
        ((Y - Y2).abs().max() / Y.abs().max().clamp_min(1e-12)) < 2e-4


# --------------------------------------------------------------------------- #
# MultiScale fold (H and E)
# --------------------------------------------------------------------------- #
def _ms_tar(family, kind):
    torch.manual_seed(11)
    tar = MultiScaleHyperTAR((16, 16, 16, 16), dim=16, groups=2,
                             family=family, kind=kind).double()
    with torch.no_grad():
        for n, p in tar.named_parameters():
            if any(tag in n for tag in (".free.", "log_gamma", "dc_b")):
                p.add_(torch.randn_like(p) * 0.05)
    return tar


def test_multiscale_fold_equivalence():
    xs = [torch.randn(2, 16, s, s, dtype=torch.float64) for s in (32, 16, 8, 4)]
    ys = [torch.randn(2, 16, s, s, dtype=torch.float64) for s in (32, 16, 8, 4)]
    for family in ("h", "e"):
        for kind in ("plain", "rep"):
            tar = _ms_tar(family, kind).eval()
            out = tar(xs, ys)
            d = copy.deepcopy(tar).switch_to_deploy()
            out2 = d(xs, ys)
            for a, b in zip(out, out2):
                assert torch.allclose(a, b, atol=1e-10, rtol=0), (family, kind)
