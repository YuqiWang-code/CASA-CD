"""Midpoint-TAR (RepH v8) unit tests.

Covers the geometric contract of the midpoint/tangent TAR: exact midpoint and
half-difference closed forms, swap symmetry and zero difference, the three
local configurations of section 5.3, parallel-transport tangency/isometry,
plain/rep initial-function equality, exact tangent-kernel folding, idempotent
deployment and the CASANet integration contract.
"""
import copy
import math
import sys
from pathlib import Path

import pytest
import torch

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from model.casa_net import CASANet  # noqa: E402
from model.layers.lgr_geometry import (  # noqa: E402
    boost_spatial,
    lift_grouped,
    mink_inner,
    q_form,
)
from model.layers.midpoint_tar import (  # noqa: E402
    MID_FAMILIES,
    MID_VARIANTS,
    MidpointTARStage,
    TangentRep,
    fields,
    increments,
    offsets,
)
from model.str_tar import MultiScaleTAR  # noqa: E402


def rand_pair(seed=7, H=4, W=4, scale=0.5, dtype=torch.float64):
    gen = torch.Generator().manual_seed(seed)
    p = torch.randn(2, 32, H, W, dtype=dtype, generator=gen) * scale
    q = torch.randn(2, 32, H, W, dtype=dtype, generator=gen) * scale
    return p, q


def rel(a, b):
    return float((a - b).norm() / (b.norm() + 1e-300))


def make_stage(family="h", rep=True, scale=0.25, seed=0, dtype=torch.float64):
    torch.manual_seed(seed)
    stage = MidpointTARStage(scale, family, rep).to(dtype).eval()
    with torch.no_grad():
        if hasattr(stage.pt, "eta"):
            stage.pt.eta.normal_(0.0, 0.1)
            stage.pt.alpha.normal_(0.0, 0.1)
    return stage


# --------------------------------------------------------------------------- #
# construction / registration
# --------------------------------------------------------------------------- #
def test_validation_and_registration():
    with pytest.raises(ValueError):
        MidpointTARStage(0.25, "bad")
    with pytest.raises(ValueError):
        MidpointTARStage(0.0, "h")
    for name in MID_VARIANTS:
        assert name in MultiScaleTAR.CHANGE_GATE_VARIANTS
    with pytest.raises(ValueError):
        MultiScaleTAR(variant="cg_mid_h_rep")  # mid_scale missing
    with pytest.raises(ValueError):
        MultiScaleTAR(variant="cg_mid_h_rep", mid_scale=0.25, reparam_mode="lrepopt")
    with pytest.raises(ValueError):
        MultiScaleTAR((24, 64, 96, 320), variant="cg_mid_h_rep", mid_scale=0.25)


# --------------------------------------------------------------------------- #
# initial-function equivalence and symmetry
# --------------------------------------------------------------------------- #
def test_plain_rep_same_init_function():
    for family in MID_FAMILIES:
        rep = make_stage(family, True, seed=1)
        with torch.no_grad():  # fold-equivalent centre: eta == 0, alpha == 0
            rep.pt.eta.zero_()
            rep.pt.alpha.zero_()
        plain = make_stage(family, False, seed=1)
        plain.load_state_dict({k: v for k, v in rep.state_dict().items()
                               if k in plain.state_dict()})
        p, q = rand_pair(dtype=torch.float64)
        with torch.no_grad():
            y_rep, d_rep = rep(p, q)
            y_plain, d_plain = plain(p, q)
        assert float((y_rep - y_plain).abs().max()) == 0.0
        assert float((d_rep - d_plain).abs().max()) == 0.0


def test_swap_symmetry_and_zero_difference():
    p, q = rand_pair(seed=3, dtype=torch.float64)
    for family in MID_FAMILIES:
        stage = make_stage(family, True, seed=2)
        with torch.no_grad():
            y, d = stage(p, q)
            y_swap, d_swap = stage(q, p)
            _, d_same = stage(p, p)
        assert float((y - y_swap).abs().max()) == 0.0
        assert float((d - d_swap).abs().max()) == 0.0
        assert float(d_same.abs().max()) == 0.0


def test_positive_gain_changes_content_not_difference():
    # Scale invariance of the local normalisation: D depends on the normalised
    # pair only, while the content stream still sees the raw (P+Q)/2.
    p, q = rand_pair(seed=5, dtype=torch.float64)
    stage = make_stage("h", True, seed=4)
    with torch.no_grad():
        y, d = stage(p, q)
        y2, d2 = stage(p, 2.0 * q)
    assert rel(d2, d) <= 1e-12
    assert rel(y2, y) > 1e-3


# --------------------------------------------------------------------------- #
# midpoint geometry vs explicit lift
# --------------------------------------------------------------------------- #
def test_midpoint_equals_lift_and_is_on_hyperboloid():
    p, q = rand_pair(seed=6, H=3, W=3, dtype=torch.float64)
    scale = 0.5
    for family in ("h",):
        m, mid, r, R = fields(p, q, torch.tensor(scale, dtype=torch.float64), family)
        n, c, h, w = p.shape
        a = p.reshape(n, c // 8, 8, h, w) * scale
        b = q.reshape(n, c // 8, 8, h, w) * scale
        A = lift_grouped(a)
        B = lift_grouped(b)
        ip = mink_inner(A, B)
        expect_m = (A + B) / torch.sqrt(2.0 + 2.0 * ip)
        assert float((m - expect_m).abs().max()) < 1e-13
        assert float((q_form(m) - 1.0).abs().max()) < 1e-12
        # [M, R] = 0: the full tangent generator is orthogonal to the midpoint.
        assert float(mink_inner(m, R).abs().max()) < 1e-12
        # r is the boosted spatial part of R.
        from model.layers.lgr_geometry import boost_spatial
        assert float((boost_spatial(m, R) - r).abs().max()) < 1e-12


def test_transport_isometry_and_weight():
    p, q = rand_pair(seed=8, H=3, W=3, dtype=torch.float64)
    scale = torch.tensor(0.5, dtype=torch.float64)
    m, mid, r, R = fields(p, q, scale, "h")
    R_neigh = list(offsets(R))
    m_neigh = list(offsets(m))
    gen = torch.Generator().manual_seed(11)
    W = torch.randn(m.shape, dtype=torch.float64, generator=gen)
    for delta, (v, y) in enumerate(zip(R_neigh, m_neigh)):
        # Project a random ambient vector to the tangent space at M_j.
        Wt = W - mink_inner(y, W) * y
        denom = 1.0 + mink_inner(y, m)
        weight = 2.0 / denom
        assert float(weight.max()) <= 1.0 + 1e-12
        assert float(weight.min()) > 0.0
        # weight = 2/(1+<M_i,M_j>) in (0, 1]; same point gives exactly 1.
        transported = v - mink_inner(m, v) / denom * (y + m)
        transported_W = Wt - mink_inner(m, Wt) / denom * (y + m)
        assert float(mink_inner(m, transported).abs().max()) < 1e-11
        assert float((mink_inner(transported, transported)
                      - mink_inner(v, v)).abs().max()) < 1e-10
        assert float((mink_inner(transported, transported_W)
                      - mink_inner(v, Wt)).abs().max()) < 1e-10
        # increments() is the weighted transported difference.
        expect = weight * (transported - R)
        assert float((increments(m, r, R, "h").__next__() - expect).abs().max()) < 1e-11
        break
    # the weight equals sech^2(d/2) = 2/(1+cosh d); at coincident midpoints 1
    y = m_neigh[0]
    w = 2.0 / (1.0 + mink_inner(y, m))
    # cosh(d/2)^2 = (1+cosh d)/2 -> w = 1/cosh(d/2)^2, cosh d = <M_i,M_j>
    cosh_d = mink_inner(y, m)
    assert float((w - 2.0 / (1.0 + cosh_d)).abs().max()) < 1e-12
    assert float((w - 1.0 / ((1.0 + cosh_d) / 2.0)).abs().max()) < 1e-12


def test_three_local_configurations():
    # Section 5.3 table: identical midpoints (w = 1), centre r, initial k = 1/16.
    n, g, d, h, w = 1, 1, 8, 3, 3
    m = lift_grouped(torch.zeros(n, g, d, h, w, dtype=torch.float64))  # origin
    r_vec = torch.linspace(0.05, 0.4, d, dtype=torch.float64)
    r = torch.zeros(n, g, d, h, w, dtype=torch.float64)
    r[0, 0, :, 1, 1] = r_vec
    R_c = torch.zeros(n, g, d + 1, h, w, dtype=torch.float64)
    R_c[0, 0, 1:, 1, 1] = r_vec

    rep = TangentRep(g, True)
    with torch.no_grad():
        assert float(rep.k.abs().max()) == 1 / 16
        assert float(rep.eta.abs().max()) == 0.0
        assert float(rep.alpha.abs().max()) == 0.0

    def readout(R_grid):
        with torch.no_grad():
            z = boost_spatial(m, rep(increments(m, r, R_grid, "h")))
            # boost_spatial at the origin keeps the spatial part
            A = r.flatten(1, 2)
            B = (-r * z)
            return z, B

    # (a) neighbours identical to the centre: Z = 0
    R_same = torch.zeros(n, g, d + 1, h, w, dtype=torch.float64)
    R_same[0, 0, 1:, :, :] = r_vec.view(d, 1, 1)
    z_a, B_a = readout(R_same)
    assert float(z_a.abs().max()) == 0.0
    assert float(B_a.abs().max()) == 0.0
    # (b) no-change neighbours (R_j = 0): Z = -R_c, u = -r/2, B = r^2/2
    R_b = torch.zeros_like(R_c)
    R_b[0, 0, 1:, 1, 1] = r_vec
    z_b, B_b = readout(R_b)
    assert float((z_b[0, 0, :, 1, 1] - (-r_vec / 2)).abs().max()) < 1e-14
    assert float((B_b[0, 0, :, 1, 1] - (r_vec * r_vec / 2)).abs().max()) < 1e-14
    # (c) neighbours opposite to the centre (R_j = -R_c): Z = -2R_c, u = -r, B = r^2
    # build a grid whose 8 neighbours equal -R_c and whose centre equals R_c
    # by calling increments on an explicit 3x3 neighbourhood: the centre pixel
    # looks at all 8 other pixels, so set all non-centre pixels to -R_c.
    R_grid = torch.zeros(n, g, d + 1, 3, 3, dtype=torch.float64)
    for i in range(3):
        for j in range(3):
            if (i, j) == (1, 1):
                R_grid[0, 0, 1:, i, j] = r_vec
            else:
                R_grid[0, 0, 1:, i, j] = -r_vec
    z_c, B_c = readout(R_grid)
    assert float((z_c[0, 0, :, 1, 1] - (-r_vec)).abs().max()) < 1e-14
    assert float((B_c[0, 0, :, 1, 1] - (r_vec * r_vec)).abs().max()) < 1e-14


def test_fp64_reconstruction_identity():
    # Appendix A, second block: lift(scale*p) = sqrt(1+|<V,V>|) M + V with the
    # tangent half-step V derived from R.
    p, q = rand_pair(seed=2333, H=32, W=32, scale=1.0, dtype=torch.float64)
    m, mid, r, R = fields(p, q, torch.tensor(0.25, dtype=torch.float64), "h")
    v = R * (0.25 / (1.0 + mink_inner(R, R)).sqrt())
    midpt = m * (1.0 - mink_inner(v, v)).sqrt()
    z = p.reshape(2, 4, 8, 32, 32) * 0.25
    recon = float((midpt[:, :, 1:] - v[:, :, 1:] - z).abs().max())
    assert recon < 1e-12
    # and the lifted centre is on the hyperboloid
    lifted = torch.cat((torch.sqrt(1.0 + (z * z).sum(2, keepdim=True)), z), 2)
    assert float((q_form(lifted) - 1.0).abs().max()) < 1e-11


# --------------------------------------------------------------------------- #
# gradients and fold
# --------------------------------------------------------------------------- #
def test_geometric_and_content_gradients_nonzero():
    torch.manual_seed(2333)
    p, q = torch.randn(2, 32, 12, 12), torch.randn(2, 32, 12, 12)
    stage = MidpointTARStage(0.25, "h", True)
    stage.train()
    out, d = stage(p, q)
    out.square().mean().backward()
    for name, param in (
            ("k", stage.pt.k), ("eta", stage.pt.eta), ("alpha", stage.pt.alpha),
            ("content", stage.content[0].weight), ("difference", stage.difference.weight),
            ("gate", stage.gate.weight), ("block", stage.block.dw.dw3.weight)):
        assert param.grad is not None, name
        assert float(param.grad.norm()) > 0.0, name
        assert torch.isfinite(param.grad).all(), name


def test_tangent_kernel_fold_fp64():
    p, q = rand_pair(seed=9, H=6, W=6, dtype=torch.float64)
    for family in MID_FAMILIES:
        stage = make_stage(family, True, seed=7)
        with torch.no_grad():
            m, _, r, R = fields(p, q, stage.scale.double(), family)
            z = list(increments(m, r, R, family))
            a = copy.deepcopy(stage.pt).double()
            b = copy.deepcopy(a).switch_to_deploy()
            assert float((a(z) - b(z)).abs().max()) < 1e-13
            assert not hasattr(b, "eta") and not hasattr(b, "alpha")
            # deployment is idempotent
            b.switch_to_deploy()
            assert float((a(z) - b(z)).abs().max()) < 1e-13


def test_stage_fold_fp32_with_local_block():
    torch.manual_seed(2333)
    p, q = torch.randn(1, 32, 10, 10), torch.randn(1, 32, 10, 10)
    stage = MidpointTARStage(0.25, "h", True).eval()
    with torch.no_grad():
        stage.pt.eta.normal_(0.0, 0.1)
        stage.pt.alpha.normal_(0.0, 0.1)
        y, d = stage(p, q)
        folded = copy.deepcopy(stage).switch_to_deploy().eval()
        y2, d2 = folded(p, q)
    assert float((y - y2).abs().max()) < 1e-5
    assert float((d - d2).abs().max()) < 1e-5
    # repeated deployment returns the same weights
    sd = {k: v.clone() for k, v in folded.state_dict().items()}
    folded.switch_to_deploy()
    assert all(torch.equal(sd[k], v) for k, v in folded.state_dict().items())
    # reload the deployment artifact into a fresh deploy-form stage: the
    # folded function is reproduced exactly.
    fresh = MidpointTARStage(0.25, "h", True).eval().switch_to_deploy()
    fresh.load_state_dict(folded.state_dict())
    assert torch.equal(fresh.pt.k, folded.pt.k)
    assert all(torch.equal(a, b) for a, b in zip(
        fresh.state_dict().values(), folded.state_dict().values()))
    with torch.no_grad():
        y3, d3 = fresh(p, q)
    assert float((y3 - y2).abs().max()) == 0.0
    assert float((d3 - d).abs().max()) < 1e-5


def test_plain_and_rep_share_stage_init_and_full_net_init():
    torch.manual_seed(17)
    plain = MultiScaleTAR((32, 32, 32, 32), variant="cg_mid_h_plain",
                          mid_scale=0.25, return_difference=True).eval()
    torch.manual_seed(17)
    rep = MultiScaleTAR((32, 32, 32, 32), variant="cg_mid_h_rep",
                        mid_scale=0.25, return_difference=True).eval()
    # identical first/third/fourth stages and identical shared stage2 weights
    for name in ("stage1", "stage3", "stage4"):
        sd_a, sd_b = getattr(plain, name).state_dict(), getattr(rep, name).state_dict()
        assert sd_a.keys() == sd_b.keys()
        assert all(torch.equal(sd_a[k], sd_b[k]) for k in sd_a)
    sd_p, sd_r = plain.stage2.state_dict(), rep.stage2.state_dict()
    shared = [k for k in sd_p if k in sd_r]
    assert all(torch.equal(sd_p[k], sd_r[k]) for k in shared)
    # and the whole-net output matches at initialisation
    gen = torch.Generator().manual_seed(1)
    p = torch.randn(1, 32, 8, 8, generator=gen)
    q = torch.randn(1, 32, 8, 8, generator=gen)
    with torch.no_grad():
        y_p, d_p = plain([p, p, p, p], [q, q, q, q])
        y_r, d_r = rep([p, p, p, p], [q, q, q, q])
    assert max(float((a - b).abs().max()) for a, b in zip(y_p, y_r)) == 0.0
    assert float((d_p[1] - d_r[1]).abs().max()) == 0.0


# --------------------------------------------------------------------------- #
# parameter ledger / deployed behavior in CASANet
# --------------------------------------------------------------------------- #
def test_parameter_ledger_matches_design():
    def count(x):
        return sum(p.numel() for p in x.parameters())

    cg = CASANet(pretrained_path=None, module="none", tar_variant="cg").eval()
    assert count(cg) == 2_093_461
    assert count(cg.tar.stage2) == 22_466
    assert count(copy.deepcopy(cg).switch_to_deploy()) == 2_043_842
    assert count(copy.deepcopy(cg).switch_to_deploy().tar.stage2) == 19_456
    for arm, layer_train, total_train in (
            ("cg_mid_h_plain", 22_306, 2_093_301),
            ("cg_mid_h_rep", 22_326, 2_093_321)):
        net = CASANet(pretrained_path=None, module="none", tar_variant=arm,
                      mid_scale=0.25).eval()
        assert count(net) == total_train
        assert count(net.tar.stage2) == layer_train
        dep = copy.deepcopy(net).switch_to_deploy().eval()
        assert count(dep) == 2_043_682
        assert count(dep.tar.stage2) == 19_296


def test_casainet_integration_none_and_manifold():
    torch.set_num_threads(2)
    net = CASANet(pretrained_path=None, module="manifold", tar_variant="cg",
                  prototype_pooling="lorentz").eval()
    torch.manual_seed(2333)
    stage = MidpointTARStage(0.25, "h", True).eval()
    with torch.no_grad():
        stage.pt.eta.normal_(0.0, 0.1)
        stage.pt.alpha.normal_(0.0, 0.1)
    net.tar.stage2 = stage
    with torch.no_grad():
        a = torch.randn(1, 3, 128, 128)
        b = torch.randn(1, 3, 128, 128)
        logits = net.forward_logits(a, b)
        dep = copy.deepcopy(net).switch_to_deploy().eval()
        logits2 = dep.forward_logits(a, b)
    assert [tuple(x.shape) for x in logits] == [(1, 1, 128, 128)] * 4
    assert max(float((x - y).abs().max()) for x, y in zip(logits, logits2)) < 2e-4

    net = CASANet(pretrained_path=None, module="none", tar_variant="cg_mid_h_rep",
                  mid_scale=0.25).eval()
    with torch.no_grad():
        net.tar.stage2.pt.eta.normal_(0.0, 0.1)
        net.tar.stage2.pt.alpha.normal_(0.0, 0.1)
        a = torch.randn(1, 3, 128, 128)
        b = torch.randn(1, 3, 128, 128)
        raw = net.forward_logits(a, b)
        prob = net(a, b)
        dep = copy.deepcopy(net).switch_to_deploy().eval()
        raw2 = dep.forward_logits(a, b)
        prob2 = dep(a, b)
    assert max(float((x - y).abs().max()) for x, y in zip(raw, raw2)) < 1e-4
    assert max(float((x - y).abs().max()) for x, y in zip(prob, prob2)) < 1e-5
    assert int(((raw[0] > 0) != (raw2[0] > 0)).sum()) == 0


def test_casainet_rejects_mid_with_other_geometry():
    with pytest.raises(ValueError):
        CASANet(pretrained_path=None, module="none", tar_variant="cg_mid_h_rep")
    with pytest.raises(ValueError):
        CASANet(pretrained_path=None, module="none", tar_variant="cg_mid_h_rep",
                mid_scale=0.25, cth_arm="h-metric-plain")
    with pytest.raises(ValueError):
        CASANet(pretrained_path=None, module="none", tar_variant="cg_mid_h_rep",
                mid_scale=0.25, mcs_arm="mcs-e-plain")
