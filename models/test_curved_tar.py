"""CPU checks for the RepH-v9 curved hyperbolic TAR variants.

The checks use the simulation package as a numerical reference for the
geometry/operator and heads when it is present (they print a skip message when
the server package only contains ``models/``), verify the branch mixing fold,
gradient/no-op guards, auxiliary head wiring and end-to-end deployment
consistency.  ``cg_curved`` replaces only stage2; ``cg_curved_all`` keeps all
four ChangeGate front-ends and adds a parallel curved front-end per scale
sharing the ChangeGate RepLocalBlock with learnable gates.
"""
import importlib
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from model.casa_net import CASANet
from model.layers import curved_tar as C
from model.layers.curved_tar import (
    CurvedTARStage, CurvedTriOp, HypPlaneHead, HypProtoHead,
    ParallelCurvedTARStage,
)
from model.str_dcr import RepLocalBlock
from model.str_tar import ChangeGateTARStage, MultiScaleTAR

ROOT = Path(__file__).resolve().parents[1]
SIM_DIR = ROOT / "models_RepH" / "Simulation" / "CurvedRepV9"


def _close(a, b, atol):
    assert a.shape == b.shape, (a.shape, b.shape)
    err = (a - b).abs().max().item()
    assert err <= atol, f"max abs diff {err} > {atol}"


def _sim():
    if not SIM_DIR.is_dir():
        return None
    if str(SIM_DIR) not in sys.path:
        sys.path.insert(0, str(SIM_DIR))
    for name in ("hyperbolic", "operators", "decision"):
        sys.modules.pop(name, None)
    return (importlib.import_module("hyperbolic"),
            importlib.import_module("operators"),
            importlib.import_module("decision"))


def _inputs(seed=0, dtype=torch.float32):
    torch.manual_seed(seed)
    zA = torch.randn(2, 4, 8, 5, 6, dtype=dtype)
    zB = 0.75 * zA + 0.35 * torch.randn(2, 4, 8, 5, 6, dtype=dtype)
    return zA, zB


def _scale_feats(seed=0):
    """Synthetic MobileNetV2-scale feature pairs (TAR input channels)."""
    generator = torch.Generator().manual_seed(seed)
    dims = (24, 32, 96, 320)
    sizes = ((8, 8), (4, 4), (2, 2), (2, 2))
    pre = [torch.randn(1, c, h, w, generator=generator)
           for c, (h, w) in zip(dims, sizes)]
    post = [x * 0.8 + 0.2 * torch.randn(1, c, h, w, generator=generator)
            for x, (c, (h, w)) in zip(pre, zip(dims, sizes))]
    return pre, post


def test_geometry_matches_simulation():
    sim = _sim()
    if sim is None:
        print("  [skip] simulation reference not found")
        return
    sim_h, sim_ops, sim_dec = sim
    for dtype, atol in ((torch.float32, 2e-5), (torch.float64, 1e-11)):
        zA, zB = _inputs(dtype=dtype)
        s = torch.tensor([0.3, 1.1, 0.5, 2.0], dtype=dtype)
        za, zb = 0.8 * zA, zB
        la, ua = C.lift(za, s)
        lb, ub = C.lift(zb, s)
        sla, sua = sim_h.lift(za, s)
        slb, sub = sim_h.lift(zb, s)
        _close(la, sla, atol)
        _close(ua, sua, atol)
        m, v = C.midpoint_half(ua, ub)
        sm, sv = sim_h.midpoint_half(sua, sub)
        _close(m, sm, atol)
        _close(v, sv, atol)
        # transport and feature diffs between the two dates
        L = C.feature_change(m, la, lb, s)
        sL = sim_h.feature_change(sm, sla, slb, s)
        _close(L, sL, atol)
        nb_m = list(C.offsets(m))
        nb_L = list(C.offsets(L))
        snb_m = list(sim_h.offsets(sm))
        snb_L = list(sim_h.offsets(sL))
        pt = C.transport_feature(nb_m[0], nb_L[0], m, s)
        spt = sim_h.transport_feature(snb_m[0], snb_L[0], sm, s)
        _close(pt, spt, atol)
        terms = C.holonomy_terms(m, la, lb, nb_m[0])
        sterms = sim_h.holonomy_terms(sm, sla, slb, snb_m[0])
        hp, hm = C.holonomy_pair(m, la, lb, nb_m[0])
        shp, shm = sim_h.holonomy_pair(sm, sla, slb, snb_m[0])
        _close(hp, shp, atol)
        _close(hm, shm, atol)
        act = C.holonomy_action(terms, L, +1)
        sact = sim_h.holonomy_action(sterms, sL, +1)
        _close(act, sact, atol)
        om = C.cyclic_holonomy(m, la, lb, nb_m, "plus")
        som = sim_h.cyclic_holonomy(sm, sla, slb, snb_m, "plus")
        _close(om, som, atol)
        y = C.exp_map(m, L, s)
        sy = sim_h.exp_map(sm, sL, s)
        _close(y, sy, atol)


def test_operator_matches_simulation_and_folds():
    sim = _sim()
    sim_h, sim_ops, _ = sim if sim is not None else (None, None, None)
    zA, zB = _inputs(seed=3)
    configs = [
        dict(attn="uniform", h_mode="cyclic"),
        dict(attn="hyp", h_mode="both"),
        dict(attn="euc", h_mode="reverse"),
    ]
    for i, cfg in enumerate(configs):
        torch.manual_seed(20 + i)
        op = CurvedTriOp(groups=4, d=8, s0=0.35, curvature="learn", **cfg)
        ours = op(zA, zB, return_parts=True)
        if sim_ops is not None:
            sim_op = sim_ops.CurvedTriOp(groups=4, d=8, s0=0.35, curvature="learn", **cfg)
            sim_op.load_state_dict(op.state_dict(), strict=True)
            theirs = sim_op(zA, zB, return_parts=True)
            _close(ours["L"], theirs["L"], 2e-5)
            _close(ours["u"], theirs["u"], 2e-5)
            _close(ours["hvec"], theirs["hvec"], 2e-5)
            if cfg["h_mode"] == "both":
                _close(ours["hvec2"], theirs["hvec2"], 2e-5)
            w_o, n_o = op.folded_weights()
            w_s, n_s = sim_op.folded_weights()
            assert n_o == n_s
            _close(w_o, w_s, 2e-5)

        w_o, n_o = op.folded_weights()
        assert n_o[:1] == ["L"] and "Lbar" in n_o and "hvec" in n_o
        assert w_o.shape == (4, 8, len(n_o) * 8)

        train_params = sum(p.numel() for p in op.parameters())
        deploy = CurvedTriOp(groups=4, d=8, s0=0.35, curvature="learn", **cfg)
        deploy.load_state_dict(op.state_dict(), strict=True)
        deploy.switch_to_deploy()
        assert sum(p.numel() for p in deploy.parameters()) == train_params
        u_d, L_d = deploy(zA, zB)
        _close(u_d, ours["u"], 5e-5)
        _close(L_d, ours["L"], 5e-5)
        assert deploy.switch_to_deploy() is deploy


def test_no_op_guard_and_gradients():
    zA, zB = _inputs(seed=5)
    op = CurvedTriOp(groups=4, d=8, s0=0.4, curvature="learn", attn="hyp",
                     h_mode="cyclic")
    parts = op(zA, zB, return_parts=True)
    loss = parts["u"].square().mean()
    loss.backward()
    for name in ("W_T", "W_S", "W_H", "log_s", "raw_beta", "attn_bias"):
        p = getattr(op, name)
        assert p.grad is not None and p.grad.abs().sum().item() > 0, name

    with torch.no_grad():
        base = op(zA, zB)[0].clone()
        for name in ("W_T", "W_S", "W_H"):
            p = getattr(op, name)
            saved = p.detach().clone()
            p.add_(0.1)
            alt = op(zA, zB)[0]
            p.copy_(saved)
            assert (alt - base).abs().max().item() > 1e-6, name
        # disabling S/H must change the output (branches are not no-ops)
        for name in ("W_S", "W_H"):
            p = getattr(op, name)
            saved = p.detach().clone()
            p.zero_()
            alt = op(zA, zB)[0]
            p.copy_(saved)
            assert (alt - base).abs().max().item() > 1e-6, name


def test_scale_bounds_and_fixed_mode():
    op = CurvedTriOp(groups=4, d=8, s0=(0.1, 0.2, 0.3, 0.4), curvature="fixed")
    _close(op.get_scale(), torch.tensor([0.1, 0.2, 0.3, 0.4]), 1e-7)
    fixed_hi = CurvedTriOp(groups=4, d=8, s0=100.0, curvature="fixed")
    fixed_lo = CurvedTriOp(groups=4, d=8, s0=1e-6, curvature="fixed")
    _close(fixed_hi.get_scale(), torch.full((4,), 4.0), 1e-7)
    _close(fixed_lo.get_scale(), torch.full((4,), 1e-3), 1e-7)
    learn = CurvedTriOp(groups=4, d=8, s0=0.25, curvature="learn")
    with torch.no_grad():
        learn.log_s.fill_(100.0)
    assert torch.all(learn.get_scale() <= 4.0)
    with torch.no_grad():
        learn.log_s.fill_(-100.0)
    assert torch.all(learn.get_scale() >= 1e-3)


def test_local_norm_has_no_border_bias():
    torch.manual_seed(12)
    x = torch.where(torch.randn(2, 3, 8, 8) >= 0, 1.0, -1.0) * 2.0
    out = C.local_norm(x)
    assert (out.abs() - 1.0).abs().max().item() < 1e-6
    # coarse scales matter most: stage 4 is 8x8
    x4 = torch.where(torch.randn(2, 40, 8, 8) >= 0, 1.0, -1.0) * 2.0
    assert (C.local_norm(x4).abs() - 1.0).abs().max().item() < 1e-6


def test_stage_fold_residual_and_grad():
    torch.manual_seed(6)
    P = torch.randn(2, 32, 8, 8)
    Q = P + 0.2 * torch.randn_like(P)
    stage = CurvedTARStage(32, 64, groups=4, s0=0.3, curvature="learn",
                           attn="uniform", h_mode="cyclic")
    fused, delta = stage(P, Q)
    assert fused.shape == (2, 64, 8, 8) and delta.shape == (2, 64, 8, 8)
    assert torch.isfinite(fused).all() and torch.isfinite(delta).all()
    (fused.square().mean() + delta.square().mean()).backward()
    for name in ("W_T", "W_S", "W_H"):
        g = getattr(stage.op, name).grad
        assert g is not None and g.abs().sum().item() > 0, name
    assert stage.op.log_s.grad is not None and stage.op.log_s.grad.abs().sum().item() > 0

    deploy = CurvedTARStage(32, 64, groups=4, s0=0.3, curvature="learn",
                            attn="uniform", h_mode="cyclic")
    deploy.load_state_dict(stage.state_dict(), strict=True)
    deploy.switch_to_deploy()
    stage.eval()
    deploy.eval()
    with torch.no_grad():
        fused_eval, delta_eval = stage(P, Q)
        fused_d, delta_d = deploy(P, Q)
    _close(fused_d, fused_eval, 2e-4)
    _close(delta_d, delta_eval, 2e-4)

    with torch.no_grad():
        saved = stage.op.W_T.detach().clone()
        stage.op.W_T.add_(0.2)
        alt, _ = stage(P, Q)
        stage.op.W_T.copy_(saved)
    assert (alt - fused_eval).abs().max().item() > 1e-6


def test_hyp_heads_share_curvature_gradient():
    zA, zB = _inputs(seed=8)
    op = CurvedTriOp(groups=4, d=8, s0=0.5, curvature="learn")
    parts = op(zA, zB, return_parts=True)
    plane = HypPlaneHead(4, 8)
    proto = HypProtoHead(4, 8)
    lp = plane(parts, op)
    lq = proto(parts, op)
    assert lp.shape == (2, 30) and lq.shape == (2, 30)
    assert torch.isfinite(lp).all() and torch.isfinite(lq).all()
    target = 0.2 * torch.randn_like(lp)
    loss = (lp - target).square().mean() + (lq + target).square().mean()
    loss.backward()
    for p, name in ((op.log_s, "op.log_s"), (plane.w, "plane.w"),
                    (plane.raw_scale, "plane.raw_scale"),
                    (plane.encoder.net[0].weight, "plane.encoder"),
                    (proto.p, "proto.p"), (proto.raw_w, "proto.raw_w"),
                    (proto.encoder.net[0].weight, "proto.encoder")):
        assert p.grad is not None and p.grad.abs().sum().item() > 0, name


def test_hyp_heads_match_simulation():
    sim = _sim()
    if sim is None:
        print("  [skip] simulation reference not found")
        return
    _, _, sim_dec = sim
    zA, zB = _inputs(seed=13)
    op = CurvedTriOp(groups=4, d=8, s0=0.5, curvature="learn")
    parts = op(zA, zB, return_parts=True)
    for ours_cls, sim_cls in ((HypPlaneHead, sim_dec.HypPlaneHead),
                             (HypProtoHead, sim_dec.HypProtoHead)):
        torch.manual_seed(14)
        ours = ours_cls(4, 8)
        reference = sim_cls(4, 8)
        reference.load_state_dict(ours.state_dict(), strict=True)
        out_o = ours(parts, op)
        out_s = reference(parts, op)
        _close(out_o, out_s, 1e-6)


def test_auxiliary_head_wiring_grad_and_deploy():
    torch.manual_seed(15)
    model = CASANet(context_seed=17, module="none", tar_variant="cg_curved_all",
                    head="plane")
    assert model.curved_heads is not None and len(model.curved_heads) == 4
    a = torch.rand(2, 3, 64, 64)
    b = torch.rand(2, 3, 64, 64) * 0.8 + a * 0.2
    model.train()
    logits, auxiliary = model(a, b, return_aux=True)
    curved = auxiliary.get("curved_head_logits")
    assert curved is not None and len(curved) == 4
    assert all(z.shape[0] == 2 and z.shape[1] == 1 for z in curved)
    assert auxiliary["curved_head_kind"] == "plane"
    loss = sum(z.square().mean() for z in curved) + logits[0].square().mean()
    loss.backward()
    for index, head in enumerate(model.curved_heads, start=1):
        assert head.encoder.net[0].weight.grad is not None
        assert head.encoder.net[0].weight.grad.abs().sum().item() > 0
        stage = getattr(model.tar, f"stage{index}")
        assert stage.curved.op.log_s.grad is not None
        assert stage.curved.op.log_s.grad.abs().sum().item() > 0
        assert stage.cg.content.weight.grad is not None
        assert stage.cg.content.weight.grad.abs().sum().item() > 0
    model.eval()
    with torch.no_grad():
        _, eval_aux = model(a, b, return_aux=True)
    assert "curved_head_logits" not in (eval_aux or {})

    deploy = CASANet(context_seed=17, module="none", tar_variant="cg_curved_all",
                     head="plane")
    deploy.load_state_dict(model.state_dict())
    deploy.switch_to_deploy()
    deploy.eval()
    assert deploy.curved_heads is None
    with torch.no_grad():
        p = model(a, b)
        q = deploy(a, b)
    assert all((x - y).abs().max().item() <= 2e-4 for x, y in zip(p, q))
    try:
        CASANet(context_seed=17, module="none", tar_variant="cg_curved", head="plane")
    except ValueError:
        pass
    else:
        raise AssertionError("auxiliary heads must reject non-cg_curved_all variants")


def test_curvature_and_gates_have_no_weight_decay():
    from train_CASA import make_optimizer
    torch.manual_seed(16)
    tar = MultiScaleTAR((24, 32, 96, 320), dim=64, variant="cg_curved_all")
    optimizer = make_optimizer(tar)
    group_of = {id(p): group for group in optimizer.param_groups
                for p in group["params"]}
    exempt = {"log_s", "raw_gate_fuse", "raw_beta", "attn_bias"}
    for name, parameter in tar.named_parameters():
        if name.rsplit(".", 1)[-1] in exempt and not name.startswith("context."):
            assert group_of[id(parameter)]["weight_decay"] == 0.0, name
    assert group_of[id(tar.stage1.cg.content.weight)]["weight_decay"] == 1e-4


def test_cg_curved_replaces_only_stage2():
    torch.manual_seed(9)
    base = MultiScaleTAR(variant="cg", curvature="learn", curv_attn="uniform",
                         curv_h_mode="cyclic", curv_scale=0.5)
    torch.manual_seed(9)
    curved = MultiScaleTAR(variant="cg_curved", curvature="learn", curv_attn="uniform",
                           curv_h_mode="cyclic", curv_scale=0.5)
    assert isinstance(curved.stage2, CurvedTARStage)
    assert not isinstance(base.stage2, CurvedTARStage)
    # stage state other than stage2 matches exactly: same init RNG stream
    b = base.state_dict()
    c = curved.state_dict()
    common = [k for k in b if k in c]
    for k in common:
        if k.startswith("stage2."):
            continue
        assert torch.equal(b[k], c[k]), k
    # default heads/curvature choices
    assert curved.stage2.op.attn == "uniform"
    assert curved.stage2.op.h_mode == "cyclic"
    assert curved.stage2.op.curvature == "learn"


def test_end_to_end_cg_curved_fold():
    torch.manual_seed(10)
    model = CASANet(context_seed=17, module="manifold", tar_variant="cg_curved")
    model.eval()
    deploy = CASANet(context_seed=17, module="manifold", tar_variant="cg_curved")
    deploy.load_state_dict(model.state_dict())
    deploy.switch_to_deploy()
    deploy.eval()
    torch.manual_seed(11)
    a = torch.rand(1, 3, 256, 256)
    b = torch.rand(1, 3, 256, 256) * 0.8 + a * 0.2
    with torch.no_grad():
        p = model(a, b)
        q = deploy(a, b)
    assert len(p) == 4 and len(q) == 4
    for x, y in zip(p, q):
        _close(x, y, 2e-4)


def test_stage_groups_adapt_to_encoder_channels():
    cases = ((24, 3, 8), (32, 4, 6), (96, 12, 4), (320, 40, 2))
    for index, (channels, groups, size) in enumerate(cases):
        torch.manual_seed(40 + index)
        P = torch.randn(1, channels, size, size)
        Q = P + 0.15 * torch.randn_like(P)
        stage = CurvedTARStage(channels, 64, s0=0.4, curvature="learn",
                               attn="uniform", h_mode="cyclic")
        assert (stage.groups, stage.d) == (groups, 8)
        fused, delta = stage(P, Q)
        assert fused.shape == (1, 64, size, size)
        assert delta.shape == (1, 64, size, size)
        assert torch.isfinite(fused).all() and torch.isfinite(delta).all()
        (fused.square().mean() + delta.square().mean()).backward()
        for name in ("W_T", "W_S", "W_H"):
            grad = getattr(stage.op, name).grad
            assert grad is not None and grad.abs().sum().item() > 0, name
        assert stage.op.log_s.grad is not None
        assert stage.op.log_s.grad.abs().sum().item() > 0

        deploy = CurvedTARStage(channels, 64, s0=0.4, curvature="learn",
                                attn="uniform", h_mode="cyclic")
        deploy.load_state_dict(stage.state_dict(), strict=True)
        stage.eval()
        deploy.eval()
        deploy.switch_to_deploy()
        with torch.no_grad():
            fused_e, delta_e = stage(P, Q)
            fused_d, delta_d = deploy(P, Q)
        _close(fused_d, fused_e, 2e-4)
        _close(delta_d, delta_e, 2e-4)


def test_parallel_all_structure_and_shared_block():
    torch.manual_seed(41)
    base = MultiScaleTAR((24, 32, 96, 320), dim=64, variant="cg",
                         return_difference=True)
    torch.manual_seed(41)
    allv = MultiScaleTAR((24, 32, 96, 320), dim=64, variant="cg_curved_all",
                         return_difference=True)
    for index, channels in enumerate((24, 32, 96, 320), start=1):
        stage = getattr(allv, f"stage{index}")
        assert isinstance(stage, ParallelCurvedTARStage)
        assert isinstance(stage.cg, ChangeGateTARStage)
        assert isinstance(stage.curved, CurvedTARStage)
        assert stage.cg.block is not None and stage.curved.block is None
        assert sum(isinstance(module, RepLocalBlock)
                   for module in stage.modules()) == 1
        assert stage.curved.groups == channels // 8
        gates = stage.gate_values()
        expected = torch.sigmoid(torch.tensor(C.GATE_INIT)).item()
        assert set(gates) == {"curved"}
        assert abs(float(gates["curved"]) - expected) < 1e-6
    base_state, all_state = base.state_dict(), allv.state_dict()
    for key, value in base_state.items():
        if not key.startswith("stage"):
            continue
        stage_name, rest = key.split(".", 1)
        assert torch.equal(value, all_state[f"{stage_name}.cg.{rest}"]), key

    # The curved construction sits under fork_rng, so the edge head built after
    # the TAR keeps exactly the cg baseline initialisation.
    torch.manual_seed(42)
    base_edge = MultiScaleTAR((24, 32, 96, 320), dim=64, variant="cg",
                              edge_supervision=True)
    torch.manual_seed(42)
    all_edge = MultiScaleTAR((24, 32, 96, 320), dim=64, variant="cg_curved_all",
                             edge_supervision=True)
    for name in base_edge.edge_head.state_dict():
        assert torch.equal(base_edge.edge_head.state_dict()[name],
                           all_edge.edge_head.state_dict()[name]), name

    feats_a, feats_b = _scale_feats(43)
    base.eval()
    allv.eval()
    with torch.no_grad():
        fused_base, delta_base = base(feats_a, feats_b)
        fused_all, delta_all = allv(feats_a, feats_b)
    assert max((x - y).abs().max().item()
               for x, y in zip(fused_base, fused_all)) > 1e-6
    assert max((x - y).abs().max().item()
               for x, y in zip(delta_base, delta_all)) > 1e-6

    edge_tar = MultiScaleTAR((24, 32, 96, 320), dim=64, variant="cg_curved_all",
                             return_difference=True, edge_supervision=True)
    edge_tar.train()
    fused, deltas, edges = edge_tar(feats_a, feats_b)
    assert len(fused) == len(deltas) == len(edges) == 4
    for tensor in edges:
        assert tensor.shape[0] == 1 and tensor.shape[1] == 1


def test_parallel_all_gradients_and_gate_effects():
    torch.manual_seed(45)
    tar = MultiScaleTAR((24, 32, 96, 320), dim=64, variant="cg_curved_all",
                        return_difference=True)
    feats_a, feats_b = _scale_feats(46)
    fused, deltas = tar(feats_a, feats_b)
    loss = (sum(x.square().mean() for x in fused)
            + sum(x.square().mean() for x in deltas))
    loss.backward()
    for index in range(1, 5):
        stage = getattr(tar, f"stage{index}")
        for parameter, name in (
                (stage.raw_gate_fuse, f"stage{index}.raw_gate_fuse"),
                (stage.cg.content.weight, f"stage{index}.cg.content"),
                (stage.cg.gate.weight, f"stage{index}.cg.gate"),
                (stage.curved.fuse.weight, f"stage{index}.curved.fuse"),
                (stage.curved.difference.weight,
                 f"stage{index}.curved.difference"),
                (stage.curved.op.log_s, f"stage{index}.curved.op.log_s")):
            assert parameter.grad is not None
            assert parameter.grad.abs().sum().item() > 0, name
        for name in ("W_T", "W_S", "W_H"):
            grad = getattr(stage.curved.op, name).grad
            assert grad is not None and grad.abs().sum().item() > 0
        assert any(p.grad is not None and p.grad.abs().sum().item() > 0
                   for p in stage.cg.block.parameters())

    tar.eval()
    with torch.no_grad():
        fused0, delta0 = tar(feats_a, feats_b)
        for index in range(1, 5):
            stage = getattr(tar, f"stage{index}")
            saved = stage.raw_gate_fuse.detach().clone()
            stage.raw_gate_fuse.add_(2.0)
            fused1, delta1 = tar(feats_a, feats_b)
            stage.raw_gate_fuse.copy_(saved)
            assert max((x - y).abs().max().item()
                       for x, y in zip(fused0, fused1)) > 1e-6
            assert max((x - y).abs().max().item()
                       for x, y in zip(delta0, delta1)) > 1e-6


def test_parallel_all_stage_fold():
    torch.manual_seed(47)
    train_tar = MultiScaleTAR((24, 32, 96, 320), dim=64,
                              variant="cg_curved_all", return_difference=True)
    deploy_tar = MultiScaleTAR((24, 32, 96, 320), dim=64,
                               variant="cg_curved_all", return_difference=True)
    deploy_tar.load_state_dict(train_tar.state_dict(), strict=True)
    train_tar.eval()
    deploy_tar.eval()
    deploy_tar.switch_to_deploy()
    assert deploy_tar.switch_to_deploy() is deploy_tar
    feats_a, feats_b = _scale_feats(48)
    with torch.no_grad():
        fused_t, deltas_t = train_tar(feats_a, feats_b)
        fused_d, deltas_d = deploy_tar(feats_a, feats_b)
    for x, y in zip(fused_t, fused_d):
        _close(x, y, 2e-4)
    for x, y in zip(deltas_t, deltas_d):
        _close(x, y, 2e-4)
    for index in range(1, 5):
        stage = getattr(deploy_tar, f"stage{index}")
        assert sum(isinstance(module, RepLocalBlock)
                   for module in stage.modules()) == 1
        assert stage.curved.block is None


def test_end_to_end_cg_curved_all_fold():
    torch.manual_seed(49)
    model = CASANet(context_seed=17, module="manifold",
                    tar_variant="cg_curved_all")
    model.eval()
    deploy = CASANet(context_seed=17, module="manifold",
                     tar_variant="cg_curved_all")
    deploy.load_state_dict(model.state_dict())
    deploy.switch_to_deploy()
    deploy.eval()
    torch.manual_seed(50)
    a = torch.rand(1, 3, 256, 256)
    b = torch.rand(1, 3, 256, 256) * 0.8 + a * 0.2
    with torch.no_grad():
        p = model(a, b)
        q = deploy(a, b)
    assert len(p) == 4 and len(q) == 4
    for x, y in zip(p, q):
        _close(x, y, 2e-4)


def test_auxiliary_head_training_loss_integration():
    import train_CASA
    torch.manual_seed(51)
    model = CASANet(module="none", tar_variant="cg_curved_all", head="plane").train()
    a = torch.rand(1, 3, 64, 64)
    b = torch.rand(1, 3, 64, 64) * 0.8 + a * 0.2
    outputs, aux = model(a, b, return_aux=True)
    assert "curved_head_logits" in aux and aux["curved_head_kind"] == "plane"
    target = (torch.rand(1, 1, 64, 64) > 0.5).float()
    loss0, _, _ = train_CASA.training_losses(outputs, aux, target, head_weight=0.0)
    loss, _, _ = train_CASA.training_losses(outputs, aux, target, head_weight=0.5)
    assert torch.isfinite(loss)
    assert float((loss - loss0).detach()) > 1e-6
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0
               for p in model.curved_heads.parameters())
    assert train_CASA.protocol_for("cg_curved_all", "plane") == \
        "rep_h_v9_curved_parallel_all_auxhead_v1"
    assert train_CASA.protocol_for("cg_curved_all", "euc") == \
        "rep_h_v9_curved_parallel_all_v1"


def test_curvature_calibration_collect_and_load():
    import json
    import math
    import tempfile
    from types import SimpleNamespace

    import train_CASA
    from calibrate_curved import build_payload, collect

    class FakeEncoder(torch.nn.Module):
        def forward(self, x):
            b = x.shape[0]
            return [None,
                    torch.ones(b, 24, 8, 8) * 0.2 + x[:, :1, :1, :1].abs(),
                    torch.ones(b, 32, 4, 4) * 0.3,
                    torch.ones(b, 96, 2, 2) * 0.4,
                    torch.ones(b, 320, 1, 1) * 0.5]

    batches = [(torch.zeros(2, 6, 8, 8), torch.zeros(2, 1, 8, 8)) for _ in range(3)]
    norms, pairs = collect(FakeEncoder(), batches, torch.device("cpu"), limit=5)
    assert pairs == 5
    assert [norms[s].shape[1] for s in (1, 2, 3, 4)] == [3, 4, 12, 40]
    # Both dates are collected: positions = 2 * pairs * H * W.
    assert norms[1].shape[0] == 5 * 2 * 8 * 8 and norms[4].shape[0] == 5 * 2
    try:
        collect(FakeEncoder(), batches, torch.device("cpu"), limit=7)
        raise AssertionError("collect must reject an exact limit the list cannot fill")
    except RuntimeError as exc:
        assert "only has 6" in str(exc)
    args = SimpleNamespace(dataset="unit", dataset_root=Path("unit"),
                           pretrained="encoder.pth", limit=5)
    payload = build_payload(args, norms, pairs)
    assert payload["protocol"] == "rep_h_v9_curved_tri_v1"
    assert payload["split"] == "train" and payload["pairs"] == 5
    expected = [len(payload["scales"][f"stage{s}"]) for s in (1, 2, 3, 4)]
    assert expected == [3, 4, 12, 40]
    for stage, groups in ((1, 3), (2, 4), (3, 12), (4, 40)):
        q95 = torch.quantile(norms[stage].float(), 0.95, dim=0)
        wanted = (1.0 / (q95 + 1e-8)).clamp(1e-3, 4.0)
        assert all(math.isclose(a, float(b), rel_tol=1e-6)
                   for a, b in zip(payload["scales"][f"stage{stage}"], wanted))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "cal.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        loaded = train_CASA.load_curv_calibration(path)
        assert [len(x) for x in loaded] == [3, 4, 12, 40]
        assert loaded == [payload["scales"][f"stage{s}"] for s in (1, 2, 3, 4)]
        payload["scales"]["stage2"] = cargo = [0.25, 0.25]
        bad = Path(tmp) / "bad.json"
        bad.write_text(json.dumps(payload), encoding="utf-8")
        try:
            train_CASA.load_curv_calibration(bad)
            raise AssertionError("bad group count must be rejected")
        except ValueError as exc:
            assert "stage2" in str(exc)
        payload["scales"]["stage2"] = cargo = [0.25, 0.25, 0.25, 0.25]
        payload["scales"]["stage1"] = [5.0, 0.25, 0.25]
        bad.write_text(json.dumps(payload), encoding="utf-8")
        try:
            train_CASA.load_curv_calibration(bad)
            raise AssertionError("out-of-range scale must be rejected")
        except ValueError as exc:
            assert "outside" in str(exc)


def test_curvature_branch_ablation_and_gate_plumbing():
    import train_CASA
    pre, post = _scale_feats(7)
    tar = MultiScaleTAR((24, 32, 96, 320), variant="cg_curved_all",
                        curv_branches="SH", curv_gate_init=-6.0, return_difference=True)
    for index in range(1, 5):
        stage = getattr(tar, f"stage{index}")
        assert not stage.curved.op.use_T and stage.curved.op.use_S and stage.curved.op.use_H
        assert torch.allclose(stage.gate_values()["curved"],
                              torch.sigmoid(torch.tensor(-6.0)))
    fused, diffs = tar(pre, post)
    assert len(fused) == 4 and len(diffs) == 4
    stats = tar.stage1.branch_statistics(pre[0], post[0])
    assert "u_S_rms" in stats and "u_H_rms" in stats and "u_T_rms" not in stats
    model = CASANet(module="none", tar_variant="cg_curved_all",
                    curv_branches="T", curv_gate_init=-5.0)
    assert model.tar.stage4.curved.op.use_T and not model.tar.stage4.curved.op.use_H
    assert torch.allclose(model.tar.stage1.gate_values()["curved"],
                          torch.sigmoid(torch.tensor(-5.0)))
    params = train_CASA.make_optimizer(model)
    groups = {g["group_name"]: g for g in params.param_groups}
    assert "curvature_no_decay" in groups
    names = [n for n, _ in model.named_parameters() if n in train_CASA.curvature_no_decay_names(model)]
    assert any(n.endswith(".raw_gate_fuse") for n in names)
    assert not any(n.endswith(".raw_gate_delta") for n in names)


def test_d0_probe_geometry_and_metrics():
    import probe_curved_d0
    torch.manual_seed(60)
    op = CurvedTriOp(groups=4, d=8, s0=0.5, curvature="fixed")
    P = torch.randn(1, 32, 8, 8)
    Q = P + 0.1 * torch.randn_like(P)
    maps = probe_curved_d0.geometry_features(op, P, Q)
    assert maps["TSH"].shape == (1, 12, 8, 8)
    assert maps["raw"].shape == (1, 4, 8, 8)
    for key in ("T", "S", "H"):
        assert torch.isfinite(maps[key]).all()
    perfect = probe_curved_d0.binary_metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert perfect["auroc"] == 1.0 and abs(perfect["ap"] - 1.0) < 1e-9
    reversed_m = probe_curved_d0.binary_metrics([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1])
    assert reversed_m["auroc"] == 0.0


def main():
    tests = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith("test_") and callable(fn)]
    for name, fn in tests:
        print(f"  {name} ...", flush=True)
        fn()
        print("  [PASS]", flush=True)
    print(f"[OK] {len(tests)} CurvedTAR checks passed")


if __name__ == "__main__":
    main()
