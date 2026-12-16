"""S4: Appendix A reproduction — module-level and full-network checks.

The two code blocks of Appendix A are run as-is (with rows captured to CSV):
  block 1: per family (e, via_o, h) init equality, swap symmetry, zero
           same-image difference, fold equivalence, counts, gradients, FP64
           fold, cg -> stage2 replacement counts, full-net deploy diff/flips.
  block 2: negative controls (via_o, e, scaled, gain-only, no-spatial), recon,
           manifold-module full-net fold and shapes.
"""
import argparse
import copy
import csv
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import RESULTS  # noqa: E402

CODE = HERE.parents[1] / "Code"
sys.path.insert(0, str(CODE))
from model.casa_net import CASANet  # noqa: E402
from model.layers.midpoint_tar import (  # noqa: E402
    MidpointTARStage, fields, increments, mink_inner,
)

rows = []


def add(group, item, value, note=""):
    rows.append(dict(group=group, item=item, value=float(value), note=note))


def count(x):
    return sum(p.numel() for p in x.parameters())


def err(a, b):
    if isinstance(a, (tuple, list)):
        return max((u - v).abs().max().item() for u, v in zip(a, b))
    return (a - b).abs().max().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=RESULTS)
    args = ap.parse_args()

    torch.set_num_threads(2)
    torch.manual_seed(2333)
    P, Q = torch.randn(2, 32, 32, 32), torch.randn(2, 32, 32, 32)

    for family in ("e", "via_o", "h"):
        s = MidpointTARStage(.25, family).eval()
        plain = MidpointTARStage(.25, family, False).eval()
        plain.load_state_dict({k: v for k, v in s.state_dict().items()
                               if k in plain.state_dict()})
        with torch.no_grad():
            add(family, "init_err", err(s(P, Q), plain(P, Q)))
            s.pt.alpha.normal_(0, .1)
            s.pt.eta.normal_(0, .1)
            y = s(P, Q)
            d = copy.deepcopy(s).switch_to_deploy().eval()
            add(family, "swap_err", err(y, s(Q, P)))
            add(family, "same_image_D_max", s(P, P)[1].abs().max().item())
            add(family, "fold_err_fp32", err(y, d(P, Q)))
            add(family, "count_train", count(s))
            add(family, "count_plain", count(plain))
            add(family, "count_deploy", count(d))
        s.train()
        out, D = s(P, Q)
        out.square().mean().backward()
        for name, p in (("k", s.pt.k), ("eta", s.pt.eta), ("alpha", s.pt.alpha),
                        ("content", s.content[0].weight), ("difference", s.difference.weight),
                        ("gate", s.gate.weight)):
            add(family, f"grad_norm_{name}", p.grad.norm().item())
        s.eval()
        with torch.no_grad():
            a = copy.deepcopy(s.pt).double()
            b = copy.deepcopy(a).switch_to_deploy()
            m, _, r, R = fields(P.double(), Q.double(), s.scale.double(), family)
            z = list(increments(m, r, R, family))
            add(family, "fp64_pt_fold_err", (a(z) - b(z)).abs().max().item())

    net = CASANet(module="none", tar_variant="cg").eval()
    add("net", "cg_whole_train", count(net))
    add("net", "cg_stage2_train", count(net.tar.stage2))
    add("net", "cg_whole_deploy", count(copy.deepcopy(net).switch_to_deploy()))

    net.tar.stage2 = s  # family="h", rep=True
    with torch.no_grad():
        torch.manual_seed(2333)
        A0, B0 = torch.randn(1, 3, 256, 256), torch.randn(1, 3, 256, 256)
        raw = net.forward_logits(A0, B0)
        dep = copy.deepcopy(net).switch_to_deploy().eval()
        raw2 = dep.forward_logits(A0, B0)
        add("net", "h_plain_whole_train", count(net))
        add("net", "h_plain_whole_deploy", count(dep))
        add("net", "full_fold_logit_256", err(raw, raw2))
        add("net", "full_fold_prob_256", err(net(A0, B0), dep(A0, B0)))
        add("net", "full_fold_binary_flips_256", int(((raw[0] > 0) != (raw2[0] > 0)).sum()))
        add("net", "swap_full_logit_maxdiff_256", err(raw, net.forward_logits(B0, A0)))
        # 128x128 full-net fold / swap (doc table scale)
        torch.manual_seed(2333)
        a2, b2 = torch.randn(1, 3, 128, 128), torch.randn(1, 3, 128, 128)
        raw3 = net.forward_logits(a2, b2)
        dep2 = copy.deepcopy(net).switch_to_deploy().eval()
        raw4 = dep2.forward_logits(a2, b2)
        add("net", "full_fold_logit_128", err(raw3, raw4))
        add("net", "full_fold_prob_128", err(net(a2, b2), dep2(a2, b2)))
        add("net", "full_fold_binary_flips_128", int(((raw3[0] > 0) != (raw4[0] > 0)).sum()))
        add("net", "swap_full_logit_maxdiff_128", err(raw3, net.forward_logits(b2, a2)))

    # ---- block 2: negative controls on MidpointTARStage(.25) ----
    torch.manual_seed(2333)
    torch.set_num_threads(2)
    P2, Q2 = torch.randn(2, 32, 32, 32), torch.randn(2, 32, 32, 32)

    @torch.no_grad()
    def test(p, q):
        st = MidpointTARStage(.25).eval()
        o = copy.deepcopy(st)
        o.family = "via_o"
        ee = copy.deepcopy(st)
        ee.family = "e"
        y, D = st(p, q)

        def rel(x, ref=D):
            return ((x - ref).norm() / ref.norm()).item()

        add("neg", "o_vs_h_D", rel(o(p, q)[1]))
        add("neg", "e_vs_h_D", rel(ee(p, q)[1]))
        add("neg", "scaled_D", rel(st(p, 2 * q)[1]))
        add("neg", "scaled_fused", rel(st(p, 2 * q)[0], y))
        add("neg", "gain_only_D_max", st(p, 2 * p)[1].abs().max().item())
        st.pt.k.zero_()
        add("neg", "no_spatial_D", rel(st(p, q)[1]))
        m, mid, r, R = fields(p.double(), q.double(), st.scale.double(), "h")
        v = R * (.25 / (1 + mink_inner(R, R)).sqrt())
        midpt = m * (1 - mink_inner(v, v)).sqrt()
        z = p.double().reshape(2, 4, 8, 32, 32) * .25
        add("neg", "recon", float((midpt[:, :, 1:] - v[:, :, 1:] - z).abs().max()))

    test(P2, Q2)
    net2 = CASANet(module="manifold", tar_variant="cg", prototype_pooling="lorentz").eval()
    net2.tar.stage2 = MidpointTARStage(.25).eval()
    with torch.no_grad():
        a, b = torch.randn(1, 3, 256, 256), torch.randn(1, 3, 256, 256)
        out = net2.forward_logits(a, b)
        dep = copy.deepcopy(net2).switch_to_deploy().eval()
        raw2 = dep.forward_logits(a, b)
        add("neg", "manifold_fold_logit_maxdiff",
            max(float((x - y).abs().max()) for x, y in zip(out, raw2)))
        add("neg", "manifold_levels", len(out))
        add("neg", "manifold_shape_last", out[-1].shape[-1])
        add("neg", "manifold_fold_binary_flips",
            int(sum(((x > 0) != (y > 0)).sum() for x, y in zip(out, raw2))))
        add("neg", "manifold_fold_prob_maxdiff",
            max(float((torch.sigmoid(x) - torch.sigmoid(y)).abs().max())
                for x, y in zip(out, raw2)))

    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "S4_appendix_a.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["group", "item", "value", "note"])
        w.writeheader()
        w.writerows(rows)
    print(f"S4 rows={len(rows)}")
    for r in rows:
        print(f"  {r['group']:8s} {r['item']:32s} {r['value']:.6g}")


if __name__ == "__main__":
    main()
