"""S4: Appendix A reproduction — module-level and full-network checks.

The two code blocks of Appendix A are run as-is (with rows captured to CSV):
  block 1: per family (e, via_o, h) init equality, swap symmetry, zero
           same-image difference, fold equivalence, counts, gradients, FP64
           fold, cg -> stage2 replacement counts, full-net deploy diff/flips.
  block 2: negative controls (via_o, e, scaled, gain-only, no-spatial), recon,
           manifold-module full-net fold and shapes.

Every row records a `check` kind and a `passed` flag:
  * identity/equality rows use explicit tolerances (FP64 <= 1e-12,
    FP32 fold <= 2e-5, full-net logit <= 1e-4, probability <= 2e-4, exact
    zero flips/count deltas);
  * gradient rows must be finite and nonzero (> 1e-8);
  * observation rows (negative-control magnitudes, swap difference of the
    full network, counts) only require finiteness, never a difference target.
Any non-finite value or failed check makes the script exit nonzero.
"""
import argparse
import copy
import csv
import math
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


def add(group, item, value, note="", tol=None, check="observation"):
    value = float(value)
    finite = math.isfinite(value)
    passed = bool(finite)
    if check == "le":
        passed = bool(finite and value <= tol)
    elif check == "abs_le":
        passed = bool(finite and abs(value) <= tol)
    elif check == "gt":
        passed = bool(finite and value > tol)
    elif check == "eq":
        passed = bool(finite and value == tol)
    elif check == "observation":
        pass
    else:
        raise ValueError(f"unknown check kind: {check}")
    rows.append(dict(group=group, item=item, value=value,
                     tolerance="" if tol is None else float(tol),
                     check=check, passed=passed, note=note))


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
            add(family, "init_err", err(s(P, Q), plain(P, Q)),
                tol=1e-6, check="le")
            s.pt.alpha.normal_(0, .1)
            s.pt.eta.normal_(0, .1)
            y = s(P, Q)
            d = copy.deepcopy(s).switch_to_deploy().eval()
            plain_dep = copy.deepcopy(plain).switch_to_deploy().eval()
            add(family, "swap_err", err(y, s(Q, P)), tol=1e-6, check="le")
            add(family, "same_image_D_max", s(P, P)[1].abs().max().item(),
                tol=1e-6, check="le")
            add(family, "fold_err_fp32", err(y, d(P, Q)), tol=2e-5, check="le")
            add(family, "count_train", count(s))
            add(family, "count_plain", count(plain))
            add(family, "count_deploy", count(d))
            add(family, "count_plain_deploy", count(plain_dep))
            add(family, "count_train_minus_plain", count(s) - count(plain),
                tol=20, check="eq", note="eta 4x4 + alpha 4x1 = 20")
            add(family, "count_deploy_minus_plain_deploy",
                count(d) - count(plain_dep),
                tol=0, check="eq")
        s.train()
        out, D = s(P, Q)
        out.square().mean().backward()
        for name, p in (("k", s.pt.k), ("eta", s.pt.eta), ("alpha", s.pt.alpha),
                        ("content", s.content[0].weight), ("difference", s.difference.weight),
                        ("gate", s.gate.weight)):
            add(family, f"grad_norm_{name}", p.grad.norm().item(),
                tol=1e-8, check="gt")
        s.eval()
        with torch.no_grad():
            a = copy.deepcopy(s.pt).double()
            b = copy.deepcopy(a).switch_to_deploy()
            m, _, r, R = fields(P.double(), Q.double(), s.scale.double(), family)
            z = list(increments(m, r, R, family))
            add(family, "fp64_pt_fold_err", (a(z) - b(z)).abs().max().item(),
                tol=1e-12, check="le")

    net = CASANet(module="none", tar_variant="cg").eval()
    cg_train, cg_deploy = count(net), count(copy.deepcopy(net).switch_to_deploy())
    add("net", "cg_whole_train", cg_train)
    add("net", "cg_stage2_train", count(net.tar.stage2))
    add("net", "cg_whole_deploy", cg_deploy)

    net.tar.stage2 = s  # family="h", rep=True
    with torch.no_grad():
        torch.manual_seed(2333)
        A0, B0 = torch.randn(1, 3, 256, 256), torch.randn(1, 3, 256, 256)
        raw = net.forward_logits(A0, B0)
        dep = copy.deepcopy(net).switch_to_deploy().eval()
        raw2 = dep.forward_logits(A0, B0)
        add("net", "h_rep_whole_train", count(net), note="stage2 = H-Rep")
        add("net", "h_rep_whole_deploy", count(dep), note="stage2 = H-Rep")
        add("net", "full_fold_logit_256", err(raw, raw2), tol=1e-4, check="le")
        add("net", "full_fold_prob_256", err(net(A0, B0), dep(A0, B0)),
            tol=2e-4, check="le")
        add("net", "full_fold_binary_flips_256",
            int(((raw[0] > 0) != (raw2[0] > 0)).sum()), tol=0, check="eq")
        add("net", "swap_full_logit_maxdiff_256",
            err(raw, net.forward_logits(B0, A0)),
            note="observation: full-network swap asymmetry")
        # 128x128 full-net fold / swap (doc table scale)
        torch.manual_seed(2333)
        a2, b2 = torch.randn(1, 3, 128, 128), torch.randn(1, 3, 128, 128)
        raw3 = net.forward_logits(a2, b2)
        dep2 = copy.deepcopy(net).switch_to_deploy().eval()
        raw4 = dep2.forward_logits(a2, b2)
        add("net", "full_fold_logit_128", err(raw3, raw4), tol=1e-4, check="le")
        add("net", "full_fold_prob_128", err(net(a2, b2), dep2(a2, b2)),
            tol=2e-4, check="le")
        add("net", "full_fold_binary_flips_128",
            int(((raw3[0] > 0) != (raw4[0] > 0)).sum()), tol=0, check="eq")
        add("net", "swap_full_logit_maxdiff_128",
            err(raw3, net.forward_logits(b2, a2)),
            note="observation: full-network swap asymmetry")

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

        add("neg", "o_vs_h_D", rel(o(p, q)[1]),
            note="observation: via_o vs h difference")
        add("neg", "e_vs_h_D", rel(ee(p, q)[1]),
            note="observation: e vs h difference")
        add("neg", "scaled_D", rel(st(p, 2 * q)[1]),
            note="observation: scale change")
        add("neg", "scaled_fused", rel(st(p, 2 * q)[0], y),
            note="observation: scale change")
        add("neg", "gain_only_D_max", st(p, 2 * p)[1].abs().max().item(),
            note="observation: same-geodesic pair")
        st.pt.k.zero_()
        add("neg", "no_spatial_D", rel(st(p, q)[1]),
            note="observation: k=0")
        m, mid, r, R = fields(p.double(), q.double(), st.scale.double(), "h")
        v = R * (.25 / (1 + mink_inner(R, R)).sqrt())
        midpt = m * (1 - mink_inner(v, v)).sqrt()
        z = p.double().reshape(2, 4, 8, 32, 32) * .25
        add("neg", "recon", float((midpt[:, :, 1:] - v[:, :, 1:] - z).abs().max()),
            tol=1e-12, check="le")

    test(P2, Q2)
    net2 = CASANet(module="manifold", tar_variant="cg", prototype_pooling="lorentz").eval()
    net2.tar.stage2 = MidpointTARStage(.25).eval()
    with torch.no_grad():
        a, b = torch.randn(1, 3, 256, 256), torch.randn(1, 3, 256, 256)
        out = net2.forward_logits(a, b)
        dep = copy.deepcopy(net2).switch_to_deploy().eval()
        raw2 = dep.forward_logits(a, b)
        add("neg", "manifold_fold_logit_maxdiff",
            max(float((x - y).abs().max()) for x, y in zip(out, raw2)),
            tol=1e-4, check="le")
        add("neg", "manifold_levels", len(out), tol=4, check="eq")
        add("neg", "manifold_shape_last", out[-1].shape[-1], tol=256, check="eq")
        add("neg", "manifold_fold_binary_flips",
            int(sum(((x > 0) != (y > 0)).sum() for x, y in zip(out, raw2))),
            tol=0, check="eq")
        add("neg", "manifold_fold_prob_maxdiff",
            max(float((torch.sigmoid(x) - torch.sigmoid(y)).abs().max())
                for x, y in zip(out, raw2)),
            tol=2e-4, check="le")

    args.out.mkdir(parents=True, exist_ok=True)
    fields_out = ["group", "item", "value", "tolerance", "check", "passed", "note"]
    with open(args.out / "S4_appendix_a.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields_out)
        w.writeheader()
        w.writerows(rows)
    failures = [r for r in rows if not r["passed"]]
    print(f"S4 rows={len(rows)} failures={len(failures)}")
    for r in rows:
        print(f"  {r['group']:8s} {r['item']:34s} {r['value']:.6g} "
              f"{r['check']:11s} {'PASS' if r['passed'] else 'FAIL'}")
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
