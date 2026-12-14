# -*- coding: utf-8 -*-
"""M6: MCS inside CASANet - zero-init equivalence, gradients, deploy fold.

Checks
  1. with zero-initialised evidence the MCS net forward equals the CTRL net
     forward at every output scale (same seed);
  2. forward_logits is the raw pre-sigmoid output of forward;
  3. gradients reach the encoder, the MCS geometry and the MCS evidence;
  4. switch_to_deploy removes every geometry parameter and keeps the deploy
     forward equal to the train forward (probs <=2e-4, raw logits <=2e-4,
     zero sign flips), which is also what train_CASA.verify_deployment reports.
"""
from __future__ import annotations

import argparse
import copy
import random
from pathlib import Path

import torch
from torch.nn import functional as F

from common import write_csv, write_json

from model.casa_net import CASANet  # noqa: E402


def build(arm):
    torch.manual_seed(2333)
    random.seed(2333)
    return CASANet(pretrained_path=None, module="none", reph_arm="legacy",
                   la_arm="none", strain_arm="none", cth_arm="none",
                   mcs_arm=arm, mcs_scales={"1": 1.0, "2": 1.0}).eval()


def images(seed=17):
    gen = torch.Generator().manual_seed(seed)
    a = torch.rand(2, 3, 256, 256, generator=gen)
    b = torch.rand(2, 3, 256, 256, generator=gen)
    return a, b


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    a, b = images()
    rows = []
    ctrl = build("none")
    with torch.no_grad():
        ctrl_out = [t.clone() for t in ctrl(a, b)]
    for arm in ("mcs-e-fixed", "mcs-h-fixed", "mcs-e-plain", "mcs-h-plain",
                "mcs-e-rep", "mcs-h-rep"):
        net = build(arm)
        with torch.no_grad():
            out = list(net(a, b))
        eq = max(float((a - b).abs().max()) for a, b in zip(out, ctrl_out))
        rows.append(dict(arm=arm, item="init_equivalence", value=eq,
                         passed=bool(eq <= 1e-7)))
        with torch.no_grad():
            raw = list(net.forward_logits(a, b))
        fl = max(float((torch.sigmoid(r) - o).abs().max()) for r, o in zip(raw, out))
        rows.append(dict(arm=arm, item="forward_logits_sigmoid", value=fl,
                         passed=bool(fl <= 1e-7)))

        # gradient flow: the zero-initialised evidence blocks geometry gradients
        # by construction, so probe with a non-zero evidence head
        for lvl in net.mcs.levels.values():
            with torch.no_grad():
                lvl.evidence.weight.normal_(0.0, 0.3, generator=torch.Generator().manual_seed(7))
        net.zero_grad(set_to_none=True)
        logits = net.forward_logits(a, b)
        target = torch.zeros_like(logits[0])
        loss = sum(F.binary_cross_entropy_with_logits(t, target) for t in logits)
        loss.backward()
        enc_grads = [float(p.grad.abs().mean()) for p in net.encoder.parameters()
                     if p.grad is not None and p.grad.abs().max() > 0]
        grad_encoder = max(enc_grads) if enc_grads else 0.0
        level = net.mcs.levels[str(1)]
        grad_geom = 0.0
        if level.upper is not None:
            grad_geom = float(level.upper.grad.abs().mean())
        grad_ev = float(level.evidence.weight.grad.abs().mean())
        rows.append(dict(arm=arm, item="grad_encoder", value=grad_encoder,
                         passed=bool(grad_encoder > 0)))
        rows.append(dict(arm=arm, item="grad_geometry", value=grad_geom,
                         passed=bool(grad_geom > 0 or level.upper is None)))
        rows.append(dict(arm=arm, item="grad_evidence", value=grad_ev,
                         passed=bool(grad_ev > 0)))

        # deploy fold
        with torch.no_grad():
            p_out = list(net(a, b))
            logits = list(net.forward_logits(a, b))
        deploy = copy.deepcopy(net)
        deploy.switch_to_deploy()
        with torch.no_grad():
            d_out = list(deploy(a, b))
            d_logits = list(deploy.forward_logits(a, b))
        prob_diff = max(float((x - y).abs().max()) for x, y in zip(p_out, d_out))
        raw_diff = max(float((x - y).abs().max()) for x, y in zip(logits, d_logits))
        flips = sum(int(((x > 0) != (y > 0)).sum()) for x, y in zip(logits, d_logits))
        rows.append(dict(arm=arm, item="deploy_prob", value=prob_diff,
                         passed=bool(prob_diff <= 2e-4)))
        rows.append(dict(arm=arm, item="deploy_logits", value=raw_diff,
                         passed=bool(raw_diff <= 2e-4)))
        rows.append(dict(arm=arm, item="deploy_flips", value=float(flips),
                         passed=bool(flips == 0)))
        names = [n for n, _ in deploy.named_parameters()]
        geom = [n for n in names if ".upper" in n or ".a" in n or ".alpha" in n]
        rows.append(dict(arm=arm, item="deploy_no_geometry", value=float(len(geom)),
                         passed=bool(not geom)))
        assets = deploy.mcs.deploy_assets()["deploy_coefficients"]
        rows.append(dict(arm=arm, item="deploy_assets", value=float(assets),
                         passed=bool(assets in (1026, 2050))))

    write_csv(args.out / "M6_integration.csv", rows)
    failed = [r for r in rows if not r["passed"]]
    summary = dict(items=len(rows), failures=[dict(r) for r in failed],
                   passed=bool(not failed))
    write_json(args.out / "M6_summary.json", summary)
    print(f"[M6] items={len(rows)} failures={len(failed)} passed={not failed}")
    for r in failed:
        print("  FAIL", r)
    raise SystemExit(0 if not failed else 1)


if __name__ == "__main__":
    main()
