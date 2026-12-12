# -*- coding: utf-8 -*-
"""Post-hoc deploy-equivalence check for the LA-LGR(+/Strain) P1 arms (R0.2/R0.4).

For every outputs/<dataset>/<arm>/ with run_manifest.json + best_model.pth this
script rebuilds the model from the manifest, loads the checkpoint, then compares
the training-mode logits with the folded deploy model under strict FP32 on real
validation images (not random tensors):

  * raw logits via forward(..., return_aux=True); probabilities are applied once,
  * all four levels: max |p_train - p_deploy| and binary disagreement at 0.5,
  * true deploy round trip: save state_dict -> rebuild deploy-only skeleton ->
    strict load -> compare again (catch unregistered buffers / attribute bugs),
  * parameter ledger: trainable parameters, floating buffers, and the deploy
    asset buffers (la.layers.{1,2}.{kernel,b,upper}) counted separately,
  * every check outcome is written to deploy_check.json.

usage: python tools/deploy_check_la.py --run-root /path/to/Run4 \
          --checkpoints-root /path/to/Run4/checkpoints [--samples 8]
"""
import argparse
import copy
import json
import os
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.casa_net import CASANet  # noqa: E402

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def strict_fp32():
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def build(manifest, pretrained=None):
    return CASANet(
        pretrained_path=pretrained,
        module=manifest.get("module", "none"),
        tar_variant=manifest.get("tar_variant", "reparam"),
        decoder_variant=manifest.get("decoder_variant", "reparam"),
        reparam_mode=manifest.get("reparam_mode", "reparam"),
        la_arm=manifest.get("la_arm", "none"),
        reph_arm=manifest.get("reph_arm", "legacy"),
        context_seed=int(manifest.get("context_seed", 2333)),
    )


def val_batch(dataset_root, samples, size=256):
    """Load the first `samples` val pairs (A/B) and build an FP32 tensor batch."""
    pairs = []
    with open(os.path.join(dataset_root, "list", "val.txt"), encoding="utf-8") as fh:
        names = [line.strip() for line in fh if line.strip()]
    for name in names[:samples]:
        pre = cv2.cvtColor(cv2.imread(os.path.join(dataset_root, "A", name)), cv2.COLOR_BGR2RGB)
        post = cv2.cvtColor(cv2.imread(os.path.join(dataset_root, "B", name)), cv2.COLOR_BGR2RGB)
        pre = cv2.resize(pre, (size, size)).astype(np.float32) / 255.0
        post = cv2.resize(post, (size, size)).astype(np.float32) / 255.0
        pairs.append(((pre - MEAN) / STD, (post - MEAN) / STD))
    a = torch.from_numpy(np.stack([x for x, _ in pairs])).permute(0, 3, 1, 2).float()
    b = torch.from_numpy(np.stack([y for _, y in pairs])).permute(0, 3, 1, 2).float()
    return a, b


def ledger(model, deploy):
    """Separate parameter/buffer accounting (R0.4: never mix the two)."""
    params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    float_buffers = sum(t.numel() for t in model.buffers() if t.is_floating_point())
    deploy_assets = sum(t.numel() for name, t in deploy.named_buffers()
                        if name.split(".")[-1] in ("kernel", "b", "upper")
                        and t.is_floating_point())
    return dict(train_params=params, trainable=trainable,
                floating_buffers=float_buffers, deploy_asset_buffers=deploy_assets)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", required=True)
    ap.add_argument("--checkpoints-root", required=True)
    ap.add_argument("--dataset-root", required=True)
    ap.add_argument("--samples", type=int, default=8)
    args = ap.parse_args()
    a, b = val_batch(args.dataset_root, args.samples)
    strict_fp32()
    done = 0
    for ds in sorted(os.listdir(os.path.join(args.run_root, "outputs"))):
        ds_dir = os.path.join(args.run_root, "outputs", ds)
        if not os.path.isdir(ds_dir):
            continue
        for arm in sorted(os.listdir(ds_dir)):
            out = os.path.join(ds_dir, arm)
            mp = os.path.join(out, "run_manifest.json")
            cp = os.path.join(args.checkpoints_root, ds, arm, "best_model.pth")
            if not (os.path.exists(mp) and os.path.exists(cp)):
                continue
            manifest = json.load(open(mp, encoding="utf-8"))
            model = build(manifest)
            state = torch.load(cp, map_location="cpu", weights_only=False)
            state = state["model"] if isinstance(state, dict) and "model" in state else state
            model.load_state_dict(state, strict=True)
            model.eval()
            deploy = copy.deepcopy(model).switch_to_deploy().eval()
            with torch.no_grad():
                logits, _ = model(a, b, return_aux=True)
                logits_d, _ = deploy(a, b, return_aux=True)
            probs = [x.sigmoid() for x in logits]
            probs_d = [x.sigmoid() for x in logits_d]
            level_diff = [float((p - q).abs().max()) for p, q in zip(probs, probs_d)]
            flip = [int(((p > 0.5) != (q > 0.5)).sum()) for p, q in zip(probs, probs_d)]
            # round trip: save and rebuild a deploy-only skeleton from the manifest
            tmp = os.path.join(out, "deploy_roundtrip.pth")
            torch.save(deploy.state_dict(), tmp)
            deploy2 = build(manifest).switch_to_deploy().eval()
            deploy2.load_state_dict(torch.load(tmp, map_location="cpu", weights_only=False), strict=True)
            with torch.no_grad():
                logits_r, _ = deploy2(a, b, return_aux=True)
            roundtrip = max(float((p.sigmoid() - q.sigmoid()).abs().max())
                            for p, q in zip(logits_d, logits_r))
            stats = ledger(model, deploy)
            report = dict(samples=args.samples, dtype="float32", check="real_val, strict_fp32",
                          max_abs_prob_diff_primary=level_diff[0],
                          max_abs_prob_diff_all_levels=max(level_diff),
                          level_prob_diffs=level_diff, binary_flips=flip,
                          deploy_reload_max_prob_diff=roundtrip, **stats)
            with open(os.path.join(out, "deploy_check.json"), "w", encoding="utf-8") as fh:
                json.dump(report, fh, indent=2)
            print(ds, arm, "maxdiff=%.3e" % level_diff[0],
                  "flips=", sum(flip), "reload=%.3e" % roundtrip,
                  "params=", stats["train_params"], "assets=", stats["deploy_asset_buffers"])
            done += 1
    print("checked", done)


if __name__ == "__main__":
    main()
