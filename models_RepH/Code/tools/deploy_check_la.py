"""Post-hoc deploy-equivalence check for the LA-LGR-Corrected P1 arms.

For every outputs/<dataset>/<arm>/ with run_manifest.json + checkpoints, rebuild
the model from the manifest, load best_model.pth, then compare the training-mode
forward against switch_to_deploy() under strict FP32 on a fixed input batch.
Writes deploy_check.json next to the manifest.

usage: python tools/deploy_check_la.py --run-root /path/to/Run4 \
          --checkpoints-root /path/to/Run4/checkpoints
"""
import argparse
import copy
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.casa_net import CASANet  # noqa: E402


def strict_fp32():
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def build(manifest):
    return CASANet(
        pretrained_path=None,
        module=manifest.get("module", "none"),
        tar_variant=manifest.get("tar_variant", "reparam"),
        decoder_variant=manifest.get("decoder_variant", "reparam"),
        reparam_mode=manifest.get("reparam_mode", "reparam"),
        la_arm=manifest.get("la_arm", "none"),
        reph_arm=manifest.get("reph_arm", "legacy"),
        context_seed=int(manifest.get("context_seed", 2333)),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", required=True)
    ap.add_argument("--checkpoints-root", required=True)
    ap.add_argument("--seed", type=int, default=17)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    a = torch.randn(1, 3, 256, 256)
    b = torch.randn(1, 3, 256, 256)
    strict_fp32()
    done = 0
    for ds in sorted(os.listdir(os.path.join(args.run_root, "outputs"))):
        ds_dir = os.path.join(args.run_root, "outputs", ds)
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
            model.load_state_dict(state)
            model.eval()
            with torch.no_grad():
                logits = model(a, b)[0]
                deploy = copy.deepcopy(model).switch_to_deploy().eval()
                logits_d = deploy(a, b)[0]
            maxdiff = float((logits - logits_d).abs().max())
            p = torch.sigmoid(logits) > 0.5
            pd = torch.sigmoid(logits_d) > 0.5
            mismatch = int((p != pd).sum())
            params = sum(v.numel() for v in deploy.parameters())
            params += sum(t.numel() for t in deploy.buffers() if t.is_floating_point())
            report = dict(max_diff=maxdiff, binary_disagreement=mismatch,
                          deploy_params=params, check="strict_fp32, random_input")
            with open(os.path.join(out, "deploy_check.json"), "w", encoding="utf-8") as fh:
                json.dump(report, fh, indent=2)
            print(ds, arm, "maxdiff=%.3e" % maxdiff, "mismatch=", mismatch, "deploy_params=", params)
            done += 1
    print("checked", done)


if __name__ == "__main__":
    main()
