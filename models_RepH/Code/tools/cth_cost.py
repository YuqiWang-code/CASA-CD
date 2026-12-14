"""Measure RepH v6 parameter and MAC cost for CTRL and every CTH arm.

Reports (a) total train-time parameters, (b) deploy-time parameters, (c) the
geometry parameter delta over CTRL, and (d) whole-model inference MACs on a
256x256 pair, so the CTH overhead can be attributed under S14 rules.

Run from models_RepH/Code:
    python tools/cth_cost.py --out results/s14_cost.csv
"""

import argparse
import csv
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model.casa_net import CASANet  # noqa: E402
from model.layers.cth_rep import ARMS  # noqa: E402


def build(arm):
    return CASANet(None, module="none", tar_variant="reparam",
                   decoder_variant="reparam", reparam_mode="reparam",
                   cth_arm=arm, cth_scales={"1": 0.789, "2": 0.514}).eval()


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def macs_256(model, size=(1, 3, 256, 256)):
    """MACs of all conv/linear layers on one 256x256 pair (CPU, fp32)."""
    total = [0]

    def conv_hook(module, inp, out):
        if isinstance(module, torch.nn.Conv2d):
            total[0] += ((module.in_channels // module.groups) * module.out_channels
                         * module.kernel_size[0] * module.kernel_size[1]
                         * out.shape[-2] * out.shape[-1])

    def linear_hook(module, inp, out):
        total[0] += module.in_features * module.out_features * out.shape[0]

    handles = []
    for module in model.modules():
        if isinstance(module, torch.nn.Conv2d):
            handles.append(module.register_forward_hook(conv_hook))
        elif isinstance(module, torch.nn.Linear):
            handles.append(module.register_forward_hook(linear_hook))
    with torch.no_grad():
        model(torch.rand(*size), torch.rand(*size))
    for handle in handles:
        handle.remove()
    return total[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results/s14_cost.csv")
    args = parser.parse_args()

    ctrl = build("none")
    ctrl_params = count_params(ctrl)
    ctrl_macs = macs_256(ctrl)
    ctrl_deploy = build("none")
    ctrl_deploy.switch_to_deploy()
    rows = [dict(arm="none", train_params=ctrl_params,
                 deploy_params=count_params(ctrl_deploy),
                 geometry_params=0, compact_geometry=0, macs_256=ctrl_macs,
                 delta_params=0, delta_macs=0)]
    print(rows[0])

    for arm in [a for a in ARMS if a != "none"]:
        model = build(arm)
        params = count_params(model)
        macs = macs_256(model)
        deploy_model = build(arm)
        deploy_model.switch_to_deploy()
        deploy = count_params(deploy_model)
        rows.append(dict(arm=arm, train_params=params, deploy_params=deploy,
                         geometry_params=params - ctrl_params,
                         compact_geometry=720,
                         macs_256=macs, delta_params=params - ctrl_params,
                         delta_macs=macs - ctrl_macs))
        print(rows[-1])

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
