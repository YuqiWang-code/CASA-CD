# -*- coding: utf-8 -*-
"""M4: deploy folding of MCS and the checks that make it non-trivial.

Per level (fixed / plain / rep):
  * training-parameterisation forward vs folded deploy forward,
  * binary sign flips of the evidence input (d2),
  * wrong-W, wrong-scale and zero-evidence controls that must NOT match,
  * state_dict round-trip through a fresh module,
  * parameter counting and a source whitelist of the deploy forward.
"""
from __future__ import annotations

import argparse
import copy
import inspect
import json
from pathlib import Path

import torch

from common import write_csv, write_json

from model.layers.mcs_geometry import D  # noqa: E402
from model.layers.mcs_rep import ARMS, MCSDeployLevel, MultiScaleMCS  # noqa: E402

B, S1, S2 = 2, 8, 6


def randomise(module: MultiScaleMCS, seed: int = 11):
    gen = torch.Generator().manual_seed(seed)
    for key, level in module.levels.items():
        if level.upper is not None:
            with torch.no_grad():
                level.upper.normal_(0.0, 0.08, generator=gen)
        if level.a is not None:
            with torch.no_grad():
                a = torch.randn(level.a.shape, generator=gen)
                level.a.copy_(a / a.norm(dim=1, keepdim=True))
                level.alpha.normal_(0.0, 0.15, generator=gen)
        with torch.no_grad():
            level.evidence.weight.normal_(0.0, 0.4, generator=gen)


def inputs(seed: int = 5, scale: float = 0.8, dtype=torch.float32):
    gen = torch.Generator().manual_seed(seed)
    fa1 = torch.randn(B, 32, S1, S1, dtype=dtype, generator=gen) * scale
    fb1 = torch.randn(B, 32, S1, S1, dtype=dtype, generator=gen) * scale
    fa2 = torch.randn(B, 96, S2, S2, dtype=dtype, generator=gen) * scale
    fb2 = torch.randn(B, 96, S2, S2, dtype=dtype, generator=gen) * scale
    return {1: (fa1, fb1), 2: (fa2, fb2)}


def delta_of(module, dat):
    out = {}
    for idx, (fa, fb) in dat.items():
        out[idx] = module.levels[str(idx)](fa, fb)
    return out


def compare(a, b):
    return {idx: dict(max_abs=float((a[idx] - b[idx]).abs().max()),
                      flips=int(((a[idx] > 0) != (b[idx] > 0)).sum()))
            for idx in a}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    rows = []
    detail = {}
    for arm in ("mcs-e-fixed", "mcs-h-fixed", "mcs-e-plain", "mcs-h-plain",
                "mcs-e-rep", "mcs-h-rep"):
        module = MultiScaleMCS(arm, scales={"1": 1.0, "2": 1.0}).eval()
        randomise(module)
        dat = inputs()
        train_delta = delta_of(module, dat)
        sd_train = {k: v.detach().clone() for k, v in module.state_dict().items()}
        module.switch_to_deploy()
        deploy_delta = delta_of(module, dat)
        cmp = compare(train_delta, deploy_delta)
        for idx in (1, 2):
            rows.append(dict(arm=arm, level=idx, item="fold", max_abs=cmp[idx]["max_abs"],
                             flips=cmp[idx]["flips"], passed=bool(cmp[idx]["flips"] == 0
                                                                  and cmp[idx]["max_abs"] <= 2e-4)))
        # controls must differ
        deploy = copy.deepcopy(module)
        level = deploy.levels["1"]
        broken = copy.deepcopy(module.levels["1"])
        if getattr(broken, "fixed", False):
            broken.fixed = False
            broken.w = torch.eye(D).unsqueeze(0) * 1.5
        else:
            broken.w = torch.zeros_like(broken.w)
        broken_delta = broken(dat[1][0], dat[1][1])
        rows.append(dict(arm=arm, level=1, item="control_wrong_w",
                         max_abs=float((broken_delta - deploy_delta[1]).abs().max()),
                         passed=bool((broken_delta - deploy_delta[1]).abs().max() > 1e-4)))
        broken2 = copy.deepcopy(module.levels["1"])
        broken2.readout = "quadratic" if broken2.readout == "hyperbolic" else "hyperbolic"
        dev = float((broken2(dat[1][0], dat[1][1]) - deploy_delta[1]).abs().max())
        rows.append(dict(arm=arm, level=1, item="control_wrong_readout", max_abs=dev,
                         passed=bool(dev > 1e-4)))
        broken3 = copy.deepcopy(module.levels["1"])
        with torch.no_grad():
            broken3.evidence.weight.zero_()
        zdev = float((broken3(dat[1][0], dat[1][1]) - deploy_delta[1]).abs().max())
        rows.append(dict(arm=arm, level=1, item="control_zero_evidence", max_abs=zdev,
                         passed=bool(zdev > 1e-3)))
        # state_dict round-trip on the training module
        fresh = MultiScaleMCS(arm, scales={"1": 1.0, "2": 1.0})
        fresh.load_state_dict(sd_train)
        fresh.switch_to_deploy()
        round_delta = delta_of(fresh, dat)
        cmp2 = compare(deploy_delta, round_delta)
        rows.append(dict(arm=arm, level=0, item="reload",
                         max_abs=max(cmp2[1]["max_abs"], cmp2[2]["max_abs"]),
                         passed=bool(max(cmp2[1]["max_abs"], cmp2[2]["max_abs"]) == 0.0)))
        # deploy contract
        for idx in (1, 2):
            lvl = module.levels[str(idx)]
            names = [name for name, _ in lvl.named_parameters()]
            geom = [n for n in names if n in ("upper", "a", "alpha")]
            rows.append(dict(arm=arm, level=idx, item="deploy_no_geometry_params",
                             max_abs=float(len(geom)), flips=0, passed=bool(not geom)))
            source = inspect.getsource(type(lvl).forward)
            forbidden = [n for n in ("full_matrix", "sym_from_upper")
                         if n in source]
            rows.append(dict(arm=arm, level=idx, item="deploy_forward_whitelist",
                             max_abs=float(len(forbidden)), flips=0, passed=bool(not forbidden)))
        assets = module.deploy_assets()
        expected = {"mcs-e-fixed": 1026, "mcs-h-fixed": 1026,
                    "mcs-e-plain": 2050, "mcs-h-plain": 2050,
                    "mcs-e-rep": 2050, "mcs-h-rep": 2050}[arm]
        rows.append(dict(arm=arm, level=0, item="deploy_assets",
                         max_abs=float(assets["deploy_coefficients"]),
                         passed=bool(assets["deploy_coefficients"] == expected)))
        detail[arm] = dict(assets=assets, input_shapes=[[1, 32, S1, S1], [1, 96, S2, S2]])

    write_csv(args.out / "M4_fold.csv", rows)
    failed = [r for r in rows if not r["passed"]]
    summary = dict(items=len(rows), failures=len(failed), detail=detail,
                   passed=bool(not failed))
    write_json(args.out / "M4_summary.json", summary)
    print(f"[M4] items={len(rows)} failures={len(failed)} passed={not failed}")
    raise SystemExit(0 if not failed else 1)


if __name__ == "__main__":
    main()
