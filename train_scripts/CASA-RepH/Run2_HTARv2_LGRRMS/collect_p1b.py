#!/usr/bin/env python3
"""Collect validation-probe results (val-only, 8k steps, single seed 2333) from
probe JSON files. Outputs a CSV; no training is performed."""
import json
from pathlib import Path

ROOT = Path("/home/yqwang/outputs/CASA-CD/CASA-RepH/Run2")
P1A = ["legacy", "e-tar-v2-id", "h-tar-v2-id", "e-lgr-v2-plain", "h-lgr-v2-plain"]
P1B = ["e-lgr-v2-rep", "h-lgr-v2-rep", "e-lgr-v2-matchedstep", "h-lgr-v2-matchedstep",
       "e-lgr-v2-rep-rms", "h-lgr-v2-rep-rms", "h-lgr-v2-frozen-rms"]


def row(ds, arm):
    p = ROOT / "outputs" / ds / arm / "val_probe_result.json"
    if not p.is_file():
        return f"{ds},{arm},False,,,nan,"
    d = json.loads(p.read_text())
    f1 = d["val_probe"]["F1"]
    dep = d["deploy_check"]
    return (f"{ds},{arm},True,{d['total_params_m']:.6f} M,{d['best_epoch']},{f1:.4f},"
            f"maxdiff={dep['max_diff']:.3e} binary_disagreement={dep['binary_disagreement']}")


def main():
    print("dataset,arm,done,params,best_epoch,probe_f1,deploy")
    arm_sets = P1A + P1B
    for ds in ("SYSU-CD-256", "LEVIR-CD-256"):
        for arm in arm_sets:
            print(row(ds, arm))


if __name__ == "__main__":
    main()
