#!/usr/bin/env python3
"""Collect RepH v8 P2 (40K, 3 seeds) results: per-task CSV + per-arm mean CSV."""
import argparse
import csv
import json
import math
import re
from pathlib import Path

ARMS = ["cg", "cg_mid_e_plain", "cg_mid_h_plain", "cg_mid_e_rep", "cg_mid_h_rep", "cg_mid_o_rep"]
DATASETS = ["SYSU-CD-256", "LEVIR-CD-256"]


def parse_deploy(log_path: Path):
    if not log_path.exists():
        return {}
    text = log_path.read_text(errors="replace")
    hits = re.findall(r"\[DEPLOY-VERIFICATION\] (\{.*\})", text)
    if not hits:
        return {}
    try:
        return json.loads(hits[-1])
    except json.JSONDecodeError:
        return {}


def mean_std(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None, None
    m = sum(vals) / len(vals)
    if len(vals) < 2:
        return m, 0.0
    s = math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1))
    return m, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/home/yqwang/outputs/CASA-CD/CASA-RepH/Run8")
    ap.add_argument("--stage", default="P2")
    ap.add_argument("--out", default="results/p2_summary.csv")
    ap.add_argument("--out-mean", default="results/p2_means.csv")
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--seeds", default="2333,2334,2335")
    args = ap.parse_args()
    root = Path(args.root)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    rows = []
    for ds in DATASETS:
        for arm in ARMS:
            for seed in seeds:
                out = (root / "outputs" / args.stage / ds / arm /
                       f"seed{seed}" / f"steps{args.steps}" / "attempt01")
                probe_path = out / "val_probe_result.json"
                if not probe_path.exists():
                    continue
                d = json.loads(probe_path.read_text())
                m = d.get("val_probe") or {}
                dep = parse_deploy(out / "train.log")
                rows.append(
                    dict(
                        dataset=ds,
                        arm=arm,
                        seed=seed,
                        steps=args.steps,
                        best_epoch=d.get("best_epoch"),
                        F1=m.get("F1"),
                        IoU=m.get("IoU"),
                        OA=m.get("OA"),
                        Kappa=m.get("Kappa"),
                        recall=m.get("recall"),
                        precision=m.get("precision"),
                        total_params_m=d.get("total_params_m"),
                        deploy_max_diff=dep.get("max_diff"),
                        deploy_logit_max_diff=dep.get("logit_max_diff"),
                        binary_disagreement=dep.get("binary_disagreement"),
                        protocol=d.get("protocol"),
                    )
                )
    keys = list(rows[0].keys()) if rows else []
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r[k] is None else (f"{r[k]:.6g}" if isinstance(r[k], float) else r[k]))
                        for k in keys})
    print(f"wrote {out} rows={len(rows)}")

    # per dataset x arm mean/std and paired delta vs cg (same seed)
    by_key = {(r["dataset"], r["arm"], r["seed"]): r for r in rows}
    means = []
    for ds in DATASETS:
        base = {}
        for seed in seeds:
            r = by_key.get((ds, "cg", seed))
            if r and r["F1"] is not None:
                base[seed] = r["F1"]
        for arm in ARMS:
            rs = [by_key[(ds, arm, s)] for s in seeds if (ds, arm, s) in by_key]
            if not rs:
                continue
            f1s = [r["F1"] for r in rs]
            m_f1, s_f1 = mean_std(f1s)
            deltas = [(r["F1"] - base[r["seed"]]) * 100.0
                      for r in rs if r["seed"] in base and r["F1"] is not None]
            m_d, s_d = mean_std(deltas)
            rec, _ = mean_std([r["recall"] for r in rs])
            prec, _ = mean_std([r["precision"] for r in rs])
            means.append(dict(dataset=ds, arm=arm, n=len(rs),
                              F1_mean=m_f1, F1_std=s_f1,
                              delta_pp_mean=m_d, delta_pp_std=s_d,
                              recall_mean=rec, precision_mean=prec,
                              per_seed=";".join(f"{r['seed']}:{r['F1']:.4f}" for r in rs)))
    outm = Path(args.out_mean)
    mkeys = list(means[0].keys()) if means else []
    with outm.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=mkeys)
        w.writeheader()
        for r in means:
            w.writerow({k: ("" if r[k] is None else (f"{r[k]:.6g}" if isinstance(r[k], float) else r[k]))
                        for k in mkeys})
    print(f"wrote {outm} rows={len(means)}")


if __name__ == "__main__":
    main()
