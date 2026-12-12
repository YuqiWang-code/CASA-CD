#!/usr/bin/env python3
"""Collect RepH Run4 P1 val-probe results into results/p1_results.csv."""
import csv, json, os
from pathlib import Path

ROOT = Path(os.environ.get("REPH_ROOT", "/home/yqwang/outputs/CASA-CD/CASA-RepH/Run4"))
jobs = json.loads((ROOT / "jobs_p1.json").read_text())
rows = []
for j in jobs:
    out = ROOT / "outputs" / j["dataset"] / j["arm"]
    r = {"dataset": j["dataset"], "arm": j["arm"], "done": (out / "val_probe_result.json").exists()}
    try:
        probe = json.loads((out / "val_probe_result.json").read_text())
    except Exception:
        probe = {}
    r["probe_f1"] = probe.get("f1", "nan")
    r["probe_ap"] = probe.get("ap", "nan")
    r["probe_precision"] = probe.get("precision", "nan")
    r["probe_recall"] = probe.get("recall", "nan")
    try:
        deploy = json.loads((out / "deploy_check.json").read_text())
    except Exception:
        deploy = {}
    r["deploy_maxdiff"] = deploy.get("max_diff", "nan")
    r["deploy_binary_disagreement"] = deploy.get("binary_disagreement", "nan")
    try:
        mf = json.loads((out / "run_manifest.json").read_text())
    except Exception:
        mf = {}
    r["trainable_params"] = mf.get("trainable_params", "nan")
    r["deploy_params"] = mf.get("deploy_params", "nan")
    rows.append(r)
outp = ROOT / "results" / "p1_results.csv"
outp.parent.mkdir(parents=True, exist_ok=True)
with open(outp, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
print("wrote", outp, len(rows), "rows")
for r in rows:
    print(r["dataset"], r["arm"], r["done"], r["probe_f1"], r["trainable_params"], r["deploy_params"])
