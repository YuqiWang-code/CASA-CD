#!/usr/bin/env python3
"""Collect RepH v7 P1 results from val_probe_result.json + train.log."""
import argparse
import csv
import json
import re
from pathlib import Path

ARMS = [
    "none",
    "cth-v6-e-plain",
    "cth-v6-h-plain",
    "mcs-e-fixed",
    "mcs-h-fixed",
    "mcs-e-plain",
    "mcs-h-plain",
    "mcs-e-rep",
    "mcs-h-rep",
]
DATASETS = ["LEVIR-CD-256", "SYSU-CD-256"]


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


def geometry(row):
    cfg = row.get("arm_config") or {}
    mcs = cfg.get("mcs_assets") or {}
    cth = cfg.get("cth_assets") or {}
    if mcs:
        geom = sum(int(v.get("geometry_parameters", 0)) for v in mcs.values())
        ev = sum(int(v.get("evidence", 0)) for v in mcs.values())
        rep = sum(int(v.get("rep_parameters", 0)) for v in mcs.values())
        return geom, ev, rep
    if cth and isinstance(cth, dict):
        geom = int(cth.get("train_params", 0) or 0)
        ev = int(cth.get("evidence", 0) or 0) or 1024
        return geom, ev, 0
    return 0, 0, 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/home/yqwang/outputs/CASA-CD/CASA-RepH/Run7")
    ap.add_argument("--out", default="results/p1_summary.csv")
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--seed", type=int, default=2333)
    args = ap.parse_args()
    root = Path(args.root)
    rows = []
    for ds in DATASETS:
        for arm in ARMS:
            out = root / "outputs" / "P1" / ds / arm / f"seed{args.seed}" / f"steps{args.steps}" / "attempt01"
            probe_path = out / "val_probe_result.json"
            if not probe_path.exists():
                continue
            d = json.loads(probe_path.read_text())
            man_path = out / "run_manifest.json"
            if man_path.exists():
                try:
                    man = json.loads(man_path.read_text())
                    d["arm_config"] = {k: man.get(k) for k in
                                       ("mcs_arm", "mcs_assets", "cth_arm", "cth_assets")}
                except json.JSONDecodeError:
                    pass
            m = d.get("val_probe") or {}
            dep = parse_deploy(out / "train.log")
            geom, ev, rep = geometry(d)
            rows.append(
                dict(
                    dataset=ds,
                    arm=arm,
                    seed=args.seed,
                    steps=args.steps,
                    best_epoch=d.get("best_epoch"),
                    F1=m.get("F1"),
                    IoU=m.get("IoU"),
                    OA=m.get("OA"),
                    Kappa=m.get("Kappa"),
                    recall=m.get("recall"),
                    precision=m.get("precision"),
                    total_params_m=d.get("total_params_m"),
                    geometry_params=geom,
                    evidence_params=ev,
                    rep_params=rep,
                    geom_plus_evidence=geom + ev + rep,
                    deploy_max_diff=dep.get("max_diff"),
                    deploy_logit_max_diff=dep.get("logit_max_diff"),
                    binary_disagreement=dep.get("binary_disagreement"),
                    protocol=d.get("protocol"),
                )
            )
    # deltas vs CTL within dataset
    ctrl = {r["dataset"]: r["F1"] for r in rows if r["arm"] == "none"}
    for r in rows:
        base = ctrl.get(r["dataset"])
        r["delta_pp"] = (r["F1"] - base) * 100.0 if base and r["F1"] else None
    keys = list(rows[0].keys()) if rows else []
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r[k] is None else (f"{r[k]:.6g}" if isinstance(r[k], float) else r[k])) for k in keys})
    print(f"wrote {out} rows={len(rows)}")


if __name__ == "__main__":
    main()
