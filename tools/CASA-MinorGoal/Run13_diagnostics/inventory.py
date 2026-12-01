"""Read-only inventory of the Run13 / Run12R training state on the server.

Pure standard library so it can run under the bare ``python3`` used by
``outputs/remote_cmds/run.py``.  It never writes outside the destination JSON
and never touches checkpoints.
"""
import json
import os
from pathlib import Path

RUN_ROOT = Path("/home/yqwang/outputs/CASA-CD/CASA-MinorGoal/Run13")
CKPT_ROOT = Path("/share_datasets/yqwang/checkpoints/CASA-CD/CASA-MinorGoal/Run13")
RUN12R_ROOT = Path("/home/yqwang/outputs/CASA-CD/CASA-MinorGoal/Run12R")
RUN12R_CKPT = Path("/share_datasets/yqwang/checkpoints/CASA-CD/CASA-MinorGoal/Run12R")
DATASETS = ("SYSU-CD-256", "LEVIR-CD-256")
OUT = RUN_ROOT / "analysis" / "pre_run14" / "inventory"


def test_block(path):
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8", errors="replace")
    marker = "=== TEST RESULTS ==="
    end = "=== END TEST RESULTS ==="
    start = text.rfind(marker)
    if start < 0:
        return None
    stop = text.find(end, start)
    if stop < 0:
        return None
    block = text[start:stop].splitlines()
    data = {}
    for line in block:
        fields = line.split()
        if len(fields) >= 2 and fields[0] in ("F1", "Recall", "Precision", "OA", "IoU", "Kappa"):
            try:
                data[fields[0]] = float(fields[1])
            except ValueError:
                pass
        if line.startswith("[TOTAL-PARAMS]"):
            data["total_params"] = line.split()[-2]
        if line.startswith("[BEST-EPOCH]"):
            data["best_epoch"] = line.split()[-1]
        if line.startswith("[DEPLOY-CHECK]"):
            data["deploy_check"] = line.strip()
    return data


def scan_run(root, ckpt, label):
    rows = []
    if not root.exists():
        return rows
    for arm_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        if arm_dir.name == "analysis":
            continue
        for dataset in DATASETS:
            run_dir = arm_dir / dataset
            ckpt_dir = ckpt / arm_dir.name / dataset
            row = {
                "source": label,
                "arm": arm_dir.name,
                "dataset": dataset,
                "run_dir": str(run_dir) if run_dir.exists() else None,
                "checkpoint_dir": str(ckpt_dir) if ckpt_dir.exists() else None,
                "result_json": (run_dir / "result.json").exists(),
                "manifest": (run_dir / "run_manifest.json").exists(),
                "arch": (run_dir / "arch.json").exists(),
                "train_log": (run_dir / "train_log.txt").exists(),
                "test": test_block(run_dir / "train_log.txt"),
                "last_pth": (ckpt_dir / "last.pth").exists(),
                "best_pth": (ckpt_dir / "best_model.pth").exists(),
                "last_bytes": (ckpt_dir / "last.pth").stat().st_size if (ckpt_dir / "last.pth").exists() else 0,
            }
            if (run_dir / "result.json").exists():
                try:
                    result = json.loads((run_dir / "result.json").read_text())
                    row["protocol"] = result.get("protocol")
                    row["module"] = result.get("module")
                    row["best_epoch"] = result.get("best_epoch")
                    row["best_selection_f1"] = result.get("best_selection_f1")
                    row["metrics"] = result.get("metrics")
                    row["validation_diagnostics"] = result.get("validation_diagnostics")
                    row["validation_spatial"] = result.get("validation_spatial_diagnostics")
                except Exception as exc:  # noqa: BLE001 - inventory keeps going
                    row["result_error"] = repr(exc)
            if (run_dir / "run_manifest.json").exists():
                try:
                    manifest = json.loads((run_dir / "run_manifest.json").read_text())
                    row["manifest_core"] = {
                        key: manifest.get(key) for key in
                        ("protocol", "module", "lsd_geometry", "lsd_detail", "lsd_dim",
                         "tar_variant", "decoder_variant", "seed", "context_seed",
                         "max_steps_requested", "actual_steps", "selection_split",
                         "dataset", "batch_size")
                    }
                except Exception as exc:  # noqa: BLE001
                    row["manifest_error"] = repr(exc)
            rows.append(row)
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    payload = {
        "run13": scan_run(RUN_ROOT, CKPT_ROOT, "Run13"),
        "run12r": scan_run(RUN12R_ROOT, RUN12R_CKPT, "Run12R"),
        "pipeline_status_run13": None,
        "pipeline_status_run12r": None,
        "files_run13": {},
    }
    for key, path in (("pipeline_status_run13", RUN_ROOT / "pipeline_status.json"),
                      ("pipeline_status_run12r", RUN12R_ROOT / "pipeline_status.json")):
        if path.exists():
            try:
                payload[key] = json.loads(path.read_text())
            except Exception as exc:  # noqa: BLE001
                payload[key] = {"error": repr(exc)}
    for name in ("scheduling.json", "readiness.json", "pipeline.pid"):
        path = RUN_ROOT / name
        if path.exists():
            payload["files_run13"][name] = path.read_text()[:4000]
    (OUT / "inventory.json").write_text(json.dumps(payload, indent=2, sort_keys=True))
    done13 = [r for r in payload["run13"] if r["test"]]
    print(f"[inventory] run13 rows={len(payload['run13'])} complete_test={len(done13)}")
    print(f"[inventory] run12r rows={len(payload['run12r'])}")
    for row in done13:
        print(f"[inventory] {row['arm']:16s} {row['dataset']:12s} "
              f"best={row.get('best_epoch')} testF1={row['test'].get('F1')}")
    print(f"[inventory] wrote {OUT / 'inventory.json'}")


if __name__ == "__main__":
    main()
