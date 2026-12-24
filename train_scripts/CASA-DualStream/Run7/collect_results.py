"""Download Run7 artifacts, compare the 8 jobs, and rebuild docs snapshots."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("CASA_REPO", str(HERE.parents[2])))
TAG = "CASA-DualStream"
RUN = "Run7"


def run(command):
    print("$", " ".join(str(item) for item in command), flush=True)
    subprocess.run([str(item) for item in command], check=True, cwd=REPO)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--skip-excel", action="store_true")
    parser.add_argument("--skip-snapshot", action="store_true")
    args = parser.parse_args()
    local_root = REPO / "outputs" / TAG / RUN
    local_root.mkdir(parents=True, exist_ok=True)
    if not args.skip_download:
        run([sys.executable, "tools/download_training_results.py", "--tag", TAG, "--run", RUN])
    run([sys.executable, str(HERE / "compare.py"), "--root", str(local_root)])
    comparison = json.loads(
        (local_root / "comparison.json").read_text(encoding="utf-8"))
    if not comparison.get("complete") or comparison.get("issues"):
        raise SystemExit(
            "Run7 comparison is incomplete or has artifact issues; "
            "refusing to generate Excel/TXT deliverables")
    if not args.skip_excel:
        run([sys.executable, "tools/extract_metrics_to_excel.py"])
    if not args.skip_snapshot:
        snapshot = REPO / "docs" / "temporary" / TAG / RUN / f"models_and_metrics_{TAG}_{RUN}.txt"
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        source_archive = local_root / "source_code.tar.gz"
        if not source_archive.is_file():
            raise SystemExit(
                f"missing training source archive required for snapshot: {source_archive}")
        source_tree = local_root / "source_snapshot"
        if source_tree.exists():
            if source_tree.resolve().parent != local_root.resolve():
                raise SystemExit(f"refusing to remove unexpected path: {source_tree}")
            shutil.rmtree(source_tree)
        source_tree.mkdir(parents=True)
        with tarfile.open(source_archive, "r:gz") as archive:
            archive.extractall(source_tree)
        models_dir = source_tree / "models"
        if not models_dir.is_dir():
            raise SystemExit(
                f"source archive has no models/ tree: {source_archive}")
        relative_models = os.path.relpath(models_dir, REPO).replace("\\", "/")
        run([sys.executable, "tools/models_to_txt.py", "--tag", TAG, "--run", RUN,
             "--models-dir", relative_models,
             "--out", str(snapshot)])
    print(f"[COLLECTED] {local_root}")


if __name__ == "__main__":
    main()
