"""Download Run1 artifacts, compare the 4 arms, and rebuild docs snapshots."""
import argparse
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("CASA_REPO", str(HERE.parents[2])))
TAG = "CASA-DualStream"
RUN = "Run1"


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
    if not args.skip_excel:
        run([sys.executable, "tools/extract_metrics_to_excel.py"])
    if not args.skip_snapshot:
        snapshot = REPO / "docs" / "temporary" / TAG / RUN / f"models_and_metrics_{TAG}_{RUN}.txt"
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        run([sys.executable, "tools/models_to_txt.py", "--tag", TAG, "--run", RUN,
             "--out", str(snapshot)])
    print(f"[COLLECTED] {local_root}")


if __name__ == "__main__":
    main()
