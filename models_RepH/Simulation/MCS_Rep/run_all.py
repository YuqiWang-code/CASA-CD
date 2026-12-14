# -*- coding: utf-8 -*-
"""Run the local MCS simulation suite (M1, M2, M4, M5, M6).

M3 (real-feature probe) needs the datasets and a pretrained encoder and is
therefore run on the server; see README.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = [
    ("M1_geometry", "m1_geometry.py"),
    ("M2_derivative", "m2_derivative.py"),
    ("M3_midpoint", "m3_midpoint.py"),
    ("M4_fold", "m4_fold.py"),
    ("M5_stability", "m5_stability.py"),
    ("M6_integration", "m6_integration.py"),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=HERE / "results")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    failed = []
    for name, script in STEPS:
        print(f"=== {name}", flush=True)
        proc = subprocess.run([sys.executable, str(HERE / script), "--out", str(args.out)],
                              cwd=str(HERE))
        if proc.returncode != 0:
            failed.append(name)
    print("=== summary:", "all pass" if not failed else f"FAILED {failed}")
    raise SystemExit(0 if not failed else 1)


if __name__ == "__main__":
    main()
