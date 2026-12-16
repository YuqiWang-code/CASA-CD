# -*- coding: utf-8 -*-
"""Run the local Midpoint-TAR (v8) simulation and verification suite.

S1 geometry, S2 first-order invisibility/gradients, S3 stability, S4 Appendix A
(module and full-network checks), S5 Appendix B (independent transport).
All steps are CPU-only and need no dataset; results go to results/.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = [
    ("S1_geometry", "s1_geometry.py"),
    ("S2_first_order", "s2_first_order.py"),
    ("S3_stability", "s3_stability.py"),
    ("S4_appendix_a", "s4_appendix_a.py"),
    ("S5_appendix_b", "s5_appendix_b.py"),
]


def main():
    failed = []
    for name, script in STEPS:
        print(f"=== {name}", flush=True)
        proc = subprocess.run([sys.executable, str(HERE / script)], cwd=str(HERE))
        if proc.returncode != 0:
            failed.append(name)
    print("=== summary:", "all pass" if not failed else f"FAILED {failed}")
    raise SystemExit(0 if not failed else 1)


if __name__ == "__main__":
    main()
