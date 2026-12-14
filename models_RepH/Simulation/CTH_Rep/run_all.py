"""Run C1-C6 of the CTH-Rep verification suite in order.

Each script writes its CSV/summary into results/ and prints a short summary.
Run from models_RepH/Simulation/CTH_Rep:

    python run_all.py            # everything
    python run_all.py c1 c3     # selected studies
"""

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDIES = {
    "c1": "c1_geometry.py",
    "c2": "c2_fold.py",
    "c3": "c3_kernel.py",
    "c4": "c4_grad.py",
    "c5": "c5_metric.py",
    "c6": "c6_arch.py",
}


def main() -> int:
    chosen = sys.argv[1:] or list(STUDIES)
    failures = 0
    for key in chosen:
        script = STUDIES.get(key)
        if script is None:
            print(f"unknown study: {key}")
            return 2
        print(f"\n======== {key}: {script} ========")
        code = subprocess.call([sys.executable, str(HERE / script)], cwd=HERE)
        if code != 0:
            failures += 1
            print(f"!! {script} exited with {code}")
    print(f"\n{len(chosen) - failures}/{len(chosen)} studies passed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
