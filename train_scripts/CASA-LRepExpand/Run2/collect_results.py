"""Collect Run2 results into the project's tools and the temporary docs folder.

Mirrors train_scripts/CASA-MinorGoal/Run13/collect_results.py: download logs and
weights with tools/download_training_results.py, snapshot metrics with
tools/extract_metrics_to_excel.py, and write the frozen TXT with
tools/models_to_txt.py.  Metrics go to the per-run TEMP directory; this module
does not keep any metrics here.
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
TAG = 'CASA-LRepExpand'
RUN = 'Run2'
TEMP = REPO / 'docs' / 'temporary' / f'models_and_metrics_{TAG}_{RUN}'
PYTHON = sys.executable


def run(command, **kwargs):
    print('+', ' '.join(map(str, command)), flush=True)
    subprocess.run(command, check=True, **kwargs)


def main():
    tools = REPO / 'tools'
    run([PYTHON, str(tools / 'download_training_results.py'),
         '--tag', TAG, '--run', RUN])
    run([PYTHON, str(tools / 'extract_metrics_to_excel.py')])
    run([PYTHON, str(tools / 'models_to_txt.py'),
         '--tag', TAG, '--run', RUN])
    print(f'[COLLECT] done -> {TEMP} (protocol casa_lrepexpand_run2_v1)')


if __name__ == '__main__':
    main()
