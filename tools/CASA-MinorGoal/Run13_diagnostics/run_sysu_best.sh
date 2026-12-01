#!/bin/bash
# Run13 pre-Run14 diagnostics: SYSU best battery (branch / discrimination / geometry)
set -u
cd /home/yqwang/outputs/CASA-CD/CASA-MinorGoal/Run13/analysis/pre_run14/scripts
source /home/yqwang/outputs/CASA-CD/CASA-MinorGoal/Run13/runtime/train_scripts/CASA-MinorGoal/Run13/environment.sh
export CUDA_VISIBLE_DEVICES=1
export PYTHONUNBUFFERED=1
LOG=/home/yqwang/outputs/CASA-CD/CASA-MinorGoal/Run13/analysis/pre_run14/logs
mkdir -p "$LOG"

for arm in CTRL-2334 CTRL-2335 E_LOW-2334 E_LOW-2335 E_FULL-2334 E_FULL-2335 H_FULL-2334 H_FULL-2335; do
  echo "=== branch $arm ==="
  python branch_probe.py --arm "$arm" --dataset SYSU-CD-256 --checkpoint best --batch-size 32 > "$LOG/branch_${arm}.log" 2>&1 || echo "FAILED branch $arm"
done

for arm in E_LOW-2334 E_LOW-2335 E_FULL-2334 E_FULL-2335 H_FULL-2334 H_FULL-2335; do
  echo "=== discrimination $arm ==="
  python discrimination.py --arm "$arm" --dataset SYSU-CD-256 --checkpoint best --batch-size 8 > "$LOG/discrimination_${arm}.log" 2>&1 || echo "FAILED discrimination $arm"
done

for arm in E_FULL-2334 E_FULL-2335 H_FULL-2334 H_FULL-2335; do
  echo "=== geometry $arm ==="
  python geometry_probe.py --arm "$arm" --dataset SYSU-CD-256 --checkpoint best --batch-size 8 > "$LOG/geometry_${arm}.log" 2>&1 || echo "FAILED geometry $arm"
done

echo "=== SYSU BEST DONE ==="
