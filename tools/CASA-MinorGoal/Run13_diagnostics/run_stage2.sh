#!/bin/bash
# Run13 pre-Run14 diagnostics, stage 2: SYSU last + LEVIR best/last + baseline.
set -u
cd /home/yqwang/outputs/CASA-CD/CASA-MinorGoal/Run13/analysis/pre_run14/scripts
source /home/yqwang/outputs/CASA-CD/CASA-MinorGoal/Run13/runtime/train_scripts/CASA-MinorGoal/Run13/environment.sh
export CUDA_VISIBLE_DEVICES=1
export PYTHONUNBUFFERED=1
LOG=/home/yqwang/outputs/CASA-CD/CASA-MinorGoal/Run13/analysis/pre_run14/logs
mkdir -p "$LOG"

echo "=== SYSU LAST branch ==="
for arm in CTRL-2334 CTRL-2335 E_LOW-2334 E_LOW-2335 E_FULL-2334 E_FULL-2335 H_FULL-2334 H_FULL-2335; do
  python branch_probe.py --arm "$arm" --dataset SYSU-CD-256 --checkpoint last --batch-size 32 > "$LOG/branch_last_${arm}.log" 2>&1 || echo "FAILED branch-last $arm"
done

echo "=== SYSU LAST discrimination ==="
for arm in E_LOW-2334 E_LOW-2335 E_FULL-2334 E_FULL-2335 H_FULL-2334 H_FULL-2335; do
  python discrimination.py --arm "$arm" --dataset SYSU-CD-256 --checkpoint last --batch-size 8 > "$LOG/discrimination_last_${arm}.log" 2>&1 || echo "FAILED disc-last $arm"
done

echo "=== SYSU LAST geometry ==="
for arm in E_FULL-2334 E_FULL-2335 H_FULL-2334 H_FULL-2335; do
  python geometry_probe.py --arm "$arm" --dataset SYSU-CD-256 --checkpoint last --batch-size 8 > "$LOG/geometry_last_${arm}.log" 2>&1 || echo "FAILED geom-last $arm"
done

echo "=== LEVIR best branch ==="
for arm in CTRL-2334 CTRL-2335 E_LOW-2334 E_LOW-2335 E_FULL-2334 E_FULL-2335; do
  python branch_probe.py --arm "$arm" --dataset LEVIR-CD-256 --checkpoint best --batch-size 32 > "$LOG/branch_levir_${arm}.log" 2>&1 || echo "FAILED branch-levir $arm"
done

echo "=== LEVIR best discrimination ==="
for arm in E_LOW-2334 E_LOW-2335 E_FULL-2334 E_FULL-2335; do
  python discrimination.py --arm "$arm" --dataset LEVIR-CD-256 --checkpoint best --batch-size 8 > "$LOG/discrimination_levir_${arm}.log" 2>&1 || echo "FAILED disc-levir $arm"
done

echo "=== LEVIR best geometry ==="
for arm in E_FULL-2334 E_FULL-2335; do
  python geometry_probe.py --arm "$arm" --dataset LEVIR-CD-256 --checkpoint best --batch-size 8 > "$LOG/geometry_levir_${arm}.log" 2>&1 || echo "FAILED geom-levir $arm"
done

echo "=== LEVIR last branch ==="
for arm in CTRL-2334 CTRL-2335 E_LOW-2334 E_LOW-2335 E_FULL-2334; do
  python branch_probe.py --arm "$arm" --dataset LEVIR-CD-256 --checkpoint last --batch-size 32 > "$LOG/branch_levir_last_${arm}.log" 2>&1 || echo "FAILED branch-last $arm LEVIR"
done

echo "=== STAGE2 DONE ==="
