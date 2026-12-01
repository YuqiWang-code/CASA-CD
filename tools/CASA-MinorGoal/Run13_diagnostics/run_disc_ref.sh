#!/bin/bash
# Re-run discrimination with the prob_native/gate reference signals (SYSU best).
set -u
cd /home/yqwang/outputs/CASA-CD/CASA-MinorGoal/Run13/analysis/pre_run14/scripts
source /home/yqwang/outputs/CASA-CD/CASA-MinorGoal/Run13/runtime/train_scripts/CASA-MinorGoal/Run13/environment.sh
export CUDA_VISIBLE_DEVICES=1
export PYTHONUNBUFFERED=1
LOG=../logs
for arm in E_LOW-2334 E_LOW-2335 E_FULL-2334 E_FULL-2335 H_FULL-2334 H_FULL-2335; do
  python discrimination.py --arm "$arm" --dataset SYSU-CD-256 --checkpoint best --batch-size 8 \
    > "$LOG/discrimination_ref_${arm}.log" 2>&1 || echo "FAILED discrimination $arm"
done
echo "=== DISC-REF DONE ==="
