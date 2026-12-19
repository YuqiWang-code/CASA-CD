#!/usr/bin/env bash
# S9a-final driver: calibration (train images) + 16-arm counterfactuals per checkpoint.
set -u
cd /home/yqwang/outputs/CASA-CD/CASA-MinorGoal/Run10/analysis/simulation
source /home/yqwang/miniforge3/etc/profile.d/conda.sh
conda activate casacd
export S7B_THREADS=8
OUT=./S9aFinal
mkdir -p "$OUT"
for arm in R_FULL-2334 R_FULL-2335; do
  for ds in SYSU-CD-256 LEVIR-CD-256; do
    if [ -f "$OUT/summary_${arm}_${ds}_arms.json" ]; then
      echo "[skip] $arm $ds arms already done"
      continue
    fi
    echo "===== fit $arm $ds $(date -Is)"
    python -u s9a_final.py --arm "$arm" --dataset "$ds" --mode fit --out "$OUT" \
      >> "$OUT/run_fit.log" 2>&1
    echo "===== arms $arm $ds $(date -Is)"
    python -u s9a_final.py --arm "$arm" --dataset "$ds" --mode arms --images 48 --out "$OUT" \
      >> "$OUT/run_arms.log" 2>&1
  done
done
echo "ALL DONE $(date -Is)"
