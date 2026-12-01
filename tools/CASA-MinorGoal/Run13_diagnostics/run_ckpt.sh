#!/bin/bash
# Checkpoint statistics for the Run13 vs previous-generation CTRL comparison.
set -u
cd /home/yqwang/outputs/CASA-CD/CASA-MinorGoal/Run13/analysis/pre_run14/scripts
source /home/yqwang/outputs/CASA-CD/CASA-MinorGoal/Run13/runtime/train_scripts/CASA-MinorGoal/Run13/environment.sh
export CUDA_VISIBLE_DEVICES=1
export PYTHONUNBUFFERED=1
LOG=../logs
RUN12=/home/yqwang/outputs/CASA-CD/CASA-MinorGoal/Run12
RUN12R=/home/yqwang/outputs/CASA-CD/CASA-MinorGoal/Run12R
CKPT12=/share_datasets/yqwang/checkpoints/CASA-CD/CASA-MinorGoal/Run12
CKPT12R=/share_datasets/yqwang/checkpoints/CASA-CD/CASA-MinorGoal/Run12R
CKPT13=/share_datasets/yqwang/checkpoints/CASA-CD/CASA-MinorGoal/Run13

for ds in SYSU-CD-256 LEVIR-CD-256; do
  if [ "$ds" = "SYSU-CD-256" ]; then root=$RUN12; ckpt=$CKPT12; else root=$RUN12R; ckpt=$CKPT12R; fi
  for arm in CTRL-2334 CTRL-2335; do
    python baseline_probe.py --mode checkpoint --dataset "$ds" --arm13 "$arm" --checkpoint best \
      --ckpt-root "$CKPT13" --device cuda \
      > "$LOG/baseline_ckpt_run13_${arm}_${ds}.log" 2>&1 || echo "FAILED ckpt13 $arm $ds"
    python baseline_probe.py --mode checkpoint --dataset "$ds" --arm13 "$arm" --arm12r "$arm" \
      --source run12r --run12r "$root" --ckpt-root "$ckpt" --device cuda \
      > "$LOG/baseline_ckpt_prev_${arm}_${ds}.log" 2>&1 || echo "FAILED ckpt-prev $arm $ds"
  done
done
echo "=== CKPT DONE ==="
