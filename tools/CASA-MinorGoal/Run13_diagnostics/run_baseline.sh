#!/bin/bash
# Baseline probes: manifest / curves / data (CPU) and checkpoint statistics (GPU1).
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

source_of() {  # dataset -> root, ckpt
  if [ "$1" = "SYSU-CD-256" ]; then echo "$RUN12 $CKPT12"; else echo "$RUN12R $CKPT12R"; fi
}

for ds in SYSU-CD-256 LEVIR-CD-256; do
  set -- $(source_of "$ds"); root=$1; ckpt=$2
  for arm in CTRL-2334 CTRL-2335; do
    python baseline_probe.py --mode manifest --dataset "$ds" --arm13 "$arm" --arm12r "$arm" \
      --run12r "$root" > "$LOG/baseline_manifest_${arm}_${ds}.log" 2>&1 || echo "FAILED manifest $arm $ds"
  done
done
python baseline_probe.py --mode data > "$LOG/baseline_data.log" 2>&1 || echo "FAILED data"
for ds in SYSU-CD-256 LEVIR-CD-256; do
  set -- $(source_of "$ds"); root=$1; ckpt=$2
  for arm in CTRL-2334 CTRL-2335; do
    python baseline_probe.py --mode curves --dataset "$ds" --arm13 "$arm" --arm12r "$arm" \
      --run12r "$root" > "$LOG/baseline_curves_${arm}_${ds}.log" 2>&1 || echo "FAILED curves $arm $ds"
    python baseline_probe.py --mode checkpoint --dataset "$ds" --arm13 "$arm" --checkpoint best \
      --ckpt-root "$CKPT13" --device cuda \
      > "$LOG/baseline_ckpt_run13_${arm}_${ds}.log" 2>&1 || echo "FAILED ckpt13 $arm $ds"
    python baseline_probe.py --mode checkpoint --dataset "$ds" --arm13 "$arm" --arm12r "$arm" \
      --source run12r --run12r "$root" --ckpt-root "$ckpt" --device cuda \
      > "$LOG/baseline_ckpt_prev_${arm}_${ds}.log" 2>&1 || echo "FAILED ckpt-prev $arm $ds"
  done
done
echo "=== BASELINE DONE ==="
