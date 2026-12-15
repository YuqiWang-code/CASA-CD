#!/bin/bash
# Run one RepH v7 MCS arm on one dataset (8k steps, val selection, given seed).
# usage: run_one.sh <arm> <LEVIR-CD-256|SYSU-CD-256> <gpu> <steps> <seed>
set -e
ROOT=${ROOT:-/home/yqwang/outputs/CASA-CD/CASA-RepH/Run7}
PY=${PY:-/home/yqwang/miniforge3/envs/lsrep/bin/python3}
STAGE=${STAGE:-P1}
ARM=$1; DS=$2; GPU=$3; STEPS=$4; SEED=$5
DATA=/share_datasets/CD/$DS
OUT=$ROOT/outputs/$STAGE/$DS/$ARM/seed$SEED/steps$STEPS/attempt01
CKPT=$ROOT/checkpoints/$STAGE/$DS/$ARM/seed$SEED/steps$STEPS/attempt01
mkdir -p "$OUT" "$CKPT"
cd "$ROOT/runtime/v7-mcs/Code"
EXTRA=""
case "$ARM" in
  none) ;;
  cth-v6-e-plain) EXTRA="--cth-arm e-metric-plain --cth-scale-file $ROOT/../Run6/scales/$DS.json" ;;
  cth-v6-h-plain) EXTRA="--cth-arm h-metric-plain --cth-scale-file $ROOT/../Run6/scales/$DS.json" ;;
  mcs-*) EXTRA="--mcs-arm $ARM --mcs-scale-file $ROOT/scales/$DS.json" ;;
  *) echo "unknown arm $ARM" >&2; exit 2 ;;
esac
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec env CUDA_VISIBLE_DEVICES=$GPU "$PY" -u train_CASA.py \
  --dataset-root "$DATA" --output-dir "$OUT" --checkpoint-dir "$CKPT" \
  --pretrained /home/yqwang/projects/CASA-CD/pretrained_weight/mobilenet_v2-b0353104.pth \
  --module none --tar-variant reparam --decoder-variant reparam \
  --max-steps "$STEPS" --batch-size 32 --seed "$SEED" --selection-split val --val-only \
  --device cuda:0 --num-workers 2 $EXTRA >> "$OUT/train.log" 2>&1
