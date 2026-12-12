#!/bin/bash
# Run one RepH v3 arm on one dataset (P1: 8k steps, val-only, seed 2333).
# usage: run_one.sh <kind:reph|la> <arm> <SYSU-CD-256|LEVIR-CD-256> <gpu> <steps>
set -e
ROOT=${ROOT:-/home/yqwang/outputs/CASA-CD/CASA-RepH/Run3}
PY=${PY:-/home/yqwang/miniforge3/envs/lsrep/bin/python3}
KIND=$1; ARM=$2; DS=$3; GPU=$4; STEPS=$5
DATA=/share_datasets/CD/$DS
OUT=$ROOT/outputs/$DS/$ARM
CKPT=$ROOT/checkpoints/$DS/$ARM
mkdir -p "$OUT" "$CKPT"
cd "$ROOT/runtime/Code"
EXTRA=""
if [ "$KIND" = "reph" ]; then
  EXTRA="--reph-arm $ARM"
else
  EXTRA="--reph-arm legacy --la-arm $ARM"
fi
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec env CUDA_VISIBLE_DEVICES=$GPU "$PY" -u train_CASA.py \
  --dataset-root "$DATA" --output-dir "$OUT" --checkpoint-dir "$CKPT" \
  --pretrained /home/yqwang/projects/CASA-CD/pretrained_weight/mobilenet_v2-b0353104.pth \
  --module none $EXTRA --tar-variant reparam --decoder-variant reparam \
  --max-steps "$STEPS" --batch-size 32 --seed 2333 --selection-split val --val-only \
  --device cuda:0 --num-workers 2 >> "$OUT/train.log" 2>&1
