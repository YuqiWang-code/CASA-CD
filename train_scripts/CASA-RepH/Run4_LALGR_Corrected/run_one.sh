#!/bin/bash
# Run one RepH v4 arm on one dataset (P1: 8k steps, val-only, seed given).
# usage: run_one.sh <arm> <LEVIR-CD-256|SYSU-CD-256> <gpu> <steps> <seed>
set -e
ROOT=${ROOT:-/home/yqwang/outputs/CASA-CD/CASA-RepH/Run4}
PY=${PY:-/home/yqwang/miniforge3/envs/lsrep/bin/python3}
ARM=$1; DS=$2; GPU=$3; STEPS=$4; SEED=$5
DATA=/share_datasets/CD/$DS
OUT=$ROOT/outputs/$DS/$ARM
CKPT=$ROOT/checkpoints/$DS/$ARM
mkdir -p "$OUT" "$CKPT"
cd "$ROOT/runtime/Code"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec env CUDA_VISIBLE_DEVICES=$GPU "$PY" -u train_CASA.py \
  --dataset-root "$DATA" --output-dir "$OUT" --checkpoint-dir "$CKPT" \
  --pretrained /home/yqwang/projects/CASA-CD/pretrained_weight/mobilenet_v2-b0353104.pth \
  --module none --la-arm "$ARM" --tar-variant reparam --decoder-variant reparam \
  --max-steps "$STEPS" --batch-size 32 --seed "$SEED" --selection-split val --val-only \
  --device cuda:0 --num-workers 2 >> "$OUT/train.log" 2>&1
