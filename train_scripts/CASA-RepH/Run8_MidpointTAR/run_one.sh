#!/bin/bash
# Run one RepH v8 Midpoint-TAR arm on one dataset (val selection, given seed).
# usage: [ATTEMPT=attempt01] [RESUME=0|1] run_one.sh <arm> <LEVIR-CD-256|SYSU-CD-256> <gpu> <steps> <seed>
set -euo pipefail

ROOT=${ROOT:-/home/yqwang/outputs/CASA-CD/CASA-RepH/Run8}
PY=${PY:-/home/yqwang/miniforge3/envs/lsrep/bin/python3}
RUNTIME=${RUNTIME:-$ROOT/runtime/v8-midtar/Code}
PRETRAINED=${PRETRAINED:-/home/yqwang/projects/CASA-CD/pretrained_weight/mobilenet_v2-b0353104.pth}
DATA_ROOT=${DATA_ROOT:-/share_datasets/CD}
STAGE=${STAGE:-P1}
PROTOCOL=${PROTOCOL:-rep_h_v8_midtar_v1}
ATTEMPT=${ATTEMPT:-attempt01}
RESUME=${RESUME:-0}

if [[ $# -ne 5 ]]; then
  echo "usage: run_one.sh <arm> <LEVIR-CD-256|SYSU-CD-256> <gpu> <steps> <seed>" >&2
  exit 2
fi
ARM=$1
DS=$2
GPU=$3
STEPS=$4
SEED=$5
DATA=$DATA_ROOT/$DS
OUT=$ROOT/outputs/$STAGE/$DS/$ARM/seed$SEED/steps$STEPS/$ATTEMPT
CKPT=$ROOT/checkpoints/$STAGE/$DS/$ARM/seed$SEED/steps$STEPS/$ATTEMPT

case "$ARM" in
  cg)
    EXTRA=(--tar-variant cg)
    ;;
  cg_mid_*)
    SCALE_FILE=$ROOT/scales/$DS.json
    if [[ ! -f "$SCALE_FILE" ]]; then
      echo "missing Midpoint-TAR scale file for $DS: $SCALE_FILE" >&2
      exit 2
    fi
    EXTRA=(--tar-variant "$ARM" --mid-scale-file "$SCALE_FILE")
    ;;
  *)
    echo "unknown arm $ARM" >&2
    exit 2
    ;;
esac

if [[ ! -d "$RUNTIME" ]]; then
  echo "missing runtime code directory: $RUNTIME" >&2
  exit 2
fi
if [[ ! -f "$PRETRAINED" ]]; then
  echo "missing pretrained encoder: $PRETRAINED" >&2
  exit 2
fi
if [[ "$RESUME" != "1" && -f "$CKPT/last.pth" ]]; then
  echo "refusing to start a fresh attempt: $CKPT/last.pth exists (set RESUME=1)" >&2
  exit 3
fi

mkdir -p "$OUT" "$CKPT"
cd "$RUNTIME"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
RESUME_ARGS=()
if [[ "$RESUME" == "1" ]]; then
  RESUME_ARGS=(--resume)
fi

{
  echo "[RUN_ONE] $(date -Is) arm=$ARM ds=$DS gpu=$GPU steps=$STEPS seed=$SEED attempt=$ATTEMPT resume=$RESUME protocol=$PROTOCOL"
  CUDA_VISIBLE_DEVICES="$GPU" PYTHONPATH="$RUNTIME" "$PY" -u train_CASA.py \
    --dataset-root "$DATA" --output-dir "$OUT" --checkpoint-dir "$CKPT" \
    --pretrained "$PRETRAINED" \
    --module none --decoder-variant reparam \
    --protocol "$PROTOCOL" \
    --max-steps "$STEPS" --batch-size 32 --seed "$SEED" --selection-split val --val-only \
    --device cuda:0 --num-workers 2 \
    "${RESUME_ARGS[@]}" "${EXTRA[@]}"
} 2>&1 | tee -a "$OUT/train.log"
exit "${PIPESTATUS[0]}"
