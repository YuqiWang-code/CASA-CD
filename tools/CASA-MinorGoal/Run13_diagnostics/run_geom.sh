#!/usr/bin/env bash
set -euo pipefail
ROOT=/home/yqwang/outputs/CASA-CD/CASA-MinorGoal/Run13
source "${ROOT}/runtime/train_scripts/CASA-MinorGoal/Run13/environment.sh"
cd "${ROOT}/analysis/pre_run14/scripts"
export CUDA_VISIBLE_DEVICES=1
for arm in E_FULL-2334 E_FULL-2335 H_FULL-2334 H_FULL-2335; do
  echo "[geom] start ${arm}"
  python geometry_probe.py --run-root "${ROOT}" \
    --checkpoint-root /share_datasets/yqwang/checkpoints/CASA-CD/CASA-MinorGoal/Run13 \
    --output-dir "${ROOT}/analysis/pre_run14" --dataset SYSU-CD-256 \
    --arm "${arm}" --checkpoint best --batch-size 8 --device cuda
  echo "[geom] done ${arm}"
done
echo "[geom] all done"
