#!/bin/bash
# P1 dispatcher: exactly SLOTS concurrent jobs tracked by PID, 16 jobs (8 arms x 2 datasets).
set -e
ROOT=${ROOT:-/home/yqwang/outputs/CASA-CD/CASA-RepH/Run3}
GPU=${GPU:-1}
STEPS=${STEPS:-8000}
SLOTS=${SLOTS:-2}
JOBS=$ROOT/jobs_p1.txt
mkdir -p "$ROOT/logs"
: > "$ROOT/logs/dispatch.log"
pids=()
while IFS=, read -r kind arm ds; do
  [ -z "$kind" ] && continue
  while :; do
    alive=()
    for p in "${pids[@]:-}"; do
      [ -n "$p" ] && kill -0 "$p" 2>/dev/null && alive+=("$p")
    done
    pids=("${alive[@]}")
    n=${#pids[@]}
    [ "$n" -lt "$SLOTS" ] && break
    sleep 15
  done
  echo "[DISPATCH] $kind $arm $ds $(date +%H:%M:%S)" | tee -a "$ROOT/logs/dispatch.log"
  bash "$ROOT/run_one.sh" "$kind" "$arm" "$ds" "$GPU" "$STEPS" \
    >> "$ROOT/logs/${ds}_${arm}.outer.log" 2>&1 &
  pids+=($!)
  sleep 20
done < "$JOBS"
wait
echo "[DISPATCH] all jobs finished $(date +%H:%M:%S)" | tee -a "$ROOT/logs/dispatch.log"
