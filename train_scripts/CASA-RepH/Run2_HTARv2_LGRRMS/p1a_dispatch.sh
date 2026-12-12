#!/bin/bash
# P1-A dispatcher: 2 slots, sequential queue from jobs_p1a.txt.
R=${ROOT:-/home/yqwang/outputs/CASA-CD/CASA-RepH/Run2}
while IFS='|' read -r a d; do
  [ -z "$a" ] && continue
  while [ "$(jobs -pr | wc -l)" -ge 2 ]; do sleep 20; done
  bash "$R/runtime/run_one.sh" "$a" "$d" 1 8000 > "$R/logs/P1A_${d}_${a}.log" 2>&1 &
  sleep 3
done < "$R/jobs_p1a.txt"
wait
echo DONE > "$R/P1A_DONE"
