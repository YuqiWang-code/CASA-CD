#!/bin/bash
# Chain after P1-A: rerun the smoke-polluted e-tar SYSU, then queue P1-B.
R=${ROOT:-/home/yqwang/outputs/CASA-CD/CASA-RepH/Run2}
while [ ! -f "$R/P1A_DONE" ]; do sleep 30; done
rm -rf "$R/outputs/SYSU-CD-256/e-tar-v2-id" "$R/checkpoints/SYSU-CD-256/e-tar-v2-id"
bash "$R/runtime/run_one.sh" e-tar-v2-id SYSU-CD-256 1 8000 > "$R/logs/P1A_SYSU-CD-256_e-tar-v2-id.log" 2>&1 &
sleep 3
while IFS='|' read -r a d; do
  [ -z "$a" ] && continue
  while [ "$(jobs -pr | wc -l)" -ge 2 ]; do sleep 20; done
  bash "$R/runtime/run_one.sh" "$a" "$d" 1 8000 > "$R/logs/P1B_${d}_${a}.log" 2>&1 &
  sleep 3
done < "$R/jobs_p1b.txt"
wait
echo DONE > "$R/P1B_DONE"
