#!/bin/bash
# P1 Amendment 2: wait until at least NEED MiB of GPU memory are free (checked every 60 s, at most 12 h), so that no
# training session starts on a GPU another job is filling. Exit 0 when free, 1 after 12 h. Logs to stdout.
NEED=${1:-20000}
for i in $(seq 1 720); do
  FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d " ")
  [ "${FREE:-0}" -ge "$NEED" ] && { echo "[$(date '+%F %T')] GPU free ${FREE} MiB >= ${NEED}"; exit 0; }
  [ "$i" = 1 ] && echo "[$(date '+%F %T')] waiting: GPU free ${FREE} MiB < ${NEED}"
  sleep 60
done
echo "[$(date '+%F %T')] GPU memory not free after 12 h"; exit 1
