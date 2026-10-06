#!/usr/bin/env bash
# Kill a training process tree (python + dataloader workers) if host MemAvailable drops below a floor.
# Protects other jobs on this shared box from being swapped out / OOM-killed. Stops by PID, never by name.
#   scripts/memwatch.sh <pid> [floor_MiB=2500] [poll_s=5]
# Training saves last.pt every epoch, so a killed run can be continued with `train_yolo.py --resume`.
pid=${1:?pid required}; floor=${2:-2500}; poll=${3:-5}

descendants() { local c; for c in $(pgrep -P "$1" 2>/dev/null); do descendants "$c"; echo "$c"; done; }

while kill -0 "$pid" 2>/dev/null; do
  avail=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)
  if [ "$avail" -lt "$floor" ]; then
    echo "$(date -Is) MemAvailable=${avail}MiB < ${floor}MiB -> stopping process tree of pid $pid"
    tree="$(descendants "$pid") $pid"
    kill -TERM $tree 2>/dev/null
    sleep 5
    kill -KILL $tree 2>/dev/null
    exit 2
  fi
  sleep "$poll"
done
echo "$(date -Is) pid $pid exited; watchdog done"
