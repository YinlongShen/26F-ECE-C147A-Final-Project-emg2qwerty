#!/usr/bin/env bash
# Run several job files one after another (one run at a time), starting once no
# other queue is running. Each job file is read only when its turn comes, so it
# can still be edited while earlier queues run.
# Usage (lab, repo root): setsid nohup bash scripts/lab/run_chain.sh jobs/a.txt jobs/b.txt > log 2>&1 &
set -u
cd "$(dirname "$0")/../.."
PY="${PY:-$HOME/ece147a/env/bin/python}"

while pgrep -f "[r]un_queue.py" > /dev/null; do sleep 60; done
for jobfile in "$@"; do
  echo "$(date '+%m-%d %H:%M:%S') chain: starting $jobfile"
  "$PY" scripts/lab/run_queue.py "$jobfile" --slots 1
done
echo "$(date '+%m-%d %H:%M:%S') chain: all done"
