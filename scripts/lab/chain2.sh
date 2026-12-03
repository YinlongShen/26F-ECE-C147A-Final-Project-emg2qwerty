#!/usr/bin/env bash
# Experiment order after jobs/arch.txt (one run at a time), with the tuned
# configurations selected automatically on val between the tuning and final
# queues. Usage (lab, repo root): setsid nohup bash scripts/lab/chain2.sh > log 2>&1 &
set -u
cd "$(dirname "$0")/../.."
PY="${PY:-$HOME/ece147a/env/bin/python}"
q() { echo "$(date '+%m-%d %H:%M:%S') chain2: $1"; "$PY" scripts/lab/run_queue.py "$1" --slots 1; }

while pgrep -f "[r]un_queue.py" > /dev/null; do sleep 60; done
q jobs/e3_resolution.txt
q jobs/frontend.txt
q jobs/e1_tune.txt
echo "$(date '+%m-%d %H:%M:%S') chain2: selecting tuned configs on val"
"$PY" scripts/select_tuned.py
q jobs/e1_final.txt
q jobs/e4_data.txt
q jobs/e1_seeds.txt
echo "$(date '+%m-%d %H:%M:%S') chain2: all done"
