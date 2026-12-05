#!/usr/bin/env bash
# Supplementary training runs (one at a time), in the order their results are
# needed for writing: TDS receptive field (A2), frame rate at 150 epochs for
# 62.5 Hz (A1), leave-two-out by recording day (B1), then the slow 250 Hz
# BiLSTM runs (A1). Queues skip finished runs, so this can be restarted.
# Usage (lab, repo root): setsid nohup bash scripts/lab/chain4.sh > logs/chain4.log 2>&1 &
set -u
cd "$(dirname "$0")/../.."
PY="${PY:-$HOME/ece147a/env/bin/python}"
q() { echo "$(date '+%m-%d %H:%M:%S') chain4: $*"; "$PY" scripts/lab/run_queue.py "$@" --slots 1; }

while pgrep -f "[r]un_queue.py" > /dev/null; do sleep 60; done
q jobs/supp_rf.txt
q jobs/supp_frame.txt --only 'hop32'
q jobs/supp_days.txt
q jobs/supp_frame.txt --only 'hop8'
echo "$(date '+%m-%d %H:%M:%S') chain4: all done"
