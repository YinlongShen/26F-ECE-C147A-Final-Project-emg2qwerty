#!/usr/bin/env bash
# Supplementary runs A4 and A5 (2026-12-06), one at a time: the third seed of
# the TDS receptive-field runs at 150 epochs (supp_rf150 skips its finished
# runs), then the BiLSTM with 1 kHz input at 150 epochs, re-evaluated in 4 s
# chunks like every recurrent encoder in the paper. Can be restarted.
# Usage (lab, repo root): setsid nohup bash scripts/lab/chain5.sh > logs/chain5.log 2>&1 &
set -u
cd "$(dirname "$0")/../.."
PY="${PY:-$HOME/ece147a/env/bin/python}"
q() { echo "$(date '+%m-%d %H:%M:%S') chain5: $*"; "$PY" scripts/lab/run_queue.py "$@" --slots 1; }

while pgrep -f "[r]un_queue.py" > /dev/null; do sleep 60; done
q jobs/supp_rf150.txt
q jobs/supp_fs150.txt
for s in 1501 2 3; do
  d="logs/supp_fs150/bilstm_fs1000_s$s"
  [ -f "$d/results_chunk4s.json" ] && continue
  echo "$(date '+%m-%d %H:%M:%S') chain5: chunk4s $d"
  "$PY" scripts/lab/retest.py --tag chunk4s --chunk-seconds 4 "$d" || echo "FAILED $d chunk4s"
done
echo "$(date '+%m-%d %H:%M:%S') chain5: all done"
