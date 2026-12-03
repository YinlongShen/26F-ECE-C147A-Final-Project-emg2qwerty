#!/usr/bin/env bash
# Experiment order (one run at a time), replacing chain2.sh. The required
# TDS-vs-RNN comparison with 3 seeds runs early and the data study last, so a
# delay costs the secondary experiment, not the main table. The tuned
# configurations are selected automatically on val between the tuning and final
# queues; the tuning queue runs twice so a failed point is retried before the
# selection. Queues skip finished runs, so this can be restarted at any time.
# Usage (lab, repo root): setsid nohup bash scripts/lab/chain3.sh > logs/chain3.log 2>&1 &
set -u
cd "$(dirname "$0")/../.."
PY="${PY:-$HOME/ece147a/env/bin/python}"
q() { echo "$(date '+%m-%d %H:%M:%S') chain3: $*"; "$PY" scripts/lab/run_queue.py "$@" --slots 1; }

while pgrep -f "[r]un_queue.py" > /dev/null; do sleep 60; done
q jobs/e3_resolution.txt                        # rest of E3 + band-cut control (bins17)
q jobs/frontend.txt
q jobs/e1_seeds.txt --only '^(tds|bilstm)_s'    # default recipe, seeds 2 and 3: TDS and BiLSTM
q jobs/e1_tune.txt
q jobs/e1_tune.txt                              # retry pass
echo "$(date '+%m-%d %H:%M:%S') chain3: selecting tuned configs on val"
"$PY" scripts/select_tuned.py
q jobs/e1_final.txt
q jobs/e1_seeds.txt                             # default recipe, seeds 2 and 3: other encoders
q jobs/e4_data.txt
echo "$(date '+%m-%d %H:%M:%S') chain3: all done"
