#!/usr/bin/env bash
# Supplementary analysis A6, last part (2026-12-07 afternoon): TDS with a centred
# 4 s receptive field (the three new lines of jobs/supp_sym.txt; its finished runs
# are skipped) and, sharing the GPU, the three default-recipe BiLSTMs decoded with
# the matching view of 2 s on each side. Can be restarted.
# Usage (lab, repo root): setsid nohup bash scripts/lab/chain7.sh > logs/chain7.log 2>&1 &
set -u
cd "$(dirname "$0")/../.."
PY="${PY:-$HOME/ece147a/env/bin/python}"
stamp() { date '+%m-%d %H:%M:%S'; }

while pgrep -f "[r]un_queue.py" > /dev/null; do sleep 60; done
(
  for d in logs/arch/bilstm logs/e1_seeds/bilstm_s2 logs/e1_seeds/bilstm_s3; do
    [ -f "$d/results_view2.0_2.0.json" ] && continue
    echo "$(stamp) chain7: view2.0_2.0 $d"
    "$PY" scripts/lab/retest.py --tag view2.0_2.0 --view-seconds 2.0 2.0 "$d" || echo "FAILED $d view2.0_2.0"
  done
  echo "$(stamp) chain7: views done"
) &
echo "$(stamp) chain7: jobs/supp_sym.txt"
"$PY" scripts/lab/run_queue.py jobs/supp_sym.txt --slots 1
wait
echo "$(stamp) chain7: all done"
