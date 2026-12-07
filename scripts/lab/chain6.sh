#!/usr/bin/env bash
# Supplementary analysis A6 (2026-12-07, after a review of the paper), in two
# parts that share the GPU:
#  (1) inference only: the three default-recipe BiLSTMs decoded with a limited
#      view per output frame (retest.py --view-seconds): the views of TDS at a
#      1 / 2 / 4 s receptive field (0.9 past : 0.1 future), a sweep of the
#      lookahead at 0.9 s of past, and the centred views of part 2;
#  (2) training: TDS with its receptive field centred on the output frame
#      (jobs/supp_sym.txt), one run at a time.
# Can be restarted: finished evaluations and runs are skipped.
# Usage (lab, repo root): setsid nohup bash scripts/lab/chain6.sh > logs/chain6.log 2>&1 &
set -u
cd "$(dirname "$0")/../.."
PY="${PY:-$HOME/ece147a/env/bin/python}"
stamp() { date '+%m-%d %H:%M:%S'; }

while pgrep -f "[r]un_queue.py" > /dev/null; do sleep 60; done
(
  for view in "0.9 0.1" "1.8 0.2" "3.6 0.4" "0.9 0.2" "0.9 0.4" "0.9 0.8" "0.9 1.6" "0.5 0.5" "1.0 1.0"; do
    tag="view${view/ /_}"
    for d in logs/arch/bilstm logs/e1_seeds/bilstm_s2 logs/e1_seeds/bilstm_s3; do
      [ -f "$d/results_$tag.json" ] && continue
      echo "$(stamp) chain6: $tag $d"
      # shellcheck disable=SC2086
      "$PY" scripts/lab/retest.py --tag "$tag" --view-seconds $view "$d" || echo "FAILED $d $tag"
    done
  done
  echo "$(stamp) chain6: views done"
) &
echo "$(stamp) chain6: jobs/supp_sym.txt"
"$PY" scripts/lab/run_queue.py jobs/supp_sym.txt --slots 1
wait
echo "$(stamp) chain6: all done"
