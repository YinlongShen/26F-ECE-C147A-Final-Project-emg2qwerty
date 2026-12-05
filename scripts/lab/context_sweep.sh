#!/usr/bin/env bash
# Inference-context sweep (evaluation only, no training): every tuned encoder
# that keeps the frame rate (all but TDS, whose receptive field is fixed), 3
# seeds, decoded with a symmetric visible window of W seconds per output frame
# (scripts/lab/retest.py --window-seconds). Results: <run>/results_ctx<W>s.json.
# Usage (lab, repo root): setsid nohup bash scripts/lab/context_sweep.sh > logs/context_sweep.log 2>&1 &
set -u
cd "$(dirname "$0")/../.."
PY="${PY:-$HOME/ece147a/env/bin/python}"
for w in 2 4 1 8; do
  for a in bilstm bigru tds_bilstm lstm_causal conformer transformer; do
    for s in 1501 2 3; do
      d="logs/e1_final/${a}_tuned_s$s"
      [ -f "$d/results_ctx${w}s.json" ] && continue
      "$PY" scripts/lab/retest.py --tag "ctx${w}s" --window-seconds "$w" "$d" || echo "FAILED $d ctx${w}s"
    done
  done
done
echo "$(date '+%m-%d %H:%M:%S') context sweep finished"
