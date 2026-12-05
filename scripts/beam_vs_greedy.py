#!/usr/bin/env python3
"""Where does CTC beam search (no LM) lose to greedy decoding?

For each given output directory (a run, or a run's eval_chunk4s/), decodes the
saved test (or val) emissions greedily and with the pruned beam search of
scripts/decode_lm.py without an LM, and reports model-relative insertions,
deletions and substitutions for both, the errors per tenth of the session (by
position in the target), and how ambiguous the emissions are per tenth: the
share of frames whose most likely non-blank label has a probability between
0.2 and 0.8 (neither a clear key nor a clear blank).

Usage (lab machine, repo root):
    python scripts/beam_vs_greedy.py logs/e1_final/bilstm_tuned_s3 logs/e1_final/bilstm_tuned_s3/eval_chunk4s
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import Levenshtein
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from decode_lm import PrunedCTCBeamDecoder  # noqa: E402

from emg2qwerty.charset import charset  # noqa: E402
from emg2qwerty.decoder import CTCGreedyDecoder  # noqa: E402

TENTHS = 10


def errors_by_tenth(prediction: str, target: str) -> dict[str, list[int]]:
    out = {k: [0] * TENTHS for k in ("I", "D", "S")}
    for op, _, dp in Levenshtein.editops(prediction, target):
        kind = {"insert": "D", "delete": "I", "replace": "S"}[op]  # w.r.t. the model output
        out[kind][min(TENTHS - 1, dp * TENTHS // max(1, len(target)))] += 1
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+", type=Path)
    ap.add_argument("--split", default="test", choices=("test", "valfull"))
    args = ap.parse_args()
    blank = charset().null_class

    for d in args.dirs:
        item = json.loads((d / f"{args.split}_outputs/decodings.json").read_text())[0]
        em = np.load(d / f"{args.split}_outputs/emissions_0.npy").astype(np.float32)
        target = item["target"]
        greedy = CTCGreedyDecoder()
        g = greedy.decode(em, np.arange(len(em)), finish=True).text
        # Same settings as the beam-without-LM decodes of scripts/decode_lm.py.
        beam = PrunedCTCBeamDecoder(beam_size=50, lm_path=None, lm_weight=0.0, insertion_bonus=0.0,
                                    token_min_logp=-8.0, delete_key="Key.backspace")
        beam.reset()
        b = beam.decode(em, np.arange(len(em)), finish=True).text
        probs = np.exp(em)
        top_nonblank = np.delete(probs, blank, axis=1).max(axis=1)
        ambiguous = (top_nonblank > 0.2) & (top_nonblank < 0.8)
        amb_tenths = [float(ambiguous[i * len(em) // TENTHS:(i + 1) * len(em) // TENTHS].mean()) for i in range(TENTHS)]
        eg, eb = errors_by_tenth(g, target), errors_by_tenth(b, target)
        n = len(target)
        tot = lambda e: {k: sum(v) for k, v in e.items()}  # noqa: E731
        tg, tb = tot(eg), tot(eb)
        print(f"== {d}  ({len(em)} frames, {n} target keys)")
        print(f"  greedy CER {100 * sum(tg.values()) / n:6.2f}  I {tg['I']:4d} D {tg['D']:4d} S {tg['S']:4d}")
        print(f"  beam   CER {100 * sum(tb.values()) / n:6.2f}  I {tb['I']:4d} D {tb['D']:4d} S {tb['S']:4d}")
        print("  errors per tenth  greedy:", " ".join(f"{sum(eg[k][i] for k in eg):3d}" for i in range(TENTHS)))
        print("                    beam:  ", " ".join(f"{sum(eb[k][i] for k in eb):3d}" for i in range(TENTHS)))
        print("  ambiguous frames per tenth (%):", " ".join(f"{100 * a:4.1f}" for a in amb_tenths))


if __name__ == "__main__":
    main()
