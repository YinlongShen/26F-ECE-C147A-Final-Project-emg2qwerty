#!/usr/bin/env python3
"""Average the saved emissions of several runs into one ensemble "run".

Reads <run>/valfull_outputs and <run>/test_outputs of every member (same frame
grid and inference protocol required), averages the per-frame class posteriors
(``--mode prob``, default) or the log-posteriors (``--mode logprob``,
renormalized), decodes greedily, and writes OUT/valfull_outputs and
OUT/test_outputs in the format scripts/decode_lm.py reads, plus OUT/ensemble.json.
Only the validation CER is printed.

Usage (lab machine, repo root):
    python scripts/ensemble.py logs/ensemble/transformer3 logs/e1_final/transformer_tuned_s{1501,2,3}
    python scripts/decode_lm.py logs/ensemble/transformer3 --tag main
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import log_softmax, logsumexp

from emg2qwerty.decoder import CTCGreedyDecoder
from emg2qwerty.metrics import model_error_counts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--mode", choices=("prob", "logprob"), default="prob")
    args = ap.parse_args()

    decoder = CTCGreedyDecoder()
    for split in ("valfull", "test"):
        members = [json.loads((r / f"{split}_outputs/decodings.json").read_text()) for r in args.runs]
        n_items = len(members[0])
        assert all(len(m) == n_items for m in members), "members have different numbers of sessions"
        out_dir = args.out / f"{split}_outputs"
        out_dir.mkdir(parents=True, exist_ok=True)
        items, errors, keys = [], 0, 0
        for k in range(n_items):
            target = members[0][k]["target"]
            assert all(m[k]["target"] == target for m in members), "members have different targets"
            ems = [np.load(r / f"{split}_outputs/emissions_{k}.npy").astype(np.float32) for r in args.runs]
            assert all(e.shape == ems[0].shape for e in ems), f"frame grids differ: {[e.shape for e in ems]}"
            stack = np.stack(ems)  # (members, frames, classes), log-posteriors
            if args.mode == "prob":
                avg = logsumexp(stack, axis=0) - np.log(len(ems))
            else:
                avg = log_softmax(stack.mean(axis=0), axis=-1)
            decoder.reset()
            prediction = decoder.decode(avg, np.arange(len(avg)), finish=True).text
            np.save(out_dir / f"emissions_{k}.npy", avg.astype(np.float16))
            items.append({"frame_offset": members[0][k].get("frame_offset", 0),
                          "prediction": prediction, "target": target})
            c = model_error_counts(prediction, target)
            errors += c["I"] + c["D"] + c["S"]
            keys += c["N"]
        (out_dir / "decodings.json").write_text(json.dumps(items, ensure_ascii=False))
        if split == "valfull":
            print(f"{args.out.name}: {len(args.runs)} members, {args.mode} averaging, "
                  f"greedy whole-session val CER {100 * errors / keys:.2f}")
    (args.out / "ensemble.json").write_text(json.dumps(
        {"members": [str(r) for r in args.runs], "mode": args.mode}, indent=1))


if __name__ == "__main__":
    main()
