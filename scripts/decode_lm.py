#!/usr/bin/env python3
"""Offline CTC beam search with the 6-gram character LM on saved emissions.

A run saves per-session emissions at test time (``valfull_outputs/`` for the
validation session decoded like the test session, ``test_outputs/`` for the
test session). This script tunes the LM weight and insertion bonus on the
validation session only, then decodes the test session once with the best
setting, so the test set is never used for tuning.

Usage (lab, repo root):
    python scripts/decode_lm.py logs/arch/bilstm [--workers 4]
Writes <run>/lm_decoding.json.
"""
from __future__ import annotations

import argparse
import itertools
import json
from collections import Counter
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import Levenshtein
import numpy as np

from emg2qwerty.data import LabelData
from emg2qwerty.decoder import BeamState, CTCBeamDecoder, logsumexp

REPO = Path(__file__).resolve().parents[1]
LM_PATH = REPO / "models/lm/wikitext-103-6gram-charlm.bin"


@dataclass
class PrunedCTCBeamDecoder(CTCBeamDecoder):
    """`CTCBeamDecoder` that only expands labels whose emission log-prob is at
    least ``token_min_logp`` at a frame (blank is always kept). Same idea as
    pyctcdecode's ``token_min_logp``; with peaky CTC outputs most frames then
    only carry the blank, which makes whole-session decoding tractable."""

    token_min_logp: float = -8.0

    def decode(self, emissions, timestamps, finish: bool = False) -> LabelData:
        null = self._charset.null_class
        for t in range(len(emissions)):
            row = emissions[t]
            labels = np.flatnonzero(row >= self.token_min_logp)
            if null not in labels:
                labels = np.append(labels, null)
            next_beam: dict[Any, BeamState] = {}
            for prev in self.beam:
                next_ = self.next_state(prev_state=prev, label=None, timestamp=None, cache=next_beam)
                for label in labels:
                    p = row[label]
                    if label == null:
                        next_.p_b = logsumexp(next_.p_b, prev.p_b + p, prev.p_nb + p)
                        continue
                    next_n = self.next_state(
                        prev_state=prev, label=label, timestamp=timestamps[t], cache=next_beam
                    )
                    p_lm = self.lm_score(prev, next_n)
                    if label == prev.label:
                        next_.p_nb = logsumexp(next_.p_nb, prev.p_nb + p)
                        next_n.p_nb = logsumexp(next_n.p_nb, prev.p_b + p + p_lm)
                    else:
                        next_n.p_nb = logsumexp(
                            next_n.p_nb, prev.p_b + p + p_lm, prev.p_nb + p + p_lm
                        )
            self.beam = sorted(next_beam.values(), key=lambda x: x.p_total, reverse=True)
            self.beam = self.beam[: self.beam_size]
        if finish:
            return self.finish()
        return LabelData.from_labels(
            labels=self.beam[0].decoding, timestamps=self.beam[0].timestamps, _charset=self._charset
        )


def error_counts(prediction: str, target: str) -> dict[str, int]:
    ops = Counter(op for op, _, _ in Levenshtein.editops(prediction, target))
    return {"I": ops["insert"], "D": ops["delete"], "S": ops["replace"], "N": len(target)}


def cer(counts: list[dict[str, int]]) -> float:
    errors = sum(c["I"] + c["D"] + c["S"] for c in counts)
    return 100.0 * errors / sum(c["N"] for c in counts)


def load_split(run_dir: Path, split: str) -> list[dict[str, Any]]:
    out_dir = run_dir / f"{split}_outputs"
    items = json.loads((out_dir / "decodings.json").read_text())
    for k, item in enumerate(items):
        item["emissions"] = np.load(out_dir / f"emissions_{k}.npy").astype(np.float32)
    return items


def decode_items(args: tuple) -> dict[str, Any]:
    items, lm_weight, bonus, beam, min_logp, use_lm, lm_path, delete_key = args
    decoder = PrunedCTCBeamDecoder(
        beam_size=beam, lm_path=str(lm_path) if use_lm else None,
        lm_weight=lm_weight, insertion_bonus=bonus, token_min_logp=min_logp,
        delete_key=delete_key,
    )
    counts, texts = [], []
    for item in items:
        decoder.reset()
        em = item["emissions"]
        pred = decoder.decode(em, np.arange(len(em)), finish=True).text
        counts.append(error_counts(pred, item["target"]))
        texts.append(pred)
    return {"lm_weight": lm_weight, "insertion_bonus": bonus, "beam": beam,
            "token_min_logp": min_logp, "lm": use_lm, "CER": cer(counts),
            "counts": counts, "predictions": texts}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--weights", default="1,1.5,2,2.5,3")
    ap.add_argument("--bonuses", default="1,2,3,4,5")
    ap.add_argument("--beam", type=int, default=50)
    ap.add_argument("--token-min-logp", type=float, default=-8.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lm", type=Path, default=LM_PATH, help="KenLM binary/ARPA file")
    ap.add_argument("--no-delete-refund", action="store_true",
                    help="score backspace as an ordinary LM token (keystroke-domain LMs)")
    ap.add_argument("--tag", default="", help="suffix for the output file name")
    args = ap.parse_args()
    delete_key = None if args.no_delete_refund else "Key.backspace"
    common = (args.beam, args.token_min_logp)

    val = load_split(args.run_dir, "valfull")
    test = load_split(args.run_dir, "test")
    greedy_val = cer([error_counts(i["prediction"], i["target"]) for i in val])
    greedy_test = cer([error_counts(i["prediction"], i["target"]) for i in test])

    grid = list(itertools.product(
        [float(w) for w in args.weights.split(",")],
        [float(b) for b in args.bonuses.split(",")],
    ))
    jobs = [(val, w, b, *common, True, args.lm, delete_key) for w, b in grid]
    jobs.append((val, 0.0, 0.0, *common, False, None, delete_key))  # beam, no LM
    with Pool(args.workers) as pool:
        val_results = pool.map(decode_items, jobs)
    for r in val_results:
        print(f"val  lm={r['lm']!s:5} w={r['lm_weight']:<4} bonus={r['insertion_bonus']:<4} CER={r['CER']:.2f}")

    best = min((r for r in val_results if r["lm"]), key=lambda r: r["CER"])
    with Pool(2) as pool:
        test_lm, test_nolm = pool.map(decode_items, [
            (test, best["lm_weight"], best["insertion_bonus"], *common, True, args.lm, delete_key),
            (test, 0.0, 0.0, *common, False, None, delete_key),
        ])

    summary = {
        "greedy": {"valfull_CER": greedy_val, "test_CER": greedy_test},
        "beam_no_lm": {"valfull_CER": next(r for r in val_results if not r["lm"])["CER"],
                       "test_CER": test_nolm["CER"]},
        "beam_lm": {"lm_weight": best["lm_weight"], "insertion_bonus": best["insertion_bonus"],
                    "valfull_CER": best["CER"], "test_CER": test_lm["CER"],
                    "test_counts": test_lm["counts"]},
        "val_grid": [{k: r[k] for k in ("lm", "lm_weight", "insertion_bonus", "CER")}
                     for r in val_results],
        "test_prediction_lm": test_lm["predictions"],
        "settings": {"beam": args.beam, "token_min_logp": args.token_min_logp,
                     "lm": str(args.lm), "delete_refund": delete_key is not None},
    }
    out_name = f"lm_decoding{'_' + args.tag if args.tag else ''}.json"
    (args.run_dir / out_name).write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in summary.items() if k in ("greedy", "beam_no_lm")}, indent=1))
    print("beam+LM:", {k: summary["beam_lm"][k] for k in ("lm_weight", "insertion_bonus", "valfull_CER", "test_CER")})


if __name__ == "__main__":
    main()
