#!/usr/bin/env python3
"""Table of the LM decoding results written by scripts/decode_lm.py: greedy,
beam search without LM, and beam search with the LM, per run.

Validation only unless --show-test is given (see scripts/collect_results.py).

Usage: python scripts/collect_lm.py [LOG_ROOT] [--tag main] [--show-test]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", default="logs", type=Path)
    ap.add_argument("--tag", default="main")
    ap.add_argument("--show-test", action="store_true")
    args = ap.parse_args()

    keys = ["valfull_CER"] + (["test_CER"] if args.show_test else [])
    head = f"{'run':44s} " + " ".join(f"{'greedy':>7s} {'beam':>7s} {'beam+LM':>7s}" for _ in keys) + "   w  bonus"
    print(" " * 45 + " ".join(f"{k:^23s}" for k in keys))
    print(head)
    for path in sorted(args.root.glob(f"**/lm_decoding_{args.tag}.json")):
        d = json.loads(path.read_text())
        cols = " ".join(
            f"{d['greedy'][k]:7.2f} {d['beam_no_lm'][k]:7.2f} {d['beam_lm'][k]:7.2f}" for k in keys)
        name = str(path.parent.relative_to(args.root))
        print(f"{name:44s} {cols}   {d['beam_lm']['lm_weight']:<3} {d['beam_lm']['insertion_bonus']}")


if __name__ == "__main__":
    main()
