#!/usr/bin/env python3
"""Could the character LM (trained on WikiText-103) have seen the test prompts?

The emg2qwerty prompts are mostly random sequences of common words. This checks,
for the test / val / train prompts, after normalization (lowercase, letters and
digits only, contractions joined):

  * how many whole prompts occur verbatim in WikiText-103 (train split),
  * how many prompt words occur in it at all, and
  * how often adjacent word pairs of the test prompts occur in it, compared with
    pairs of the same words in random order: if the prompts are random word
    sequences, the two rates match, and the LM can only help within words.

Usage (lab machine, repo root):
    python scripts/lm_overlap.py [--corpus ~/ece147a/corpora/wikitext-103-raw/wiki.train.raw]
"""
from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from typing_stats import prompt_pairs, session_paths  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def normalize(text: str) -> str:
    text = text.lower().replace("⏎", " ").replace(" '", "'").replace("'", "")
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text).split())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", type=Path,
                    default=Path.home() / "ece147a/corpora/wikitext-103-raw/wiki.train.raw")
    ap.add_argument("--out", type=Path, default=REPO / "logs/analysis/lm_overlap.json")
    args = ap.parse_args()

    prompts = {split: sorted({normalize(t) for p in session_paths(split) for t, _ in prompt_pairs(p)})
               for split in ("test", "val", "train")}
    rng = random.Random(0)
    test_words = [w for p in prompts["test"] for w in p.split()]
    adjacent = sorted({" ".join(p.split()[i:i + 2])
                       for p in prompts["test"] for i in range(len(p.split()) - 1)})
    shuffled = sorted({f"{a} {b}" for a, b in (rng.sample(test_words, 2) for _ in range(len(adjacent)))})
    groups = {f"{split}_prompts_verbatim": items for split, items in prompts.items()}
    groups.update({"test_words": sorted(set(test_words)), "test_adjacent_pairs": adjacent,
                   "test_random_pairs": shuffled})

    found: dict[str, Counter] = {}
    with tempfile.TemporaryDirectory() as tmp:
        norm = Path(tmp) / "corpus.txt"
        with open(args.corpus, encoding="utf-8") as src, open(norm, "w") as dst:
            for line in src:
                line = normalize(line)
                if line:
                    dst.write(line + "\n")
        # One grep per group: within a group -o can still let one match hide an
        # overlapping one at the same spot, but groups do not shadow each other.
        for name, items in groups.items():
            pat = Path(tmp) / "patterns.txt"
            pat.write_text("\n".join(items) + "\n")
            out = subprocess.run(["grep", "-o", "-w", "-F", "-f", str(pat), str(norm)],
                                 capture_output=True, text=True).stdout
            found[name] = Counter(out.splitlines())

    report = {}
    for name, items in groups.items():
        k = sum(found[name][i] > 0 for i in items)
        entry = {"found": k, "total": len(items), "rate": round(k / len(items), 3)}
        if name.endswith("verbatim"):
            entry["examples"] = [i for i in items if found[name][i]][:10]
        report[name] = entry
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    for name, e in report.items():
        print(f"{name:28s} {e['found']:5d} / {e['total']:<5d} ({100 * e['rate']:.1f}%)"
              + (f"  e.g. {e['examples'][:3]}" if e.get("examples") else ""))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
