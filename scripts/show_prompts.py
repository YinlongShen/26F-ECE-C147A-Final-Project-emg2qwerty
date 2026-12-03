#!/usr/bin/env python3
"""Print a sample of prompt texts and the typed keystroke streams (train split)."""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from typing_stats import prompt_pairs, session_paths  # noqa: E402

pairs = [pair for path in session_paths("train") for pair in prompt_pairs(path)]
rng = random.Random(0)
for target, typed in rng.sample(pairs, 14):
    print("PROMPT:", target)
    print("TYPED :", typed)
upper = sum(c.isupper() for t, _ in pairs for c in t)
chars = sum(len(t) for t, _ in pairs)
print(f"{len(pairs)} prompts, {len(set(t for t, _ in pairs))} distinct; uppercase share {100 * upper / chars:.2f}%")
