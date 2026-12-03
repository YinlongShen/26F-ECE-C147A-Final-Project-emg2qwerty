#!/usr/bin/env python3
"""Typing-behaviour statistics of the subject: how often backspace is used, how
many typos remain uncorrected, and which special keys occur. Computed per split
(train sessions only are used to fit the typing-aware LM).

Usage: python scripts/typing_stats.py [--split train|val|test|all]
"""
from __future__ import annotations

import argparse
import collections
from pathlib import Path

import Levenshtein
import yaml

from emg2qwerty.charset import charset
from emg2qwerty.data import EMGSessionData, LabelData

REPO = Path(__file__).resolve().parents[1]
CS = charset()
BACKSPACE = CS.key_to_char("Key.backspace")


def session_paths(split: str) -> list[Path]:
    cfg = yaml.safe_load((REPO / "config/user/single_user.yaml").read_text())["dataset"]
    splits = ["train", "val", "test"] if split == "all" else [split]
    return [REPO / "data" / f"{s['session']}.hdf5" for sp in splits for s in cfg[sp]]


def apply_backspaces(text: str) -> str:
    out: list[str] = []
    for ch in text:
        if ch == BACKSPACE:
            if out:
                out.pop()
        else:
            out.append(ch)
    return "".join(out)


def prompt_pairs(path: Path):
    """Yield (prompt text, typed keystroke string) for every text prompt."""
    session = EMGSessionData(path)
    for prompt in session.prompts:
        payload = prompt.get("payload")
        if not payload or "text" not in payload:
            continue
        typed = LabelData.from_keystrokes(
            session.keystrokes, start_t=prompt["start"], end_t=prompt["end"]
        ).text
        yield CS.clean_str(payload["text"]), typed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train", choices=["train", "val", "test", "all"])
    args = ap.parse_args()

    tot: collections.Counter = collections.Counter()
    special: collections.Counter = collections.Counter()
    run_lengths: collections.Counter = collections.Counter()
    for path in session_paths(args.split):
        for target, typed in prompt_pairs(path):
            tot["prompts"] += 1
            tot["typed_keys"] += len(typed)
            tot["backspaces"] += typed.count(BACKSPACE)
            tot["prompts_with_backspace"] += BACKSPACE in typed
            tot["target_chars"] += len(target)
            tot["uncorrected_edits"] += Levenshtein.distance(apply_backspaces(typed), target)
            tot["typed_vs_target_edits"] += Levenshtein.distance(typed, target)
            run = 0
            for ch in typed + "\0":
                if ch == BACKSPACE:
                    run += 1
                elif run:
                    run_lengths[run] += 1
                    run = 0
            for ch in typed:
                if not ch.isalnum() and ch not in " .,":
                    special[ch] += 1

    print(f"split={args.split}: {dict(tot)}")
    print(f"backspace share of keystrokes: {100 * tot['backspaces'] / tot['typed_keys']:.2f}%")
    print(f"prompts containing a correction: {100 * tot['prompts_with_backspace'] / tot['prompts']:.1f}%")
    print(f"uncorrected error rate (after applying backspaces): "
          f"{100 * tot['uncorrected_edits'] / tot['target_chars']:.2f}%")
    print(f"keystroke stream vs prompt text edit rate: "
          f"{100 * tot['typed_vs_target_edits'] / tot['target_chars']:.2f}%")
    print("backspace run lengths:", sorted(run_lengths.items())[:10])
    print("special keys:", special.most_common(12))


if __name__ == "__main__":
    main()
