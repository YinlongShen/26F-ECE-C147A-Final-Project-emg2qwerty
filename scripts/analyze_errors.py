#!/usr/bin/env python3
"""Error analysis of decoded test sessions.

For each system (a run's greedy output, or an LM decoding of it):
  * S/D/I breakdown and CER with a 95% bootstrap CI over prompts (the test
    session is split at Enter keys of the reference, so each prompt is one
    resampling unit);
  * substitutions split by keyboard geometry (adjacent key, same finger, same
    hand, other hand) and errors that involve backspace;
  * error rate inside typo-correction episodes of the reference (the typed
    keys that get deleted, plus the backspaces) versus elsewhere.
With two or more systems, also a paired bootstrap CI of each CER difference
against the first system.

Usage: python scripts/analyze_errors.py SYSTEM [SYSTEM ...] [--split test]
  SYSTEM = <run_dir>               greedy output saved by the run
         | <run_dir>:<lm tag>      prediction in <run_dir>/lm_decoding_<tag>.json
"""
from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path

import Levenshtein

from emg2qwerty.charset import charset

CS = charset()
BS = CS.key_to_char("Key.backspace")
ENTER = CS.key_to_char("Key.enter")
QWERTY = ["`1234567890-=", "qwertyuiop[]\\", "asdfghjkl;'", "zxcvbnm,./"]
# Touch-typing finger of each key: (hand, finger), fingers 1=index .. 4=pinky.
FINGER = {}
for row in QWERTY:
    for col, c in enumerate(row):
        idx = col if row is not QWERTY[0] else col - 1
        if idx <= 0:
            FINGER[c] = ("L", 4)
        elif idx == 1:
            FINGER[c] = ("L", 3)
        elif idx == 2:
            FINGER[c] = ("L", 2)
        elif idx in (3, 4):
            FINGER[c] = ("L", 1)
        elif idx in (5, 6):
            FINGER[c] = ("R", 1)
        elif idx == 7:
            FINGER[c] = ("R", 2)
        elif idx == 8:
            FINGER[c] = ("R", 3)
        else:
            FINGER[c] = ("R", 4)
FINGER.update({" ": ("T", 0), BS: ("R", 4), ENTER: ("R", 4)})


def neighbours() -> dict[str, set[str]]:
    pos = {c: (r, i) for r, row in enumerate(QWERTY) for i, c in enumerate(row)}
    nb: dict[str, set[str]] = collections.defaultdict(set)
    for c, (r, i) in pos.items():
        for rr, ii in [(r, i - 1), (r, i + 1), (r - 1, i), (r - 1, i + 1), (r + 1, i - 1), (r + 1, i)]:
            if 0 <= rr < 4 and 0 <= ii < len(QWERTY[rr]):
                nb[c].add(QWERTY[rr][ii])
    nb["="].add(BS)
    nb[BS].update({"=", "\\"})
    nb["\\"].add(ENTER)
    nb["'"].add(ENTER)
    nb[ENTER].update({"\\", "'"})
    return nb


NB = neighbours()


def substitution_class(target: str, pred: str) -> str:
    if BS in (target, pred):
        return "backspace"
    if pred in NB.get(target.lower(), set()):
        return "adjacent"
    ft, fp = FINGER.get(target.lower()), FINGER.get(pred.lower())
    if ft is None or fp is None:
        return "other"
    if ft == fp:
        return "same_finger"
    if ft[0] == fp[0]:
        return "same_hand"
    return "other_hand"


def correction_mask(target: str) -> list[bool]:
    """True for reference keys that belong to a typo-correction episode: keys
    later removed by backspace, and the backspaces themselves."""
    mask = [False] * len(target)
    stack: list[int] = []
    for i, ch in enumerate(target):
        if ch == BS:
            mask[i] = True
            if stack:
                mask[stack.pop()] = True
        elif ch == ENTER:
            stack.clear()
        else:
            stack.append(i)
    return mask


def load_system(spec: str, split: str) -> tuple[str, list[str], list[str]]:
    run, _, tag = spec.partition(":")
    out = json.loads((Path(run) / f"{split}_outputs" / "decodings.json").read_text())
    targets = [o["target"] for o in out]
    if tag:
        lm = json.loads((Path(run) / f"lm_decoding_{tag}.json").read_text())
        key = "test_prediction_lm"
        assert split == "test", "LM predictions are stored for the test split only"
        preds = lm[key]
    else:
        preds = [o["prediction"] for o in out]
    return spec, preds, targets


def per_prompt_errors(pred: str, target: str) -> tuple[list[dict], dict]:
    """Attribute every edit operation to the reference prompt it falls into."""
    bounds = [i for i, c in enumerate(target) if c == ENTER]
    starts = [0] + [b + 1 for b in bounds]
    n_prompts = len(starts) if starts[-1] < len(target) else len(starts) - 1
    starts = starts[:n_prompts]

    def prompt_of(pos: int) -> int:
        lo, hi = 0, n_prompts - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if starts[mid] <= min(pos, len(target) - 1):
                lo = mid
            else:
                hi = mid - 1
        return lo

    prompts = [collections.Counter() for _ in range(n_prompts)]
    for k in range(n_prompts):
        end = starts[k + 1] if k + 1 < n_prompts else len(target)
        prompts[k]["N"] = end - starts[k]
    mask = correction_mask(target)
    detail = collections.Counter()
    for op, sp, dp in Levenshtein.editops(pred, target):
        k = prompt_of(dp)
        kind = {"insert": "D", "delete": "I", "replace": "S"}[op]  # w.r.t. the model output
        prompts[k][kind] += 1
        in_corr = dp < len(target) and mask[dp]
        detail[f"{'corr' if in_corr else 'normal'}_errors"] += 1
        if kind == "S":
            detail[f"S_{substitution_class(target[dp], pred[sp])}"] += 1
        missed_bs = kind in ("D", "S") and target[dp] == BS
        extra_bs = kind in ("I", "S") and pred[sp] == BS
        if missed_bs or extra_bs:
            detail["errors_involving_backspace"] += 1
    detail["corr_keys"] = sum(mask)
    detail["normal_keys"] = len(target) - sum(mask)
    return [dict(p) for p in prompts], dict(detail)


def cer_of(prompts: list[dict]) -> float:
    e = sum(p.get("S", 0) + p.get("D", 0) + p.get("I", 0) for p in prompts)
    return 100.0 * e / max(1, sum(p["N"] for p in prompts))


def bootstrap(per_system: list[list[dict]], n: int = 10000, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    m = len(per_system[0])
    samples = [[] for _ in per_system]
    for _ in range(n):
        idx = [rng.randrange(m) for _ in range(m)]
        for s, prompts in enumerate(per_system):
            samples[s].append(cer_of([prompts[i] for i in idx]))
    out = []
    for s in range(len(per_system)):
        xs = sorted(samples[s])
        diff = sorted(a - b for a, b in zip(samples[s], samples[0]))
        out.append({"ci95": (xs[int(0.025 * n)], xs[int(0.975 * n)]),
                    "diff_vs_first_ci95": (diff[int(0.025 * n)], diff[int(0.975 * n)]),
                    "p_not_better_than_first": sum(d >= 0 for d in diff) / n})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("systems", nargs="+")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    results, per_system = [], []
    for spec in args.systems:
        name, preds, targets = load_system(spec, args.split)
        prompts, detail = [], collections.Counter()
        for pred, target in zip(preds, targets):
            p, d = per_prompt_errors(pred, target)
            prompts += p
            detail.update(d)
        per_system.append(prompts)
        totals = {k: sum(p.get(k, 0) for p in prompts) for k in ("S", "D", "I", "N")}
        results.append({"system": name, "CER": cer_of(prompts), **totals, **detail,
                        "corr_region_err_per_key": detail["corr_errors"] / max(1, detail["corr_keys"]),
                        "normal_region_err_per_key": detail["normal_errors"] / max(1, detail["normal_keys"])})
    for r, b in zip(results, bootstrap(per_system)):
        r.update(b)

    for r in results:
        print(f"{r['system']}: CER {r['CER']:.2f} [{r['ci95'][0]:.2f}, {r['ci95'][1]:.2f}]  "
              f"S {r['S']} D {r['D']} I {r['I']} / N {r['N']}  "
              f"corr-region {100 * r['corr_region_err_per_key']:.1f}% vs normal {100 * r['normal_region_err_per_key']:.1f}%")
        subs = {k[2:]: v for k, v in r.items() if k.startswith("S_")}
        print(f"   substitutions by geometry: {subs}; errors involving backspace: {r.get('errors_involving_backspace', 0)}")
        if r is not results[0]:
            lo, hi = r["diff_vs_first_ci95"]
            print(f"   diff vs first: [{lo:+.2f}, {hi:+.2f}]  P(not better) = {r['p_not_better_than_first']:.4f}")
    if args.out:
        args.out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
