#!/usr/bin/env python3
"""Build character-level LM corpora in the *keystroke* domain for CTC decoding.

The provided 6-gram LM (scripts/lm/build_char_lm.sh) only models lower-case
letters inside words: spaces, punctuation and backspace are out of vocabulary.
The reference sequences of emg2qwerty, however, are raw keystroke streams in
which ~8% of the tokens belong to "typo -> keep typing -> notice -> backspace
-> retype" episodes. This script

1. fits a small typing-error model on the TRAINING sessions only
   (episode rate, typo confusions, how many keys are typed before the typo is
   noticed, over-deletion), and writes it to <out>/typing_error_model.json;
2. turns WikiText-103 (raw) into prompt-like units (lower case, 3-5 words;
   half Wikipedia phrases, half random word lists, like the emg2qwerty
   prompts), as keystroke tokens named exactly like `CharacterSet` keys
   ("a", "Key.space", "Key.backspace", ...);
3. writes two corpora: clean.txt (no typing errors) and typing.txt (errors
   injected with the fitted model). Enter is left out on purpose: each line is
   one prompt, so the LM's sentence end plays the role of Enter (the decoder
   treats out-of-vocabulary keys as an end of sentence).

Usage (lab): python scripts/lm/build_typing_corpus.py \
    --wikitext ~/ece147a/corpora/wikitext-103-raw/wiki.train.raw --out ~/ece147a/lm
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from typing_stats import BACKSPACE, CS, prompt_pairs, session_paths  # noqa: E402

ENTER = CS.key_to_char("Key.enter")
ALLOWED = set(CS.allowed_chars) - {BACKSPACE, ENTER, CS.key_to_char("Key.shift")}
QWERTY = ["`1234567890-=", "qwertyuiop[]\\", "asdfghjkl;'", "zxcvbnm,./"]


def keyboard_neighbours() -> dict[str, list[str]]:
    pos = {c: (r, i) for r, row in enumerate(QWERTY) for i, c in enumerate(row)}
    nb: dict[str, list[str]] = {}
    for c, (r, i) in pos.items():
        cand = [(r, i - 1), (r, i + 1), (r - 1, i), (r - 1, i + 1), (r + 1, i - 1), (r + 1, i)]
        nb[c] = [QWERTY[rr][ii] for rr, ii in cand if 0 <= rr < 4 and 0 <= ii < len(QWERTY[rr])]
    nb[" "] = list("cvbnm")
    return nb


# ---------------------------------------------------------------------------
# 1. Typing-error model from the training sessions
# ---------------------------------------------------------------------------


def fit_error_model() -> dict:
    episodes, confusions = [], collections.Counter()
    k_hist, extra_hist, n_target = collections.Counter(), collections.Counter(), 0
    for path in session_paths("train"):
        for target, typed in prompt_pairs(path):
            target = target.rstrip(ENTER)
            typed = typed.rstrip(ENTER)
            n_target += len(target)
            buf: list[str] = []
            j = 0
            while j < len(typed):
                if typed[j] != BACKSPACE:
                    buf.append(typed[j])
                    j += 1
                    continue
                b = 0
                while j < len(typed) and typed[j] == BACKSPACE:
                    b += 1
                    j += 1
                L = len(buf)
                i = next((x for x in range(L) if x >= len(target) or buf[x] != target[x]), L)
                if i < L:  # an error is in the buffer: deleting back to it is a correction
                    intended = target[i] if i < len(target) else None
                    if intended is not None:
                        confusions[(intended, buf[i])] += 1
                    k = L - i - 1
                    extra = max(0, b - (L - i))
                    k_hist[min(k, 12)] += 1
                    extra_hist[min(extra, 6)] += 1
                    episodes.append({"b": b, "k": k, "extra": extra})
                else:  # only correct keys deleted ("false alarm"): model as identity typo
                    if L > 0:
                        confusions[(buf[L - b] if b <= L else buf[0],) * 2] += 1
                    k_hist[max(0, b - 1)] += 1
                    extra_hist[0] += 1
                    episodes.append({"b": b, "k": max(0, b - 1), "extra": 0})
                del buf[max(0, L - b):]
    total_conf = sum(confusions.values())
    model = {
        "episode_rate_per_char": len(episodes) / n_target,
        "n_episodes": len(episodes),
        "n_target_chars": n_target,
        "k_hist": {str(k): v for k, v in sorted(k_hist.items())},
        "extra_delete_hist": {str(k): v for k, v in sorted(extra_hist.items())},
        "neighbour_share": sum(v for (a, t), v in confusions.items()
                               if t in keyboard_neighbours().get(a, [])) / max(1, total_conf),
        "identity_share": sum(v for (a, t), v in confusions.items() if a == t) / max(1, total_conf),
        "confusions": {f"{a}\t{t}": v for (a, t), v in confusions.most_common()},
    }
    return model


class TypoSampler:
    """Samples typed keys given the intended key: empirical confusions mixed
    with a keyboard-neighbour prior (add-alpha smoothing)."""

    def __init__(self, model: dict, rng: random.Random, alpha: float = 1.0) -> None:
        self.rng = rng
        self.nb = keyboard_neighbours()
        counts: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
        for key, v in model["confusions"].items():
            a, t = key.split("\t")
            counts[a][t] += v
        self.table: dict[str, tuple[list[str], list[float]]] = {}
        for a in ALLOWED:
            c = collections.Counter({t: alpha for t in self.nb.get(a, [])})
            c.update(counts.get(a, {}))
            if not c:
                c[a] = 1.0
            keys = [k for k in c if k in ALLOWED]
            self.table[a] = (keys, [float(c[k]) for k in keys])
        self.k_vals, self.k_w = self._hist(model["k_hist"])
        self.x_vals, self.x_w = self._hist(model["extra_delete_hist"])

    @staticmethod
    def _hist(h: dict) -> tuple[list[int], list[float]]:
        return [int(k) for k in h], [float(v) for v in h.values()]

    def typo(self, intended: str) -> str:
        keys, w = self.table.get(intended, ([intended], [1.0]))
        return self.rng.choices(keys, w)[0]

    def k(self) -> int:
        return self.rng.choices(self.k_vals, self.k_w)[0]

    def extra(self) -> int:
        return self.rng.choices(self.x_vals, self.x_w)[0]


def inject_errors(s: str, rate: float, sampler: TypoSampler, rng: random.Random) -> list[str]:
    """Simulate typing `s`: at each intended key, with probability `rate`
    a typo is typed, k more correct keys follow, then 1+k(+extra) backspaces,
    then the over-deleted keys and the intended key are retyped."""
    out: list[str] = []
    for i, ch in enumerate(s):
        if rng.random() < rate:
            k = min(sampler.k(), len(s) - i - 1)
            extra = min(sampler.extra(), i)
            out.append(sampler.typo(ch))
            out.extend(s[i + 1 : i + 1 + k])
            out.extend([BACKSPACE] * (1 + k + extra))
            out.extend(s[i - extra : i])
        out.append(ch)
    return out


# ---------------------------------------------------------------------------
# 2. Prompt-like units from WikiText-103 raw
# ---------------------------------------------------------------------------

DETOK = [(" @-@ ", "-"), (" @,@ ", ","), (" @.@ ", "."), (" ( ", " ("), (" )", ")"),
         (" ,", ","), (" .", "."), (" ;", ";"), (" :", ":"), (" !", "!"), (" ?", "?"),
         (" 's", "'s"), (" 't", "'t"), (" n't", "n't"), (" 're", "'re"), (" 'll", "'ll"),
         (" 've", "'ve"), (" 'd", "'d"), (" 'm", "'m"), (' " ', ' "')]


def clean_line(line: str) -> str | None:
    line = line.strip()
    if not line or line.startswith("="):
        return None
    for a, b in DETOK:
        line = line.replace(a, b)
    line = line.lower()
    line = "".join(c for c in line if c in ALLOWED)
    line = re.sub(r"\s+", " ", line).strip()
    return line or None


def units_from_wikitext(
    path: Path, n_units: int, rng: random.Random, max_paragraphs: int = 150_000
) -> list[str]:
    sentences, vocab = [], collections.Counter()
    with open(path, encoding="utf-8") as f:
        for raw in f:
            line = clean_line(raw)
            if line is None:
                continue
            words = line.split(" ")
            sentences.append(words)
            vocab.update(w for w in words if w.isalpha() and len(w) > 1)
            if len(sentences) >= max_paragraphs:
                break
    words, freqs = zip(*vocab.most_common(50000))
    cum, total = [], 0
    for f_ in freqs:
        total += f_
        cum.append(total)
    units = []
    while len(units) < n_units:
        n = rng.randint(3, 5)
        if rng.random() < 0.5:  # Wikipedia phrase
            sent = sentences[rng.randrange(len(sentences))]
            if len(sent) < n:
                continue
            start = rng.randrange(len(sent) - n + 1)
            units.append(" ".join(sent[start : start + n]))
        else:  # random word list, frequency-weighted
            units.append(" ".join(rng.choices(words, cum_weights=cum, k=n)))
    return units


def to_tokens(chars: list[str] | str) -> str:
    return " ".join(CS.unicode_to_key(ord(c)) if c in (" ", BACKSPACE) else c for c in chars)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wikitext", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--units", type=int, default=2_000_000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    model = fit_error_model()
    (args.out / "typing_error_model.json").write_text(json.dumps(model, indent=1, ensure_ascii=False))
    print(f"error model: episode rate {model['episode_rate_per_char']:.4f}/char over "
          f"{model['n_episodes']} episodes; neighbour share {model['neighbour_share']:.2f}; "
          f"identity share {model['identity_share']:.2f}; k {model['k_hist']}; "
          f"extra {model['extra_delete_hist']}")

    units = units_from_wikitext(args.wikitext, args.units, rng)
    sampler = TypoSampler(model, rng)
    rate = model["episode_rate_per_char"]
    n_tok = collections.Counter()
    with open(args.out / "clean.txt", "w") as clean, open(args.out / "typing.txt", "w") as typing:
        for u in units:
            clean.write(to_tokens(u) + "\n")
            noisy = inject_errors(u, rate, sampler, rng)
            typing.write(to_tokens(noisy) + "\n")
            n_tok["clean"] += len(u)
            n_tok["typing"] += len(noisy)
            n_tok["backspace"] += noisy.count(BACKSPACE)
    print(f"{len(units)} units; tokens {dict(n_tok)}; backspace share "
          f"{100 * n_tok['backspace'] / n_tok['typing']:.2f}%")
    for name in ("clean.txt", "typing.txt"):
        with open(args.out / name) as f:
            print(name, "sample:", [next(f).strip() for _ in range(2)])


if __name__ == "__main__":
    main()
