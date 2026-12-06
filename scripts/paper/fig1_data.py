#!/usr/bin/env python3
"""Data for Figure 1: one real 4 s segment of the test session.

Searches the test session for a short stretch of typing that contains an
error-correction episode (a mistyped key and the backspace that removes it) in
which the final system's LM decoding breaks the episode while fixing an
ordinary typo that greedy decoding made. Everything comes from saved outputs:
the target keystrokes and their press times, the greedy and LM predictions of
the final system (aligned to the target with Levenshtein opcodes), and the raw
EMG of the window, turned into a per-electrode log-power strip.

Writes logs/analysis/fig1_segment.json.

Usage (lab machine, repo root): python scripts/paper/fig1_data.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import Levenshtein
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
from analyze_errors import correction_mask  # noqa: E402
from typing_stats import session_paths  # noqa: E402

from emg2qwerty.data import EMGSessionData  # noqa: E402
from emg2qwerty.modules import BatchLogSpectrogram  # noqa: E402

FINAL = REPO / "logs/ensemble/conformer3_logprob"
WINDOW_S = 4.0
MAX_SPAN_S = 3.4  # keys of the segment fit in the window with margins


def align(pred: str, target: str) -> tuple[list[str], dict[int, str], dict[int, str]]:
    """Per target index: 'ok', 'sub' or 'del' (model view); the substituted character;
    characters the model inserted before a target index."""
    status = ["ok"] * len(target)
    subs: dict[int, str] = {}
    ins: dict[int, str] = {}
    for op, i1, i2, j1, j2 in Levenshtein.opcodes(pred, target):
        if op == "replace":
            n = min(i2 - i1, j2 - j1)
            for k in range(n):
                status[j1 + k] = "sub"
                subs[j1 + k] = pred[i1 + k]
            for k in range(j1 + n, j2):
                status[k] = "del"
            if i2 - i1 > n:
                ins[j1 + n] = ins.get(j1 + n, "") + pred[i1 + n:i2]
        elif op == "delete":  # in the prediction only: a model insertion
            ins[j1] = ins.get(j1, "") + pred[i1:i2]
        elif op == "insert":  # in the target only: a model deletion
            for k in range(j1, j2):
                status[k] = "del"
    return status, subs, ins


def main() -> None:
    path = session_paths("test")[0]
    session = EMGSessionData(path)
    stamps = session.timestamps
    label = session.ground_truth(stamps[0], stamps[-1])
    target, key_t = label.text, np.asarray(label.timestamps)
    outputs = json.loads((FINAL / "test_outputs/decodings.json").read_text())[0]
    assert outputs["target"] == target, "target string does not match the saved decodings"
    greedy = outputs["prediction"]
    lm = json.loads((FINAL / "lm_decoding_main.json").read_text())["test_prediction_lm"][0]
    st_g, sub_g, ins_g = align(greedy, target)
    st_l, sub_l, ins_l = align(lm, target)
    corr = correction_mask(target)

    best = None
    for s in range(len(target)):
        if s and target[s - 1] not in " ⏎":  # start at a word boundary
            continue
        e = s
        while e < len(target) and key_t[e] - key_t[s] <= MAX_SPAN_S:
            e += 1
        idx = range(s, e)
        fixed = [k for k in idx if not corr[k] and st_g[k] != "ok" and st_l[k] == "ok"]
        broken = [k for k in idx if corr[k] and st_g[k] == "ok" and st_l[k] != "ok"]
        if not fixed or not broken:
            continue
        other_lm = sum(st_l[k] != "ok" for k in idx if not corr[k]) + sum(len(ins_l.get(k, "")) for k in idx)
        other_g = sum(st_g[k] != "ok" for k in idx if k not in fixed) + sum(len(ins_g.get(k, "")) for k in idx)
        score = (other_lm, other_g, abs((e - s) - 22))
        if best is None or score < best[0]:
            best = (score, s, e, fixed, broken)
    assert best is not None, "no segment with both a fixed typo and a broken correction episode"
    _, s, e, fixed, broken = best

    t0 = key_t[s] - 0.25
    t1 = t0 + WINDOW_S
    a, b = np.searchsorted(stamps, [t0, t1])
    window = session[a:b]
    x = torch.as_tensor(np.stack([window["emg_left"], window["emg_right"]], axis=1)).float()  # (T, 2, 16)
    frames, _ = BatchLogSpectrogram(64, 16)(x[:, None], torch.tensor([len(x)], dtype=torch.int32))
    power = frames[:, 0].reshape(frames.shape[0], 32, 33)[:, :, 1:17].mean(-1).numpy()  # 31-500 Hz
    power = (power - power.mean(0)) / (power.std(0) + 1e-6)  # z-score per electrode

    keys = [{"t": float(key_t[k] - t0), "char": target[k], "index": k}
            for k in range(len(target)) if t0 <= key_t[k] <= t1]
    rows = {"target": target[s:e], "corr": [bool(corr[k]) for k in range(s, e)],
            "greedy": {"status": st_g[s:e], "subs": {str(k - s): v for k, v in sub_g.items() if s <= k < e},
                       "ins": {str(k - s): v for k, v in ins_g.items() if s <= k <= e}},
            "lm": {"status": st_l[s:e], "subs": {str(k - s): v for k, v in sub_l.items() if s <= k < e},
                   "ins": {str(k - s): v for k, v in ins_l.items() if s <= k <= e}},
            "fixed": [k - s for k in fixed], "broken": [k - s for k in broken]}
    out = {"session": path.name, "t0_unix": float(t0), "window_s": WINDOW_S,
           "frame_rate_hz": 125.0, "power_z": power.T.round(3).tolist(), "keys": keys, "rows": rows,
           "segment_index": [s, e],
           "greedy_text": greedy[:0], "note": "power_z: electrodes (left 1-16, right 1-16) x frames"}
    dest = REPO / "logs/analysis/fig1_segment.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out))
    print("segment", s, e, repr(target[s:e]))
    print("greedy status", "".join({"ok": ".", "sub": "S", "del": "D"}[x] for x in st_g[s:e]), "ins", rows["greedy"]["ins"])
    print("lm     status", "".join({"ok": ".", "sub": "S", "del": "D"}[x] for x in st_l[s:e]), "ins", rows["lm"]["ins"])
    print("corr          ", "".join("c" if c else "." for c in rows["corr"]))
    print("fixed", rows["fixed"], "broken", rows["broken"], "keys in window", len(keys))


if __name__ == "__main__":
    main()
