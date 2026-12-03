#!/usr/bin/env python3
"""How often is a training window infeasible for CTC at each frame rate?

CTC needs at least ``len(labels) + (number of adjacent equal labels)`` output
frames, because a blank must separate repeated keys. The module's CTC loss uses
``zero_infinity=True``, so an infeasible window silently contributes zero loss.
This counts such windows over the training sessions for the frame rates of E3
(spectrogram hop 8/16/32/64 at 2 kHz = 250/125/62.5/31.25 Hz), for

  * encoders that keep the frame rate and trim the context frames before the
    loss (BiLSTM and the other non-shrinking encoders), and
  * the TDS encoder, whose valid convolutions consume the context instead,

using the same window grid as training (4 s windows, 1800/200 samples of
context) without the random jitter. It also reports how full the windows are
(required frames / available frames).

Usage (lab machine, repo root): python scripts/ctc_feasibility.py [--out logs/analysis/ctc_feasibility.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from emg2qwerty.data import EMGSessionData

REPO = Path(__file__).resolve().parents[1]
WINDOW, PAD_LEFT, PAD_RIGHT, N_FFT = 8000, 1800, 200, 64
HOPS = (8, 16, 32, 64)


def frames(samples: int, hop: int) -> int:
    return (samples - N_FFT) // hop + 1


def emission_frames(samples: int, hop: int) -> dict[str, int]:
    """Output frames for a raw window of ``samples``, as scripts/make_jobs.py
    scales the context and the TDS kernel with the hop."""
    scale = 16 / hop
    total = frames(samples, hop)
    trim = round(112 * scale) + round(12 * scale)
    tds_shrink = 4 * (max(2, round(31 * scale) + 1) - 1)  # 4 blocks of valid convs
    return {"trim": total - trim, "tds": total - tds_shrink}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default="single_user")
    ap.add_argument("--out", type=Path, default=REPO / "logs/analysis/ctc_feasibility.json")
    args = ap.parse_args()

    cfg = yaml.safe_load((REPO / f"config/user/{args.user}.yaml").read_text())
    sessions = [s["session"] for s in cfg["dataset"]["train"]]

    need, raw_len = [], []  # per window: required frames, raw samples incl. context
    n_keys, n_repeats = 0, 0
    for name in sessions:
        path = next((REPO / "data").glob(f"*{name}*.hdf5"))
        with EMGSessionData(path) as session:
            timestamps = session.timestamps
            for offset in range(0, len(session) - WINDOW + 1, WINDOW):
                start = max(offset - PAD_LEFT, 0)
                end = min(offset + WINDOW + PAD_RIGHT, len(session))
                labels = np.asarray(
                    session.ground_truth(timestamps[offset], timestamps[offset + WINDOW - 1]).labels
                )
                repeats = int((labels[1:] == labels[:-1]).sum()) if len(labels) > 1 else 0
                need.append(len(labels) + repeats)
                raw_len.append(end - start)
                n_keys += len(labels)
                n_repeats += repeats
    need_a, raw_a = np.asarray(need), np.asarray(raw_len)

    report = {
        "sessions": len(sessions), "windows": len(need), "keys": n_keys,
        "adjacent_repeats": n_repeats,
        "keys_per_window": {"mean": float(np.mean(need_a)), "p99": float(np.percentile(need_a, 99)),
                            "max": int(need_a.max())},
        "by_hop": {},
    }
    print(f"{len(need)} windows, {n_keys} keys, {n_repeats} adjacent repeats; "
          f"required frames per window: mean {need_a.mean():.1f}, max {need_a.max()}")
    print(f"{'hop':>4} {'Hz':>7} {'encoder':>8} {'frames':>7} {'infeasible':>10} {'max fill':>9} {'p99 fill':>9}")
    for hop in HOPS:
        entry = {"frame_rate_hz": 2000 / hop}
        for kind in ("trim", "tds"):
            avail = np.asarray([emission_frames(int(n), hop)[kind] for n in raw_a])
            fill = need_a / np.maximum(avail, 1)
            entry[kind] = {
                "typical_frames": int(np.median(avail)),
                "infeasible_windows": int((need_a > avail).sum()),
                "max_fill": float(fill.max()), "p99_fill": float(np.percentile(fill, 99)),
            }
            print(f"{hop:>4} {2000 / hop:>7.2f} {kind:>8} {int(np.median(avail)):>7} "
                  f"{int((need_a > avail).sum()):>10} {fill.max():>9.2f} {np.percentile(fill, 99):>9.2f}")
        report["by_hop"][str(hop)] = entry
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
