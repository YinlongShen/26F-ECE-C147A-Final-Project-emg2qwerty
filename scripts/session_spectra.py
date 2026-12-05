#!/usr/bin/env python3
"""Average log-power spectrum of every session (16 train, val, test).

Same log-spectrogram as the models (n_fft 64 at 2 kHz: 33 bins, 31.25 Hz
apart), averaged over all 32 electrodes and all frames of a session. Reports
each session's mean log-power per band and how far it is from the training
average in each band, to see whether the test (or val) day differs in the band
that the 1 kHz / band-cut runs remove (500-1000 Hz).

Usage (lab machine, repo root): python scripts/session_spectra.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from typing_stats import session_paths  # noqa: E402

from emg2qwerty.data import EMGSessionData  # noqa: E402
from emg2qwerty.modules import BatchLogSpectrogram  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
BANDS = {"0-250": (0, 8), "250-500": (8, 16), "500-750": (16, 24), "750-1000": (24, 33)}


def session_spectrum(path: Path, spec: BatchLogSpectrogram) -> np.ndarray:
    with EMGSessionData(path) as session:
        data = session[0:len(session)]
    x = torch.as_tensor(np.stack([data["emg_left"], data["emg_right"]], axis=1)).float()  # (T, 2, 16)
    frames, _ = spec(x[:, None], torch.tensor([len(x)], dtype=torch.int32))  # (F, 1, 2, 16, 33)
    return frames.reshape(-1, 32, 33).mean(dim=(0, 1)).numpy()


def main() -> None:
    torch.set_num_threads(4)
    spec = BatchLogSpectrogram(64, 16)
    rows = []
    for split in ("train", "val", "test"):
        for path in session_paths(split):
            rows.append({"split": split, "date": path.name[:10], "session": path.name[:21],
                         "spectrum": session_spectrum(path, spec).tolist()})
    train = np.mean([r["spectrum"] for r in rows if r["split"] == "train"], axis=0)
    print(f"{'split':6s} {'date':10s} " + " ".join(f"{b:>9s}" for b in BANDS)
          + " | diff from train mean: " + " ".join(f"{b:>9s}" for b in BANDS))
    for r in rows:
        s = np.asarray(r["spectrum"])
        bands = {b: float(s[i:j].mean()) for b, (i, j) in BANDS.items()}
        diff = {b: float((s - train)[i:j].mean()) for b, (i, j) in BANDS.items()}
        r.update({"bands": bands, "diff_from_train_mean": diff})
        print(f"{r['split']:6s} {r['date']:10s} " + " ".join(f"{v:9.2f}" for v in bands.values())
              + " | " + " ".join(f"{v:+9.2f}" for v in diff.values()))
    out = REPO / "logs/analysis/session_spectra.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"bands_bins": BANDS, "sessions": rows, "train_mean": train.tolist()}, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
