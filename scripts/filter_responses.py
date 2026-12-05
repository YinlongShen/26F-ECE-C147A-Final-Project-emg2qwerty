#!/usr/bin/env python3
"""Frequency responses of the learned filterbank front ends (FE runs).

Each of the 33 filter pairs (cosine / sine, 64 taps at 2 kHz) produces a power
output; for a sinusoid of frequency f with random phase its mean response is
(|W_cos(f)|^2 + |W_sin(f)|^2) / 2. Because the outputs are log-compressed, a
filter's overall gain only adds a constant per bin; what matters is where each
filter's passband sits. This reports, per run, every learned filter's peak
frequency, its own share of response below 500 Hz, its bandwidth (region within
3 dB of the peak), how far peaks moved from the STFT bins (STFT init), and the
change of the peak gain in dB (which only matters through the log and the
normalization statistics).

Usage (lab machine, repo root): python scripts/filter_responses.py
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
FS, NFFT_PLOT = 2000, 1024


def responses(weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """weight (2 * bins, 1, n_fft) -> (freqs, response (bins, freqs))."""
    w = weight[:, 0, :]
    bins = w.shape[0] // 2
    spec = np.abs(np.fft.rfft(w, n=NFFT_PLOT, axis=-1)) ** 2
    resp = 0.5 * (spec[:bins] + spec[bins:])
    return np.fft.rfftfreq(NFFT_PLOT, 1 / FS), resp


def describe(freqs: np.ndarray, resp: np.ndarray) -> dict:
    """Per-filter shape measures, independent of each filter's overall gain."""
    norm = resp / resp.sum(-1, keepdims=True)
    peak = freqs[resp.argmax(-1)]
    own_below = norm[:, freqs < 500].sum(-1)
    # bandwidth: width of the region within 3 dB of the peak
    bw = (resp >= resp.max(-1, keepdims=True) / 2).sum(-1) * (freqs[1] - freqs[0])
    return {"peak_hz": peak, "own_share_below_500": own_below, "bandwidth_hz": bw}


def stft_reference() -> np.ndarray:
    n = np.arange(64)
    win = 0.5 - 0.5 * np.cos(2 * np.pi * n / 64)
    ang = 2 * np.pi * np.arange(33)[:, None] * n[None, :] / 64
    return (np.concatenate([np.cos(ang), -np.sin(ang)]) * win / np.sqrt((win ** 2).sum()))[:, None, :]


def main() -> None:
    out = {}
    freqs, ref_resp = responses(stft_reference())
    ref = describe(freqs, ref_resp)
    ref_gain = ref_resp.max(-1)
    print(f"{'run':30s} {'peak<500':>8s} {'median own share<500':>20s} {'median bw (Hz)':>14s} "
          f"{'|peak shift| med/max':>20s} {'gain change dB (<500 / >500)':>28s}")
    rows = [("fixed STFT (reference)", ref_resp)]
    for path in sorted(glob.glob(str(REPO / "logs/frontend/*/checkpoints/epoch=*.ckpt"))):
        state = torch.load(path, map_location="cpu")["state_dict"]
        rows.append((Path(path).parents[1].name, responses(state["logspec.weight"].float().numpy())[1]))
    for run, resp in rows:
        d = describe(freqs, resp)
        shift = np.abs(d["peak_hz"] - ref["peak_hz"])
        gain_db = 10 * np.log10(resp.max(-1) / ref_gain)
        low = ref["peak_hz"] < 500
        out[run] = {k: v.round(3).tolist() for k, v in d.items()}
        out[run]["gain_change_db"] = gain_db.round(2).tolist()
        stft_like = "random" not in run
        print(f"{run:30s} {int((d['peak_hz'] < 500).sum()):>4d}/33 {np.median(d['own_share_below_500']):20.2f} "
              f"{np.median(d['bandwidth_hz']):14.1f} "
              + (f"{np.median(shift):9.1f} / {shift.max():6.1f}" if stft_like else f"{'(random init)':>20s}")
              + (f"   {gain_db[low].mean():+8.1f} / {gain_db[~low].mean():+6.1f}" if stft_like else ""))
    path = REPO / "logs/analysis/filter_responses.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
