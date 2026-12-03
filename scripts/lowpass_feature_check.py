#!/usr/bin/env python3
"""Per-bin log-spectrogram statistics of real EMG (a stretch of the val session):
plain 2 kHz vs the low-pass-only control of E3 (resample to fs and back), to see
what the band above the cutoff looks like to the spectrogram normalization.

Usage (lab machine, repo root): python scripts/lowpass_feature_check.py"""
import glob
import h5py, numpy as np, torch, torchaudio, yaml
from emg2qwerty.modules import BatchLogSpectrogram

cfg = yaml.safe_load(open("config/user/single_user.yaml"))
path = glob.glob(f"data/*{cfg['dataset']['val'][0]['session']}*.hdf5")[0]
with h5py.File(path, "r") as h:
    ts = h["emg2qwerty"]["timeseries"][200000:260000]
x = torch.as_tensor(np.stack([ts["emg_left"], ts["emg_right"]], 1)).float()  # (T, 2, 16)
x = x[:, None]  # (T, N=1, bands, C)
spec = BatchLogSpectrogram(64, 16)
n = torch.tensor([x.shape[0]], dtype=torch.int32)

def bins(sig):
    f, _ = spec(sig, n)          # (F, 1, 2, 16, 33)
    f = f.reshape(-1, 33)
    return f.mean(0), f.std(0)

m0, s0 = bins(x)
print("bin Hz   | plain mean  std |", " | ".join(f"lowpass{fs} mean  std" for fs in (1000, 500, 250)))
rows = []
for fs in (1000, 500, 250):
    y = torchaudio.functional.resample(x.movedim(0, -1), 2000, fs)
    y = torchaudio.functional.resample(y, fs, 2000)[..., : x.shape[0]].movedim(-1, 0).contiguous()
    rows.append(bins(y))
for b in (0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 24, 28, 32):
    print(f"{b * 31.25:7.1f} | {m0[b]:9.2f} {s0[b]:5.2f} | " + " | ".join(
        f"{m[b]:13.2f} {s[b]:5.2f}" for m, s in rows))
for fs, (m, s) in zip((1000, 500, 250), rows):
    cut = int(fs / 2 / 31.25)

    print(f"lowpass{fs}: mean of bin means in band {m[:cut].mean():.2f}, above cutoff {m[cut + 1:].mean():.2f}; "
          f"across-bin std of means {m.std():.2f} (plain {m0.std():.2f})")
