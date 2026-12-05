#!/usr/bin/env python3
"""Do the learned filters matter at inference? For each learnable-filterbank run
with STFT initialization, copy its best checkpoint with the filters reset to the
fixed STFT (everything else as trained) into logs/frontend_swap/<run>/ and
evaluate it with scripts/lab/retest.py (no training). If the CER stays the same,
the small filter changes are not what makes these models better.

Usage (lab machine, repo root): python scripts/lab/swap_frontend.py
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from emg2qwerty.modules import LearnableFilterbank  # noqa: E402


def main() -> None:
    stft = LearnableFilterbank(64, 16, init="stft").weight.detach()
    for run in sorted((REPO / "logs/frontend").glob("*_learnfb_stft_s*")):
        out = REPO / "logs/frontend_swap" / run.name
        if (out / "results.json").exists():
            print("skip", run.name)
            continue
        (out / "checkpoints").mkdir(parents=True, exist_ok=True)
        shutil.copytree(run / "hydra_configs", out / "hydra_configs", dirs_exist_ok=True)
        for f in ("emg2qwerty.log",):
            shutil.copy(run / f, out / f)
        best = next((run / "checkpoints").glob("epoch=*.ckpt"))
        ckpt = torch.load(best, map_location="cpu")
        learned = ckpt["state_dict"]["logspec.weight"]
        ckpt["state_dict"]["logspec.weight"] = stft.to(learned.dtype).clone()
        torch.save(ckpt, out / "checkpoints" / best.name)
        shutil.copy(run / "checkpoints/last.ckpt", out / "checkpoints/last.ckpt")
        print(f"{run.name}: max |learned - stft| = {(learned - stft).abs().max():.4f}", flush=True)
        subprocess.run([sys.executable, "scripts/lab/retest.py", str(out)], cwd=REPO, check=False)


if __name__ == "__main__":
    main()
