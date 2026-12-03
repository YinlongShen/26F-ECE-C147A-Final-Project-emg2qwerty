#!/usr/bin/env python3
"""Generate the job files for the experiment matrix in PLAN.md (E1 seeds, E3, E4).

Usage: python scripts/make_jobs.py   (writes jobs/*.txt)
"""
from __future__ import annotations

from pathlib import Path

import random

JOBS = Path(__file__).resolve().parents[1] / "jobs"
COMMON = "transforms=gpu +trainer.precision=16 num_workers=8"
ABLATION_EPOCHS = 75  # reduced, equal budget for every point of a sweep
STEPS_PER_EPOCH_16 = 16  # sessions in the full training set

# Indices into dataset.train of config/user/single_user.yaml.
JUNE = [0, 1, 2, 6, 7, 8, 10, 11, 12, 14]
JULY = [3, 4, 5, 9, 13, 15]
TEST_DAY = [1, 7]  # recorded on 2021-06-02, the same day as the test session

MODELS = {"tds": "model=tds_generic", "bilstm": "model=bilstm_ctc"}


def line(name: str, *overrides: str) -> str:
    return f"{name:28s} | {' '.join(o for o in overrides if o)}"


def frame_rate_overrides(model: str, hop: int) -> list[str]:
    """Spectrogram hop at 2 kHz with n_fft fixed at 64 (31.25 Hz bins).
    Context, TDS kernel (~1 s receptive field) and time masks keep their
    durations in seconds."""
    scale = 16 / hop  # frames per 125 Hz frame
    ctx = [round(112 * scale), round(12 * scale)]
    o = [f"module.gpu_frontend.hop_length={hop}",
         f"module.context_frames=[{ctx[0]},{ctx[1]}]",
         f"module.gpu_frontend.specaug.time_mask_param={max(1, round(25 * scale))}"]
    if model == "tds":
        o.append(f"module.encoder.kernel_width={max(2, round(31 * scale) + 1)}")
    return o


def sample_rate_overrides(fs: int, lowpass_only: bool = False) -> list[str]:
    """Resample to fs on the GPU; n_fft and hop scale with fs so frames stay at
    125 Hz with 31.25 Hz bins (lowpass_only keeps 2 kHz and n_fft 64)."""
    o = [f"module.gpu_frontend.resample_freq={fs}"]
    if lowpass_only:
        return o + ["module.gpu_frontend.lowpass_only=true"]
    k = 2000 // fs
    n_fft, hop = 64 // k, 16 // k
    bins = n_fft // 2 + 1
    return o + [f"module.gpu_frontend.n_fft={n_fft}", f"module.gpu_frontend.hop_length={hop}",
                f"module.in_features={16 * bins}",
                f"module.gpu_frontend.specaug.freq_mask_param={max(1, round(4 * bins / 33))}"]


def fixed_steps_overrides(n_sessions: int) -> list[str]:
    """Same number of gradient steps as ABLATION_EPOCHS on all 16 sessions."""
    f = STEPS_PER_EPOCH_16 / n_sessions
    return [f"trainer.max_epochs={round(ABLATION_EPOCHS * f)}",
            f"lr_scheduler.scheduler.warmup_epochs={round(10 * f)}",
            f"+trainer.check_val_every_n_epoch={max(1, round(f))}"]


def main() -> None:
    JOBS.mkdir(exist_ok=True)
    ep = f"trainer.max_epochs={ABLATION_EPOCHS}"

    # E3: temporal resolution x bandwidth (TDS and BiLSTM, 2 seeds).
    e3 = ["# E3 temporal resolution x bandwidth, 75 epochs, seeds 1501 and 2."]
    for seed in (1501, 2):
        for m, model in MODELS.items():
            for hop in (16, 32, 8, 64):  # 125, 62.5, 250, 31.25 Hz frames
                e3.append(line(f"{m}_hop{hop}_s{seed}", model, COMMON, ep, f"seed={seed}",
                               *frame_rate_overrides(m, hop)))
            for fs in (1000, 500, 250):
                e3.append(line(f"{m}_fs{fs}_s{seed}", model, COMMON, ep, f"seed={seed}",
                               *sample_rate_overrides(fs)))
        for fs in (1000, 500, 250):
            if seed == 1501:
                e3.append(line(f"bilstm_lowpass{fs}_s{seed}", MODELS["bilstm"], COMMON, ep,
                               f"seed={seed}", *sample_rate_overrides(fs, lowpass_only=True)))
    # Mechanism check for the full-session RNN failures reported by earlier
    # teams: no context trimming before the CTC loss.
    e3.append(line("bilstm_notrim_s1501", MODELS["bilstm"], COMMON, ep, "seed=1501",
                   "module.context_frames=[0,0]"))
    (JOBS / "e3_resolution.txt").write_text("\n".join(e3) + "\n")

    # E4: data efficiency at a fixed number of gradient steps.
    rng = random.Random(0)
    e4 = ["# E4 data efficiency: fixed gradient steps (= 75 epochs on 16 sessions)."]
    for k in (1, 2, 4, 8):
        for r in range(3):
            subset = sorted(rng.sample(range(16), k))
            for m, model in MODELS.items():
                e4.append(line(f"{m}_n{k}_r{r}", model, COMMON, "seed=1501",
                               f"train_session_subset=[{','.join(map(str, subset))}]",
                               *fixed_steps_overrides(k)))
    for m, model in MODELS.items():
        e4.append(line(f"{m}_n16", model, COMMON, "seed=1501", *fixed_steps_overrides(16)))
    groups = {
        "july6": JULY,
        "june6_notestday": [0, 2, 6, 8, 12, 14],
        "june6_testday": [0, 1, 6, 7, 8, 14],
        "mixed6": [0, 3, 6, 9, 12, 13],
    }
    for seed in (1501, 2):
        for g, subset in groups.items():
            e4.append(line(f"bilstm_{g}_s{seed}", MODELS["bilstm"], COMMON, f"seed={seed}",
                           f"train_session_subset=[{','.join(map(str, subset))}]",
                           *fixed_steps_overrides(len(subset))))
    (JOBS / "e4_data.txt").write_text("\n".join(e4) + "\n")

    # E1 seeds 2 and 3 for the main table (150 epochs, default recipe).
    archs = {"tds": "tds_generic", "bilstm": "bilstm_ctc", "bigru": "bigru_ctc",
             "tds_bilstm": "tds_bilstm_ctc", "lstm_causal": "lstm_causal_ctc",
             "conformer": "conformer_ctc", "transformer": "transformer_ctc"}
    e1 = ["# E1 main table, seeds 2 and 3 (seed 1501 is jobs/arch.txt)."]
    for seed in (2, 3):
        for name, model in archs.items():
            e1.append(line(f"{name}_s{seed}", f"model={model}", COMMON, f"seed={seed}"))
    (JOBS / "e1_seeds.txt").write_text("\n".join(e1) + "\n")

    for f in ("e3_resolution.txt", "e4_data.txt", "e1_seeds.txt"):
        n = sum(1 for l in (JOBS / f).read_text().splitlines() if l and not l.startswith("#"))
        print(f"jobs/{f}: {n} runs")


if __name__ == "__main__":
    main()
