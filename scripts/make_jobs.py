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
BATCH_SIZE = 32
# 4 s training windows per session, in the order of dataset.train of
# config/user/single_user.yaml (session lengths differ: 14.5 to 19.8 minutes).
TRAIN_WINDOWS = [240, 272, 223, 227, 226, 223, 260, 297, 234, 219, 254, 234, 224, 218, 266, 218]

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


ARCHS = {"tds": "tds_generic", "bilstm": "bilstm_ctc", "bigru": "bigru_ctc",
         "tds_bilstm": "tds_bilstm_ctc", "lstm_causal": "lstm_causal_ctc",
         "conformer": "conformer_ctc", "transformer": "transformer_ctc"}
# (name, frame rate Hz, SpecAugment on, sampling rate Hz)
TUNE_CONFIGS = [
    (f"{rate}hz_spec{'on' if spec_on else 'off'}{'' if fs == 2000 else '_fs1k'}",
     125 if rate == 125 else 62.5, spec_on, fs)
    for fs in (2000, 1000) for spec_on in (True, False) for rate in (125, 62)
]


def tune_overrides(arch: str, frame_hz: float, spec_on: bool, fs: int = 2000) -> list[str]:
    """Equal tuning grid for every encoder: frame rate (125 / 62.5 Hz, keeping
    receptive fields and masks fixed in seconds) x SpecAugment on/off x sampling
    rate (2 / 1 kHz, 31.25 Hz bins either way, as in E3)."""
    o: list[str] = []
    hop = 16 if frame_hz == 125 else 32  # at 2 kHz
    if fs != 2000:
        k = 2000 // fs
        bins = 64 // k // 2 + 1
        hop //= k
        o += [f"module.gpu_frontend.resample_freq={fs}", f"module.gpu_frontend.n_fft={64 // k}",
              f"module.gpu_frontend.hop_length={hop}", f"module.in_features={16 * bins}"]
        if spec_on:
            o.append(f"module.gpu_frontend.specaug.freq_mask_param={max(1, round(4 * bins / 33))}")
    if frame_hz != 125:
        if fs == 2000:
            o.append(f"module.gpu_frontend.hop_length={hop}")
        o += ["module.context_frames=[56,6]"]
        o += {"tds": ["module.encoder.kernel_width=17"],
              "tds_bilstm": ["module.encoder.conv_kernel_width=15"],
              "conformer": ["module.encoder.conv_kernel_size=15"]}.get(arch, [])
        if arch in ("conformer", "transformer"):
            o.append("module.test_chunk_frames=250")  # keep 4 s test chunks
        if spec_on:
            o.append("module.gpu_frontend.specaug.time_mask_param=12")
    if not spec_on:
        o.append("module.gpu_frontend.specaug=null")
    return o


def tune_source(arch: str, cfg: str) -> str:
    """Run directory of a tuning point; TDS/BiLSTM points that E3 already ran
    (2 kHz spec-on at 125 / 62.5 Hz, 1 kHz spec-on at 125 Hz) come from E3."""
    if arch in ("tds", "bilstm"):
        if cfg == "125hz_specon":
            return f"logs/e3_resolution/{arch}_hop16_s1501"
        if cfg == "62hz_specon":
            return f"logs/e3_resolution/{arch}_hop32_s1501"
        if cfg == "125hz_specon_fs1k":
            return f"logs/e3_resolution/{arch}_fs1000_s1501"
    return f"logs/e1_tune/{arch}_{cfg}"


def steps_per_epoch(subset: list[int]) -> int:
    return -(-sum(TRAIN_WINDOWS[i] for i in subset) // BATCH_SIZE)


def fixed_steps_overrides(subset: list[int]) -> list[str]:
    """As close as whole epochs allow to the optimizer steps of ABLATION_EPOCHS
    on all 16 sessions (75 x 120 = 9000), from the subset's actual number of
    windows; warm-up and validation interval scale with the epoch count."""
    target = ABLATION_EPOCHS * steps_per_epoch(list(range(len(TRAIN_WINDOWS))))
    epochs = round(target / steps_per_epoch(subset))
    f = epochs / ABLATION_EPOCHS
    return [f"trainer.max_epochs={epochs}",
            f"lr_scheduler.scheduler.warmup_epochs={round(10 * f)}",
            f"+trainer.check_val_every_n_epoch={max(1, round(f))}"]


def e4_subsets() -> list[tuple[int, int, list[int]]]:
    """The random training subsets of E4 as (sessions k, resample r, indices), in job order."""
    rng = random.Random(0)
    return [(k, r, sorted(rng.sample(range(16), k))) for k in (1, 2, 4, 8) for r in range(3)]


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
    # Band-cut control for the sampling-rate result: 2 kHz input, no resampling,
    # only the 17 lowest spectrogram bins (the same 0-500 Hz bins as the 1 kHz
    # front end), same input size and frequency mask as the fs1000 runs.
    for seed in (1501, 2):
        for m, model in MODELS.items():
            e3.append(line(f"{m}_bins17_s{seed}", model, COMMON, ep, f"seed={seed}",
                           "module.gpu_frontend.keep_bins=17", "module.in_features=272",
                           "module.gpu_frontend.specaug.freq_mask_param=2"))
    # Mechanism check for the full-session RNN failures reported by earlier
    # teams: no context trimming before the CTC loss.
    e3.append(line("bilstm_notrim_s1501", MODELS["bilstm"], COMMON, ep, "seed=1501",
                   "module.context_frames=[0,0]"))
    (JOBS / "e3_resolution.txt").write_text("\n".join(e3) + "\n")

    # E4: data efficiency at a fixed number of gradient steps.
    # Learning curves also for the Transformer: does it gain more from data?
    e4_models = {**MODELS, "transformer": "model=transformer_ctc"}
    e4 = ["# E4 data efficiency: ~9000 optimizer steps for every subset (= 75 epochs on 16",
          "# sessions), epochs computed from each subset's actual number of windows."]
    for k, r, subset in e4_subsets():
        for m, model in e4_models.items():
            e4.append(line(f"{m}_n{k}_r{r}", model, COMMON, "seed=1501",
                           f"train_session_subset=[{','.join(map(str, subset))}]",
                           *fixed_steps_overrides(subset)))
    for m, model in e4_models.items():
        e4.append(line(f"{m}_n16", model, COMMON, "seed=1501",
                       *fixed_steps_overrides(list(range(16)))))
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
                           *fixed_steps_overrides(subset)))
    (JOBS / "e4_data.txt").write_text("\n".join(e4) + "\n")

    # E1 seeds 2 and 3 for the main table (150 epochs, default recipe).
    e1 = ["# E1 main table, seeds 2 and 3 (seed 1501 is jobs/arch.txt)."]
    for seed in (2, 3):
        for name, model in ARCHS.items():
            e1.append(line(f"{name}_s{seed}", f"model={model}", COMMON, f"seed={seed}"))
    (JOBS / "e1_seeds.txt").write_text("\n".join(e1) + "\n")

    # E1 tuning: the same 8-point grid for every encoder (75 epochs, seed 1501).
    tune = ["# E1 equal-budget tuning: frame rate x SpecAugment x sampling rate per encoder,",
            "# 75 epochs. TDS/BiLSTM points that E3 already ran (hop16, hop32, fs1000) are reused."]
    for arch, model in ARCHS.items():
        for cfg, *params in TUNE_CONFIGS:
            if tune_source(arch, cfg).startswith("logs/e1_tune/"):
                tune.append(line(f"{arch}_{cfg}", f"model={model}", COMMON, ep, "seed=1501",
                                 *tune_overrides(arch, *params)))
    (JOBS / "e1_tune.txt").write_text("\n".join(tune) + "\n")

    # Learnable filterbank front end (raw EMG), compared with the E3 hop16 references.
    fe = ["# Front end: learnable filterbank on raw EMG (STFT or random init), 75 epochs."]
    for seed in (1501, 2):
        fe.append(line(f"tds_learnfb_stft_s{seed}", MODELS["tds"], COMMON, ep, f"seed={seed}",
                       "module.gpu_frontend.learnable_filterbank=stft"))
        fe.append(line(f"bilstm_learnfb_stft_s{seed}", MODELS["bilstm"], COMMON, ep, f"seed={seed}",
                       "module.gpu_frontend.learnable_filterbank=stft"))
        fe.append(line(f"bilstm_learnfb_random_s{seed}", MODELS["bilstm"], COMMON, ep, f"seed={seed}",
                       "module.gpu_frontend.learnable_filterbank=random"))
    (JOBS / "frontend.txt").write_text("\n".join(fe) + "\n")

    # Supplementary experiments (added 2026-12-05 after the main queue).
    # A2: does TDS lose to the BiLSTM because it only sees ~1 s? Widen the TDS
    # receptive field (4 blocks of valid convs: 4 * (kernel - 1) + 1 frames at
    # 125 Hz) from 1 s (kernel 32, the E3 tds_hop16 runs) to 2 s and 4 s; the
    # window padding grows with it (0.9 / 0.1 split) so the outputs still cover
    # the 4 s window.
    rf = ["# Supplement A2: TDS receptive field 2 s / 4 s (1 s = E3 tds_hop16), 75 epochs."]
    for seed in (1501, 2):
        for name, kernel, padding in (("rf2s", 63, "[3600,400]"), ("rf4s", 125, "[7200,800]")):
            rf.append(line(f"tds_{name}_s{seed}", MODELS["tds"], COMMON, ep, f"seed={seed}",
                           f"module.encoder.kernel_width={kernel}", f"datamodule.padding={padding}"))
    (JOBS / "supp_rf.txt").write_text("\n".join(rf) + "\n")

    # A2b (added 2026-12-05 late): the same receptive fields at the full 150-epoch
    # default budget, so the context comparison also holds without the shorter
    # budget (1 s = the default-recipe runs arch/tds and e1_seeds/tds_s2/_s3).
    # A4 (added 2026-12-06): seed 3, so that the comparison has the three seeds
    # of the main table (finished runs are skipped by the queue).
    rf150 = ["# Supplement A2b / A4: TDS receptive field 2 s / 4 s at 150 epochs (default recipe)."]
    for seed in (1501, 2, 3):
        for name, kernel, padding in (("rf2s", 63, "[3600,400]"), ("rf4s", 125, "[7200,800]")):
            rf150.append(line(f"tds_{name}_s{seed}", MODELS["tds"], COMMON, f"seed={seed}",
                              f"module.encoder.kernel_width={kernel}", f"datamodule.padding={padding}"))
    (JOBS / "supp_rf150.txt").write_text("\n".join(rf150) + "\n")

    # A3 (added 2026-12-05 late): the Transformer learning curve again at 62.5 Hz
    # with SpecAugment kept, where the Transformer is stable, so that it differs
    # from the E4 TDS / BiLSTM curves in frame rate only (its tuned configuration
    # also drops SpecAugment, which would confound the slope at small subsets).
    # Same subsets, seed and ~9000 optimizer steps as E4.
    tf62 = tune_overrides("transformer", 62.5, True)
    tf = ["# Supplement A3: Transformer data curve at 62.5 Hz, SpecAugment on, E4 subsets and steps."]
    for k, r, subset in e4_subsets():
        tf.append(line(f"transformer62_n{k}_r{r}", "model=transformer_ctc", COMMON, "seed=1501",
                       f"train_session_subset=[{','.join(map(str, subset))}]",
                       *fixed_steps_overrides(subset), *tf62))
    tf.append(line("transformer62_n16", "model=transformer_ctc", COMMON, "seed=1501",
                   *fixed_steps_overrides(list(range(16))), *tf62))
    (JOBS / "supp_data_tf.txt").write_text("\n".join(tf) + "\n")

    # A1: the frame-rate effect at the full 150-epoch budget (125 Hz = the
    # default-recipe runs in arch/ and e1_seeds/): 62.5 Hz for TDS and BiLSTM,
    # 3 seeds; 250 Hz for the BiLSTM, 2 seeds (TDS converges by 75 epochs).
    fr = ["# Supplement A1: frame rate at 150 epochs, otherwise the default recipe."]
    for m in ("tds", "bilstm"):
        for seed in (1501, 2, 3):
            fr.append(line(f"{m}_hop32_s{seed}", MODELS[m], COMMON, f"seed={seed}",
                           *frame_rate_overrides(m, 32)))
    for seed in (1501, 2):
        fr.append(line(f"bilstm_hop8_s{seed}", MODELS["bilstm"], COMMON, f"seed={seed}",
                       *frame_rate_overrides("bilstm", 8)))
    (JOBS / "supp_frame.txt").write_text("\n".join(fr) + "\n")

    # A5 (added 2026-12-06): the sampling-rate effect at the full 150-epoch
    # budget, like A1 for the frame rate (the 125 Hz BiLSTM has not converged
    # after 75 epochs). 1 kHz input, otherwise the default recipe, 3 seeds; the
    # 2 kHz references are the default-recipe runs in arch/ and e1_seeds/.
    fs150 = ["# Supplement A5: 1 kHz input at 150 epochs, otherwise the default recipe (BiLSTM)."]
    for seed in (1501, 2, 3):
        fs150.append(line(f"bilstm_fs1000_s{seed}", MODELS["bilstm"], COMMON, f"seed={seed}",
                          *sample_rate_overrides(1000)))
    (JOBS / "supp_fs150.txt").write_text("\n".join(fs150) + "\n")

    # A6 (added 2026-12-07, after a review of the paper): TDS sees 0.9 of its
    # receptive field before and 0.1 after every output (padding [1800,200]), and
    # the widened models of A2b / A4 keep that split, so they gain mostly past
    # context. Here the receptive field is centred on the output frame instead:
    # 1 s is the baseline TDS with only the padding changed (0.5 s on each side),
    # 2 s uses the kernel of A2b (1 s on each side). Default recipe, 150 epochs,
    # 3 seeds. This asks whether TDS can use lookahead when it is trained with it.
    # The centred 4 s field (kernel of A2b / A4, 2 s on each side) was added the same
    # day, after the 1 s and 2 s runs, to complete the curve; it runs last.
    sym = ["# Supplement A6: TDS with a receptive field centred on the output frame (1 / 2 / 4 s), 150 epochs."]
    widths = (("sym1s", None, "[1000,1000]"), ("sym2s", 63, "[2000,2000]"), ("sym4s", 125, "[4000,4000]"))
    for group in (widths[:2], widths[2:]):
        for seed in (1501, 2, 3):
            for name, kernel, padding in group:
                sym.append(line(f"tds_{name}_s{seed}", MODELS["tds"], COMMON, f"seed={seed}",
                                *([f"module.encoder.kernel_width={kernel}"] if kernel else []),
                                f"datamodule.padding={padding}"))
    (JOBS / "supp_sym.txt").write_text("\n".join(sym) + "\n")

    # B1: same-day data at full scale. Leave two sessions out of the 16: the two
    # recorded on the test day (1, 7), the two on the val day (2, 12), or two
    # control pairs (0, 8: 2021-06-03; 4, 9: 2021-07-21). BiLSTM, default recipe,
    # ~9000 optimizer steps like E4 (all 16 sessions, seed 1501 = e4_data/bilstm_n16).
    days = ["# Supplement B1: leave-two-out by recording day, BiLSTM, ~9000 steps, 2 seeds."]
    days.append(line("bilstm_all16_s2", MODELS["bilstm"], COMMON, "seed=2",
                     *fixed_steps_overrides(list(range(16)))))
    for name, drop in (("no_testday", (1, 7)), ("no_valday", (2, 12)),
                       ("no_0603", (0, 8)), ("no_0721", (4, 9))):
        subset = [i for i in range(16) if i not in drop]
        for seed in (1501, 2):
            days.append(line(f"bilstm_{name}_s{seed}", MODELS["bilstm"], COMMON, f"seed={seed}",
                             f"train_session_subset=[{','.join(map(str, subset))}]",
                             *fixed_steps_overrides(subset)))
    (JOBS / "supp_days.txt").write_text("\n".join(days) + "\n")

    for f in ("e3_resolution.txt", "e4_data.txt", "e1_seeds.txt", "e1_tune.txt", "frontend.txt",
              "supp_rf.txt", "supp_rf150.txt", "supp_data_tf.txt", "supp_frame.txt", "supp_days.txt",
              "supp_fs150.txt", "supp_sym.txt"):
        n = sum(1 for l in (JOBS / f).read_text().splitlines() if l and not l.startswith("#"))
        print(f"jobs/{f}: {n} runs")


if __name__ == "__main__":
    main()
