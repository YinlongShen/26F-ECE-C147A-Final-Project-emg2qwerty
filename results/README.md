# Experiment results (exported from the lab machine)

Small result files of every experiment run for the project (subject 89335547, course split), copied from
`logs/` on the lab machine with `rsync` (see "Updating" below). Model checkpoints (29 GB), saved emissions
(16 GB) and the progress-bar stdout logs are **not** included; they stay on the lab machine.

Exported 2026-12-07 after all queues had finished (the last queue, `supp_sym`, finished at 15:18 PST).
Recurrent encoders also carry a `results_chunk4s.json` (4 s chunks), the protocol the paper uses for them.

## Quick start

`summary/runs.csv` has one row per finished run (238 runs; whole-session decoding): windowed val CER, whole-session val CER (`valfull`),
whole-session test CER, insertions / deletions / substitutions (named from the model's point of view), parameter
count, epochs, optimizer steps, minutes of training data (`train_min`; empty for re-evaluations and for runs
trained before the field was added), training time in hours (`hours`) and the Hydra overrides of the run.

## Layout

`runs/<queue>/<run>/` per run:

| file | contents |
|---|---|
| `results.json` | `val_metrics` (4 s windows), `valfull_metrics` (val session decoded like test), `test_metrics`, `num_params`, `train_seconds`, `epochs_trained`, `optimizer_steps`, `train_minutes`, `overrides` |
| `results_<tag>.json` | re-evaluations of the same checkpoint under another inference protocol: `chunk4s` (4 s chunks), `ctx1s` ... `ctx8s` (symmetric window of 1-8 s per output frame), `view<past>_<future>` (limited view: every output frame sees at least that many seconds before and after it; default BiLSTMs only) |
| `lm_decoding_main.json` | greedy, beam search without LM, beam search with the 6-gram character LM (val and test CER), the LM weight and insertion bonus chosen on val, LM test predictions |
| `test_outputs/decodings.json`, `valfull_outputs/decodings.json` | predicted and target keystroke strings (greedy) |
| `eval_<tag>/` | the outputs and configs of a re-evaluation (`results_<tag>.json` is its summary) |
| `hydra_configs/` | `config.yaml` (full resolved config), `overrides.yaml` |
| `command.txt`, `REVISION`, `REVISION.train` | the exact command and the code version (git commit) of the run |
| `lightning_logs/version_*/` | TensorBoard event files: train/val loss and CER per epoch, learning rate |
| `emg2qwerty.log` | the run's log (config, checkpoints, final metrics) |

Queues:

| queue | what |
|---|---|
| `arch` | 7 encoders, default recipe (150 epochs), seed 1501; `tds_faithful` = original CPU feature pipeline |
| `e1_seeds` | the same, seeds 2 and 3 |
| `e1_tune` | equal-budget tuning grid (frame rate x SpecAugment x sampling rate, 75 epochs, seed 1501); TDS/BiLSTM points that E3 already covers live in `e3_resolution` |
| `e1_final` | each encoder's val-selected configuration, 150 epochs, seeds 1501 / 2 / 3 |
| `e3_resolution` | frame rate (hop 8-64), sampling rate (fs 250-1000), band-cut (`bins17`), low-pass control, no context trimming; TDS and BiLSTM, 75 epochs |
| `frontend` | learnable filterbank front end (STFT or random init); `frontend_swap` = the same checkpoints with the filters reset to the STFT |
| `e4_data` | training data from 1 to 16 sessions at ~9000 optimizer steps; date subsets (`july6`, `june6_*`, `mixed6`) |
| `supp_rf` | TDS with a 2 s / 4 s receptive field, 75 epochs |
| `supp_rf150` | the same at the default 150 epochs (seeds 1501, 2 and 3; the paper's receptive-field comparison) |
| `supp_frame` | 62.5 Hz (TDS, BiLSTM) and 250 Hz (BiLSTM) at 150 epochs |
| `supp_days` | leave-two-out by recording day (BiLSTM) |
| `supp_fs150` | BiLSTM with 1 kHz input at 150 epochs, otherwise the default recipe (3 seeds; checks the sampling-rate sweep) |
| `supp_sym` | TDS with the receptive field centred on the output frame (1 s: 0.5 + 0.5 s, 2 s: 1 + 1 s, 4 s: 2 + 2 s), default recipe, 3 seeds |
| `supp_data_tf` | Transformer at 62.5 Hz with SpecAugment, training data from 1 to 16 sessions (E4 subsets, ~9000 steps) |
| `ensemble` | posterior averages of 3 seeds (final system: `conformer3_logprob`, selected on val) |
| `analysis` | CTC feasibility, learned filter responses, LM corpus overlap, session spectra |
| `*.log` | the queue logs (start / end / duration of every run) |

## Notes

- **Insertion / deletion names.** The released metric (`emg2qwerty/metrics.py`) counts an edit of the
  prediction into the target, so the logged `IER` is the model's *deletion* rate and `DER` its *insertion* rate.
  `summary/runs.csv` and the analysis scripts use the model's point of view (`*_I` = model insertions).
- **Selection.** Checkpoints, configurations, ensembles and LM weights were selected on the validation session
  only. Test metrics were computed at the end of every run and were visible during development (see
  `docs/PLAN.md` section 6).
- `docs/PLAN.md` sections 5-5.7 summarize the results; `scripts/paper/make_assets.py` builds the paper's
  figures and tables from these files (it expects them under `logs/`).

## Updating

From the repository root, with the lab machine reachable as `lab`:

```bash
rsync -az --prune-empty-dirs \
  --exclude 'smoke*/' --exclude 'bench*/' --exclude 'core/' --exclude 'checkpoints/' --exclude 'retest/' \
  --include '*/' --include '*.json' --include '*.yaml' --include 'command.txt' --include 'REVISION*' \
  --include 'events.out.tfevents.*' --include 'emg2qwerty.log' --include '/*.log' \
  --exclude '*' \
  lab:ece147a/emg2qwerty/logs/ results/runs/
```

`summary/runs.csv` is regenerated on the lab machine with `python scripts/collect_results.py logs --show-test`
(development queues `smoke*`, `bench*`, `core` dropped).
