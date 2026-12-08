# Single-user sEMG keystroke decoding on emg2qwerty (ECE C147A final project)

Yinlong Shen, Melanie Li, Tim Chen, Vin Chen

We decode keystrokes from wrist surface EMG for one subject of the emg2qwerty dataset (user `89335547`, the
course split: 16 training sessions, 1 validation session, 1 test session). Seven encoders are trained under one
front end, recipe and step budget, with 3 seeds each, before and after an equal-budget tuning grid. They are
decoded greedily, with beam search, and with beam search plus a 6-gram character LM. The final system averages
the log-posteriors of three tuned Conformer seeds and decodes them with beam search and the LM. Its test CER is
**6.57%** (95% paired bootstrap interval over prompts **[5.43, 7.74]**); all choices were made on the
validation session (val CER 5.88%). The paper's main claim: context use, not context length, separates the sequence encoders from the TDS
baseline. A longer receptive field helps TDS by at most 1.0 point (21.9%, 20.9% and 21.5% test CER at 1, 2 and 4 s). Centring
the field on the output, which gives TDS more than the baseline's 0.1 s of lookahead, lowers its error to 19.7%
(1 s) and 19.3% (2 s), but a BiLSTM limited at inference to the same 1 s on each side of the output reaches 15.9%. On this dataset the
LM acts as a spelling prior: it cuts errors on ordinary typing by 47–60% but adds errors inside
error-correction episodes (a key typed, then deleted with backspace).

Original dataset and baselines: [emg2qwerty](https://github.com/facebookresearch/emg2qwerty) and
Sivakumar et al., *emg2qwerty: A Large Dataset with Baselines for Touch Typing using Surface Electromyography*,
2024, [arXiv:2410.20081](https://arxiv.org/abs/2410.20081).

## What we changed relative to the course starter repo

The starter repo ends at commit `376923b`; `git diff 376923b HEAD` shows all our changes.

| Change | Where |
|---|---|
| Generic module: the baseline front end (`SpectrogramNorm` + rotation-invariant MLP), then any encoder, then a linear CTC head. It trims context frames before the CTC loss and can decode the test session in chunks (`test_chunk_frames`, `test_chunk_context`) | `SEMGEncoderCTCModule` in [emg2qwerty/lightning.py](emg2qwerty/lightning.py) |
| Encoders `TDSEncoder`, `RNNEncoder` (LSTM/GRU, uni-/bidirectional, optional TDS conv blocks in front), `TransformerEncoder`, `ConformerEncoder` | [emg2qwerty/modules.py](emg2qwerty/modules.py) |
| Encoder configs: [tds_generic](config/model/tds_generic.yaml) (baseline TDS inside the generic module), [bilstm_ctc](config/model/bilstm_ctc.yaml), [bigru_ctc](config/model/bigru_ctc.yaml), [tds_bilstm_ctc](config/model/tds_bilstm_ctc.yaml), [lstm_causal_ctc](config/model/lstm_causal_ctc.yaml), [conformer_ctc](config/model/conformer_ctc.yaml), [transformer_ctc](config/model/transformer_ctc.yaml) | `config/model/` (`tds_conv_ctc.yaml` is the original baseline) |
| GPU feature pipeline: workers only slice, rotate and jitter raw EMG; log-spectrogram, SpecAugment, resampling (`resample_freq`, `lowpass_only`) and band cut (`keep_bins`) run batched on the GPU | `BatchLogSpectrogram`, `BatchSpecAugment` in [modules.py](emg2qwerty/modules.py); `featurize` in [lightning.py](emg2qwerty/lightning.py); [config/transforms/gpu.yaml](config/transforms/gpu.yaml) |
| CPU equivalents for electrode selection and resampling (`SelectElectrodes`, `Resample`); no job in `jobs/` uses them | [emg2qwerty/transforms.py](emg2qwerty/transforms.py), [config/transforms/ablation.yaml](config/transforms/ablation.yaml) |
| Learnable filterbank front end on raw EMG, initialized from the STFT or at random (`module.gpu_frontend.learnable_filterbank=stft\|random`) | `LearnableFilterbank` in [modules.py](emg2qwerty/modules.py) |
| Training entry point: `train_session_subset` (training on a subset of sessions), whole-session val decoding (`valfull`), `results.json` per run, checkpoint resume from the run directory | [emg2qwerty/train.py](emg2qwerty/train.py), [config/base.yaml](config/base.yaml) |
| Error counts named from the model's point of view (`model_error_counts`) | [emg2qwerty/metrics.py](emg2qwerty/metrics.py) |
| Offline LM decoding of saved emissions; LM weight and insertion bonus tuned on val only | [scripts/decode_lm.py](scripts/decode_lm.py), [scripts/lab/decode_all.py](scripts/lab/decode_all.py), [scripts/collect_lm.py](scripts/collect_lm.py) |
| Keystroke-domain LMs (clean and typing-aware; negative result) | [scripts/lm/build_typing_corpus.py](scripts/lm/build_typing_corpus.py), [scripts/lm/build_typing_lm.sh](scripts/lm/build_typing_lm.sh) |
| Ensemble: averages the posteriors or log-posteriors of several runs | [scripts/ensemble.py](scripts/ensemble.py) |
| Job generation, val-only config selection, queue runner, re-evaluation | [scripts/make_jobs.py](scripts/make_jobs.py), [scripts/select_tuned.py](scripts/select_tuned.py), [scripts/lab/run_queue.py](scripts/lab/run_queue.py), [scripts/lab/retest.py](scripts/lab/retest.py) |
| Analysis: error decomposition and bootstrap, beam-vs-greedy, CTC feasibility, learned filters, LM corpus overlap, session spectra, typing statistics, filter swap | [analyze_errors.py](scripts/analyze_errors.py), [beam_vs_greedy.py](scripts/beam_vs_greedy.py), [ctc_feasibility.py](scripts/ctc_feasibility.py), [filter_responses.py](scripts/filter_responses.py), [lm_overlap.py](scripts/lm_overlap.py), [session_spectra.py](scripts/session_spectra.py), [typing_stats.py](scripts/typing_stats.py), [lab/swap_frontend.py](scripts/lab/swap_frontend.py) |
| Paper figures and tables | [scripts/paper/make_assets.py](scripts/paper/make_assets.py), [make_appendix.py](scripts/paper/make_appendix.py), [fig1_data.py](scripts/paper/fig1_data.py), [fig1_plot.py](scripts/paper/fig1_plot.py) |
| Tests for the new encoders and metrics | [emg2qwerty/tests/encoders_test.py](emg2qwerty/tests/encoders_test.py), [metrics_test.py](emg2qwerty/tests/metrics_test.py) |

## Setup

**Environment.** We trained in the env built by [scripts/lab/setup_env.sh](scripts/lab/setup_env.sh): conda-forge
Python 3.10 with pip-installed torch 2.3.0 (CUDA 12.1 wheels), pytorch-lightning 1.8.6, KenLM from
`kpu/kenlm`, and `pip install --no-deps -e` of the repo. It expects the repo at `$ROOT/emg2qwerty` and creates
the env at `$ROOT/env` (default `ROOT=~/ece147a`; conda path via `CONDA`):

```bash
ROOT=<parent-of-repo> bash scripts/lab/setup_env.sh
```

`requirements.txt` has nearly the same pins (`pip install -r requirements.txt && pip install -e .`).
`environment.yml` is the inherited conda env with older pins (numpy 1.24.4, scipy 1.10.1, KenLM from
`camel-kenlm`); we did not run with it. **KenLM is required even for training**: `emg2qwerty/decoder.py` imports
`kenlm`, and the LM itself is in the repo (`models/lm/wikitext-103-6gram-charlm.bin`). Building KenLM needs a C++
compiler and the Python headers. We ran on one RTX 2080 Ti; a 150-epoch run takes about 0.5 h (column `hours`
in `results/summary/runs.csv`).

**Data.** Session files are read from `<repo>/data/<session>.hdf5` (`dataset.root: ${hydra:runtime.cwd}/data`
in [config/base.yaml](config/base.yaml)). [scripts/lab/download_data.sh](scripts/lab/download_data.sh)
downloads this subject's 18 sessions (~4.7 GB) from the course Box folder, using the file list in
[sessions_89335547.tsv](scripts/lab/sessions_89335547.tsv):

```bash
bash scripts/lab/download_data.sh data      # or download elsewhere and: ln -s <dir> data
```

**Split.** [config/user/single_user.yaml](config/user/single_user.yaml) (unchanged from the starter): 16 training
sessions; val `2021-06-04-1622862148`; test `2021-06-02-1622682789`. `train_session_subset=[...]` indexes into
the training list (data-efficiency and leave-two-out runs); val and test never change.

## Reproduce

### Check the reported numbers from `results/` (no GPU, no data)

```bash
# summary table (238 runs): byte-identical to the committed results/summary/runs.csv
python scripts/collect_results.py results/runs --show-test --out runs_check.csv
cmp runs_check.csv results/summary/runs.csv

# the scripts below read logs/<queue>/<run>/ (the lab layout), so point logs/ at the export
ln -s results/runs logs

# final system: CER 6.57 [5.43, 7.74], S 179 / D 88 / I 37 of 4627 keys
python scripts/analyze_errors.py logs/ensemble/conformer3_logprob:main

# regenerate the val-selected tuned configs (jobs/e1_final.txt, jobs/e1_selection.json)
python scripts/select_tuned.py

# paper figures (frame_context, app_context, decoding, secondary), tables (encoders, final, study_map) + numbers.json
python scripts/paper/make_assets.py --out <out_dir>
# appendix tables (app_*.tex), figure app_curves + appendix_numbers.json; reads <out_dir>/numbers.json
# and jobs/e1_selection.json, so run it after the two commands above
python scripts/paper/make_appendix.py --out <out_dir>
python scripts/paper/fig1_plot.py --out <out_dir>/figures     # Figure 1, from logs/analysis/fig1_segment.json
```

`make_assets.py` and `make_appendix.py` print `0 missing` when every input is present. `make_appendix.py` also needs the session files in `data/`: its first table, `app_sessions.tex`, reads
durations and keystroke counts from them, and without them the script stops before writing the others. `make_assets.py` computes its own bootstrap (4000 resamples), so `final.tex` shows the
interval to one decimal, [5.4, 7.7]; the two-decimal interval above comes from `analyze_errors.py` (10000
resamples).

### Train one run

From `results/runs/arch/bilstm/command.txt` (BiLSTM, default recipe, seed 1501), with the lab paths replaced:

```bash
python -m emg2qwerty.train model=bilstm_ctc transforms=gpu +trainer.precision=16 num_workers=8 \
  hydra.run.dir=<REPO>/logs/arch/bilstm
```

Expected (`results.json`): whole-session val CER 13.06, test CER 14.00 (greedy).

### Evaluate a checkpoint only

From `results/runs/arch/bilstm/eval_chunk4s/command.txt` (the same checkpoint, test session encoded in 4 s chunks,
the protocol the paper uses for recurrent encoders):

```bash
python -m emg2qwerty.train model=bilstm_ctc transforms=gpu +trainer.precision=16 num_workers=8 \
  module.test_chunk_frames=500 train=False \
  checkpoint='<REPO>/logs/arch/bilstm/checkpoints/epoch=147-step=17760.ckpt' \
  hydra.run.dir=<REPO>/logs/arch/bilstm/eval_chunk4s
```

`scripts/lab/retest.py` writes this command for you from the run's own overrides and best checkpoint (the epoch
and step in the file name depend on your run). Expected (`results_chunk4s.json`): val 13.31, test 15.09.

```bash
python scripts/lab/retest.py --python "$(which python)" --tag chunk4s --chunk-seconds 4 logs/arch/bilstm
```

### Queues, final system

```bash
python scripts/lab/run_queue.py jobs/arch.txt --slots 1 --python "$(which python)"   # -> logs/arch/<run>/
python scripts/select_tuned.py              # after jobs/e1_tune.txt and jobs/e3_resolution.txt
python scripts/lab/run_queue.py jobs/e1_final.txt --slots 1 --python "$(which python)"
python scripts/ensemble.py logs/ensemble/conformer3_logprob logs/e1_final/conformer_tuned_s{1501,2,3} --mode logprob
python scripts/decode_lm.py logs/ensemble/conformer3_logprob --tag main
```

`run_queue.py`, `retest.py` and the `scripts/lab/*.sh` chains default to the lab interpreter
`~/ece147a/env/bin/python` (`--python` or `PY=` overrides it). Queues skip runs that already have a
`results.json`. The order we ran them in is in [scripts/lab/chain3.sh](scripts/lab/chain3.sh) to
[chain7.sh](scripts/lab/chain7.sh). Ensemble members and mode are recorded in
`results/runs/ensemble/conformer3_logprob/ensemble.json`.

## Experiment map

| Queue | Source | Runs | What it is | Used in (`make_assets.py` / `make_appendix.py` output) |
|---|---|---|---|---|
| `arch` | [jobs/arch.txt](jobs/arch.txt) | 8 | 7 encoders, default recipe, 150 epochs, seed 1501; `tds_faithful` = original CPU feature pipeline | `encoders.tex`, `final.tex` |
| `e1_seeds` | [jobs/e1_seeds.txt](jobs/e1_seeds.txt) | 14 | the same, seeds 2 and 3 | `encoders.tex`, `final.tex` |
| `e1_tune` | [jobs/e1_tune.txt](jobs/e1_tune.txt) | 50 | equal-budget grid: frame rate × SpecAugment × sampling rate, 75 epochs | `frame_context` (b); selection |
| `e1_final` | `jobs/e1_final.txt`, written by `select_tuned.py` (not committed) | 21 | each encoder's val-selected config, 150 epochs, 3 seeds | `encoders.tex`, `decoding`, `app_context` |
| `e3_resolution` | [jobs/e3_resolution.txt](jobs/e3_resolution.txt) | 36 | frame rate, sampling rate, band cut, low-pass control, no context trimming; TDS and BiLSTM, 75 epochs | `frame_context` (a), `secondary` (a) |
| `frontend` | [jobs/frontend.txt](jobs/frontend.txt) | 6 | learnable filterbank (STFT or random init); `frontend_swap` = filters reset to the STFT | `app_frontend.tex` |
| `e4_data` | [jobs/e4_data.txt](jobs/e4_data.txt) | 47 | 1–16 training sessions at ~9000 optimizer steps; date subsets | `secondary` (d) |
| `supp_rf` | [jobs/supp_rf.txt](jobs/supp_rf.txt) | 4 | TDS with a 2 s / 4 s receptive field, 75 epochs | `app_context.tex` |
| `supp_rf150` | [jobs/supp_rf150.txt](jobs/supp_rf150.txt) | 6 | the same at 150 epochs, 3 seeds | `frame_context` (c), Fig. 1 |
| `supp_sym` | [jobs/supp_sym.txt](jobs/supp_sym.txt) | 9 | TDS with the receptive field centred on the output (1 / 2 / 4 s), 150 epochs, 3 seeds. The matching limited-view evaluations of the default BiLSTMs (`retest.py --view-seconds`) are `results_view*.json` under `arch/bilstm` and `e1_seeds/bilstm_s*` | `frame_context` (c), Fig. 1, `app_views.tex` |
| `supp_frame` | [jobs/supp_frame.txt](jobs/supp_frame.txt) | 8 | 62.5 Hz (TDS, BiLSTM) and 250 Hz (BiLSTM) at 150 epochs | `frame_context` (a) |
| `supp_fs150` | [jobs/supp_fs150.txt](jobs/supp_fs150.txt) | 3 | BiLSTM with 1 kHz input at 150 epochs | `secondary` (a) |
| `supp_data_tf` | [jobs/supp_data_tf.txt](jobs/supp_data_tf.txt) | 13 | Transformer at 62.5 Hz, 1–16 training sessions at ~9000 optimizer steps | `secondary` (d) |
| `supp_days` | [jobs/supp_days.txt](jobs/supp_days.txt) | 9 | leave-two-out by recording day (BiLSTM) | `secondary` (c) |
| `ensemble` | no job file: `scripts/ensemble.py` + `scripts/decode_lm.py` | 6 | posterior / log-posterior averages: 3 Conformer seeds, 3 Transformer seeds, or all 6; final system `conformer3_logprob` (selected on val) | `final.tex`, `decoding` (b) |

Run counts are rows of `results/summary/runs.csv` (ensembles: directories under `results/runs/ensemble/`). The
remaining `jobs/` files (`smoke*`, `bench*`, `core`) were development runs and are not exported. Paper figures and
tables: Fig. 1 = `fig1_variant_A.pdf` from `fig1_plot.py` (panels a and b; `overview.pdf` in the paper source).
`make_assets.py` writes Fig. 2-4 (`frame_context`, `decoding`, `secondary`), Table 1 (`encoders.tex`), Table 2
(`final.tex`), the appendix figure `app_context.pdf` and `study_map.tex` (not used in the paper). `make_appendix.py`
writes the appendix tables (`app_*.tex`) and `app_curves.pdf`. The paper source is not in this repo.

## Results layout

All small result files (configs, commands, metrics, predictions, TensorBoard logs) are in [results/](results/).
[results/README.md](results/README.md) describes the per-run files, the queues and how the export was made.

## Notes for graders

- **Not in the repo:** model checkpoints (29 GB) and saved emissions (16 GB) stay on the lab machine. Retraining
  needs the data and a GPU. Re-running LM decoding or the ensemble needs the emissions, which a training or
  `retest.py` run writes to `test_outputs/` and `valfull_outputs/`.
- **Insertion/deletion names are swapped in the logs.** The released `CharacterErrorRates` edits the prediction
  into the target, so the logged `IER` is the model's *deletion* rate and `DER` its *insertion* rate. Logged
  `results.json` files keep the released names; `runs.csv`, `analyze_errors.py` and the paper use the model's
  point of view (`model_error_counts` in [emg2qwerty/metrics.py](emg2qwerty/metrics.py)).
- **Selection used val only, but test was visible.** Checkpoints, tuned configs, ensembles and LM weights were
  selected on the validation session. Every run also evaluated the test session when it finished, so test numbers
  were visible during development. The 1 kHz half of the tuning grid was added after seeing E3's val and test
  results; `select_tuned.py` also records the choice on the pre-planned 2 kHz half. Both are disclosed in the
  paper (and in [docs/PLAN.md](docs/PLAN.md) §6).
- **Training is deterministic on our setup.** Runs are seeded (`pl.seed_everything(seed, workers=True)`).
  Retraining an identical config gave byte-identical val and test predictions:
  `e4_data/bilstm_n16` vs `e3_resolution/bilstm_hop16_s1501`, and `supp_days/bilstm_all16_s2` vs
  `e3_resolution/bilstm_hop16_s2`. `trainer.deterministic` is not set, so other GPUs or library versions may
  differ.
- **No pretrained weights.** We did not use `generic.ckpt` or any public model trained on this subject's data.
  `generic.ckpt` was trained on this subject's course val and test sessions
  ([survey](docs/reports/emg2qwerty%20相关工作与方法调研.md)), so we removed the released checkpoints (commit
  `60c6eb8`) and trained every model from random initialization.

## Acknowledgements

Based on the ECE C147/247 course starter repo by Calvin Pang and joe-lin-tech
([joe-lin-tech/emg2qwerty](https://github.com/joe-lin-tech/emg2qwerty)), which is built on Meta's
[emg2qwerty](https://github.com/facebookresearch/emg2qwerty) (code, dataset, TDS baseline, CTC decoders and the
WikiText-103 6-gram character LM in `models/lm/`).

## License

emg2qwerty is CC-BY-NC-SA-4.0 licensed, as found in the LICENSE file.

## Citing emg2qwerty

```
@misc{sivakumar2024emg2qwertylargedatasetbaselines,
      title={emg2qwerty: A Large Dataset with Baselines for Touch Typing using Surface Electromyography},
      author={Viswanath Sivakumar and Jeffrey Seely and Alan Du and Sean R Bittner and Adam Berenzweig and Anuoluwapo Bolarinwa and Alexandre Gramfort and Michael I Mandel},
      year={2024},
      eprint={2410.20081},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2410.20081},
}
```
