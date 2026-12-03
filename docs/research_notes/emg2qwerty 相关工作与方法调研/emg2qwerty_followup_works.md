# Academic follow-up work on emg2qwerty (Oct 2024 – Dec 3, 2026): models, protocols, CERs, findings

Scope note (how this catalogue was built, as of 2026-12-03):
- Semantic Scholar lists 53 papers citing arXiv 2410.20081; most only cite it as background — [S2 citations API](https://api.semanticscholar.org/graph/v1/paper/arXiv:2410.20081/citations?fields=title,authors,year,venue,externalIds,abstract&limit=1000). An arXiv full-record search for "emg2qwerty" returns 6 records (dataset paper, SplashNet, MyoText, MyoCodec, NHN, Typing Matters) — [arXiv API query](https://export.arxiv.org/api/query?search_query=all:emg2qwerty).
- Every candidate with an arXiv HTML version was opened and its full text searched for "emg2qwerty"/CER. Papers that only cite emg2qwerty are listed separately. The EMNLP 2026 paper was found by web search; it was not yet in the Semantic Scholar citation list, so coverage of late-2026 venue papers may be incomplete.
- Protocol vocabulary used below (from SplashNet/NHN): **generic / zero-shot** = one model trained on the 100 official training users and tested on the 8 held-out users; **personalized / fine-tuned** = that generic model fine-tuned separately on each of the 8 held-out users; **TDT** = test-domain *test* sessions (2 per held-out user, 16 total); **TDV** = those users' validation sessions; **ODV** = SplashNet's "other-domain validation" users. Decoding is either **greedy** (no LM) or **beam** (backspace-aware CTC beam search with a 6-gram character LM trained on WikiText-103, as in the original paper) — [NHN §4](https://arxiv.org/html/2610.07713), [SplashNet §4.5–4.6](https://arxiv.org/html/2506.12356v2).

## Q1. Which papers/preprints use emg2qwerty for model development, and what did each do?

### Takeaway
About ten works since mid-2025 train or evaluate models on emg2qwerty. On the official protocol (8 held-out users, test sessions), generic CER has dropped from the baseline's 51.78% (beam) / 55.38% (greedy) to 19.94% (beam; CNN–Conformer, EMNLP 2026). Personalized CER has dropped from 6.95% to 3.43% (beam), and to 2.01% with a fine-tuned LLM corrector under a separate windowed protocol. The most recent preprints (Oct–Nov 2026) are NHN, Typing Matters and MyoCodec. Several headline numbers come from non-standard protocols and cannot be compared with the official ones: MyoText's 5.4%, EMG-FM-Bench's 19.7%, and Typing Reinvented's "online" CERs.

### Cited Findings

#### A. Leaderboard on the official split (8 held-out users, TDT; mean over users)
Generic / zero-shot:

| System (paper) | Encoder / frontend | Params | Greedy CER | Beam CER | Source |
|---|---|---|---|---|---|
| emg2qwerty baseline (Sivakumar et al. 2024) | log-spectrogram + rotation-inv. MLP + TDS-Conv | 5.29M | 55.38 | 51.78 | [SplashNet Table 3](https://arxiv.org/html/2506.12356v2) |
| SplashNet-mini (Hadidi et al., NeurIPS 2025) | 6-band spectrogram + RTN + ACM + split-and-share TDS | 1.38M | 45.26 | 36.41 | [SplashNet Table 3](https://arxiv.org/html/2506.12356v2) |
| SplashNet (upscaled) | same, wider | 2.58M | 44.78 | 35.67 | [SplashNet Table 3](https://arxiv.org/html/2506.12356v2) |
| Transformer Small (Mehlman et al. 2025) | raw sEMG + conv featurizer + causal Transformer | 5.4M | 35.2 (decoding not stated; others list it as greedy) | – | [Mehlman Table 2](https://arxiv.org/html/2507.22094v1) |
| Transformer Tiny, distilled from Large | same | 2.2M | 31.9 | – | [Mehlman Table 3](https://arxiv.org/html/2507.22094v1) |
| Transformer Large | same | 109M | 30.5 | – | [Mehlman Table 2](https://arxiv.org/html/2507.22094v1) |
| NHN (Wang et al. 2026, arXiv) | raw waveform + causal whitening + multi-timescale encoder + TDS head | 0.88M | 38.62 | 28.75 | [NHN Table 2](https://arxiv.org/html/2610.07713) |
| CNN–Conformer full (Wang, Shu, Koike, EMNLP 2026) | raw sEMG multi-scale CNN + split-and-share Conformer + keyboard-state aux. loss | 9.8M | 29.58 | **19.94** | [EMNLP 2026 Table 1](https://aclanthology.org/2026.emnlp-main.598.pdf) |
| Typing Matters (Durgam et al. 2026, arXiv) | pooled log-spectrogram + causal running norm + Mamba (selective SSM); typing-LM fusion | 8.06M + 8.18M LM | 36.69 (greedy readout) | 25.13 (prefix beam + learned typing LM, not the 6-gram) | [Typing Matters Tables 1–2](https://arxiv.org/html/2611.18464) |
| Mehlman Large + Typing Matters' typing LM | – | 109.54M + 8.18M | – | 26.77 | [Typing Matters Table 1](https://arxiv.org/html/2611.18464) |

Personalized (generic model fine-tuned per held-out user), TDT:

| System | Greedy | Beam | Source |
|---|---|---|---|
| TDS baseline | 11.28 | 6.95 | [EMNLP Table 1](https://aclanthology.org/2026.emnlp-main.598.pdf); [SplashNet Table 4](https://arxiv.org/html/2506.12356v2) |
| SplashNet (shared) | 12.39 | 5.51 | [NHN Table 2](https://arxiv.org/html/2610.07713) |
| SplashNet-mini (shared) | 13.22 | 5.87 | [NHN Table 2](https://arxiv.org/html/2610.07713) |
| Transformer Tiny / Small / Large (Mehlman) | 9.7 / 7.9 / 6.8 (their TDS reference: 11.39) | – | [Mehlman Table 2](https://arxiv.org/html/2507.22094v1) |
| Distilled Tiny / Small, then personalized | 8.6 / 7.1 | – | [Mehlman Table 3](https://arxiv.org/html/2507.22094v1) |
| NHN | 9.41 | 3.83 | [NHN Table 2](https://arxiv.org/html/2610.07713) |
| CNN–Conformer full (EMNLP 2026) | 6.45 | **3.43** | [EMNLP Table 1](https://aclanthology.org/2026.emnlp-main.598.pdf) |

#### B. Per-paper catalogue (chronological)

1. **SplashNet** — Nima Hadidi, Jason Chan, Ebrahim Feghhi, Jonathan C. Kao (UCLA). "SplashNet: Split-and-Share Encoders for Accurate and Efficient Typing with Surface Electromyography." NeurIPS 2025 main track; arXiv 2506.12356 (v2, Nov 2025). Code and checkpoints: github.com/nhadidi/SplashNet — [arXiv HTML](https://arxiv.org/html/2506.12356v2); [NeurIPS poster](https://neurips.cc/virtual/2025/poster/119272); [proceedings](https://papers.nips.cc/paper_files/paper/2025/hash/f29af347aedbdaa316043aa8457a8fb6-Abstract-Conference.html)
   - Method: three changes to the TDS baseline — [SplashNet §4](https://arxiv.org/html/2506.12356v2).
     - **Reduced spectral granularity (RSG):** 33 → 6 frequency bands.
     - **Rolling Time Normalization (RTN):** a causal, per-feature cumulative z-score that replaces batch-norm, with statistics frozen over a 1 s (125-frame) warm-up.
     - **Aggressive Channel Masking (ACM):** per-electrode frequency masks on the 6-band features in 2/3 of mini-batches. One mask erases a whole electrode with p = 0.5; two masks with p = 0.75.
     - **Split-and-Share encoder:** each hand is processed by a weight-shared stream, and the streams are merged at the final linear layer.
   - Protocol: official 100/8-user split, generic zero-shot and per-user fine-tuning; greedy and 6-gram beam reported. The authors also add an "other domain validation" set built from 4 single-session training-pool users. Their reason: the official generic validation sessions come from training users, so selecting on them "encourages models that memorize participant-specific idiosyncrasies" — [SplashNet §4.6](https://arxiv.org/html/2506.12356v2)
   - Results:
     - Zero-shot TDT beam: 51.78 → 36.41 (mini) → 35.67 (SplashNet). Fine-tuned TDT beam: 6.95 → 5.87 → 5.51. The headline claims are 31% and 21% relative improvements — [SplashNet abstract & Tables 2–3](https://arxiv.org/html/2506.12356v2)
     - Under greedy decoding the fine-tuned SplashNet variants are *worse* than the baseline (about 12.1–13.2 vs 11.28 TDT). The authors attribute this partly to the aggressive masking on reduced spectral features — [SplashNet §5.2, Table 4](https://arxiv.org/html/2506.12356v2)
   - Code and checkpoints are public. The paper notes the encoder still merges both wrists at the output layer, so it is not fully on-band — [SplashNet §6](https://arxiv.org/html/2506.12356v2)

2. **Scaling and Distilling Transformer Models for sEMG** — Nicholas Mehlman (USC), Jean-Christophe Gagnon-Audet, Michael Shvartsman, Kelvin Niu, Alexander H. Miller, Shagun Sodhani (Meta FAIR). arXiv 2507.22094 (Jul 2025). Semantic Scholar lists the venue as Transactions on Machine Learning Research (not checked on OpenReview). Code: github.com/facebookresearch/fairemg — [arXiv HTML](https://arxiv.org/html/2507.22094v1); [S2 metadata](https://api.semanticscholar.org/graph/v1/paper/arXiv:2410.20081/citations?fields=title,authors,year,venue,externalIds,abstract&limit=1000)
   - Model: raw 2 kHz sEMG → 3-layer conv featurizer (instance norm, strides 5-2-2 → 100 Hz) → causal Transformer encoder → linear CTC head. Windows are 4 s plus 900 ms past and 100 ms future padding. A grid of hidden sizes 128–1024 × 2–10 layers up to 109M parameters, plus logit distillation (Hinton-style) from the Large model — [Mehlman §3.1–3.2, App. B](https://arxiv.org/html/2507.22094v1)
   - Protocol: official split. Reports generic cross-user and personalized results (fine-tune for 100 epochs, select on validation CER, report test CER). The paper never mentions LM/beam decoding, and later papers list these numbers as greedy — [Mehlman App. B.4](https://arxiv.org/html/2507.22094v1); [EMNLP Table 1 caption](https://aclanthology.org/2026.emnlp-main.598.pdf)
   - Results: generic 30.5 (Large) vs TDS 55.57; distillation gives Tiny 31.9 at about 50× fewer parameters; personalized Large 6.8 vs TDS 11.39 — [Mehlman Tables 2–3](https://arxiv.org/html/2507.22094v1)

3. **Typing Reinvented: Towards Hands-Free Input via sEMG** — Kunwoo Lee, Dhivya Sreedhar, Pushkar Saraf, C. Lee, Kateryna Shapovalenko. arXiv 2511.18213 (Nov 2025) — [arXiv HTML](https://arxiv.org/html/2511.18213)
   - Model: keeps the baseline log-spectrogram front-end and rotation-invariant MLP, and makes the encoder strictly causal. Two variants: TDS + 2-layer Transformer (FFN 2048), and a 3-layer, 6-head Conformer. Decoding options: greedy, 6-gram beam, Flan-T5 or GPT-4 Turbo correction at space or sentence level — [Typing Reinvented §4](https://arxiv.org/html/2511.18213)
   - Results:
     - Generic CER, "online" (sliding 4 s windows) / "offline" (whole sequence): causal TDS 24.98 / 58.32; TDS + Transformer 21.60 / 44.43; Conformer 20.34 / 43.21.
     - Personalized offline: acausal TDS 10.86 vs causal Conformer 10.10.
     - Best LM row: GPT-4 Turbo sentence-level correction on greedy output, 22.71% "personalized offline."
     — [Typing Reinvented Table 2](https://arxiv.org/html/2511.18213)
   - Caveat: protocols are unclear. Online CER is far lower than offline CER for the same model, and the LM-correction rows (22.7–45.6%) sit in the "personalized" column even though the personalized greedy baseline is 10.86% — [Typing Reinvented Table 2](https://arxiv.org/html/2511.18213)

4. **MyoText** — Meghna Roy Chowdhury, Shreyas Sen, Yi Ding (Purdue). "From Muscle to Text with MyoText: sEMG to Text via Finger Classification and Transformer-Based Decoding." arXiv 2601.03098 (Jan 2026). Formatted in an IMWUT template; acceptance not verified — [arXiv HTML](https://arxiv.org/html/2601.03098)
   - Pipeline:
     - Uses ground-truth keystroke timestamps to cut ±1 s segments around each keypress (oracle segmentation).
     - A CNN–BiLSTM–Attention classifier predicts 8 fingers; an ergonomic QWERTY prior builds letter/word candidates.
     - A fine-tuned T5-base reconstructs the sentence.
     — [MyoText §4.1, §5.1](https://arxiv.org/html/2601.03098)
   - Results on a 30-user subset:
     - Finger accuracy: 85.45% cross-validation, 81.4% leave-one-user-out on 5 users.
     - Direct 26-letter classification: 51.2% CV, 28.5% LOUO.
     - Sentence-level CER 5.4% (WER 6.5%) — [MyoText Table 6, §5.1.2](https://arxiv.org/html/2601.03098)
   - Caveat: MyoText states the emg2qwerty baseline gives "64% CER (i.e., 36% per-character accuracy, since CER=1-accuracy)" on the same 30 users. That definition is incorrect, and the EMNLP 2026 paper says MyoText's numbers "are not directly comparable to the official full-session emg2qwerty benchmark" — [MyoText §5.4](https://arxiv.org/html/2601.03098); [EMNLP §2](https://aclanthology.org/2026.emnlp-main.598.pdf)

5. **Ortone et al. 2026, BSPC** — A. Ortone, M. Fabre, R. Massa, A. Mazzoni, G. Desoli, C. M. Oddo, E. Neftci. "Efficient sEMG decoding with hybrid, multi-timescale neural networks." *Biomedical Signal Processing and Control* 128:111215 (2026), DOI 10.1016/j.bspc.2026.111215 — [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S1746809426017696); citation verified in [NHN references](https://arxiv.org/html/2610.07713)
   - NHN describes it as "linear state-space models for typing" and excludes it from quantitative comparison "because evaluation protocols differ" — [NHN §2](https://arxiv.org/html/2610.07713)
   - **UNVERIFIED (paywalled; seen only in a search-engine snippet of the highlights):** structured linear SSMs as an efficient baseline for raw-sEMG decoding on emg2qwerty, SNN variants that exploit sparsity, and RNNs as the best accuracy–efficiency trade-off. No CER numbers were verified.

6. **MyoCodec: A Streaming Neural Codec for Electromyography** — Jihwan Lee, Kleanthis Avramidis, Junhyeok Lee, Tiantian Feng, Najim Dehak, et al. arXiv 2609.36687 (Sep 29, 2026) — [arXiv HTML](https://arxiv.org/html/2609.36687)
   - Model: causal Transformer + residual-VQ codec producing 50 Hz tokens at 2.4 kb/s per channel, trained on 12 public EMG datasets. Downstream emg2qwerty model: frozen codec features → rotation-invariant MLP → 4-layer causal Transformer → CTC. No SpecAugment or jitter. Beam width 50, LM weight 2.0, 6-gram LM — [MyoCodec App. D](https://arxiv.org/html/2609.36687)
   - CER (greedy seen / greedy unseen / beam seen / beam unseen):

     | Representation | Greedy seen | Greedy unseen | Beam seen | Beam unseen |
     |---|---|---|---|---|
     | Log-spectrogram | 24.02 | 52.98 | 16.86 | 48.57 |
     | TinyMyo | 21.16 | 50.02 | 14.48 | 44.55 |
     | BioCodec | 18.52 | 51.87 | 13.07 | 47.78 |
     | MyoCodec | 18.43 | 50.47 | 12.74 | 45.77 |

     — [MyoCodec Table 3](https://arxiv.org/html/2609.36687). The exact definition of "seen subjects" was not verified.

7. **EMG-FM-Bench** — Tianhao Wu, Jiawei Yu, Xiangdong Hu, Xuying Wu, Hongyu Wu, Sidharth Anupkrishnan, et al. arXiv 2610.06450 (v2, Oct 13, 2026) — [arXiv HTML](https://arxiv.org/html/2610.06450)
   - Setup: emg2qwerty is the benchmark's only sequence task. Non-overlapping 3 s windows resampled to 1 kHz, CTC loss. Pretrained time-series foundation models are fine-tuned.
   - CER: Chronos-2-B 19.7, Chronos-2-S 24.0, MOMENT-B 24.4, MOMENT-S 26.8, UniTS 29.8, Lag-Llama 38.0; PatchTST, TimesFM and BRANT 46.8–54.9 — [EMG-FM-Bench §4.5, Table 6](https://arxiv.org/html/2610.06450)
   - Partitioning is per-subject (about 70/15/15 contiguous blocks) within a pool of about 90% of subjects, so the results are in-distribution. It was not verified that emg2qwerty used exactly this scheme. Not comparable to the official benchmark — [EMG-FM-Bench App. B.4](https://arxiv.org/html/2610.06450)

8. **Neuromotor Hierarchy Network (NHN)** — He Wang, Hongyuan Qi, Zhaoxian Zhang, Jinbin Luo, Linyi He, M. Motani, et al. arXiv 2610.07713 (v3, Oct 2026) — [arXiv HTML](https://arxiv.org/html/2610.07713)
   - Model: raw waveform → "measurement adaptation" (causal partial whitening plus a log-std intensity path) → parameter-efficient spatiotemporal encoder with multi-timescale history → latent "motor primitive" state at 100 Hz, with a backbone shared between wrists → TDS head with CTC — [NHN §3.1, §4](https://arxiv.org/html/2610.07713)
   - Protocol: SplashNet's splits and evaluation; greedy and 6-gram beam (WikiText-103 LM).
   - Results: zero-shot TDT 38.62 greedy / 28.75 beam; fine-tuned TDT 9.41 / 3.83; 0.88M parameters and 17.85 GFLOPs per 30 s. These are 19.40% and 30.42% relative beam reductions vs SplashNet — [NHN Table 2, §5.1](https://arxiv.org/html/2610.07713)
   - NHN does not compare against the EMNLP 2026 or Typing Matters numbers.

9. **sEMG Typing Transcription with Conformer Encoding and Beam-Aware LLM Correction** — Yuanxi Wang, Lun Shu, Yasuharu Koike (Institute of Science Tokyo). EMNLP 2026 main, pp. 13763–13780 — [ACL Anthology](https://aclanthology.org/2026.emnlp-main.598/); [PDF](https://aclanthology.org/2026.emnlp-main.598.pdf)
   - Frontend: raw 2 kHz sEMG in 4 s windows (+900/100 ms context), band-rotation and temporal-jitter augmentation.
     - Multi-scale 1-D CNN (kernels 7/11/15, instance norm), total stride 20 → about 100 Hz.
     - Split-and-share Conformer (shared weights across wrists).
     - Auxiliary heads predicting hand-specific keyboard position and typing activity (λ_pos = 0.29, λ_act = 0.01).
     - CTC with backspace-aware 6-gram beam search.
     — [EMNLP §3.2](https://aclanthology.org/2026.emnlp-main.598.pdf)
   - Protocol: official split (100 train users, 8 held-out); personalized = generic fine-tuned per held-out user; each test session decoded whole — [EMNLP §4.1](https://aclanthology.org/2026.emnlp-main.598.pdf)
   - Cumulative ablation (generic greedy / generic beam / personalized greedy / personalized beam):

     | Variant | Generic greedy | Generic beam | Pers. greedy | Pers. beam |
     |---|---|---|---|---|
     | CNN–Conformer | 33.40 | 24.14 | 8.01 | 4.75 |
     | + multi-scale CNN | 32.59 | 23.70 | 8.21 | 4.76 |
     | + split-and-share | 30.58 | 20.92 | 6.59 | 3.46 |
     | + keyboard-state auxiliary supervision | 29.58 | 19.94 | 6.45 | 3.43 |

     — [EMNLP Table 1](https://aclanthology.org/2026.emnlp-main.598.pdf)
   - Causality of the Conformer was not verified.

10. **Typing Matters: Muscle, Language and Typing Behaviour in Live Keystroke Decoding from sEMG** — Abhilash Durgam, Nyle Siddiqui, Mubarak Shah, Qiushi Fu (UCF). arXiv 2611.18464 (v2, Nov 16, 2026). The most recent work found — [arXiv HTML](https://arxiv.org/html/2611.18464)
   - Model: per-electrode log-STFT pooled into broad bands → causal running mean/variance normalization → rotation-invariant MLP per hand → stacked selective-SSM (Mamba-style) blocks with zero lookahead. Each whole session is decoded in one pass with the state never reset. "Session-stateful" training carries the SSM state and normalization statistics across chunks — [Typing Matters §3.2](https://arxiv.org/html/2611.18464)
   - The encoder is fused with an 8.18M autoregressive "typing model" by CTC prefix beam search. The typing model is trained on WikiText rewritten as human-like keystrokes, with typos, backspaces and line breaks sampled from an error process fitted to the Aalto typing data. It never sees emg2qwerty text — [Typing Matters §3.3](https://arxiv.org/html/2611.18464)
   - Result: cross-user CER 25.13 ± 0.51 (16 test sessions, 8 users, 5 seeds), vs the prior best of 30.5 — [Typing Matters Table 1](https://arxiv.org/html/2611.18464)

#### C. Works that use emg2qwerty only as pretraining data (no emg2qwerty CER reported)
- **PhysioWave** (Yanlong Chen et al., NeurIPS 2025): its EMG pretraining set includes EMG2Pose and EMG2Qwerty; downstream evaluation is NinaPro DB5, EPN-612 and UCI gesture classification — [PhysioWave HTML](https://arxiv.org/html/2506.10351)
- **PhysioWave-T** (arXiv 2611.08969, Nov 2026): the sEMG encoder is pretrained on 5.1M one-second windows, including 2,359,161 from emg2qwerty — [PhysioWave-T HTML](https://arxiv.org/html/2611.08969)
- **BioCodec** ("Neural Codecs as Biosignal Tokenizers," Avramidis et al., arXiv 2510.09095): the EMG codec is pretrained on emg2qwerty; downstream evaluation is Ninapro DB2/3/5 and EMG MCS — [BioCodec HTML](https://arxiv.org/html/2510.09095)
- **EMGBlend** (arXiv 2609.25582): emg2qwerty is part of a 462,980-window pretraining pool; downstream tasks are gesture and force — [EMGBlend HTML](https://arxiv.org/html/2609.25582)
- **LiteEMG-FM** (arXiv 2610.02497) was withdrawn by its authors ("experimental evaluation and validation are insufficient") — [arXiv record](https://arxiv.org/abs/2610.02497)
- **NeuroRVQ** (arXiv 2510.13068): cites emg2qwerty, but no HTML full text was available to check usage — [arXiv abstract](https://arxiv.org/abs/2510.13068)
- **Cite only (checked full text):** ReactEMG (2506.19815), LowKeyEMG (2507.19736; a 7-key reduced-keyset EMG typing system using its own real-time data and the RWKV LM; SplashNet's first author is a co-author), SPECTRE (2512.22481), EMGFlow (2604.13685), Learning Without Augmenting (2510.22655), and Hadidi et al. 2026 on emg2pose (2603.08212) — [LowKeyEMG abstract](https://arxiv.org/abs/2507.19736); [S2 citation list](https://api.semanticscholar.org/graph/v1/paper/arXiv:2410.20081/citations?fields=title,authors,year,venue,externalIds,abstract&limit=1000)

### Inferences
- The strongest verified official-protocol numbers are EMNLP 2026's CNN–Conformer: 19.94% generic beam and 3.43% personalized beam. NHN (28.75 / 3.83) and Typing Matters (25.13, causal, learned typing LM) are close behind and were published around the same time. None of the three compare against each other, so no single SOTA claim is fully settled.
- Ideas that recur across independent groups: causal per-session normalization (SplashNet's RTN, Typing Matters' running statistics, NHN's causal whitening), sharing one encoder across both wrists (SplashNet, EMNLP, NHN), and raw-waveform learned frontends (Mehlman, EMNLP, NHN). These are the best-supported directions.
- SplashNet comes from Jonathan C. Kao's lab at UCLA ECE. It is plausible that this course is connected to that lab — unverified.

### Gaps
- Google Scholar "cited by" and IEEE Xplore could not be queried directly. Semantic Scholar's list lagged (it missed the EMNLP 2026 paper), so late-2026 conference and journal papers may be missing.
- Ortone et al. (BSPC 2026) is paywalled. Its architectures and CERs are unverified, beyond NHN's note that its protocol differs.
- MyoCodec's exact "seen vs unseen" split and EMG-FM-Bench's emg2qwerty partitioning were not fully verified.
- Student course reports were excluded by design, e.g. the GitHub project [06huange/EMG-to-Text-Transcription](https://github.com/06huange/EMG-to-Text-Transcription), whose README claims a 13.62% test CER for a Conformer (unverified, course scope).

## Q2. Architectures beyond TDS tried on emg2qwerty — which beat TDS, by how much, under which setting?

### Takeaway
Transformers, Conformers, an LSTM, ViT, selective SSMs (Mamba) and physiology-inspired multi-timescale encoders have all beaten TDS on generic cross-user CER. Much of the gain comes from the frontend (raw waveform + learned conv) and from normalization, not from the sequence model alone. In the one controlled comparison, a 10-layer LSTM matched, but did not beat, TDS once both used the same learned frontend.

### Cited Findings
- **Transformer vs TDS, parameter-matched (Mehlman):** generic CER Tiny (2.2M) 35.9, Small (5.4M) 35.2, Large (109M) 30.5, vs TDS-ConvNet (5.3M) 55.57. Gains continue up to 109M parameters despite a fixed dataset size — [Mehlman Table 2, §4.2](https://arxiv.org/html/2507.22094v1)
- **Frontend × encoder ablation (generic CER, trained from scratch):** — [Mehlman Table 4](https://arxiv.org/html/2507.22094v1)

  | Encoder | Raw sEMG + CNN | Spectrogram + MLP |
  |---|---|---|
  | TDS | 45.84 | 56.78 |
  | Transformer | 36.96 | 45.15 |

  The learned featurizer is worth 10.94 (TDS) and 8.19 (Transformer) points; the encoder swap is worth 8.88–11.63 points.
- **Other architectures, generic CER (about 5M parameters, same raw+CNN featurizer):** Time-CNN (5.9M) 70.14; **LSTM (unidirectional, 10 layers, 5.3M) 45.96**; ViT 34.73–37.29. The authors note the LSTM gain over TDS "may largely be due to the enhanced featurizer," because TDS with the same raw featurizer scores about 45. The hidden size is given as 256 in the text and 128 in Table 19 (inconsistent) — [Mehlman App. C.1, Tables 18–19](https://arxiv.org/html/2507.22094v1)
- **Conformer (EMNLP 2026):** the CNN–Conformer alone reaches 33.40 greedy / 24.14 beam generic, vs TDS 55.38 / 51.78. Full system: 29.58 / 19.94 generic; 6.45 / 3.43 personalized — [EMNLP Table 1](https://aclanthology.org/2026.emnlp-main.598.pdf)
- **Causal Conformer and TDS+Transformer (Typing Reinvented):** generic offline 43.21 (Conformer) and 44.43 (TDS+Transformer), vs causal TDS 58.32 — [Typing Reinvented Table 2](https://arxiv.org/html/2511.18213)
- **Selective SSM / Mamba (Typing Matters):** the causal Mamba encoder alone (greedy readout) gives 36.69 generic, and 25.13 with typing-LM fusion — [Typing Matters Table 2](https://arxiv.org/html/2611.18464)
- **Split-and-share TDS (SplashNet):** zero-shot beam 35.67 vs 51.78. In zero-shot greedy decoding, the joint-hand RTN+ACM model (43.80 TDT) beat the split-and-share models (45.26). The authors' explanation is that joint-hand encoders learn a stronger implicit LM across hands, which becomes redundant once a 6-gram LM is added — [SplashNet App. A.3](https://arxiv.org/html/2506.12356v2)
- **NHN:** 0.88M parameters; zero-shot 38.62 / 28.75 and fine-tuned 9.41 / 3.83 (greedy / beam). NHN itself notes that "The Transformer baselines achieve lower TDT greedy CER, but with larger parameter counts and greater computation" — [NHN §5.1, Table 2](https://arxiv.org/html/2610.07713)
- **Efficiency and on-device:**
  - SplashNet-mini: 1.38M parameters, 36.84 GFLOPs per 30 s, vs baseline 5.29M / 61.61 — [SplashNet Table 2](https://arxiv.org/html/2506.12356v2)
  - Mehlman inference: Large 26.966 ms vs Small 5.7 ms per sample — [Mehlman §4.3](https://arxiv.org/html/2507.22094v1)
  - TinyMyo, a 3.6M-parameter EMG foundation model, runs on the GAP9 MCU, but its own paper reports no emg2qwerty results. MyoCodec used it as an emg2qwerty frontend — [TinyMyo abstract](https://arxiv.org/abs/2512.15729); [MyoCodec Table 3](https://arxiv.org/html/2609.36687)
- **Not found:** no verified attention-seq2seq or RNN-T model, and no spiking-network CER on emg2qwerty. The SNN/SSM/RNN comparison in Ortone et al. (BSPC 2026) is unverified (see Q1).

### Inferences
- For the course's required recurrent-vs-baseline comparison, the most relevant published data point is that an LSTM matches TDS once both use the same frontend (45.96 vs 45.84, generic). Recurrent models are therefore competitive but not clearly superior on the generic task. Selective SSMs (Mamba) that carry state across a whole session look like the strongest recurrent-family option (Typing Matters).
- The frontend matters as much as the encoder. Any architecture comparison should hold the frontend fixed (spectrogram vs raw + conv), or the result will be confounded — Mehlman showed exactly this confound.
- The SplashNet greedy-vs-beam reversal suggests that the ranking of architectures can change with the decoder. A project evaluated with greedy decoding should not assume beam-search rankings carry over.

### Gaps
- All architecture comparisons above are multi-user (100-user generic or generic → fine-tuned). No verified paper compares architectures for single-user, train-from-scratch models — the course setting.
- No GRU or BiLSTM CTC results on the official protocol were found. MyoText's BiLSTM is a per-keystroke classifier, and EMG-FM-Bench lists a BiLSTM reference, but no emg2qwerty CER for it was verified.

## Q3. Self-supervised pretraining / foundation models with emg2qwerty results

### Takeaway
Few foundation-model papers report emg2qwerty CER, and those that do use non-standard protocols. The evidence that self-supervised pretraining helps on emg2qwerty is thin. The best-supported "pretraining" benefit is simply supervised generic training on 100 users followed by fine-tuning.

### Cited Findings
- **MyoCodec** (frozen codec tokens + causal Transformer, no augmentation): it beats the log-spectrogram front-end on "seen" subjects (beam 12.74 vs 16.86), but the margin on unseen subjects is small (45.77 vs 48.57). TinyMyo's continuous features are best on unseen subjects (44.55 beam) — [MyoCodec Table 3](https://arxiv.org/html/2609.36687)
- **EMG-FM-Bench:** after fine-tuning, the time-series FMs range widely on emg2qwerty, from Chronos-2-B 19.7 to BRANT/TimesFM/PatchTST at 46.8–54.9. Model ranks on emg2qwerty correlate with gesture-classification ranks — [EMG-FM-Bench §4.5](https://arxiv.org/html/2610.06450)
- **Pretraining-only users** (PhysioWave, PhysioWave-T, BioCodec, EMGBlend) report no emg2qwerty CER — see Q1 part C.
- **Distillation as an alternative to SSL:** distilling a 109M supervised Transformer into small students gains 0.8–4.0 points of CER, i.e. 7–11% relative, in both generic and personalized settings — [Mehlman Table 3](https://arxiv.org/html/2507.22094v1)
- **Generic pretraining → fine-tuning:** the original paper initializes personalized models "either with random weights or with the weights of the generic model" — [emg2qwerty §5.2](https://arxiv.org/html/2410.20081v3). All follow-up personalized numbers (Q1 table A) use generic initialization.
- **Single-user / low-data regime:** no work found reports self-supervised pretraining gains specifically in a single-user or low-data emg2qwerty regime.

### Inferences
- For a single-user project, a pretrained codec or foundation-model encoder used as a frozen feature extractor (MyoCodec, BioCodec, TinyMyo checkpoints) is a feasible "stand-out" experiment. But the published evidence for it is mostly on seen or in-distribution users with no augmentation, so gains are uncertain.

### Gaps
- No paper found does masked-modelling or contrastive pretraining on emg2qwerty and then fine-tunes on a single user with limited data while reporting official-protocol CER.
- EMG-FM-Bench's emg2qwerty decoding mode (greedy vs LM) and exact split were not verified.

## Q4. Cross-user / cross-session adaptation on emg2qwerty

### Takeaway
The verified adaptation methods on emg2qwerty are mainly (a) causal per-session input normalization, (b) aggressive channel or band masking, (c) bilateral weight sharing, and (d) supervised fine-tuning of a generic model per user. No verified test-time-adaptation, domain-adversarial or user-embedding method on emg2qwerty was found.

### Cited Findings
- **RTN** (causal cumulative z-score per feature): the largest single zero-shot gain in SplashNet's ablation.

  | Variant | Zero-shot TDT greedy | Zero-shot TDT beam |
  |---|---|---|
  | +RSG | 52.27 | 47.18 |
  | +RSG +RTN | 46.07 | 39.15 |

  RTN also improved fine-tuning (beam 6.92 → 6.63, p = .028). It needs no calibration and adds essentially no latency — [SplashNet Tables 2–3, §2](https://arxiv.org/html/2506.12356v2)
- **ACM:** alone it improves zero-shot (beam 47.18 → 42.62) but *hurts* fine-tuning (7.45 vs 6.92). Combined with RTN it gives zero-shot 36.42 and fine-tuned 6.53. The authors' interpretation is that fine-tuned models rely more on user-specific higher-order correlations — [SplashNet §5.2, Table 3](https://arxiv.org/html/2506.12356v2)
  - ACM is robust to mask-width settings of 8–16. Removing RSG (keeping 33 bands) does not significantly hurt but costs more compute. RTN computed over 4 s sliding windows only at inference costs +1.3 TDT (SplashNet-mini 36.41 → 37.71), but only +0.28 when train and inference windows match — [SplashNet App. A.5](https://arxiv.org/html/2506.12356v2)
- **NHN's measurement adaptation** (causal partial whitening blending channel-wise normalization and joint whitening, plus a cumulative-mean-centred log-std intensity path) underlies its zero-shot 28.75 beam — [NHN §3.1, Table 2](https://arxiv.org/html/2610.07713)
- **Typing Matters** applies causal running normalization carried across the whole session (an appendix compares "State vs Normalization"). Resetting the decoder state every 32 s costs +3.20 CER; every 256 s costs +0.29 — [Typing Matters Table 4](https://arxiv.org/html/2611.18464)
- **Split-and-share across wrists** improves both settings in the EMNLP Conformer ablation: generic beam 23.70 → 20.92, personalized beam 4.76 → 3.46 — [EMNLP Table 1](https://aclanthology.org/2026.emnlp-main.598.pdf)
- **Validation-protocol critique:** official generic validation sessions come from training users, so they are a poor proxy for zero-shot. For the baseline, "train-domain val" greedy CER is 22.51 while zero-shot TDT is 55.38 — [SplashNet §4.6, Table 3](https://arxiv.org/html/2506.12356v2)
  - Holding out 18 more users for validation (78 training users) raised zero-shot TDT, e.g. Share 38.45 vs 36.41 with 96 users — [SplashNet App. A.8](https://arxiv.org/html/2506.12356v2)
- **Personalization of distilled students:** personalizing the distilled Tiny/Small models gave 8.6 / 7.1, vs 9.7 / 7.9 without distillation — [Mehlman Table 3](https://arxiv.org/html/2507.22094v1)
- **Split membership of the course's subject:** user **89335547** is part of the official *generic training pool*, not one of the 8 held-out personalization users. In the repo's `generic.yaml` it has 16 sessions under `train:` and 2 under `val:` — [emg2qwerty generic.yaml](https://github.com/facebookresearch/emg2qwerty/blob/main/config/user/generic.yaml)

### Inferences
- Because user 89335547's 16 training sessions are in the official generic training set, and its 2 remaining sessions in the generic validation set, any public generic checkpoint trained on the official split (Meta's baseline, SplashNet's checkpoints) has trained on this user's data and selected checkpoints on what are likely the course's val/test sessions. Using such checkpoints for "pretrain + fine-tune" would leak. A clean pretraining experiment would retrain generic models with 89335547 excluded.
- Published personalized CERs (3.4–7%) are for *other* users, *fine-tuned from a 100-user model*, mostly *with a 6-gram LM*. They are not a fair target for a from-scratch, greedy-decoded single-user model with ~30% val CER.
- For a single-user, cross-session setting, RTN-style causal per-session normalization is the cheapest verified idea to test. In SplashNet it helped even in the fine-tuned, within-user setting, where ACM did not.

### Gaps
- No emg2qwerty results were found for test-time adaptation (entropy minimization, BN statistics adaptation), domain-adversarial training, user-embedding conditioning, or few-shot calibration beyond full fine-tuning.
- EMG-FM-Bench's five-shot target-cohort adaptation results for emg2qwerty specifically were not verified.

## Q5. Language-model integration on emg2qwerty — measured CER gains

### Takeaway
LMs give very large gains, and LM-aware design is now a primary research axis. On zero-shot, a 6-gram beam cuts 4–10 points of CER, and a learned "typing-aware" LM fused into beam search cuts 11.6 points. A LoRA-fine-tuned LLM given beam N-best lists cuts personalized CER from 3.42 to 2.01. Untuned LLMs, or correctors that see only the 1-best output, do not help.

### Cited Findings
- **6-gram character LM beam vs greedy (official TDT), points of CER saved:**

  | System | Zero-shot greedy → beam | Fine-tuned greedy → beam |
  |---|---|---|
  | TDS | 55.38 → 51.78 | 11.28 → 6.95 |
  | SplashNet | 44.78 → 35.67 | 12.39 → 5.51 |
  | NHN | 38.62 → 28.75 | 9.41 → 3.83 |
  | EMNLP CNN–Conformer | 29.58 → 19.94 | 6.45 → 3.43 |

  — [NHN Table 2](https://arxiv.org/html/2610.07713); [EMNLP Table 1](https://aclanthology.org/2026.emnlp-main.598.pdf)
- **Typing-behaviour LM (Typing Matters)**, all with the same encoder and search (greedy readout 36.69):

  | LM prior trained on | CER | Change vs greedy |
  |---|---|---|
  | Measured keystrokes | 34.91 | −1.78 |
  | Plain prose | 33.62 | −3.07 |
  | Prose rewritten as realistic typing | 25.13 | −11.56 |
  | Rewriting with random errors | 28.46 | −8.23 |

  Adding the typing LM to Mehlman's Large encoder gives 30.5 → 26.77. The 8.18M typing model also beats a 6-gram on autocomplete: top-1 completion 69.2% vs 37.2% — [Typing Matters Tables 1–3, 5](https://arxiv.org/html/2611.18464)
- **Beam-aware LLM correction (EMNLP 2026),** windowed protocol: 4 s windows, top-20 hypotheses exported, top-10 from each of 3 consecutive windows given to the LLM.

  | Corrector | Generic CER / WER | Personalized CER / WER |
  |---|---|---|
  | None (windowed rank-1) | 22.56 / 58.86 | 3.42 / 17.51 |
  | Untuned Qwen3.5-9B | 22.66 / – | 3.72 / – |
  | Fine-tuned Flan-T5-base | 22.54 / – | 3.60 / – |
  | **LoRA-fine-tuned Qwen3.5-9B** | 19.65 / 44.09 | 2.01 / 9.11 |
  | Top-10 oracle | 16.16 / – | 1.18 / – |

  Applied to full-session output, the fine-tuned LLM gives 20.07 → 18.61 (generic) and 2.85 → 2.40 (personalized). Gains come mainly from fewer substitutions. Larger chunks (1 → 3 windows) and more candidates (top-1 → top-10) help, with saturation at top-20 — [EMNLP Table 2, §4.3–4.5](https://aclanthology.org/2026.emnlp-main.598.pdf)
- **Memorization check:** the LLM still improves inputs with low character-10-gram overlap with training references (23.22 → 21.25) — [EMNLP Table 3](https://aclanthology.org/2026.emnlp-main.598.pdf)
- **Cost:** CTC beam search takes a median 1475 ms per 4 s window, vs 3 ms for the CNN–Conformer forward pass. The LLM adds 357 ms per chunk — [EMNLP App. A.2](https://aclanthology.org/2026.emnlp-main.598.pdf)
- **Earlier LLM attempts (Typing Reinvented):** GPT-4 Turbo and Flan-T5 correction of a causal TDS gave 22.71–45.55% in an unclearly defined "personalized offline" setting — [Typing Reinvented Table 2](https://arxiv.org/html/2511.18213)
- **MyoText** uses a fine-tuned T5 as the sentence decoder over finger-constrained candidates. Its 5.4% CER depends on oracle keystroke segmentation — [MyoText §4.1, §5.1.2](https://arxiv.org/html/2601.03098)

### Inferences
- If the course allows any decoder change, adding the repo's 6-gram beam search is the single cheapest large improvement: about 4–10 points zero-shot and about half the CER after fine-tuning in published systems. Reporting both greedy and beam CER would also expose the SplashNet-style rank reversals.
- The newest finding is that the LM should model *typing* (typos, backspaces), not prose. A small character LM trained on synthetic typo-injected text is a feasible, distinctive project extension. Typing Matters shows that realistic error injection matters: random errors give 28.46 vs 25.13.

### Gaps
- No published measurement of LM gains for a *single-user, from-scratch* model was found.
- Typing Matters' prefix-beam weights and the EMNLP LM weight were not extracted in detail.

## Q6. Analyses of channels, sampling rate / spectral resolution, data quantity, latency/streaming, interpretability, error structure

### Takeaway
Available analyses suggest several things:
- Spectral resolution can be cut from 33 to 6 bands at no cost.
- Training-time channel dropout improves cross-user robustness.
- The task needs the full 32 channels rather than hand-averaged signals.
- Causal decoding with long carried-over state is feasible and often better than windowed decoding.
- Substitutions dominate the residual errors.

Direct sampling-rate ablations were not found.

### Cited Findings
- **Spectral resolution:** SplashNet's 6-band features match 33-band features. Removing RSG "does not significantly degrade performance but incurs higher compute and memory costs" — [SplashNet App. A.5](https://arxiv.org/html/2506.12356v2). Typing Matters also pools spectrogram bins into broad bands — [Typing Matters §3.2](https://arxiv.org/html/2611.18464)
- **Channels:**
  - Adjacent electrodes are strongly correlated, with influence extending up to two neighbouring channels; this motivates rotation invariance — [Typing Reinvented §3](https://arxiv.org/html/2511.18213)
  - Averaging each arm's signals into 2 channels dropped finger-classification accuracy to 40.3%, vs 71.2% with all 32 channels (CNN-LSTM) — [MyoText §5.1.1](https://arxiv.org/html/2601.03098)
  - ACM, which on average zeros out more than half the electrodes during training, improved zero-shot CER — [SplashNet §2, §4.3](https://arxiv.org/html/2506.12356v2)
- **Augmentation (raw-sEMG Transformer):**

  | Input masking | No rotation | With rotation |
  |---|---|---|
  | None | 36.24 | 36.92 |
  | Length 7 | 33.96 | 33.32 |
  | Length 15 | 33.05 | 34.77 |

  Masking helps by about 3 points; channel-rotation augmentation gives no substantive gain — [Mehlman Table 5](https://arxiv.org/html/2507.22094v1)
- **Bitrate / representation:** 50 Hz codec tokens at 2.4 kb/s per channel perform comparably to or better than 125 Hz log-spectrograms on emg2qwerty — [MyoCodec Table 3](https://arxiv.org/html/2609.36687). EMG-FM-Bench resampled to 1 kHz without an ablation — [EMG-FM-Bench App. B.4](https://arxiv.org/html/2610.06450)
- **Lookahead / latency:**
  - Decoding is best at −20 ms lookahead and slightly worse at 0 ms, then improves with more future context. The authors' hypothesis is that muscle activation precedes the keystroke and key-contact vibration adds artifacts — [MyoCodec §3.2, Fig. 3](https://arxiv.org/html/2609.36687)
  - The causal TDS baseline is "only slightly worse than the acausal version" — [Typing Reinvented §5](https://arxiv.org/html/2511.18213)
  - Typing Matters decodes with zero lookahead and argues that all published CERs are offline; resetting state every 32 s costs +3.2 CER — [Typing Matters §2, Table 4](https://arxiv.org/html/2611.18464)
- **Data quantity:** with 18 fewer training users (78 vs 96), zero-shot TDT beam CER rose by about 1.8–3.5 points across SplashNet variants (e.g. RTN 39.15 → 42.62; Share 36.41 → 38.45). This is confounded with the validation-set change — [SplashNet App. A.8](https://arxiv.org/html/2506.12356v2). Model scaling (2.2M → 109M) helps even with fixed data — [Mehlman §4.2](https://arxiv.org/html/2507.22094v1)
- **Interpretability:**
  - SplashNet: PSTHs of spectral features per key with and without RTN, plus UMAP of early representations — [SplashNet Fig. 1, App. A.7](https://arxiv.org/html/2506.12356v2)
  - NHN: learned motor-primitive activations, adaptive timescales and key-profile similarity — [NHN §5.2](https://arxiv.org/html/2610.07713)
  - MyoText: finger-specific waveform morphology — [MyoText §5.3](https://arxiv.org/html/2601.03098)
- **Error structure:**
  - Substitutions dominate CER and WER, especially in the generic setting; the LLM mainly fixes substitutions — [EMNLP Fig. 2](https://aclanthology.org/2026.emnlp-main.598.pdf)
  - MyoText's sentence errors fall into semantically similar substitutions, dropped proper nouns, and truncation — [MyoText §5.1.2](https://arxiv.org/html/2601.03098)
  - Typing Reinvented breaks CER into substitution, insertion and deletion components — [Typing Reinvented §4.4](https://arxiv.org/html/2511.18213)

### Inferences
- For the course's optional directions:
  - **Preprocessing / sampling-rate:** the spectral-band reduction (33 → 6 bands) and per-session normalization are the best-supported variants to try.
  - **Channel ablation:** structured electrode masking (ACM-style) is a published, testable idea with clear cross-user motivation. For a single user its effect is uncertain — ACM hurt in the fine-tuned setting without RTN.
  - **Streaming / latency:** a causal model with carried state (GRU/LSTM/Mamba trained statefully across chunks) would directly address a gap that Typing Matters highlights.

### Gaps
- No paper was found that systematically ablates the raw sampling rate (e.g., 2 kHz vs 1 kHz vs 500 Hz), the spectrogram hop or frame rate, or the number of training sessions for a single user on emg2qwerty.
- No per-key or per-finger CER breakdown on the official protocol was verified.
