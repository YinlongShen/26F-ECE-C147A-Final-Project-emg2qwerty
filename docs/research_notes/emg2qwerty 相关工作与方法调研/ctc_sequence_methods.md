# CTC sequence-modeling methods from ASR, handwriting/sign recognition and neural-signal BCIs, and how they transfer to small-data sEMG keystroke decoding (emg2qwerty, single subject)

Scope: these notes cover encoder choice, length mismatch, streaming/latency, CTC training tricks, regularization, and decoding. They are written for an emg2qwerty single-subject CTC project: 125 Hz frames, about 99 characters plus blank, 4-s training windows, and test decoding over a whole session.

Tags used below:
- **[snippet]**: the fact comes from a search-engine or abstract-level summary of the primary source, not from its full text.
- **[not re-fetched]**: a well-known paper that was cited but not opened during this research.
- **[unverified]**: not confirmed.

Arithmetic that applies published numbers to emg2qwerty is my own. It is always placed under "Inferences".

---

## 1. Encoder architectures for CTC and their small-data behaviour (TDS, BiLSTM/DeepSpeech2, Conformer family, conv families, Transformers, Mamba/SSMs)

### Takeaway
At few-hours scale, the safest encoders are:
- **Finite-receptive-field convolutional encoders** (TDS-style).
- **Recurrent encoders**, possibly behind a conv front-end (the DeepSpeech2-style CNN+RNN).

Neural BCI work with similar data volumes still finds GRU baselines hard to beat. Vanilla Transformers underperform at about 100 h (Miyazaki et al., LibriSpeech-100) and overfit more. They become competitive only when you add all of the following:
- convolution modules (Conformer-style);
- relative or rotary position information;
- very aggressive time masking or dropout;
- a small size.

One course-project paper reports that a 3-layer causal Conformer slightly beats the acausal TDS baseline on emg2qwerty personalized decoding. That paper was not peer-reviewed. Bidirectional Mamba matches Conformer at about 100 h and is more robust to long inputs. However, it has not beaten GRUs on small neural-decoding data.

### Cited Findings

**Project baseline facts (emg2qwerty)**
- **Dataset**: 1,135 sessions, 108 users, 346 hours. Citation: Sivakumar, Seely, Du, Bittner, Berenzweig, Bolarinwa, Gramfort, Mandel, "emg2qwerty: A Large Dataset with Baselines for Touch Typing using Surface Electromyography", NeurIPS 2024 Datasets & Benchmarks — [arXiv 2410.20081](https://arxiv.org/abs/2410.20081)
- **Features**: sEMG is sampled at 2 kHz on 16 electrode pairs per band (32 channels). The model uses 33 log-frequency spectral features per channel, computed every 8 ms (125 Hz) with a 32 ms window. A 2D BatchNorm is the first layer. A rotation-invariant module (linear + ReLU over electrode shifts −1/0/+1, averaged) outputs 384-d per band, and the two bands are concatenated — [emg2qwerty full text](https://arxiv.org/html/2410.20081v3)
- **Encoder and training**:
  - 4 TDS blocks with temporal kernel width 32 give a 1 s (125-frame) receptive field.
  - Training uses 4-s windows padded with 900 ms past and 100 ms future context.
  - Optimizer: Adam for 150 epochs. LR ramps linearly from 1e-8 to 1e-3 over 10 epochs, then cosine-anneals to 1e-6. Batch size is 32 per GPU.
  - CTC worked better empirically than cross-entropy.
  - Source: [emg2qwerty full text](https://arxiv.org/html/2410.20081v3)
- **Baseline CER (Table 3, test, mean ± std over 8 users)**:

  | Model | No LM | 6-gram char LM |
  |---|---|---|
  | Generic zero-shot | 55.38 ± 4.10 | 51.78 ± 4.61 |
  | Personalized from scratch | 15.38 ± 5.88 | 9.55 ± 5.16 |
  | Personalized fine-tuned from generic | 11.28 ± 4.45 | 6.95 ± 3.61 |

  Validation CER for the from-scratch model is 15.65 without LM and 11.03 with LM. The authors say models become usable at about 10% CER or less — [emg2qwerty full text](https://arxiv.org/html/2410.20081v3)

**Convolutional encoders**
- **TDS** (Hannun, Lee, Xu, Collobert, "Sequence-to-Sequence Speech Recognition with Time-Depth Separable Convolutions", 2019; usually cited as Interspeech 2019 — the arXiv page lists no venue):
  - The TDS block "dramatically reduces the number of parameters in the model while keeping the receptive field large".
  - The model is "an order of magnitude more efficient than a strong RNN baseline".
  - With a conv LM it beats the best prior seq2seq result on noisy LibriSpeech by >22% relative WER.
  - Source: [arXiv 1904.02619](https://arxiv.org/abs/1904.02619)
- **QuartzNet** (Kriman et al., ICASSP 2020): residual blocks of 1D time-channel separable convolutions with BN and ReLU, trained with CTC. It is near state of the art on LibriSpeech and WSJ with fewer parameters. The abstract gives no parameter count — [arXiv 1910.10261](https://arxiv.org/abs/1910.10261)
- **Citrinet** (Majumdar et al., 2021): separable convolutions plus squeeze-and-excitation, with subword CTC. It comes close to the best Transducer models on LibriSpeech, TED-LIUM2, AISHELL-1 and MLS — [arXiv 2104.01721](https://arxiv.org/abs/2104.01721)
- **ContextNet** (Han et al., Interspeech 2020; RNN-T with a fully convolutional encoder, squeeze-and-excitation for global context, and width scaling), on LibriSpeech 960 h:
  - Full model: 2.1/4.6 WER without LM, 1.9/4.1 with LM.
  - Small model (about 10M parameters): 2.9/7.0 without LM.
  - Source: [arXiv 2005.03191](https://arxiv.org/abs/2005.03191)

**RNN / CNN+RNN encoders (DeepSpeech2)**
- **DeepSpeech2** (Amodei et al., ICML 2016): a conv front-end followed by recurrent layers, trained with CTC on characters. Dev WER, simple RNN vs GRU:
  - 5 layers, 3 recurrent: 10.56 vs 8.00.
  - 7 layers, 5 recurrent: 9.78 vs 7.79.

  Sequence-wise BatchNorm hurt a 1-recurrent-layer net (13.55 → 14.40) but helped deep ones (7 recurrent: 10.83 → 9.52) — [arXiv 1512.02595](https://arxiv.org/abs/1512.02595)
- **DS2 data scaling**: 120 h → 29.23 dev WER; 1,200 h → 13.80; 12,000 h → 8.46. That is about 40% relative WER reduction per 10× data — [arXiv 1512.02595](https://arxiv.org/abs/1512.02595)

**Conformer and its successors** (almost all evidence is from LibriSpeech 960 h; treat it as large-scale evidence)
- **Conformer configurations** (Gulati et al., "Conformer: Convolution-augmented Transformer for Speech Recognition", Interspeech 2020):

  | Size | Params | Layers | Dim | Heads | Conv kernel | WER no LM | WER with LM |
  |---|---|---|---|---|---|---|---|
  | S | 10.3M | 16 | 144 | 4 | 32 | 2.7/6.3 | 2.1/5.0 |
  | M | 30.7M | 16 | 256 | — | — | 2.3/5.0 | — |
  | L | 118.8M | 17 | 512 | — | — | 2.1/4.3 | — |

  Source: [arXiv 2005.08100](https://arxiv.org/abs/2005.08100) ([ar5iv full text](https://ar5iv.labs.arxiv.org/html/2005.08100))
- **Conformer ablation** (Table 3; WER dev-clean/dev-other/test-clean/test-other, no LM). The rows strip Conformer features step by step toward a vanilla Transformer block. I read the table as cumulative, per the paper's "move towards a vanilla Transformer block" framing; verify this before quoting the rows as isolated ablations.
  - Full Conformer: 1.9/4.4/2.1/4.3
  - Swish → ReLU: 1.9/4.4/2.0/4.5
  - Remove convolution block: 2.1/4.8/2.1/4.9
  - Single FFN instead of macaron pair: 2.1/5.1/2.1/5.0
  - Relative-PE self-attention → vanilla self-attention: 2.3/5.8/2.4/5.6

  Depthwise conv kernel size 3–65 changed test-other only between 4.29 and 4.46, so the kernel size is not critical — [ar5iv 2005.08100](https://ar5iv.labs.arxiv.org/html/2005.08100)
- **Squeezeformer** (Kim et al., NeurIPS 2022):
  - Temporal U-Net that lowers the frame rate in the middle layers.
  - Each block is MHA-or-conv followed by an FFN, replacing the macaron structure; redundant LayerNorms are removed.
  - LibriSpeech test-other without LM: 7.5/6.5/6.0%, which is 3.1/1.4/0.6% better than Conformer-CTC at the same FLOPs.
  - Source: [arXiv 2206.00888](https://arxiv.org/abs/2206.00888)
- **E-Branchformer vs Conformer** (Peng et al., Interspeech 2023, ESPnet): across 15 ASR, 2 ST and 3 SLU benchmarks, E-Branchformer is "comparable or better than Conformer in almost all evaluation sets" and "more stable during training" — [arXiv 2305.11073](https://arxiv.org/abs/2305.11073). Original E-Branchformer paper: Kim et al., SLT 2022 [not re-fetched] — [arXiv 2210.00077](https://arxiv.org/abs/2210.00077)
- **Zipformer** (Yao et al., ICLR 2024; k2/icefall):
  - Multi-rate U-Net-like encoder.
  - BiasNorm, a LayerNorm variant that keeps length information.
  - SwooshR/SwooshL activations.
  - ScaledAdam optimizer.
  - Claimed "faster, more memory-efficient, and better-performing" than Conformer on LibriSpeech, Aishell-1 and WenetSpeech. The exact frame rates were not verified.
  - Source: [arXiv 2310.11230](https://arxiv.org/abs/2310.11230)

**Transformers at small scale: evidence for and against**
- **Against: overfitting.** Zeyer, Bahar, Irie, Schlüter, Ney, "A Comparison of Transformer and LSTM Encoder Decoder Models for ASR", ASRU 2019, using LibriSpeech 1000 h, Switchboard 300 h and TED-LIUM2 200 h:
  - Transformer training is more stable but "seems to overfit more".
  - Putting two LSTM layers before the Transformer encoder gives "a much better positional encoding".
  - A SpecAugment variant improved the Transformer by 33% relative and the LSTM by 15%.
  - Source: [arXiv 1905.03072](https://arxiv.org/abs/1905.03072) [snippet]
- **Against: weak at 100 h.** Miyazaki, Masuyama, Murata, "Exploring the Capability of Mamba in Speech Applications", 2024 (ESPnet). Pure-CTC results on LibriSpeech-100h (clean/other WER; column labels reconstructed from the extracted table):

  | Encoder | Params | Clean | Other |
  |---|---|---|---|
  | Transformer | 17.3M | 12.8 | 28.1 |
  | Conformer | 27.0M | 9.8 | 23.3 |
  | E-Branchformer | 26.4M | 9.5 | 22.9 |
  | Unidirectional Mamba | 24.2M | 15.7 | 33.6 |
  | Bidirectional Mamba | 26.3M | 9.1 | 23.5 |

  Source: [arXiv 2406.16808](https://arxiv.org/abs/2406.16808) ([ar5iv](https://ar5iv.labs.arxiv.org/html/2406.16808))
- **Against: no gain in a small neural-signal benchmark.** Willett et al., "Brain-to-Text Benchmark '24: Lessons Learned", 2024. The public dataset is 10,000 sentences.
  - Transformers "did not seem to improve performance" over the RNN baseline.
  - The authors note Transformers usually need very large datasets.
  - Deep state-space models did not help either: a bidirectional Mamba scored 11.05% WER vs 9.22% for the tuned RNN.
  - The Linderman team speculated the task depends little on long-range information, and that the RNN's stacked input windows reduce the need for long-range models.
  - Source: [arXiv 2412.17227](https://arxiv.org/abs/2412.17227) ([full text](https://arxiv.org/html/2412.17227))
- **For: Transformers can win at small scale with the right recipe.** Karita et al., "A Comparative Study on Transformer vs RNN in Speech Applications", ASRU 2019, ESPnet joint CTC/attention. The Transformer beat the RNN on 13/15 ASR corpora, including:
  - JSUT, 10 h: CER 18.7 vs 20.6.
  - VoxForge-it, 16 h: 9.4/9.1 vs 12.9/12.6.
  - AURORA4, 15 h.
  - WSJ, 81 h: 6.8/4.4 vs 7.0/4.7.

  Training tips from the same paper:
  - Dropout is "essential for Transformer to avoid over-fitting" but did not help the RNN.
  - The Transformer needs larger minibatches; with small ones it "typically became under-fitted after the warmup steps".
  - They averaged the parameters of the last 10 epochs.
  - They trained for 20–200 epochs, mostly 100.
  - Source: [arXiv 1909.06317](https://arxiv.org/abs/1909.06317) ([ar5iv](https://ar5iv.labs.arxiv.org/html/1909.06317))
- **For: small, heavily time-masked Transformer on neural speech BCI data.** Feghhi, Kaasyap, Hadidi, Kao, "Time-Masked Transformers with Lightweight Test-Time Adaptation for Neural Speech Decoding", 2025:
  - Over 50% of each trial is masked on average during training.
  - The Transformer uses 83% fewer parameters and 52% less peak GPU memory than the GRU.
  - Combined with test-time adaptation, it cuts WER by over 20%.
  - Source: [arXiv 2507.02800](https://arxiv.org/abs/2507.02800) [abstract-level]
- **For: emg2qwerty itself (non-peer-reviewed course project).** Lee, Sreedhar, Saraf, Lee, Shapovalenko, "Typing Reinvented: Towards Hands-Free Input via sEMG", CMU, arXiv 2025:
  - A causal 3-layer Conformer (6 heads, kernel 31, FFN 256) reached 10.10% personalized offline CER, vs 10.86% for the acausal TDS baseline. Both used greedy decoding without LM.
  - Generic CER was 20.34% online and 43.21% offline, vs 24.98% and 58.32% for causal TDS.
  - Source: [arXiv 2511.18213](https://arxiv.org/abs/2511.18213)
- **For: a few tens of hours of single-speaker EMG.** Gaddy & Klein built a single-speaker facial-EMG dataset of nearly 20 hours ("Digital Voicing of Silent Speech", EMNLP 2020 — [arXiv 2010.02960](https://arxiv.org/abs/2010.02960)). Their follow-up model applies conv feature extractors plus Transformer layers to raw EMG, improving open-vocabulary intelligibility by 25.8% absolute ("An Improved Model for Voicing Silent Speech", ACL 2021 — [arXiv 2106.01933](https://arxiv.org/abs/2106.01933)) [snippet].
- **Scale caveat for sEMG.** Mehlman et al., "Scaling and Distilling Transformer Models for sEMG", TMLR 2025:
  - Vanilla Transformers scale on sEMG up to 110M parameters, improving cross-user performance.
  - They distil into models 50× smaller with <1.5% absolute loss.
  - Typical sEMG models elsewhere are "usually <10M parameters".
  - This is multi-user, not single-subject — [arXiv 2507.22094](https://arxiv.org/abs/2507.22094)
- **Meta's wrist-sEMG handwriting decoder.** Kaifosh, Reardon & CTRL-labs at Reality Labs, "A generic non-invasive neuromotor interface for human-computer interaction", Nature 645:702–711, 2025:
  - Handwriting reached 20.9 wpm, and personalization improved handwriting decoding by 16% — [Nature](https://www.nature.com/articles/s41586-025-09255-w) via [IDEAS listing](https://ideas.repec.org/a/nat/nature/v645y2025i8081d10.1038_s41586-025-09255-w.html) [snippet]
  - Handwriting training data: 80 users, 98.8 h, about 1.2 h per user — [GitHub](https://github.com/facebookresearch/generic-neuromotor-interface)
  - The braindecode architecture-only port describes a 15-block Conformer with 2× downsampling at blocks 5 and 10, an attention-window schedule of (16,)×10 + (8,)×5, and a CTC vocabulary of 100 — [braindecode/MetaNeuromotorHand README](https://huggingface.co/braindecode/MetaNeuromotorHand/blob/main/README.md). This was not checked against the paper's methods text.

**Sign-language CTC (small datasets)**
- Min, Hao, Chai, Chen, "Visual Alignment Constraint for Continuous Sign Language Recognition", ICCV 2021:
  - "Overfitting is one of the most critical problems in CSLR training."
  - "Sufficient training of the feature extractor is critical."
  - They add auxiliary alignment losses on the feature extractor.
  - Source: [arXiv 2104.02330](https://arxiv.org/abs/2104.02330)

**State-space models (Mamba)**
- Bidirectional Mamba blocks: no positional encoding, state size 16, expansion 4. For stability the authors needed dropout 0.2 after the projections and AdamW. At 100 h it "did not surpass the Conformer/E-Branchformer in test_other" (table above) — [ar5iv 2406.16808](https://ar5iv.labs.arxiv.org/html/2406.16808)
- ConMamba vs Conformer (Interspeech 2025): reported to give similar WER on short inputs but up to 50% lower WER on long-context inputs — [Zevallos et al., Interspeech 2025 PDF](https://www.isca-archive.org/interspeech_2025/zevallos25_interspeech.pdf) [snippet; unverified, the paper was not opened]

### Inferences
- **Data budget.**
  - 16 sessions at the dataset-average length of about 18 min (346 h / 1,135 sessions) is about 5 h, or about 2.2M frames at 125 Hz. That is about 4,400 non-overlapping 4-s windows.
  - LibriSpeech-100 at 100 Hz is about 36M frames.
  - The 17–27M-parameter CTC encoders used on LS-100 are therefore probably oversized here. A 1–10M-parameter encoder is a more defensible budget, consistent with "usually <10M" in sEMG work.
- **Expected ranking for this project**, from these sources:
  1. TDS or a similar finite-receptive-field conv encoder: strong, length-invariant, cheap.
  2. A 2–4-layer BiGRU/BiLSTM on the 768-d per-band MLP features, or a CNN+RNN hybrid (TDS or 1D-conv front-end, then 1–3 BiGRU layers). DS2 and the BCI literature back these as robust small-data choices; GRU ≥ simple RNN at small scale in DS2.
  3. A small Conformer/E-Branchformer (about 4–8 layers, d about 144–256, conv kernel about 15–31 frames, relative PE or RoPE). It can win, as on emg2qwerty in the CMU paper, but only with strong time masking and dropout.
  4. A vanilla Transformer with absolute PE: the weakest choice at this scale, and a long-input liability (see Section 2).
- **Bidirectional Mamba** is a reasonable "length-robust" alternative to attention. The evidence does not suggest it will beat RNN or TDS at few-hours scale.
- **U-Net-style downsampling** (Squeezeformer, Zipformer, Meta's 2×/4× schedule) lowers the middle-layer frame rate. Check that the output frame rate still leaves enough frames per character (see Section 4).
- **Long-range context matters little for keystrokes.** emg2qwerty reaches about 11–15% CER with a 1-s receptive field, and the BCI teams likewise found that keystroke/phoneme evidence is local. The likely gains from bigger context models are therefore small. Language context is better supplied by the LM.

### Gaps
- No verified TIMIT or low-resource-language Conformer/E-Branchformer parameter/WER tables were collected.
- QuartzNet and Citrinet parameter counts and WERs were not verified (abstracts only).
- Zipformer and Squeezeformer exact frame rates were not verified.
- No peer-reviewed head-to-head of BiLSTM vs TDS vs Conformer on emg2qwerty single-subject data was found. The only comparison is the non-peer-reviewed CMU report, which has no LSTM row.
- Meta's handwriting architecture comes from a third-party architecture port, not the paper text.

---

## 2. Train/test length mismatch (4-s training windows vs full-session test decoding) and best practices for full-session decoding

### Takeaway
How bad the mismatch is depends on the encoder:
- **Finite-receptive-field conv encoders (TDS)** are immune by construction.
- **CTC BiLSTMs** have historically generalized reasonably to long inputs, but recurrent models trained only on short segments can collapse into long runs of blank (deletions).
- **Attention models** are the most fragile. Absolute positional embeddings do not extrapolate, and full attention on a full session is computationally prohibitive.

Proven remedies, in order of simplicity:
1. Overlapping chunked inference that discards edge logits and concatenates the kept CTC logits, then runs one LM beam search over the whole session.
2. Relative or rotary position information, or no explicit PE with a conv/RNN front-end.
3. Limited-context or chunk-masked attention, trained that way, so full-session inference becomes streaming.
4. For LSTMs, random state passing during training.

### Cited Findings
- **emg2qwerty test protocol**: "Entire sessions are fed at once, without batching, to avoid padding effects" — [emg2qwerty full text](https://arxiv.org/html/2410.20081v3)
- **Attention models trained on short utterances fail on long audio.** Chiu et al., "A Comparison of End-to-End Models for Long-Form Speech Recognition", ASRU 2019. Training utterances were at most 17.28 s; test videos ran 22–99 min.
  - Soft attention: 67.1% WER (63.2 of it deletions).
  - RNN-T: 12.0%.
  - The paper cites prior work (Soltau et al. 2017) showing end-to-end CTC models "can generalize well on long utterances" (BiLSTM CTC: 14.5 and 13.5 on YouTube).

  Source: [arXiv 1911.02242](https://arxiv.org/abs/1911.02242) ([ar5iv](https://ar5iv.labs.arxiv.org/html/1911.02242))
- **Overlapping segment inference (Chiu et al. 2019)**:
  - Method: 8-s or 16-s windows with 50% overlap. A DP alignment merges the odd-window and even-window hypotheses, keeping the word with higher confidence. Confidence peaks at the window center, so the merge "prefers the predictions further from the utterance boundary". This doubles compute.
  - Without overlap, plain 16-s segmentation cost RNN-T 10% relative (12.0 → 13.2); overlapping inference restored it to 11.9.
  - Attention models dropped from 49–67% WER to about 11.6–12.8%.
  - Source: [ar5iv 1911.02242](https://ar5iv.labs.arxiv.org/html/1911.02242)
- **Recurrent models trained on short utterances: blank-dominated deletions.** Narayanan, Prabhavalkar, Chiu, Rybach, Sainath, Strohman, "Recognizing Long-Form Speech Using Streaming End-to-End Models", 2019. A unidirectional-LSTM RNN-T trained on short voice-search queries:
  - In-domain WER: 4.9%.
  - Long-form TTS-audiobook: 49.0% (43.6% deletions). YouTube: 69.1% (65.4% deletions).
  - The model "prefers predicting sequences of blanks instead of valid words".
  - **Random state passing** (carrying LSTM states across utterances with probability 0.5, "similar in spirit to truncated BPTT") cut audiobook WER to 16.2%, a 67% relative improvement, and deletions to 6.9 points.

  Source: [arXiv 1910.11455](https://arxiv.org/abs/1910.11455) ([ar5iv](https://ar5iv.labs.arxiv.org/html/1910.11455))
- **CTC chunking with stride** (Hugging Face; N. Patry, "Making automatic speech recognition work on large files with Wav2Vec2 in 🤗 Transformers", 1 Feb 2022):
  - Method: split audio into overlapping chunks, drop the logits in each chunk's left/right stride, and concatenate the rest.
  - Result is "extremely close" to running on the full audio. It works because CTC predicts one token distribution per frame, so the kept logits can be chained without realignment.
  - Settings: the example uses chunk_length_s=10 with stride_length_s=(4, 2). The default stride on each side is chunk/6.
  - LM-boosted CTC decoding works unchanged on the merged logits.
  - Source: [HF blog](https://huggingface.co/blog/asr-chunking)
- **Absolute positional embeddings do not extrapolate.** Absolute PEs "suffer from generalization issues when evaluating on sequences longer than seen at training time". Relative PEs are "more robust to input length change" but cost more compute and memory. CAPE (continuous augmented positional embeddings) is proposed as a cheap fix. Citation: Likhomanenko, Xu, Synnaeve, Collobert, Rogozhnikov, "CAPE: Encoding Relative Positions with Continuous Augmented Positional Embeddings", 2021 (NeurIPS 2021 per common citation, [not re-verified]) — [arXiv 2106.03143](https://arxiv.org/abs/2106.03143)
- **RoPE vs relative PE in ASR.** Zhang, Parcollet, van Dalen, Bhattacharya, "Benchmarking Rotary Position Embeddings for Automatic Speech Recognition", 2025:
  - RoPE gives similar or better error rates than RelPos, with up to 21% less training time.
  - RelPos is quadratic in input length while RoPE is linear and "more compatible with fast attention".
  - Tested on 100–50,000 h, streaming and non-streaming, in SpeechBrain.
  - The paper does not address length generalization.
  - Source: [arXiv 2501.06051](https://arxiv.org/abs/2501.06051)
- **Conv/LSTM layers can replace positional encoding.** Two initial LSTM layers in a Transformer encoder give "a much better positional encoding" — [Zeyer et al. 2019](https://arxiv.org/abs/1905.03072) [snippet]
- **Limited-context attention for long audio.**
  - Rekesh et al., "Fast Conformer with Linearly Scalable Attention for Efficient Speech Recognition", ASRU 2023: swap global attention for limited-context attention after training, then fine-tune with a global token. This enables "long-form speech up to 11 hours" in one pass and is 2.8× faster than Conformer — [arXiv 2305.05084](https://arxiv.org/abs/2305.05084)
  - Koluguri et al., "Investigating End-to-End ASR Architectures for Long Form Audio Transcription", 2023: "self-attention with local attention and global token has the best accuracy", and "CTC-based models are more robust and efficient than RNNT on long form audio" — [arXiv 2309.09950](https://arxiv.org/abs/2309.09950)
- **Mamba on long inputs.** Trained on TEDLIUM2 segments and tested on concatenations of three consecutive segments, the Conformer-Transformer degraded once inputs exceeded about 25 s; Mamba in the encoder or decoder mitigated this — [ar5iv 2406.16808](https://ar5iv.labs.arxiv.org/html/2406.16808)
- **Dynamic chunk training** (U2/WeNet; Zhang et al., "Unified Streaming and Non-streaming Two-pass End-to-end Model for Speech Recognition", 2020). For each batch, half the time the chunk is the full utterance; otherwise it is uniform in 1–25 frames. One model then serves both full-context and chunked decoding — [arXiv 2012.05481](https://arxiv.org/abs/2012.05481)
- **Windowed attention in recent neural-signal decoders.**
  - Meta's handwriting Conformer port uses a local attention-window schedule — [braindecode README](https://huggingface.co/braindecode/MetaNeuromotorHand/blob/main/README.md)
  - BrainWhisperer (Boccato, Olak, Ferrante, 2026) modifies Whisper with "windowed self-attention" for intracortical speech decoding — [arXiv 2603.13321](https://arxiv.org/abs/2603.13321)
- **Mask size should scale with input length.** Park et al., "SpecAugment on Large Scale Datasets", 2019/ICASSP 2020, introduces adaptive time masking, where the number or size of time masks scales with utterance length. This matters if training windows get longer — [arXiv 1912.05533](https://arxiv.org/abs/1912.05533)
- **emg2qwerty course-project Conformer**: "Online inference uses a sliding 4-second window ... Offline inference processes the entire sequence at once". No ablation of the two modes was reported — [arXiv 2511.18213](https://arxiv.org/html/2511.18213v1)

### Inferences
- **Size of the mismatch.**
  - An average session is about 18.3 min, about 1.37×10^5 frames at 125 Hz. That is about 275× the 500-frame training window.
  - Full self-attention over 1.37×10^5 frames would need a 1.9×10^10-entry attention matrix, about 75 GB in fp32 per head per layer if materialized. With 4× subsampling it is still about 4.7 GB.
  - Memory-efficient kernels avoid storing the matrix, but compute stays O(T²). The model also never saw such attention spans in training.
  - Conclusion: Transformer/Conformer models should be decoded in chunks or built with local/chunked attention.
- **TDS is length-invariant.** With a 1-s receptive field and running-statistics BatchNorm at eval, full-session decoding equals chunked decoding with margins of at least 0.5–1 s. Its validation (window) and test (session) numbers are comparable.
- **BiLSTM/BiGRU: test both modes.** Run validation sessions through both full-session and chunked inference, and report both. Watch the deletion rate and long blank runs; they are the signature of long-input failure (Narayanan; Chiu). If full-session decoding degrades:
  - use overlapping chunks matched to the training length (for example 4–8-s chunks with ≥1-s discarded margins each side, about 2× compute); and/or
  - fine-tune on longer windows (8–16 s) at the end of training; and/or
  - for a unidirectional LSTM, use random state passing: carry hidden state between consecutive windows of the same session during training, then carry it at test.
- **Transformer/Conformer recommendations:**
  - Use relative-PE or RoPE, or no explicit PE with the conv module or a conv/LSTM front-end supplying position.
  - Either (a) train on 4-s windows and decode with overlapping chunks of the same length, or (b) train with chunk/limited-context masks (U2-style dynamic chunks, or a fixed local window) so the model is exactly length-agnostic. Option (b) also gives the latency study for free (Section 3).
- **Merging CTC chunks.**
  - CTC outputs are frame-synchronous, so merging is trivial: keep the center region's log-probs, concatenate in time, then run greedy or LM beam search once over the whole session. This keeps LM context across chunk borders.
  - Do not merge per-chunk text strings. That reintroduces the DP-alignment problem Chiu et al. had to solve for attention models.
  - Set the discarded margin to at least the model's effective context (TDS receptive field about 1 s; attention: the window or training length).
- **Make validation match test.** Validation uses 4-s windows but test uses whole sessions, so model selection and LM-weight tuning on window-level validation can choose models that break on long inputs. Use full-session decoding of the validation sessions for final selection and LM tuning.
  - Supporting evidence (my arithmetic, cause not established): emg2qwerty's LM gain is larger on test than on validation. From scratch it is 37.9% vs 29.5% relative; fine-tuned it is 38.4% vs 27.0%. This suggests the two protocols behave differently.

### Gaps
- No study was found that trains a BiLSTM-CTC on about 4-s windows and evaluates it on about 20-min inputs. The closest are Soltau 2017 (via Chiu 2019) and Narayanan 2019 (unidirectional RNN-T).
- No emg2qwerty-specific ablation of full-session vs chunked decoding was found.
- The CAPE full-text ASR length-extrapolation numbers were not retrieved.
- "Input Length Matters" (Lu et al., 2021, [arXiv 2110.03841](https://arxiv.org/abs/2110.03841)) was identified but not reviewed.

---

## 3. Streaming vs bidirectional models: accuracy cost, lookahead/latency trade-offs, CTC emission delay

### Takeaway
On speech, going from full context to chunked attention costs roughly 10–55% relative error at 320–640 ms chunks: U2 CTC on AISHELL-1 at a 640 ms chunk is +11%, and streaming CTC on LibriSpeech at a 320 ms chunk is +41% on test-clean and +55% on test-other. Delay penalties trade more accuracy for earlier CTC emissions.

The emg2qwerty baseline is already nearly causal: 900 ms past and 100 ms future padding. A non-peer-reviewed report finds a causal Conformer is competitive. The sensible latency study sweeps future context and reports CER (with and without LM) against two quantities: algorithmic lookahead, and measured emission delay (CTC peak time minus keystroke time).

### Cited Findings
- **emg2qwerty baseline context**: training windows padded with 900 ms past and 100 ms future context — [emg2qwerty full text](https://arxiv.org/html/2410.20081v3)
- **Causal Conformer on emg2qwerty (course project)**: the paper describes that baseline as "acausal" with about 900 ms history and 100 ms lookahead. Its strictly causal Conformer reached 10.10% personalized offline CER vs 10.86% for acausal TDS (greedy, no LM) — [arXiv 2511.18213](https://arxiv.org/html/2511.18213v1)
- **DeepSpeech2 lookahead (row) convolution**: τ = 19 future steps, placed above all recurrent layers, for unidirectional deployment. The deployed unidirectional Mandarin system scored 6.10 CER vs 5.81 for the bidirectional research model. This is not a clean comparison: deployment also changed precision and beam pruning — [arXiv 1512.02595](https://arxiv.org/abs/1512.02595)
- **U2 dynamic-chunk results** (AISHELL-1 CER, full / chunk 16 / 8 / 4 / 1 frames of 40 ms):

  | Decoding | Full | 16 | 8 | 4 | 1 |
  |---|---|---|---|---|---|
  | CTC prefix beam | 5.49 | 6.08 | 6.41 | 6.64 | 7.58 |
  | Attention rescoring | 4.90 | 5.33 | 5.52 | 5.71 | 6.23 |

  Static-chunk training did worse in streaming mode with the attention decoder or attention rescoring (chunk 16: 5.55 vs 5.33 rescoring; 5.95 vs 5.51 attention decoder). With CTC prefix beam search, dynamic chunks were slightly better at chunks 4–16 (6.08/6.41/6.64 vs static 6.30/6.50/6.69). Static chunks were better at chunk 1 (6.73 vs 7.58) and in full-context mode (5.18 vs 5.49). The abstract reports 5.33% CER "with 640ms latency" — [ar5iv 2012.05481](https://ar5iv.labs.arxiv.org/html/2012.05481)
- **Delay-penalized CTC** (Yao, Kang, Kuang, Guo, Yang, Yang, Lin, Povey, "Delay-penalized CTC implemented based on Finite State Transducer", Interspeech 2023; k2):
  - Why delay arises: CTC training "prefers alignments with more future context", which increases symbol delay.
  - How delay is measured: Mean Start Delay and Mean End Delay against reference alignments made with torchaudio, over correctly recognized words, with greedy decoding.
  - LibriSpeech results (test-clean/test-other):

    | Setting | test-clean WER | test-other WER | MSD |
    |---|---|---|---|
    | Non-streaming | 3.24 | 7.89 | — |
    | Streaming, 320 ms chunks | 4.56 | 12.21 | 273 ms |
    | Delay penalty λ=0.010 | 5.32 | 13.82 | 108 ms |
    | Delay penalty λ=0.025 | 6.44 | 15.53 | −18 ms |

  Source: [arXiv 2305.11539](https://arxiv.org/abs/2305.11539) ([HTML](https://arxiv.org/html/2305.11539))
- **Handwriting BCI, causal online vs bidirectional offline**: online raw CER was 5.9% (95% CI 5.3–6.5). With an offline LM it fell to 0.89%. Retraining a bidirectional decoder offline with all data, plus the LM, gave 0.17% — [Willett et al. 2021, PMC Table 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC8163299/) [snippet]
- **FastEmit in a BCI RNN**: FastEmit, a latency regularizer, was among the RNN training changes (with step LR decay and coordinated dropout) that brought the Linderman team's RNN to 9.22% WER — [B2T '24](https://arxiv.org/html/2412.17227)
- **CTC peakiness**: CTC converges toward peaky outputs, and the blank label is essential to its success. This is relevant because peak position defines emission time — [Zeyer, Schlüter, Ney, "Why does CTC result in peaky behavior?", 2021, arXiv 2105.14849](https://arxiv.org/abs/2105.14849)

### Inferences
- **Latency-study design for emg2qwerty.** Sweep future context F ∈ {0, 50, 100, 250, 500, 1000} ms. Implement it as:
  - TDS: shift the window padding, or make the convs causal with an F-frame right offset;
  - unidirectional GRU/LSTM: add a DS2-style lookahead conv with τ = F/8 ms frames;
  - Conformer: attention masks with right-context F, and a causal depthwise conv.

  Report greedy CER, LM CER, and emission delay. Emission delay = mean (CTC peak frame of a correctly decoded character − its keystroke timestamp), in the spirit of MSD/MED. If keystroke timestamps exist in the emg2qwerty labels, which should be verified in the data loader, no forced aligner is needed.
- **Bidirectional ceiling.** Include a BiLSTM or full-context Conformer as an upper bound. Speech results suggest the gap between causal and bidirectional models shrinks as lookahead reaches about 0.3–0.6 s. For sEMG, muscle activity around the key press may make the gap smaller still. That is a hypothesis to test, supported only by the non-peer-reviewed CMU result.
- **Unidirectional CTC peaks lag.** If measured delay is large, try a delay penalty or FastEmit-style regularizer, or simply limit right context. Expect a WER-style cost, as in the delay-penalized CTC table.

### Gaps
- No peer-reviewed sEMG study quantifying CTC emission delay vs keystroke time was found.
- Emformer and peak-first CTC were not reviewed. Emformer: Shi et al., ICASSP 2021, [arXiv 2010.10759](https://arxiv.org/abs/2010.10759) [not re-fetched].
- How precise emg2qwerty keystroke timestamps are, relative to EMG onset, was not verified.

---

## 4. CTC-specific training tricks (intermediate/self-conditioned CTC, subsampling vs label density, peaky/blank behaviour, entropy/label smoothing, curriculum, warmup, loss normalization)

### Takeaway
Intermediate CTC (InterCTC) is the best-evidenced near-free gain at small-to-medium scale:
- Put it at the middle layer with weight 0.3.
- It gives about 7–18% relative WER gains on 81–207-h corpora.

Self-conditioned CTC goes further. Beyond that:
- Keep the CTC output frame rate high enough for characters. DS2's English characters degraded sharply at about 1.8 output frames per character. For emg2qwerty that means at most about 4× temporal subsampling.
- Treat zero_infinity as a safety net, not a fix.
- Choose checkpoints by LM-decoded CER, not greedy CER.

### Cited Findings
- **Intermediate CTC.** Lee & Watanabe, "Intermediate Loss Regularization for CTC-based Speech Recognition", ICASSP 2021.
  - Setup: an auxiliary CTC loss at layer ⌊L/2⌋ with weight w = 0.3 in all experiments; stochastic depth with p_L = 0.7.
  - InterCTC improved every Transformer and Conformer configuration tested. Results:

    | Model | Corpus (metric) | Baseline | +InterCTC |
    |---|---|---|---|
    | 12-layer Transformer | WSJ eval92 (81 h) | 16.5 | 13.6 |
    | 12-layer Transformer | TED-LIUM2 test (207 h) | 14.0 | 12.3 |
    | 12-layer Conformer | WSJ eval92 | 12.4 | 10.8 |
    | 12-layer Conformer | TED-LIUM2 test | 9.8 | 9.1 |
    | 12-layer Conformer | AISHELL-1 test CER | 6.0 | 5.6 |

  - Stochastic depth helped only deeper models (24/48 layers) and did not help Conformer on TED-LIUM2.
  - The best WSJ result was Conformer + InterCTC + stochastic depth: 9.9% eval92.

  Source: [arXiv 2102.03216](https://arxiv.org/abs/2102.03216) ([ar5iv](https://ar5iv.labs.arxiv.org/html/2102.03216))
- **Self-conditioned CTC.** Nozaki & Komatsu, "Relaxing the Conditional Independence Assumption of CTC-based ASR by Conditioning on Intermediate Predictions", Interspeech 2021. Intermediate predictions are fed back into the next layers.
  - More than 20% relative WER reduction over standard CTC on WSJ.
  - On TED-LIUM2, comparable to a strong autoregressive model with beam search while decoding at least 30× faster.

  Source: [arXiv 2104.02724](https://arxiv.org/abs/2104.02724) [snippet]
- **Temporal striding vs character density (DS2 Table 5, WER without LM)**:

  | Stride | Character outputs | Bigram outputs |
  |---|---|---|
  | 2 | 14.93 | 14.56 |
  | 3 | 15.01 | 15.60 |
  | 4 | 18.86 | 14.84 |

  The paper ties this to English's higher character rate (about 14.1 characters/s vs 3.3 for Mandarin), and says bigram outputs "allow for larger strides without any sacrifice" — [arXiv 1512.02595](https://arxiv.org/abs/1512.02595)
- **PyTorch CTCLoss behaviour**:
  - `reduction='mean'`: "the output losses will be divided by the target lengths and then the mean over the batch is taken".
  - `zero_infinity`: zeroes infinite losses and their gradients. These occur mainly "when the inputs are too short to be aligned to the targets".
  - blank defaults to 0.
  - The cuDNN path has extra requirements (concatenated targets, all input_lengths = T, target_length ≤ 256, int32 arguments) and may be nondeterministic.

  Source: [PyTorch docs](https://docs.pytorch.org/docs/stable/generated/torch.nn.CTCLoss.html)
- **Peaky behaviour.** CTC trained from uniform initialization "converges towards peaky behavior". On a simple task, a feed-forward net reached 100% error. Related losses with a label prior avoid peakiness and converge better — [Zeyer, Schlüter, Ney 2021](https://arxiv.org/abs/2105.14849)
- **Entropy regularization (EnCTC/EsCTC).** Liu, Jin, Zhang, "Connectionist Temporal Classification with Maximum Entropy Regularization", NeurIPS 2018. CTC tends toward "highly peaky and overconfident distributions", a symptom of overfitting. Maximum-conditional-entropy regularization (EnCTC) and an equal-spacing prior (EsCTC) consistently improved scene-text recognition over CTC — [NeurIPS 2018](https://papers.nips.cc/paper/2018/hash/e44fea3bec53bcea3b7513ccef5857ac-Abstract.html) [snippet]
- **SortaGrad curriculum** (DS2 Table 2, dev WER):
  - Without BatchNorm: 11.96 unsorted → 10.83 with SortaGrad.
  - With BatchNorm: 9.78 → 9.52.

  Source: [arXiv 1512.02595](https://arxiv.org/abs/1512.02595)
- **Warmup and learning-rate schedules**:
  - Conformer: 10k warmup steps, peak LR 0.05/√d, Adam (β2 = 0.98, ε = 1e-9) — [ar5iv 2005.08100](https://ar5iv.labs.arxiv.org/html/2005.08100)
  - emg2qwerty: 10-epoch linear warmup, then cosine — [emg2qwerty](https://arxiv.org/html/2410.20081v3)
  - Transformers under-fit after warmup with small minibatches; use gradient accumulation to emulate large ones — [Karita et al. 2019](https://ar5iv.labs.arxiv.org/html/1909.06317)
  - In B2T '24, schedule changes alone moved a GRU from 9.22% to 8.00% WER: layer norm, linear LR decay from 0.025 to 0.0005 over 20k iterations, and speckled masking at 0.3 — [B2T '24](https://arxiv.org/html/2412.17227)
- **Output units and LM-decoded selection (B2T '24)**:
  - Context-dependent diphone outputs (about 1,600 classes) lowered PER from 16.62% to 15.34%. They were part of the winning system.
  - Lower phoneme error does not always mean lower WER after the n-gram LM: TeamCyber's CNN/TCN variants lowered PER to about 15% but raised WER.

  Source: [B2T '24](https://arxiv.org/html/2412.17227)
- **Auxiliary supervision of lower layers** fights CTC overfitting on small CSLR datasets — [VAC, ICCV 2021](https://arxiv.org/abs/2104.02330)

### Inferences
- **Label density for emg2qwerty.** Characters are about 10–30 frames apart at 125 Hz. Output frames per character for each subsampling factor:

  | Subsampling | Output frames per character |
  |---|---|
  | 1× | 10–30 |
  | 2× | 5–15 |
  | 4× | 2.5–7.5 |
  | 8× | 1.25–3.75 |
  | 16× | 0.6–1.9 |

  DS2's character models degraded at about 1.8 frames per character (stride 4 at 100 Hz with about 14 chars/s) but not at about 2.4 (stride 3). So:
  - Treat 4× as the practical maximum for character CTC here.
  - 8× hits the DS2 failure regime during fast bursts.
  - Repeated characters ("ll", "ss", consecutive backspaces) need an extra blank frame, so they make this worse.
  - Before training, count windows where the subsampled length is shorter than the target length plus the number of repeats. Do not let zero_infinity silently discard them.
  - For U-Net encoders, only the final output rate matters for CTC feasibility, but over-aggressive middle downsampling can still blur adjacent keystrokes.
- **Apply InterCTC to every candidate encoder.** It is cheap at training time and costs nothing at inference. Attach a linear + CTC head after the middle TDS block, middle LSTM layer, or middle Conformer block, with w ≈ 0.3. Self-conditioning is a second-step experiment.
- **Loss normalization.** With PyTorch `mean`, each window's loss is divided by its character count. Sparse windows (pauses) then get as much weight as dense ones. The alternative is `sum` divided by batch size, which weights by characters. Pick one, keep it fixed across architecture comparisons, and retune the LR if you switch.
- **Peakiness and blank dominance are normal for CTC.** Worry only if greedy outputs collapse to blanks on long inputs (Section 2) or the LM cannot fix overconfident errors. Entropy regularization (EnCTC) is an optional ablation, not a default.
- **SortaGrad is moot for fixed 4-s windows.** It becomes relevant only if you train on variable-length windows (for example a short-to-long curriculum).
- **Choose checkpoints by LM-decoded CER.** Use full-session validation (B2T '24 lesson; Section 2).
- **Skip character-bigram output units.** The DS2/diphone-style idea would make the vocabulary roughly 99² ≈ 9.8k, which is far too sparse for a few hours of data.

### Gaps
- No verified small-data ASR evidence was found for label smoothing with CTC; only the scene-text EnCTC result exists.
- No verified source was found for gradient-clipping thresholds in CTC recipes.
- No head-to-head of CTC loss normalization schemes was found.
- The self-conditioned CTC full-text numbers were not retrieved.

---

## 5. Regularization for small data (SpecAugment policies, dropout/stochastic depth, weight decay, EMA/checkpoint averaging, self-training, model size)

### Takeaway
At small scale the binding constraint is data, so use:
- a small model;
- strong time-domain masking (attention models tolerate, and need, much more masking than RNNs);
- dropout (essential for Transformers);
- augmentations that mimic sEMG nuisance factors (electrode rotation, band jitter);
- checkpoint averaging or seed ensembles.

Two levers have the largest documented effects in this setting:
- pretraining or fine-tuning from other users' data (emg2qwerty: −27% relative CER);
- per-session nonstationarity handling (BCI day-specific layers and rolling z-scoring).

### Cited Findings
- **emg2qwerty augmentation**:
  - SpecAugment time masks: up to 3, each up to 200 ms.
  - Frequency masks: up to 2, each up to 4 bins.
  - Band rotation by −1/0/+1 electrode.
  - Temporal jitter between bands: 0–120 samples, up to 60 ms.

  Fine-tuning from the generic model vs training from scratch: test CER 15.38 → 11.28 without LM, 9.55 → 6.95 with LM — [emg2qwerty](https://arxiv.org/html/2410.20081v3)
- **Conformer regularization (960 h)**: dropout 0.1 on each module output, variational noise, ℓ2 1e-6 on all weights, SpecAugment F = 27 with ten time masks of max ratio 0.05 — [ar5iv 2005.08100](https://ar5iv.labs.arxiv.org/html/2005.08100)
- **SpecAugment helps Transformers more than LSTMs**: a SpecAugment variant improved the Transformer by 33% and the LSTM by 15% relative; Transformers overfit more — [Zeyer et al. 2019](https://arxiv.org/abs/1905.03072) [snippet]
- **Transformer regularization tips (Karita 2019)**: dropout "essential for Transformer to avoid over-fitting" (but not RNN); final model = average of the last 10 epochs; data augmentation "greatly improved both Transformer and RNN" — [ar5iv 1909.06317](https://ar5iv.labs.arxiv.org/html/1909.06317)
- **Very aggressive time masking for small neural-signal Transformers**: over 50% of each trial masked on average — [Feghhi et al. 2025](https://arxiv.org/abs/2507.02800)
- **BCI RNN masking**: speckled masking at 0.3 and coordinated dropout improved RNNs — [B2T '24](https://arxiv.org/html/2412.17227)
- **Stochastic depth** (p_L = 0.7) helped 24- and 48-layer Transformers but not 12-layer ones on WSJ/AISHELL, and not Conformer on TED-LIUM2 — [ar5iv 2102.03216](https://ar5iv.labs.arxiv.org/html/2102.03216)
- **Mamba stability** required dropout 0.2 after the projections and AdamW instead of Adam — [ar5iv 2406.16808](https://ar5iv.labs.arxiv.org/html/2406.16808)
- **Handwriting BCI augmentation** (README of the code release):
  - Synthetic-data augmentation that builds new sentences (`makeSyntheticSentences.py`; about 100 GB generated).
  - "Artificial firing rate drifts" improved generalization to held-out blocks.

  Source: [fwillett/handwritingBCI](https://github.com/fwillett/handwritingBCI)
- **Speech BCI nonstationarity handling** (Willett et al., "A high-performance speech neuroprosthesis", Nature 620:1031–1036, 2023):
  - Day-specific input layers outperform a single shared input layer.
  - Rolling z-scoring "improves performance substantially".
  - Adding more prior days shows diminishing returns.

  Source: [Europe PMC full text](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC10468393/fullTextXML); [Nature](https://www.nature.com/articles/s41586-023-06377-x)
- **Noisy-student self-training.** Park et al., "Improved Noisy Student Training for Automatic Speech Recognition", Interspeech 2020. With LibriSpeech 100 h labeled plus 860 h unlabeled, it reached 4.2/8.6 WER vs the prior 100-h state of the art of 4.74/12.20. It filters, balances and augments the pseudo-labels with adaptive SpecAugment — [arXiv 2005.09629](https://arxiv.org/abs/2005.09629)
- **Original SpecAugment**: time warping, frequency masking and time masking. Park et al., "SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition", Interspeech 2019 — [arXiv 1904.08779](https://arxiv.org/abs/1904.08779) [not re-fetched]
- **Model and data scaling**:
  - About 40% relative WER drop per 10× data in DS2 — [arXiv 1512.02595](https://arxiv.org/abs/1512.02595)
  - Cross-user sEMG Transformers keep improving up to 110M parameters — [Mehlman et al. 2025](https://arxiv.org/abs/2507.22094)
  - Overfitting dominates CTC training on small continuous-sign datasets — [VAC](https://arxiv.org/abs/2104.02330)

### Inferences
- **Default regularization package for a single subject:**
  - Keep emg2qwerty's rotation and jitter augmentations.
  - Increase time-mask coverage for attention models, for example from about 15% of the window up to 30–50%, and sweep it.
  - Dropout 0.1–0.3.
  - AdamW with modest weight decay, tuned.
  - InterCTC.
  - Average the last N checkpoints, or keep an EMA.
  - Train 3–5 seeds of the final model and ensemble them (Section 6).
- **If the project rules allow other users' data**, generic pretraining plus single-subject fine-tuning is the largest documented single lever. emg2qwerty: −26.7% relative CER without LM, −27.2% with LM. This dwarfs most architecture differences.
- **Session nonstationarity is the sEMG analogue of the BCI day effect** (electrode placement and skin contact change across sessions). Two cheap analogues of day-specific input layers and rolling z-scoring:
  - per-session feature normalization, for example per-session mean/variance on the log-spectrogram computed over the whole session at test time;
  - small per-session affine adapters.

  These are worth an ablation. Because test sessions are unseen, use session-agnostic or test-time-estimated statistics only.
- **Synthetic sequence augmentation** (splicing keystroke-aligned EMG snippets into new text, as in the handwriting BCI) is possible but risky: muscle co-activation between successive keys is not captured. Treat it as an advanced experiment.
- **Noisy-student training needs unlabeled same-domain data.** For a single-subject project it applies only if extra unlabeled sessions are allowed; never self-train on test sessions.

### Gaps
- No verified ASR-specific evidence quantifying EMA vs checkpoint averaging was found.
- No verified weight-decay values for small-data CTC recipes were found.
- No published comparison of SpecAugment policies specifically for sEMG spectrograms was found beyond the emg2qwerty defaults.

---

## 6. Decoding: CTC prefix beam search with character n-gram LM, LM-weight/insertion tuning, neural-LM and LLM rescoring; precedents from neural BCIs

### Takeaway
A character n-gram LM in first-pass beam search is the most reliable post-hoc gain for character-level CTC:
- emg2qwerty: 38% relative test CER;
- DS2 English characters: 36–48% relative WER;
- handwriting BCI: CER 5.9% → 0.89%.

The gain shrinks as the acoustic model improves. In neural-signal-to-text systems, the biggest recent gains come from three steps beyond the n-gram LM:
- rescoring n-best lists with large neural LMs (GPT-2, OPT);
- ensembling several decoders;
- having a fine-tuned LLM merge their outputs (B2T '24: 8.09% → 5.77% WER).

For keystrokes with backspaces, use a backspace-aware decoder like emg2qwerty's. Tune the LM weight and insertion bonus on full-session validation decodes.

### Cited Findings
- **emg2qwerty decoder**:
  - First-pass beam search "similar to Pratap et al. (2019)", with a lexicon-free 6-gram character LM (modified Kneser-Ney, KenLM, trained on WikiText-103 raw).
  - A custom backspace-aware beam search updates LM state safely; the authors call this more complex than ASR decoding.
  - LM weight and insertion bonus are not reported.
  - LM gains, test: 15.38 → 9.55 (from scratch) and 11.28 → 6.95 (fine-tuned).

  Source: [emg2qwerty](https://arxiv.org/html/2410.20081v3)
- **DS2 LM gains (n-gram LM)**: English 27.79 → 14.39 WER (48% relative) for a small model and 14.93 → 9.52 (36%) for a large one. Mandarin 27% and 23% — [arXiv 1512.02595](https://arxiv.org/abs/1512.02595)
- **torchaudio flashlight decoder.** Signature: `ctc_decoder(lexicon, tokens, lm=None, lm_dict=None, nbest=1, beam_size=50, beam_size_token=None, beam_threshold=50, lm_weight=2, word_score=0, unk_score=-inf, sil_score=0, log_add=False, blank_token='-', sil_token='|', unk_word='<unk>')`.
  - `lexicon=None` selects lexicon-free decoding.
  - `lm` accepts a KenLM path or a custom `CTCDecoderLM`.

  Source: [torchaudio 2.8 docs](https://docs.pytorch.org/audio/2.8/generated/torchaudio.models.decoder.ctc_decoder.html)

  Deprecation status:
  - The built-in flashlight integration is deprecated in favour of the `flashlight-text` package — [torchaudio source note](https://docs.pytorch.org/audio/2.0.0/_modules/torchaudio/models/decoder/_ctc_decoder.html)
  - The separate CUDA CTC decoder was deprecated in 2.8 and slated for removal in 2.9 — [torchaudio 2.8 docs](https://docs.pytorch.org/audio/2.8/generated/torchaudio.models.decoder.cuda_ctc_decoder.html) [snippet]
- **pyctcdecode**: the LM is word-based ("the LM itself has no notion of this and is still word-based" for BPE vocabularies). The README example uses alpha = 0.5 and beta = 1.0, "tuned on a val set", and warns that defaults suit "one particular use case" — [kensho-technologies/pyctcdecode](https://github.com/kensho-technologies/pyctcdecode)
- **Handwriting BCI** (Willett, Avansino, Hochberg, Henderson, Shenoy, "High-performance brain-to-text communication via handwriting", Nature 593:249–254, 2021):
  - About 90 characters/min (about 18 wpm) when copying sentences.
  - Raw online output: roughly 1 error in 18–19 characters. With autocorrect: <1% error — [Stanford Medicine news](https://med.stanford.edu/news/all-news/2021/05/software-turns-handwriting-thoughts-into-on-screen-text.html)
  - CER: online raw 5.9% → offline LM 0.89% → offline bidirectional retrain + LM 0.17%; matching WER 25.1% → 3.4% → 1.5% — [PMC Table 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC8163299/) [snippet]
  - Code release: GRU layers (cuDNN), HMM forced-alignment labeling, synthetic data augmentation, bigram LM decoding via Kaldi, then GPT-2 (1558M) rescoring. On HeldOutTrials: raw CER 2.78% → bigram LM 0.80% → plus GPT-2 0.34% — [fwillett/handwritingBCI](https://github.com/fwillett/handwritingBCI)
- **Speech BCI (Willett et al. 2023)**:
  - Five-layer GRU outputting phoneme probabilities every 80 ms, trained with CTC (blank and silence tokens).
  - Inputs: threshold crossings plus spike-band power. Day-specific input layers; rolling z-scoring.
  - 10,850 training sentences by the final day.
  - Custom 125,000-word trigram LM in Kaldi.
  - WER: 9.1% (50-word vocabulary) and 23.8% (125k words) online. An improved LM offline gave 17.4%; with a proximal test set, 11.8%.

  Source: [Europe PMC full text](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC10468393/fullTextXML); [Nature](https://www.nature.com/articles/s41586-023-06377-x)
- **Rapid calibration (Card et al., "An Accurate and Rapidly Calibrating Speech Neuroprosthesis", NEJM 391:609–618, 2024)**:
  - Phonemes are decoded every 80 ms, then passed through "an openly available language model" and "two further open-source language models".
  - Day 1 used 213 sentences over 30 min, 50 words: 0.44% WER.
  - Day 2 added 1.4 h, 125k words: 9.8% WER.
  - With more data: 2.5% WER in the final 5 evaluation sessions; 97.3% words correct within 16 cumulative hours of use.
  - Recalibration took about 7.5 min using 20 sentences.

  Source: [PMC11328962](https://pmc.ncbi.nlm.nih.gov/articles/PMC11328962/)
- **Brain-to-Text '24 decoding lessons**:
  - Baseline: RNN → CTC phonemes → 5-gram → OPT rescoring, 9.7% WER.
  - Winner (DConD-LIFT): a single diphone RNN with 5-gram + OPT scored about 8.09%. Merging ten RNN outputs with a fine-tuned GPT-3.5 scored 5.77%. In-context learning without fine-tuning scored 7.29%.
  - LISA: ensembled RNN seeds plus an LLM, 8.9%.
  - "Ensembling ... merging the outputs of multiple independent decoders with a fine-tuned LLM" gave the largest gains; all top three entries used it.

  Source: [arXiv 2412.17227](https://arxiv.org/abs/2412.17227) ([full text](https://arxiv.org/html/2412.17227))
- **EMG silent speech with LLM rescoring.** Benster, Wilson, Elisha, Willett, Druckmann, "A Cross-Modal Approach to Silent Speech with LLM-Enhanced Recognition" (MONA LISA), 2024:
  - Gaddy silent-EMG WER 28.8% → 12.2%.
  - Vocal EMG 23.3% → 3.7%.
  - B2T '24 9.8% → 8.9%.
  - LISA's isolated contribution is not reported on the abstract page.

  Source: [arXiv 2403.05583](https://arxiv.org/abs/2403.05583)
- **LLM post-correction on emg2qwerty (course project)**: tested Flan-T5 and GPT-4 Turbo correction at space and sentence granularity. The extracted table was ambiguous, so its numbers are not quoted here — [arXiv 2511.18213](https://arxiv.org/html/2511.18213v1)
- **Chunked CTC logits**: LM-boosted decoders work unchanged on the merged logits — [HF blog](https://huggingface.co/blog/asr-chunking)

### Inferences
- **Decoder choice.** Make emg2qwerty's own backspace-aware beam decoder with the provided KenLM 6-gram character LM the primary decoder.
  - torchaudio's lexicon-free flashlight decoder with a character KenLM is a reasonable cross-check. It has no backspace semantics: the LM would score "⌫" as an ordinary token, and a WikiText LM has never seen one. Expect it to do worse on backspace-heavy text.
  - pyctcdecode is word-LM-oriented and a poor fit for a character LM.
- **Tuning.**
  - Grid-search LM weight (for example 0.1–2) and insertion bonus (about −1 to +3), with beam 50–100, on validation sessions decoded exactly like test (full session or merged chunks).
  - Expect roughly 25–40% relative CER reduction from the 6-gram if the acoustic model is in the 10–15% CER range. Expect less as it improves (DS2 trend).
- **Rescoring.** A second pass that rescores n-best lists with a neural character or word LM, or a small LLM, follows the BCI precedent (GPT-2/OPT rescoring; LLM merging of ensembles). Two caveats:
  - Keystroke targets contain real typos and backspaces, so "correcting" toward fluent text could raise CER against the raw keystroke reference.
  - LLM steps should be ablated and reported separately from encoder comparisons.
- **Ensembling.**
  - If several encoders share one output frame rate, frame-wise averaging of CTC log-posteriors before beam search is a cheap ensemble. CTC peaks of different architectures may not line up in time, so check this against n-best/ROVER-style merging.
  - Seed ensembles of one architecture are the lowest-risk option.

#### Cross-cutting recommended recipe for the project (synthesis of Sections 1–6; inference)
1. **Encoders to compare**, all about 2–10M parameters, all on the shared per-band MLP features:
   - (a) TDS baseline;
   - (b) 2–4-layer BiGRU/BiLSTM;
   - (c) TDS/conv front-end plus 1–2 BiGRU layers;
   - (d) 4–8-layer Conformer with relative-PE or RoPE and conv kernel about 15–31 frames;
   - (e) unidirectional LSTM/GRU and a causal-masked Conformer for the latency study.
2. **CTC setup**: temporal subsampling ≤4×. Verify there are no infeasible windows. InterCTC at the middle layer with w = 0.3. One fixed loss-normalization convention throughout.
3. **Regularization**:
   - emg2qwerty augmentations;
   - heavier time masking for attention models;
   - dropout 0.1–0.3;
   - AdamW;
   - warmup plus cosine;
   - gradient accumulation for Transformers;
   - checkpoint averaging;
   - 3–5 seeds.
4. **Length handling**:
   - Decode validation sessions in full to mirror test.
   - For BiLSTM and attention models, also run overlapping chunked inference (keep the center, discard ≥1-s margins, concatenate CTC log-probs, then one LM pass), and report both.
   - Never use absolute sinusoidal PE.
5. **Latency study**: sweep future context from 0 to 1 s. Report greedy and LM CER against lookahead and the measured peak-minus-keystroke delay.
6. **Decoding**: backspace-aware 6-gram beam search tuned on full-session validation. Optional seed ensembles and n-best LLM rescoring, reported as separate ablations.

### Gaps
- The LM weight and insertion bonus used in emg2qwerty were not reported.
- It was not verified whether emg2qwerty CER is computed on raw keystroke sequences (including "⌫") or on text after backspaces are applied. This decides whether LLM correction is well-defined.
- No published neural-LM or LLM rescoring result on emg2qwerty single-subject decoding was verified.
- Card et al.'s exact LM stack (n-gram order, LLM identity) was not in the fetched main text.
- Willett 2023's "improved LM" was not described in the fetched text.
- No winning-solution write-up for Brain-to-Text '25 was found.
