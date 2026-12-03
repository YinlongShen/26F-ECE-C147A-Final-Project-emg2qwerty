# Meta's own wrist-sEMG decoding work: emg2qwerty (NeurIPS 2024 D&B), CTRL-labs Nature 2025 neuromotor interface, emg2pose — protocols, models, recipes, numbers (researched 2026-12-03)

Retrieval note: numbers come from the primary sources cited inline: the emg2qwerty arXiv HTML v3, official GitHub repo files, the Nature article HTML, and the emg2pose arXiv HTML. A page-reading tool extracted them. I extracted emg2qwerty Table 3 twice and got the same values both times. They also match a third-party paper's citation of them (51.8% / 7.0%). Where a source only paraphrased a point, or I could not see it, I say so. "Inference" bullets are my reasoning, not source claims.

## Q1. emg2qwerty: benchmark protocols and every reported CER, plus which setting matches a single-subject random-init project

### Takeaway
emg2qwerty defines two benchmarks over 108 users:
- **Generic (cross-user):** one model trained on the users that are not held out, then tested on 8 held-out users.
- **Personalized:** one model per held-out user, with 2 val and 2 test sessions each. Each model either starts from random weights or is finetuned from the generic model.

The paper has only one CER table (Table 3), which reports the mean ± std over those 8 users. The setting closest to a single-subject, from-scratch project is **Personalized (random-init)**: **15.38 ± 5.88% test CER with no LM (greedy)** and **9.55 ± 5.16% with the 6-gram character-LM beam search**. Validation CER is 15.65 ± 5.95% and 11.03 ± 4.45% respectively.

### Cited Findings
**Citation, venue and versions**
- Full citation: Viswanath Sivakumar, Jeffrey Seely, Alan Du, Sean R. Bittner, Adam Berenzweig, Anuoluwapo Bolarinwa, Alexandre Gramfort, Michael I. Mandel (all Reality Labs, Meta; Seely's work was done while at Meta). "emg2qwerty: A Large Dataset with Baselines for Touch Typing using Surface Electromyography." arXiv:2410.20081. — [arXiv HTML v3](https://arxiv.org/html/2410.20081v3)
- **Venue verified.** The arXiv Comments field reads "Published at NeurIPS 2024 Datasets and Benchmarks Track". Versions: v1 26 Oct 2024, v2 4 Nov 2024, v3 20 Mar 2025. DOI 10.48550/arXiv.2410.20081. Subjects: cs.LG, cs.HC, eess.AS. — [arXiv abs page](https://arxiv.org/abs/2410.20081)
- The repo BibTeX (key `emg2qwerty_neurips2024`) gives *Advances in Neural Information Processing Systems* 37, pp. 91373–91389, Curran Associates. — [emg2qwerty GitHub README](https://github.com/facebookresearch/emg2qwerty)
- NeurIPS 2024 poster page. — [neurips.cc poster 97743](https://neurips.cc/virtual/2024/poster/97743)
- Meta's 5 Dec 2024 blog says emg2qwerty and emg2pose are "to be included at NeurIPS 2024 in the Datasets and Benchmarks track". — [Meta AI blog, 2024-12-05](https://ai.meta.com/blog/open-sourcing-surface-electromyography-datasets-neurips-2024/)

**Protocols**
- **Personalized benchmark:**
  - 8 test users are sampled from the 108 participants.
  - For each test user, 2 sessions are held out for validation and 2 for test; that user's remaining sessions train their personalized model.
  - Initialization is either random or the generic model's weights ("finetuned").
  - [arXiv HTML v3, Sec. 4](https://arxiv.org/html/2410.20081v3)
- **Generic benchmark:**
  - One model is trained on sessions from the remaining "100 users".
  - Two sessions per training user are held out for validation, which keeps the 8 test users out of hyperparameter choices.
  - [arXiv HTML v3, Sec. 4](https://arxiv.org/html/2410.20081v3)
  - In the code, the generic test split is "the union of the test splits of the N held out `user{n}.yaml` configs". — [scripts/generate_splits.py](https://raw.githubusercontent.com/facebookresearch/emg2qwerty/main/scripts/generate_splits.py)
- **Test users:** the paper does not name them; it points to the repo configs. — [arXiv HTML v3](https://arxiv.org/html/2410.20081v3)
  - The `test:` block of `generic.yaml` holds 8 users × 2 sessions = 16 sessions. The users are 5775561, 14989984, 18243794, 43037958, 43359267, 67011593, 71786456 and 75228805. — [config/user/generic.yaml](https://raw.githubusercontent.com/facebookresearch/emg2qwerty/main/config/user/generic.yaml)
  - Example: `user0.yaml` is user 43037958, with 10 train / 2 val / 2 test sessions, all recorded 17–18 Dec 2020. Personalized training-set size therefore varies by user (N_sessions − 4). — [config/user/user0.yaml](https://raw.githubusercontent.com/facebookresearch/emg2qwerty/main/config/user/user0.yaml)
- **Metric:** CER is the Levenshtein edit distance between predicted and ground-truth keystroke sequences, divided by the ground-truth length. — [arXiv HTML v3](https://arxiv.org/html/2410.20081v3)
- **Train vs test windows:** training uses contiguous 4-s windows; test sessions are fed whole, without batching. — [arXiv HTML v3, Sec. 5.2](https://arxiv.org/html/2410.20081v3)
- **What "No LM" means:**
  - The paper does not define its "No LM" column. — [arXiv HTML v3](https://arxiv.org/html/2410.20081v3)
  - The repo's test commands are titled "greedy decoding" (`decoder=ctc_greedy`) and "beam search with the 6-gram char LM" (`decoder=ctc_beam`). The default decoder in `base.yaml` is `ctc_greedy`. — [README](https://github.com/facebookresearch/emg2qwerty); [config/base.yaml](https://raw.githubusercontent.com/facebookresearch/emg2qwerty/main/config/base.yaml)

**Table 3: the only quantitative results table.** CER in %, mean ± std across the 8 held-out test users; lower is better. — [arXiv HTML v3, Table 3](https://arxiv.org/html/2410.20081v3)

| Model | No LM, Val | No LM, Test | 6-gram char-LM, Val | 6-gram char-LM, Test |
|---|---|---|---|---|
| Generic (no personalization) | 55.57 ± 4.40 | 55.38 ± 4.10 | 52.10 ± 5.54 | 51.78 ± 4.61 |
| Personalized (random-init) | 15.65 ± 5.95 | 15.38 ± 5.88 | 11.03 ± 4.45 | 9.55 ± 5.16 |
| Personalized (finetuned from generic) | 11.39 ± 4.28 | 11.28 ± 4.45 | 8.31 ± 3.19 | 6.95 ± 3.61 |

**Statements about Table 3**
- The ± values are standard deviations across the 8 test users, not across random seeds. The caption says the improvements from personalization and from the LM all have p < .005. — [arXiv HTML v3, Table 3](https://arxiv.org/html/2410.20081v3)
- The best setting is personalized, finetuned, with LM: mean test CER 6.95%. The best single user reached a test CER of 3.16%. No other per-user numbers are given (no worst user, no per-user table). — [arXiv HTML v3, Sec. 5.3](https://arxiv.org/html/2410.20081v3)
- **Usability threshold:**
  - Models "tend to become usable at a CER of approximately 10% or less".
  - For comparison, the paper cites Palin et al. (2019): a 2.3% uncorrected error rate for mobile typing, which may include autocorrect.
  - [arXiv HTML v3, Sec. 5.3](https://arxiv.org/html/2410.20081v3)
- **Generic model:**
  - On unseen users it is unusable (CER > 50%). The authors attribute this to having only 100 training users.
  - They note that another group reached usable out-of-the-box generalization with roughly 10× more users, on different tasks.
  - [arXiv HTML v3, Sec. 5.3](https://arxiv.org/html/2410.20081v3)
- **Finetuned vs random-init:** finetuned beats random-init on every metric. The authors read this as evidence that sEMG representations transfer across users. — [arXiv HTML v3, Sec. 5.3](https://arxiv.org/html/2410.20081v3)
- Meta's blog says adding a language model brings CER below 10%, "a value thought to be a critical threshold for making a text model usable". — [Meta AI blog](https://ai.meta.com/blog/open-sourcing-surface-electromyography-datasets-neurips-2024/)
- **Corroboration (non-Meta):** SplashNet (UCLA) quotes the baseline as misrecognizing 51.8% of characters zero-shot and 7.0% after fine-tuning. These equal Table 3's LM test values, rounded. I saw this only in a search snippet. — [SplashNet, arXiv 2506.12356](https://arxiv.org/html/2506.12356v2)

### Inferences
- **The closest Meta setting to our project is "Personalized (random-init)".** It is one user's data, trained from scratch with CTC, 150 epochs, and an unchanged TDS-Conv recipe. Compare our greedy test CER with 15.38 ± 5.88%; if we run the repo's 6-gram beam search, compare with 9.55 ± 5.16%. Differences from our setting:
  - The paper averages over 8 different users, not 89335547.
  - It trains for 150 epochs; the course uses about 40.
  - Its users have N − 4 training sessions (10 for user0). Our subject has 16 training sessions.
  - It holds out 2 val and 2 test sessions per user; the course holds out 1 and 1.
- **One user cannot be compared directly with an 8-user mean.** The per-user std is about 6 CER points, and the only per-user anchor is the best user's 3.16% (finetuned + LM).
- **Course vs paper validation CER.** The course's roughly 30% val CER after 40 epochs is about double the paper's 15.65% (random-init, 150 epochs, 8-user mean). Fewer epochs, which compress the 10-epoch warm-up plus cosine schedule, and differences between users are plausible causes. I have not verified the cause.
- **What the generic "Val" column measures.** It is plausibly the 8 held-out users' val sessions, not `generic.yaml`'s val split of seen users:
  - Table 3 reports every row "across the 8 test users".
  - The generic Val (55.57%) and Test (55.38%) CERs are nearly identical, which suggests unseen users.
  - The paper never states this explicitly.
- **The "Personalized (finetuned)" numbers are not a fair comparator** if our team finetunes the released `generic.ckpt` on user 89335547, because that checkpoint already saw this user's sessions (see Q4).

### Gaps
- I found no per-user CERs for the 8 test users besides the best (3.16%), and no per-user results for any non-test user, including 89335547.
- I did not retrieve the beam-search settings (beam width, LM weight, insertion bonus) from `config/decoder/ctc_beam.yaml`.
- I found no OpenReview reviews for the paper; a search turned up only the NeurIPS poster page and arXiv.

## Q2. Every ablation and analysis in the emg2qwerty paper and appendix

### Takeaway
Beyond Table 3 (generic vs personalized random-init vs personalized finetuned, crossed with no LM vs 6-gram LM), the paper reports no quantitative ablations. The design choices that follow are backed only by qualitative statements:
- spectral vs rectified input
- SpecAugment
- receptive field
- CTC vs cross-entropy

There are no experiments on any of the following:
- number of training users (scaling)
- amount of per-user data
- augmentation components
- model size
- error types
- typing speed vs CER
- number of electrodes
- sampling rate

### Cited Findings
**Design choices backed only by statements**
- **Input features:** spectral features "outperformed rectification of the time domain signal". No numbers. — [arXiv HTML v3, Sec. 5.1](https://arxiv.org/html/2410.20081v3)
- **Augmentation:** SpecAugment gives "modest but consistent improvements". No table. — [arXiv HTML v3, Sec. 5.2](https://arxiv.org/html/2410.20081v3)
- **Receptive field:** a 1-s receptive field (125 samples) is described as having "proven important". No sweep is reported. — [arXiv HTML v3, Sec. 5.1](https://arxiv.org/html/2410.20081v3)
- **Loss:** "we empirically find the best performance with CTC loss". Cross-entropy (possible because key timings are known) is mentioned as the alternative, but no numbers are given. — [arXiv HTML v3, Sec. 5.1](https://arxiv.org/html/2410.20081v3)
- **Hyperparameters:** set without "a thorough sweep". — [arXiv HTML v3, Sec. 5.2](https://arxiv.org/html/2410.20081v3)

**Language-model effect (quantified only in Table 3, test CER)**
- Generic: 55.38 → 51.78.
- Personalized random-init: 15.38 → 9.55.
- Personalized finetuned: 11.28 → 6.95.
- The LM is a 6-gram modified Kneser-Ney character LM (KenLM, trained on WikiText-103 raw). The beam-search decoder is backspace-aware so it "safely updates LM states".
- [arXiv HTML v3, Table 3 & Sec. 5.1](https://arxiv.org/html/2410.20081v3)

**Scaling and data quantity**
- There is no formal curve over number of users or data per user.
- The paper says generalization "emerge[s] even at the scale of 100 users".
- [arXiv HTML v3](https://arxiv.org/html/2410.20081v3)
- Appendix B notes that 94 of the 108 participants have at least 2 hours of data. It frames this as useful for experiments that need equal data per subject. — [arXiv HTML v3, App. B](https://arxiv.org/html/2410.20081v3)

**Signal and domain analyses (text only; no dedicated figure)**
- **Domain shift.** Section 1 lists three sources:
  - anatomy and physiology across users
  - band placement across sessions (bands are doffed and donned between sessions)
  - typing strategy across users
  - [arXiv HTML v3, Sec. 1](https://arxiv.org/html/2410.20081v3)
- **Timing.** sEMG "typically precedes the onset of the corresponding motion by tens of milliseconds", which opens the possibility of "negative latency" detection. Figure 1 shows the left hand activating before the "t" press. — [arXiv HTML v3, Sec. 2 & Fig. 1](https://arxiv.org/html/2410.20081v3)
- **ASR analogy.** Speech is "a time-varying filter applied to a time-varying source", while sEMG arises "through a purely additive combination of muscles". Typing has no homophone ambiguity, but backspace has to be handled. — [arXiv HTML v3, Sec. 1](https://arxiv.org/html/2410.20081v3)
- **Figures.** The paper has only two:
  - Fig. 1: an example of the 32-channel signal plus the hardware. The left and right bands are mirror images: electrode positions match anatomically, but polarity is reversed.
  - Fig. 2: a diagram of the dataset splits.
  - There is no architecture figure and no domain-shift or embedding figure.
  - [arXiv HTML v3](https://arxiv.org/html/2410.20081v3)

**Other sections**
- **Table 1 (positioning):** prior EMG datasets range from 5 to 78 subjects. emg2qwerty is consumer-grade, recorded at the wrist, for HCI, with 108 subjects and multiple sessions per subject. — [arXiv HTML v3, Table 1](https://arxiv.org/html/2410.20081v3)
- **Limitations (Sec. 6):**
  - requires touch-typing skill on QWERTY
  - English only
  - physical keyboard on a desk
  - possible force/amplitude domain mismatch for keyboard-free typing
  - on-device inference is still needed
  - the hardware is proprietary
  - [arXiv HTML v3, Sec. 6](https://arxiv.org/html/2410.20081v3)
- **Future work (Sec. 7):**
  - domain adaptation
  - self-supervision
  - end-to-end sequence learning
  - differentiable language models
  - white-box feature extraction such as unsupervised spike detection and sorting, which "could enable" models robust to electrode placement and physiology
  - [arXiv HTML v3, Sec. 7](https://arxiv.org/html/2410.20081v3)
- **Ethics (App. B):** because the amount of data per subject varies, a generic model may perform unevenly across subgroups. — [arXiv HTML v3, App. B](https://arxiv.org/html/2410.20081v3)
- **Meta's blog on personalization data:** it says personalizing with roughly half an hour of a user's typing data gives further gains, and that cross-user generalization appears at about 100 users. — [Meta AI blog](https://ai.meta.com/blog/open-sourcing-surface-electromyography-datasets-neurips-2024/)

### Inferences
- Every direction the project is considering has no Meta baseline on emg2qwerty:
  - architecture comparison
  - preprocessing/augmentation ablation
  - channel ablation
  - data efficiency
  - sampling rate

  Any controlled result there is new relative to the paper. It also means we must build our own internal baselines with the same splits and decoder.
- The blog's "about half an hour" of personalization data does not match the paper's protocol. The paper's personalized models train on N − 4 full sessions (10 sessions for user0, with an average session of 18.0 min). I found no experiment in the paper text behind the half-hour figure.
- The appendix's "≥2 h for 94/108 users" is a ready precedent for subsampling the training data to equal durations, for example in a data-efficiency curve.

### Gaps
- I could not find quantitative support for the SpecAugment, receptive-field, spectral-vs-rectified or CTC-vs-CE claims. None appears in the paper or appendix text I retrieved.
- I found no error-type analysis (substitutions/insertions/deletions, per-key confusions) and no typing-speed-vs-CER analysis in the paper.

## Q3. emg2qwerty training recipe, architecture, dataset statistics, and labeling

### Takeaway
The baseline is a log-spectrogram front end feeding a per-band rotation-invariant MLP, then 4 TDS conv blocks (1-s receptive field), then CTC. It was trained with Adam for 150 epochs: 10-epoch linear warm-up to 1e-3, then cosine decay to 1e-6, batch 32 per GPU. Augmentations are SpecAugment, ±1 band rotation and 0–60 ms left/right jitter. The paper does not report a parameter count, and it does not try LSTM, Transformer or Conformer models; it only says ResNets, RNNs and Transformers work in ASR. Labels are the actual keylogger keystrokes, typos and backspaces included, mapped to 98 key classes plus a CTC blank.

### Cited Findings
**Architecture**
- **Features:** 33 log-scaled spectral features per channel × 32 channels, computed every 8 ms with a 32 ms window, on a log frequency scale with "appropriate cutoffs" (the exact cutoffs are not given). — [arXiv HTML v3, Sec. 5.1](https://arxiv.org/html/2410.20081v3)
- **First layer:** a 2D batch normalization layer. — [arXiv HTML v3, Sec. 5.1](https://arxiv.org/html/2410.20081v3)
- **Rotation-invariant module (one per band):**
  - A Linear layer plus ReLU is applied to the band's electrodes shifted by −1, 0 and +1, and the three outputs are averaged.
  - Input per band is 33 × 16 = 528 features; output is 384 features. The two bands' outputs are concatenated.
  - [arXiv HTML v3, Sec. 5.1](https://arxiv.org/html/2410.20081v3)
- **TDS blocks:** 4 Time-Depth-Separable convolutional blocks, each with kernel width 32 samples. Receptive field is 1 s (125 samples). Loss is CTC. — [arXiv HTML v3, Sec. 5.1](https://arxiv.org/html/2410.20081v3)
- **Repo model config (`TDSConvCTCModule`):**
  - `in_features` 528 = (n_fft//2+1)×16
  - `mlp_features` [384]
  - `block_channels` [24, 24, 24, 24]
  - `kernel_width` 32 ("total temporal receptive field of 125 samples")
  - [config/model/tds_conv_ctc.yaml](https://raw.githubusercontent.com/facebookresearch/emg2qwerty/main/config/model/tds_conv_ctc.yaml)
- **Repo data module (`WindowedEMGDataModule`):** `window_length` 8000 samples (4 s); `padding` [1800, 200] samples (900 ms past / 100 ms future). — [config/model/tds_conv_ctc.yaml](https://raw.githubusercontent.com/facebookresearch/emg2qwerty/main/config/model/tds_conv_ctc.yaml)
- **Streaming padding:** the paper says the padding is asymmetric — 900 ms past and 100 ms future context — "for streaming". — [arXiv HTML v3, Sec. 5.2](https://arxiv.org/html/2410.20081v3)
- **Language model:**
  - The LM is a 6-gram modified Kneser-Ney character LM trained on WikiText-103 raw with KenLM. It is combined with the CTC outputs in a first-pass, backspace-aware beam-search decoder. — [arXiv HTML v3, Sec. 5.1](https://arxiv.org/html/2410.20081v3)
  - The LM ships in `models/lm/` in binary and ARPA formats; `scripts/lm/build_char_lm.sh <ngram_order>` rebuilds it. — [README](https://github.com/facebookresearch/emg2qwerty)
- **Other architectures:** the paper notes that "convolutional ResNets, RNNs and transformers have all been effective in ASR" but says "we do not explore them here". LSTM and Conformer are not mentioned. — [arXiv HTML v3, Sec. 5.1](https://arxiv.org/html/2410.20081v3)
- **Parameter count:** not reported. — [arXiv HTML v3](https://arxiv.org/html/2410.20081v3)

**Training recipe**
- **Optimizer and schedule:** Adam, 150 epochs. The LR ramps linearly from 1e-8 to 1e-3 over the first 10 epochs, then follows cosine annealing toward 1e-6 (Loshchilov & Hutter). — [arXiv HTML v3, Sec. 5.2](https://arxiv.org/html/2410.20081v3)
- **Batch and compute:**
  - Batch size 32 per GPU.
  - The generic model trained on 8 A10 GPUs; each personalized model on one A10.
  - Frameworks: PyTorch, PyTorch Lightning, Hydra.
  - [arXiv HTML v3, Sec. 5.2](https://arxiv.org/html/2410.20081v3)
- **Repo `base.yaml`:**
  - `seed` 1501, `batch_size` 32, `num_workers` 4, `max_epochs` 150
  - `monitor_metric` val/CER (mode min); ModelCheckpoint monitors val/CER with `save_last: True`
  - defaults: `log_spectrogram` transforms, `tds_conv_ctc` model, `adam` optimizer, `linear_warmup_cosine_annealing` scheduler, `ctc_greedy` decoder
  - [config/base.yaml](https://raw.githubusercontent.com/facebookresearch/emg2qwerty/main/config/base.yaml)
- **Augmentations:**
  - SpecAugment time masking: up to 3 masks, each up to 200 ms.
  - Frequency masking: up to 2 masks, each up to 4 contiguous bins, applied i.i.d. per channel.
  - Band rotation: −1, 0 or +1, sampled uniformly.
  - Temporal alignment jitter: 0–120 samples (60 ms at 2 kHz).
  - [arXiv HTML v3, Sec. 5.2](https://arxiv.org/html/2410.20081v3)
- **Why TDS:** the paper frames its baselines as "standard modeling techniques" from ASR. I found no explicit argument for TDS over other ASR architectures. — [arXiv abs](https://arxiv.org/abs/2410.20081); [arXiv HTML v3](https://arxiv.org/html/2410.20081v3)

**Dataset statistics (Table 2)**
- 108 subjects and 1,135 sessions.
- Sessions per subject: average 10, max 18, min 1.
- Total recording: 346.4 h.
- Per subject: average 3.2 h, max 6.5 h, min 15.3 min.
- Per session: average 18.0 min, max 47.5 min, min 9.5 min.
- Typing rate per subject: average 265, max 439, min 130 keys/min.
- 5,262,671 keystrokes in total.
- [arXiv HTML v3, Table 2](https://arxiv.org/html/2410.20081v3)
- The paper text also gives a mean of 4.4 characters per second. Appendix A says sessions last "10 to 45 minutes", which slightly conflicts with Table 2. — [arXiv HTML v3](https://arxiv.org/html/2410.20081v3)
- **Files:** 1,135 HDF5 session files plus `metadata.csv` (1,136 files). Each file holds left and right sEMG, the prompted text, the keylogger ground truth and timestamps. — [README](https://github.com/facebookresearch/emg2qwerty)

**Hardware and recording**
- sEMG-RD, one band per wrist, with 16 differential electrode pairs per band (32 channels in total) and dry gold-plated electrodes.
- 2 kHz sampling, 12-bit depth, maximum amplitude 6.6 mV.
- Analog band-pass with −3 dB points at 20 Hz and 850 Hz, plus a 40 Hz high-pass in post-processing.
- Data streamed over Bluetooth; the keyboard was an Apple Magic Keyboard (US English).
- [arXiv HTML v3, Sec. 4 & App. A](https://arxiv.org/html/2410.20081v3)

**Participants and protocol**
- **Screening:** participants self-reported touch-typing (correct finger-to-key mapping at least about 90% of the time) and then passed a typing speed/accuracy test. Rigid finger mapping was not enforced.
- **Prompts:** lowercase text with basic punctuation — words sampled from a dictionary plus English Wikipedia sentences, filtered for offensive terms.
- **Typos:** backspace could be used freely to correct them.
- **Sessions:** bands were doffed and donned between sessions.
- **Quality control:** sessions with Bluetooth failures or missing keylogger ground truth were discarded.
- [arXiv HTML v3, Sec. 4 & App. A](https://arxiv.org/html/2410.20081v3)

**Labels and alignment**
- **Ground truth and synchronization:**
  - A keylogger records each key's key-down and key-up timestamps.
  - A synchronization algorithm corrects clock drift between the sEMG devices and the laptop.
  - Left and right bands are aligned by interpolating to the nearest sample (0.5 ms).
  - [arXiv HTML v3, Sec. 4](https://arxiv.org/html/2410.20081v3)
- **What goes into a training window (code):**
  - Windowed training labels come from the keylogger keystrokes (condition `on_keyboard`), not from the prompt text.
  - A key belongs to a window if its key-down (`start`) time falls inside the un-padded window. Padding adds context but no labels.
  - `window_length=None` gives one window covering the whole session (used at test time).
  - Stride defaults to the window length (non-overlapping windows). A random-offset `jitter` exists but defaults to False in the dataset class.
  - [emg2qwerty/data.py](https://raw.githubusercontent.com/facebookresearch/emg2qwerty/main/emg2qwerty/data.py)
- **Character set (code):**
  - 98 key labels plus a CTC blank, so `num_classes` = 99 and the blank index is 98.
  - Labels cover a–z, A–Z, 0–9, 32 ASCII punctuation marks, backspace (⌫), enter (⏎), space and shift (⇧).
  - There is no case folding: uppercase letters are their own classes, and shift is a separate class.
  - Unsupported keys (for example tab, ctrl, cmd) are dropped after normalization.
  - [emg2qwerty/charset.py](https://raw.githubusercontent.com/facebookresearch/emg2qwerty/main/emg2qwerty/charset.py)

### Inferences
- **Effective batch size:** the generic model's is 8 × 32 = 256; a personalized model's is 32 (one GPU).
- **Backspaces in CER.** CER is computed on keystroke sequences, and ⌫ is a label. Backspace keystrokes are therefore probably part of both targets and predictions — models must decode corrections, not the final text. Verify this in the metric code before claiming it in the report.
- **Frame-rate budget for a sampling-rate study.** At 125 Hz frames and 4.4 keys/s on average, there are about 28 frames per key. The fastest subject (439 keys/min ≈ 7.3 keys/s) leaves about 17 frames per key. CTC needs at least one frame per label (more around repeated characters), so heavy temporal downsampling of the frame rate will eventually make CTC alignment infeasible for fast typists. Reducing the raw sampling rate (2 kHz) is a separate question from the frame rate.
- **Parameter count.** The paper gives none, so count the baseline's parameters directly (sum of `numel`) for any architecture-size comparison; do not take a figure from a third party.

### Gaps
- I did not retrieve the exact log-spectrogram frequency cutoffs, the SpecAugment `time_mask_param` value in the transforms config, the beam-search configuration, or the metric code's handling of backspace.
- Typing speed and session durations for user 89335547 specifically were not checked (they are in `metadata.csv`).
- For left/right shift keys, my read of `charset.py` was ambiguous: they may be mapped to ⇧ or dropped. Check the code.

## Q4. How the generic vs personalized splits were built, and the generic.ckpt leakage for user 89335547

### Takeaway
`scripts/generate_splits.py` (seed 1501) works in two steps:
- It holds out 8 users for personalization, chosen by giving precedence to users with the most sessions among users without quality-check tags.
- Every other user with at least 4 sessions goes into the generic split, with 2 val sessions per user and the rest train.

User 89335547 is not one of the 8 held-out users. `generic.yaml` lists 16 of its sessions in generic **train**, and its remaining 2 sessions sit in the block after train and before `test:`, i.e., generic **val**. The released generic model was trained (16 sessions) and checkpoint-selected (2 sessions) on all 18 of this subject's sessions. Finetuning `generic.ckpt` on 89335547 therefore does not reproduce the paper's "personalized (finetuned)" protocol and gives optimistic CERs.

### Cited Findings
- **What the script says it does** (quoted from its docstring):
  - "Samples N users to be held out for personalization by giving precedence to those with the most number of sessions."
  - "Generates a single `generic.yaml` config such that the train and val splits are from all but the N users held out in (1), and the test split is the union of the test splits of the N held out `user{n}.yaml` configs."
  - [scripts/generate_splits.py](https://raw.githubusercontent.com/facebookresearch/emg2qwerty/main/scripts/generate_splits.py)
- **Script defaults:** `--n-test-users` 8, `--n-val-sessions-per-user` 2, `--n-test-sessions-per-user` 2, `--min-train-sessions-per-user` 2, `--seed` 1501. — [scripts/generate_splits.py](https://raw.githubusercontent.com/facebookresearch/emg2qwerty/main/scripts/generate_splits.py)
- **Choosing the held-out users (`sample_test_users`):**
  - Any user with non-empty `quality_check_tags` in `metadata.csv` is excluded from candidacy.
  - The remaining users are taken tier by tier, from the highest session count downward, with random subsampling inside the last tier.
  - [scripts/generate_splits.py](https://raw.githubusercontent.com/facebookresearch/emg2qwerty/main/scripts/generate_splits.py)
- **Generic split:**
  - It includes all non-held-out users, QC-tagged users included.
  - Users with fewer than 2 + 2 = 4 sessions are dropped by `filter_users`.
  - 2 val sessions are sampled per user and the rest go to train. Generic test = the held-out users' personalized test sessions.
  - [scripts/generate_splits.py](https://raw.githubusercontent.com/facebookresearch/emg2qwerty/main/scripts/generate_splits.py)
- **User 89335547 in generic train: 16 sessions.** All carry the suffix `-keystrokes-dca-study@1-0efbe614-9ae6-4131-9192-4398359b4f5f`. — [config/user/generic.yaml](https://raw.githubusercontent.com/facebookresearch/emg2qwerty/main/config/user/generic.yaml)
  - 2021-06-02: 1622679967, 1622681518, 1622682789
  - 2021-06-03: 1622765527
  - 2021-06-04: 1622861066, 1622862148, 1622863166
  - 2021-06-05: 1622884635, 1622885888, 1622889105
  - 2021-07-21: 1626915176, 1626916256, 1626917264
  - 2021-07-22: 1627001995, 1627003020, 1627004019
- **User 89335547's other 2 sessions:** `2021-06-03-1622764398-...` and `2021-06-03-1622766673-...`.
  - They appear after the train block and before the `test:` header, i.e., in the generic val block. This fits the script's 2 val sessions per user, and 16 + 2 = 18 sessions in total.
  - 89335547 does not appear in the `test:` block, which holds only the 8 held-out users listed in Q1.
  - The tool I used read the file in two chunks. The second chunk did not show the `val:` header itself, so the val placement rests on the first chunk ending partway through val.
  - [config/user/generic.yaml](https://raw.githubusercontent.com/facebookresearch/emg2qwerty/main/config/user/generic.yaml)
- **Generic training uses val for checkpoint selection.** It runs with `user=generic` on 8 GPUs. `base.yaml` monitors val/CER (mode min) through ModelCheckpoint, so generic-val sessions drive checkpoint selection. — [README](https://github.com/facebookresearch/emg2qwerty); [config/base.yaml](https://raw.githubusercontent.com/facebookresearch/emg2qwerty/main/config/base.yaml)
- **The official personalization command applies `generic.ckpt` only to the held-out users.** It uses `user="glob(user*)"` (user0–user7) with `checkpoint=${HOME}/emg2qwerty/models/generic.ckpt`. — [README](https://github.com/facebookresearch/emg2qwerty)
- **The paper's own rationale:** the generic model's 2 validation sessions per training user keep the 8 test users out of hyperparameter choices, i.e., test users are fully unseen by the generic model. — [arXiv HTML v3, Sec. 4](https://arxiv.org/html/2410.20081v3)
- **No `single_user.yaml` in the official repo.** `config/user/single_user.yaml` returns HTTP 404 there, so the course's single-subject split (16/1/1) is not part of the official benchmark. — [raw URL attempted](https://raw.githubusercontent.com/facebookresearch/emg2qwerty/main/config/user/single_user.yaml)

### Inferences
- **How leaky `generic.ckpt` is depends on where the course's val/test sessions sit:**
  - If they are among the 16 generic-train sessions, the released checkpoint was trained directly on them.
  - If they are the 2 generic-val sessions (…4398, …6673), they were used to select the checkpoint.
  - Either way, the "finetune from `generic.ckpt`" setting for 89335547 is contaminated. Compare the course `single_user.yaml` session IDs against the lists above to state which case applies.
- **A clean "pretrain on other users, then finetune" experiment** would need a generic model retrained with 89335547 removed from `generic.yaml`, or an honest report limited to random-init comparisons.
- **89335547 probably carries quality-check tags.** It has 18 sessions, the dataset maximum, yet the held-out user0 (43037958) has only 14. The selection scans session-count tiers from the top, so a QC-clean 18-session user would have been taken before any 14-session user. 89335547 was therefore most likely excluded from held-out candidacy because it has quality-check tags in `metadata.csv`. This assumes the committed YAMLs were produced by the committed script and the released metadata; check `metadata.csv` (`quality_check_tags`) to confirm.
- **"100 users" is likely nominal.** Table 2 reports a minimum of 1 session per subject, and the generic split drops users with fewer than 4 sessions. The generic train set therefore probably has at most 99 users, and the paper's "100 users" is likely just 108 − 8. I have not verified this by counting.

### Gaps
- I did not inspect the hyperparameters or config embedded in the released `models/generic.ckpt`, so I cannot independently confirm it was trained with exactly this committed `generic.yaml`. The user's team reports that it was.
- I did not count the distinct users in the generic train and val blocks: the file is 115 KB and the reading tool cannot count reliably.

## Q5. CTRL-labs at Reality Labs, "A generic non-invasive neuromotor interface for human-computer interaction" (Nature 2025)

### Takeaway
This paper (Nature 645:702–711; published 23 Jul 2025) uses the same 16-channel, 2 kHz sEMG-RD wristband family. It trains generic decoders on thousands of participants, including **6,527 handwriting participants**.

| Task | Model | Loss / output |
|---|---|---|
| Handwriting | MPF features → rotation-invariant FC → **causal 15-layer Conformer** | **CTC + FastEmit**, greedy decoding |
| Discrete gestures | Conv + 3-layer LSTM | — |
| Wrist | MPF + 2-layer LSTM | — |

Offline performance follows a power law in both data and parameters. Closed-loop handwriting reaches 20.9 WPM. Personalizing handwriting with 20 min of data improves median performance by 16%. That gain shrinks as pretraining scale grows, and finetuning on another participant's data hurts. Single-participant models generalize poorly to other people.

### Cited Findings
**Citation and dates**
- Full citation: Kaifosh, P., Reardon, T. R. & CTRL-labs at Reality Labs. "A generic non-invasive neuromotor interface for human-computer interaction." *Nature* 645, 702–711 (2025). DOI 10.1038/s41586-025-09255-w. — [Nature article](https://www.nature.com/articles/s41586-025-09255-w)
- Received 23 Feb 2024, accepted 6 Jun 2025, published 23 Jul 2025; issue date 18 Sep 2025; open access. — [Nature article](https://www.nature.com/articles/s41586-025-09255-w)
- Corresponding authors are Kaifosh and Reardon, at Reality Labs at Meta, New York. All contributors are current or former Meta employees. — [Nature article](https://www.nature.com/articles/s41586-025-09255-w)
- The bioRxiv preprint (10.1101/2024.02.23.581779, Feb 2024) is titled "A generic noninvasive neuromotor interface…". — [bioRxiv PDF](https://www.biorxiv.org/content/10.1101/2024.02.23.581779.full.pdf)

**Hardware (sEMG-RD)**
- Dry electrodes, 2 kHz sampling, low noise of 2.46 μVrms, dynamic range about 65.5 dB.
- 48 electrode pins form 16 bipolar channels, aligned with the forearm's proximal–distal axis.
- Four band sizes, with inter-electrode spacing of 10.6, 12, 13 or 15 mm.
- Analog 20 Hz high-pass and 850 Hz low-pass.
- Bluetooth, more than 4 h of battery. The IMU was not used in any reported experiment.
- [Nature, Fig. 1 & ED Fig. 1](https://www.nature.com/articles/s41586-025-09255-w)

**Participants and splits**
- **Training participants:**
  - wrist: 162 (96 of them with 2 sessions)
  - discrete gestures: 4,900
  - handwriting: 6,627 in total, about 1 h 15 min each on average
- **Held-out offline test participants:** 22 (wrist), 100 (gestures), 50 (handwriting).
- **Handwriting split:** of 100 held-out participants, 50 are val and 50 are test.
- **Naive closed-loop participants:** 17 (wrist), 24 (gestures), 20 (handwriting).
- **Demographics:** reported for 11,236 participants.
- [Nature, Results, Methods, ED Fig. 3](https://www.nature.com/articles/s41586-025-09255-w)

**Handwriting model**
- **Architecture:**
  - MPF ("multivariate power frequency") features: 160-sample (80 ms) window, 40-sample (20 ms) stride, 384 dims.
  - A rotation-invariance module: FC with 512 units and LeakyReLU, using ±1-channel shifts.
  - A Conformer "consisting of 15 layers", with 4 heads and conv kernel 8. Stride is 1 except at layers 5 and 10 (stride 2).
  - Causal local self-attention, with a window of 16 for the first 10 layers and 8 for the last 5.
  - Channel-averaged pooling, then linear, then softmax.
  - [Nature, Methods](https://www.nature.com/articles/s41586-025-09255-w)
- **Loss and decoding:** CTC ("alignment free loss") with FastEmit regularization to reduce streaming latency. Decoding is greedy CTC, with repeats removed. No LM or beam search is described for the reported results. — [Nature, Methods](https://www.nature.com/articles/s41586-025-09255-w)
- **Augmentation:** SpecAugment (time and frequency masks) plus rotation augmentation that shifts all channels by −1, 0 or +1, chosen uniformly. — [Nature, Methods](https://www.nature.com/articles/s41586-025-09255-w)
- **Model sizes:** about 1M and about 60M parameters, varied through the feed-forward and input dimensions. The largest model has 60.2M parameters, needs 801.7 MFLOPs per output sample, and was trained on 6,527 participants. — [Nature, Methods & Fig. 5](https://www.nature.com/articles/s41586-025-09255-w)
- **Recipe:**
  - AdamW, up to 200 epochs, batch 512 (32 processes × 16).
  - Weight decay 5e-2, gradient-clip norm 0.1.
  - Cosine schedule with 1,500 warm-up steps.
  - LR 6e-4 for the 1M model and 3e-4 for the 60M model.
  - The largest run took 33 min per epoch, 4 days 17 h in total, on 4 A10G GPUs.
  - [Nature, Methods](https://www.nature.com/articles/s41586-025-09255-w)

**Other task models**
- **Discrete gestures:**
  - Preprocessing: input rescaled by 2.46e-6, 40 Hz 4th-order Butterworth high-pass, and compression f(x) = x/(μ+|x|) with μ = 32.
  - Network: 1D conv with stride 10 (2 kHz → 200 Hz), dropout 0.1, LayerNorm, 3 LSTM layers, LayerNorm, then a linear + sigmoid output over 9 gestures. Width is 128 (small) or 512 (large).
  - Loss: multilabel BCE.
  - Recipe: Adam with clipping, batch 512, LR warm-up from 5e-7 to 5e-4 over 5 epochs, then halved every 25 epochs.
  - Labels are shifted +100 ms, with a matching tolerance of −50 to +250 ms.
  - [Nature, Methods](https://www.nature.com/articles/s41586-025-09255-w)
- **Wrist:**
  - Network: MPF features, rotation-invariant FC (512), 2 LSTM layers of 512, then a linear output.
  - Loss: L1.
  - Recipe: Adam 1e-3, batch 1,024, 4-s segments, up to 300 epochs.
  - [Nature, Methods](https://www.nature.com/articles/s41586-025-09255-w)
- **Feature comparison:** MPF features beat RMS-power features for wrist decoders (p < 1e-4), with the RMS models parameter-matched at 4.4M. — [Nature, ED Fig. 6](https://www.nature.com/articles/s41586-025-09255-w)

**Results**
- **Offline:**
  - "greater than 90% classification accuracy for held-out participants in handwriting and gesture detection" (handwriting in Fig. 2g, n = 50 held-out participants).
  - Wrist angle velocity error below 13° s⁻¹.
  - [Nature, Abstract & Results](https://www.nature.com/articles/s41586-025-09255-w)
- **Closed loop:**
  - Handwriting: 20.9 WPM (Fig. 3j). Open-loop handwriting without a pen reached 25.1 WPM (n = 75); phone keyboards are "below 36 WPM".
  - Discrete gestures: 0.88 detections/s, vs 1.45 for a Joy-Con.
  - Wrist: 0.66 target acquisitions/s, with a median acquisition time of 1.51 s vs 0.68 s for a MacBook trackpad.
  - The handwriting decoder's information rate is 528 bits/min.
  - [Nature, Results & Discussion](https://www.nature.com/articles/s41586-025-09255-w)
- **Example:** in Supplementary Video 3, one user's single session reaches CER 0.057 at 28.4 WPM. — [Nature, Supplementary Video 3 caption](https://www.nature.com/articles/s41586-025-09255-w)

**Scaling**
- "empirical performance follows a power law both as a function of parameters and data quantity". — [Nature, Results](https://www.nature.com/articles/s41586-025-09255-w)
- **Fitted form:** Er = e + A_N/N^αN + A_D/D^αD, with N = participants and D = parameters. Personalization curves are fitted as Er = e + A/N^α. Fits minimize MSLE using L-BFGS-B with 200 basin-hopping iterations. — [Nature, Methods](https://www.nature.com/articles/s41586-025-09255-w)
- **Grid:**
  - handwriting: 9 corpora from 25 to 6,527 participants, geometrically spaced
  - gestures: 40 to 4,800 participants
  - wrist: 20 to 130 participants
  - The exponents are in Supplementary Tables 1–2.
  - [Nature, Methods](https://www.nature.com/articles/s41586-025-09255-w)

**Personalization (handwriting)**
- **Setup:**
  - 40 held-out test participants, with 1, 2, 5, 10 and 20 min of labelled data.
  - Finetuning LR(N) = 1.24e-5 × N^−0.42, where N is the number of pretraining participants.
  - Cosine schedule with no warm-up, no weight decay, 300 epochs, batch 256, and no early stopping in the main results.
  - 3 sessions per participant are held out for test, one per posture.
  - [Nature, Methods](https://www.nature.com/articles/s41586-025-09255-w)
- **Main gain:** "using just 20 min of personalization data resulted in a 16% improvement in the median performance", for a generic model pretrained on 6,400 participants. Gains shrink as pretraining participants increase. — [Nature, Fig. 5c](https://www.nature.com/articles/s41586-025-09255-w)
- **Equivalent pretraining data (Fig. 5d):**
  - For the 25-participant model (1,900 min of pretraining), 20 min of personalization "was equivalent to training a generic model with 14,000 min of additional data from other participants", i.e. 7× the original corpus.
  - The text gives "only about 1 min for the 200 participant model".
  - [Nature, Fig. 5d](https://www.nature.com/articles/s41586-025-09255-w)
- **Own vs other participants' data (Fig. 5e):**
  - Same-participant personalization improved 88% of participants, with a relative improvement of 8.35 ± 2.36%.
  - Personalizing on another participant's data improved only 7% of pairs, with an average relative decrease of 8.86 ± 0.53%.
  - [Nature, Fig. 5e](https://www.nature.com/articles/s41586-025-09255-w)
- **Who benefits (Fig. 5f):** gains correlate with the pretrained model's CER, i.e. weaker users gain more; max P = 0.0035. — [Nature, Fig. 5f](https://www.nature.com/articles/s41586-025-09255-w)
- **Early stopping (ED Fig. 10):** repeated with early stopping, more personalization data — not more iterations — drives the gain, and regressions among top users disappear. The authors caution these are validation-only results. — [Nature, ED Fig. 10](https://www.nature.com/articles/s41586-025-09255-w)

**Single-participant models (discrete gestures; the closest analogue to single-subject training)**
- **Setup:** 100 participants with at least 5 sessions; models trained on 2, 3 or 4 sessions and tested on one held-out session. — [Nature, Methods & Fig. 2c–d](https://www.nature.com/articles/s41586-025-09255-w)
- **Findings:**
  - Same-participant performance improves "substantially" with more sessions.
  - Cross-participant performance is "substantially worse" and benefits "only mildly" from more data.
  - "For 98% of participants, the model trained on their own data performed better compared with all other single-participant models."
  - Donor and receiver performance are uncorrelated (r = 0.11, p = 0.26).
  - Gesture signatures are more similar within a band placement than across placements or individuals.
  - [Nature, Fig. 2c–d & ED Fig. 5](https://www.nature.com/articles/s41586-025-09255-w)

**Data and code release**
- **Paper statement:** "We have publicly released 1,060 sEMG recordings from 300 participants spanning the 3 tasks" — 100 participants per task, about 74 h wrist, 63 h gestures, 126 h handwriting — under CC BY-NC-SA 4.0. — [Nature, Data availability (Methods)](https://www.nature.com/articles/s41586-025-09255-w)
- **Repo:**
  - Each task has an 80 / 10 / 10 participant train/val/test split.
  - Handwriting: train 80 users / 618 recordings / 98.8 h; val 10 / 135 / 31.5 h; test 10 / 54 / 10.4 h.
  - Data are 2 kHz and high-pass filtered at 40 Hz.
  - The README warns its metrics "may deviate slightly" from the paper. Its license is listed as CC-BY-NC-4.0.
  - [generic-neuromotor-interface README](https://github.com/facebookresearch/generic-neuromotor-interface)

### Inferences
- **Scale explains the generic gap.** emg2qwerty's generic model saw about 100 users and fails on new users (>50% CER). Meta's own handwriting decoder needed about 6.5k participants to reach >90% accuracy on held-out people. A single-subject project should not expect cross-user transfer from small pretraining pools.
- **Personalization pays off most when pretraining is small** (7× equivalent data at 25 participants). This supports framing single-user and small-pool regimes as data-limited.
- **Reusable methods for the project:**
  - Fit power laws to CER vs minutes or sessions of training data (Er = e + A/N^α) for the data-efficiency study.
  - Use fixed data budgets (1/2/5/10/20 min or 2/3/4 sessions).
  - Report the fraction of cases improved and the relative change (mean ± s.e.m.).
  - Beware early stopping on the test set.
- **Architecture menu, as Meta itself uses it:**
  - a causal Conformer + CTC for text-like output (handwriting)
  - LSTM heads after a conv/feature front end (gestures, wrist)
  - ±1-channel rotation augmentation plus SpecAugment in all text models
  - Front ends reduce 2 kHz raw sEMG to 50 Hz (MPF, 20 ms stride) or 200 Hz (gesture conv); emg2qwerty uses 125 Hz frames.

### Gaps
- I could not retrieve the exact offline handwriting CER values for the generic models; they are plotted in Fig. 2g/5 but not stated in the text. The fitted scaling exponents (Supplementary Tables 1–2) and the CER range in Fig. 5f were also not available.
- I found no channel-count, electrode-subset or sampling-rate ablations, and no explicit latency or lookahead numbers, in the retrieved text.
- **License conflict:** the paper says CC BY-NC-SA 4.0, but the repo README says CC-BY-NC-4.0.
- **Count discrepancies:**
  - The README's per-task hours (wrist 77.2 h, gestures 64.0 h, handwriting 140.7 h) do not exactly match the paper's 74 / 63 / 126 h.
  - Its recording counts sum to 1,089, not the paper's 1,060.

## Q6. emg2pose (Meta, NeurIPS 2024 Datasets & Benchmarks): architectures, generalization, transferable lessons

### Takeaway
emg2pose (193 users, 370 h, 16 channels per band at 2 kHz, motion-capture labels) benchmarks generalization to unseen users, unseen pose "stages", and both.

- **Best baseline (vemg2pose):** a TDS conv featurizer from 2 kHz down to 50 Hz, then a 2×512 LSTM that predicts joint-angle velocities.
- **Transformer:** a BERT-style transformer decoder "performs similarly or slightly worse than the LSTM".
- **Data scaling:** more training users considerably reduces error on held-out users.
- **Augmentation:** the same ±1 rotation augmentation as the other papers.

### Cited Findings
**Citation and venue**
- Full citation: Sasha Salter*, Richard Warren*, Collin Schlager*, Adrian Spurr, Shangchen Han, Rohin Bhasin, Yujun Cai, Peter Walkington, Anuoluwapo Bolarinwa, Robert Wang, Nathan Danielson, Josh Merel, Eftychios Pnevmatikakis, Jesse Marshall (Reality Labs, Meta). "emg2pose: A Large and Diverse Benchmark for Surface Electromyographic Hand Pose Estimation." arXiv:2412.02725v1 (2 Dec 2024). — [arXiv HTML](https://arxiv.org/html/2412.02725)
- **Venue:** NeurIPS 2024 Datasets & Benchmarks, per Meta's blog and the NeurIPS poster page. The arXiv text I read carries no venue statement. — [Meta AI blog](https://ai.meta.com/blog/open-sourcing-surface-electromyography-datasets-neurips-2024/); [NeurIPS poster 97615](https://neurips.cc/virtual/2024/poster/97615)

**Dataset**
- 193 users, 370 h, 29 stages, 751 sessions (band placements), about 80M labelled frames.
- sEMG-RD with 16 bipolar channels per band. Appendix A gives 2 kHz at 12 bits; Sec. 3.1's "22kHz" is inconsistent with that.
- Motion capture: 26-camera OptiTrack at 60 Hz, 19 markers per hand. Inverse kinematics failed on 12.7% of frames.
- [arXiv HTML](https://arxiv.org/html/2412.02725)

**Splits**
- Three test sets: User (unseen users), Stage (unseen stages) and User+Stage.
- Overall ratio about 0.7 : 0.1 : 0.2.
- The train split has 158 subjects, 250.9 h and 23 stages.
- [arXiv HTML](https://arxiv.org/html/2412.02725)

**Models**
- **vemg2pose:**
  - Three 1D convolutions (kernels 11, 5, 17; strides 5, 2, 4) and 4 TDS blocks, taking 2 kHz down to 50 Hz.
  - An LSTM with "two hidden layers of size 512" predicts joint angular velocities, which are integrated over time.
  - The output is scaled by 0.01.
  - [arXiv HTML, App. C.1](https://arxiv.org/html/2412.02725)
- **Comparison models:**
  - emg2pose: TDS + MLP predicting angles.
  - NeuroPose: U-Net.
  - SensingDynamics: 2D conv + MLP.
  - [arXiv HTML, Table 7](https://arxiv.org/html/2412.02725)

**Preprocessing and training**
- Preprocessing:
  - 40 Hz high-pass.
  - Rescaling so the noise floor has std 1.
  - The left hand's signal sign is flipped.
- Loss: L1 on joint angles (weight 1) plus a fingertip distance term (weight 0.01).
- Training:
  - Windows of 1–6 s.
  - Up to 500 epochs, with early stopping after 50 epochs without improvement.
  - Batch 64 per GPU.
- Sweep over:
  - window length (2,000–12,000 samples)
  - LR (1e-3 / 1e-4)
  - gradient clipping
  - MLP vs LSTM decoder

  "A learning rate of 0.001 was universally optimal."
- Rotation augmentation shifts the channels by one of three uniformly sampled offsets, during training only.
- [arXiv HTML, Sec. 4 & App. C.4](https://arxiv.org/html/2412.02725)

**Results: regression, mean ± SD across users (angular error ° / landmark distance mm)** — [arXiv HTML, results table](https://arxiv.org/html/2412.02725)

| Test set | vemg2pose | NeuroPose | SensingDynamics |
|---|---|---|---|
| User | 12.2 ± 1.3 / 15.8 ± 1.9 | 13.2 ± 1.1 / 17.5 ± 1.3 | 15.5 ± 1.4 / 21.8 ± 2.1 |
| Stage | 15.2 ± 1.6 / 20.4 ± 2.2 | 17.2 ± 1.7 / 24.0 ± 2.1 | 18.8 ± 1.6 / 26.6 ± 2.0 |
| User + Stage | 15.8 ± 1.4 / 21.6 ± 2.0 | 17.5 ± 1.5 / 24.9 ± 1.7 | 18.7 ± 1.6 / 27.2 ± 2.0 |

**Tracking (vemg2pose only)**
- User: 7.7 ± 1.0° / 10.3 ± 1.5 mm. Stage: 11.2 ± 1.4 / 15.2 ± 1.9. User+Stage: 11.0 ± 1.0 / 15.4 ± 1.4.
- Significance was tested with Wilcoxon signed-rank tests with Bonferroni correction.
- [arXiv HTML](https://arxiv.org/html/2412.02725)
- Meta's blog says "only 1 cm error on held-out users". This matches the tracking-task User value (10.3 mm), not the regression value (15.8 mm). — [Meta AI blog](https://ai.meta.com/blog/open-sourcing-surface-electromyography-datasets-neurips-2024/)

**LSTM vs Transformer decoder (App. D.3)**
- Setup: a BERT-style encoder, swept over 2/4/6 layers and 2/4/8 heads, with its feature dimension halved for memory.
- Regression (Transformer vs LSTM): User 12.5 vs 12.2°; Stage 16.1 vs 15.2°; User+Stage 16.2 vs 15.8°.
- Tracking: 8.0 vs 7.7°; 11.7 vs 11.2°; 11.4 vs 11.0°.
- "In general, the transformer performs similarly or slightly worse than the LSTM."
- [arXiv HTML, Tables 8–9](https://arxiv.org/html/2412.02725)

**Other analyses**
- **Velocity vs position (App. D.2):** "emg2pose has similar joint angular error in the regression task, but much worse performance on the tracking task". Velocity space also encourages smoother predictions. — [arXiv HTML, App. D.2](https://arxiv.org/html/2412.02725)
- **Data scaling (Fig. 6):** increasing the number of training users considerably reduces error for held-out users, and more stages per user helps in every generalization mode. — [arXiv HTML, Fig. 6](https://arxiv.org/html/2412.02725)
- **Holding out data (Fig. 7):** excluding users or stages from training markedly degrades performance. — [arXiv HTML, Fig. 7](https://arxiv.org/html/2412.02725)
- **Difficulty:**
  - Stage difficulty varies a lot.
  - The thumb is most reliably predicted, and proximal joints are easier than distal ones.
  - Visual occlusion does not hurt sEMG.
  - [arXiv HTML, Sec. 4.3, App. D.1, D.4](https://arxiv.org/html/2412.02725)
- **Limitations and future work:**
  - Cross-person generalization "will likely require new algorithmic advances".
  - Personalization "has also been shown to be beneficial" but is not explored.
  - State-space, diffusion and probabilistic models are left for future work.
  - There is no human-in-the-loop testing.
  - [arXiv HTML, Sec. 5 & Conclusion](https://arxiv.org/html/2412.02725)
- **Non-Meta follow-up (Mar 2026):** a re-evaluation reports that once a scaling scalar is tuned, position decoding outperforms velocity decoding on Tracking in all three conditions. I saw this only in a search snippet and did not verify it. — [arXiv 2603.08212](https://arxiv.org/abs/2603.08212)

### Inferences
- **Lessons that transfer to keystroke decoding:**
  - A TDS conv front end plus a recurrent (LSTM) head is Meta's strongest sEMG sequence baseline at the scale of about 150 users. A Transformer head did not beat it, so a "CNN + RNN" variant of the emg2qwerty TDS model is a well-motivated comparator for the architecture study.
  - Noise-floor normalization and ±1-electrode rotation augmentation are standard across Meta's sEMG work.
  - Front-end downsampling to about 50 Hz works for continuous pose.
  - Report generalization axes separately (user vs session/placement vs content).

### Gaps
- Parameter counts, the optimizer name and the LR schedule for emg2pose models were not visible in the text I read.
- No rotation-augmentation ablation or held-out-session (band placement) test set is reported separately.

## Q7. Later Meta material (2025–2026) and what is newest

### Takeaway
Meta has published no updated emg2qwerty benchmark numbers, leaderboard or follow-up emg2qwerty paper as of 2026-12-03.

**Meta items since the 2024 papers:**
- the Nature paper and its code/data release (Jul 2025)
- a NeurIPS 2025 demo
- a NEMAR EMG-BIDS re-release of emg2qwerty (v2.0.0, dated Feb 2026)
- archival of the emg2qwerty GitHub repo on **1 Aug 2026** (now read-only)
- a NeurIPS 2026 workshop demo of the "Meta Neural Band", scheduled for 12 Dec 2026, with no new numbers

**Newest emg2qwerty results are not from Meta.** The newest headline result I saw is a non-Meta Nov 2026 arXiv paper claiming 25.13% cross-user CER.

### Cited Findings
- **NEWEST (Meta), emg2qwerty repo archived:** the repo page says "This repository was archived by the owner on Aug 1, 2026. It is now read-only."
  - Code license CC-BY-NC-4.0; the page shows 10 commits.
  - There is no changelog, news or leaderboard on the page.
  - [emg2qwerty GitHub](https://github.com/facebookresearch/emg2qwerty)
- **NEWEST (Meta-adjacent), NEMAR re-release:**
  - Dataset nm000104 v2.0.0, "Published Feb 23, 2026".
  - BIDS datatype "emg" plus a Zarr copy; 108 participants, 1,135 sessions, 346.4 h, 5.26M keystrokes, 32 channels at 2 kHz; 223 GB.
  - The full archive was removed, so files are downloaded individually.
  - License CC-BY-NC-SA-4.0; DOI 10.82901/nemar.nm000104.
  - It lists the emg2qwerty authors and Meta Reality Labs / CTRL-labs funding, but the page does not name the uploader and does not describe changes from the original release.
  - [NEMAR nm000104](https://nemar.org/dataset/nm000104)
  - The original repo already ships `scripts/convert_to_bids.py`. — [README](https://github.com/facebookresearch/emg2qwerty)
- **NEWEST (Meta), NeurIPS 2026 demo:** "Meta Neural Band", presented by Dan Hill and Alexandre Gramfort in the workshop "Foundation Models for the Brain and Body".
  - Scheduled Sat 12 Dec 2026, 3:30–5:00 PM AEDT.
  - It describes a calibration-free sEMG wristband trained on thousands of participants and reports no accuracy, latency or benchmark numbers.
  - [NeurIPS 2026 entry 174097](https://neurips.cc/virtual/2026/174097)
- **NeurIPS 2025 demo:** a listing titled "Demo: Meta Reality Labs neural wrist band". I saw the title in search results only; the page was not read. — [NeurIPS 2025 entry 130020](https://neurips.cc/virtual/2025/130020)
- **2025, Nature paper and code/data:** published 23 Jul 2025 (see Q5). The generic-neuromotor-interface repo has 8 commits and no changelog. — [Nature](https://www.nature.com/articles/s41586-025-09255-w); [GitHub](https://github.com/facebookresearch/generic-neuromotor-interface)
  - Meta's companion blog "Control Shift: New Reality Labs Research on sEMG Published in 'Nature'" says personalization can improve handwriting recognition accuracy by up to 16% and that over 100 h of sEMG from 300 participants were released. I saw only search-result text. — [Meta blog](https://www.meta.com/blog/reality-labs-surface-emg-research-nature-publication-ar-glasses-orion/)
  - Press coverage dates the announcement to 23 Jul 2025. — [The Register](https://www.theregister.com/2025/07/23/meta_wristband_ui_control/)
- **Dec 2024, Meta AI blog:** the 5 Dec 2024 post launching emg2qwerty and emg2pose. It says the two datasets cover 301 participants and 716 h, are "the largest open source sEMG datasets to date", and each offers "10x as much data as the next largest single-task, single-device dataset". It also lists future directions: domain adaptation, self-supervision, end-to-end sequence learning, differentiable LMs, and MUAP decomposition. — [Meta AI blog](https://ai.meta.com/blog/open-sourcing-surface-electromyography-datasets-neurips-2024/)
- **NEWEST emg2qwerty result (NOT Meta):** "Typing Matters: Muscle, Language and Typing Behaviour in Live Keystroke Decoding from sEMG".
  - Authors: Abhilash Durgam, Nyle Siddiqui, Mubarak Shah, Qiushi Fu. The arXiv page shows no affiliations; none of these names appear on the Meta author lists above.
  - arXiv 2611.18464; v1 13 Nov 2026, v2 16 Nov 2026.
  - Method: a fully causal, zero-lookahead state-space-model decoder fused with an autoregressive LM.
  - Claims: 25.13% CER on emg2qwerty's cross-user benchmark ("state-of-the-art"), a 5.4% relative improvement over the previous best, and 6.7× fewer parameters.
  - [arXiv abs](https://arxiv.org/abs/2611.18464)
- **Other non-Meta work (search snippets only):** MyoText (Jan 2026) evaluates on 30 emg2qwerty participants. — [arXiv 2601.03098](https://arxiv.org/pdf/2601.03098)

### Inferences
- Table 3 of the 2024 paper (v3, Mar 2025) is still the only official Meta emg2qwerty benchmark. Any project comparison should cite those numbers and the archived repo's fixed splits.
- The emg2qwerty cross-user CER has moved from the paper's 51.78% (generic + LM, test) to claims of about 25% in non-Meta 2026 work. That work's exact protocols (LM, split, causality) must be checked before comparing; this is outside this note's Meta-only scope.

### Gaps
- I found no Meta leaderboard, no updated emg2qwerty results, and no official statement explaining why the repo was archived.
- I did not open the NeurIPS 2025 demo page or the "Control Shift" blog in full.
- I found no Meta 2025–2026 paper on keystroke decoding specifically, as opposed to handwriting or gestures. Its absence rests on two targeted searches, not an exhaustive sweep.
