# Prior UCLA ECE C147/C247 student projects on emg2qwerty (subject 89335547): what was typical, what was rare, what won

Survey date: 2026-12-03. Method: GitHub REST API (fork lists of joe-lin-tech/emg2qwerty, Calvin-Pang/emg2qwerty and facebookresearch/emg2qwerty; repository search for "emg2qwerty", "C247 emg", "C147 emg", "emg keystroke"), the README of each candidate repo compared line by line against the upstream README, top-level file listings, and the full text of 23 student report PDFs plus the Winter 2025 and Winter 2026 project-guideline PDFs found inside student repos. Two web searches turned up no other blog, Medium or LinkedIn write-ups, only GitHub and arXiv. Every CER below gives its split (val/test), decoding (greedy, or beam search with LM) and epochs wherever the source states them. "n/s" means the source does not say.

Academic-integrity note: about 30 repos were created from October to December 2026 (27 of them forks of Calvin-Pang/emg2qwerty created in November and December 2026). These look like current Fall 2026 classmates, so I left them out of the survey on purpose. Everything below comes from earlier offerings and summarizes ideas and numbers only.

## Q1. Which public repos and reports exist from previous offerings?

### Takeaway
The public footprint is large. Two prior offerings clearly used this exact assignment: Winter 2025 (Prof. J.C. Kao; course repo joe-lin-tech/emg2qwerty, due 14 Mar 2025) and Winter 2026 (Prof. Kao; course repo Calvin-Pang/emg2qwerty). Together they left about 100 forks and dozens of non-fork repos, and about 23 student reports can be read as PDFs on GitHub. Most forks are unmodified or code-only. Only about 35 repos have a README or report with usable results.

### Cited Findings
- **Course repos and fork counts (as of 2026-12-03).** joe-lin-tech/emg2qwerty was created 2025-02-05 as a fork of facebookresearch and has 43 direct forks, almost all created Feb–Mar 2025. Calvin-Pang/emg2qwerty was created 2026-02-13 as a fork of joe-lin-tech, was last pushed 2026-11-05, and has 86 forks: about 59 created Feb 20–Mar 16, 2026 (Winter 2026) and 27 created Nov–Dec 2026 (current quarter). — [joe-lin-tech forks API](https://api.github.com/repos/joe-lin-tech/emg2qwerty/forks?per_page=100); [Calvin-Pang forks API](https://api.github.com/repos/Calvin-Pang/emg2qwerty/forks?per_page=100); [joe-lin-tech/emg2qwerty](https://github.com/joe-lin-tech/emg2qwerty); [Calvin-Pang/emg2qwerty](https://github.com/Calvin-Pang/emg2qwerty)
- GitHub repository search for "emg2qwerty" returns 66 non-fork repos. Many are student projects re-uploaded as standalone repos, for example "UCLA ECE C147A Project - Winter 2026" and "ECE C147/C247 Final Project". — [GitHub search API](https://api.github.com/search/repositories?q=emg2qwerty&per_page=100)
- **Winter 2025 guideline** (PDF committed in a student repo). Prof. J.C. Kao; TAs B. Qu, K. Pang, S. Dong, S. Rajesh, T. Monsoor, X. Yan; due Friday March 14, 2025. Course repo joe-lin-tech/emg2qwerty. The baseline takes about 1 h on Colab for 40 epochs and reaches val CER about 30. At least one recurrent architecture is required. Suggested directions: preprocessing/augmentation, channels vs CER, data amount vs CER, sampling rate vs CER. There was also an optional "SOTA project" track (zero-shot generalization, e.g. SWAD; fine-tuning; few-data fine-tuning; Kao's 8-channel 200 Hz finger dataset), with an offer of lab help toward a conference paper. Page limit 7 for baseline projects, 9 for SOTA/custom; NeurIPS 2024 template. — [W25 guideline PDF in Ashish-Basetty repo](https://github.com/Ashish-Basetty/emg2qwerty-C147-Proj/blob/main/final_project.pdf) (an identical copy is [philipdoucla/project.pdf](https://github.com/philipdoucla/emg2qwerty/blob/main/project.pdf))
- **Winter 2026 guideline.** Same "baseline" project and the same five directions, now pointing to Calvin-Pang/emg2qwerty, with Google Cloud Education Credits for GPUs. Grading is creativity 7, insight 7, performance 6, write-up 4, capped at 20; ≤7 pages; NeurIPS 2024 template. The rubric names "comparing CNN, RNN, and RNN + CNN architectures" as an example of creativity. No SOTA-track section appears in the extracted text. — [W26 guideline PDF in idkac repo](https://github.com/idkac/emg2qwerty/blob/main/26W_ECE147_247_FinalProject.pdf)
- Student report PDFs that can be read on GitHub (23):
  - Winter 2025: [LLeon360](https://github.com/LLeon360/emg2qwerty/blob/main/report.pdf), [TheUmairKhan](https://github.com/TheUmairKhan/emg2qwerty-neural-decoder/blob/main/emg2qwerty_neural_decoder.pdf), [YigitTurali](https://github.com/YigitTurali/emg2qwerty/blob/main/247_Project_report.pdf), [aseseri](https://github.com/aseseri/emg2qwerty/blob/main/Project_Report.pdf), [nickjcsmith](https://github.com/nickjcsmith/emg2qwerty/blob/main/NS_C147_Report.pdf), [tt219493](https://github.com/tt219493/emg2qwerty/blob/main/report.pdf), [yoyo-xyy](https://github.com/yoyo-xyy/emg2qwerty-project-models/blob/main/project_report.pdf), [zberman1234](https://github.com/zberman1234/emg2qwerty/blob/main/Report.pdf), [lakshman8664 (master branch)](https://github.com/lakshman8664/ECE_C247_Final_Project/blob/master/C247_Project_Report.pdf), [agustincosta](https://github.com/agustincosta/emg2qwerty/blob/main/report/report.pdf)
  - Winter 2026: [cweihan01](https://github.com/cweihan01/emg2qwerty/blob/main/Final_Report.pdf), [samcby](https://github.com/samcby/Decoding-QWERTY-Keystrokes-from-sEMG-Architecture-and-Data-Ablations-on-emg2qwerty/blob/main/Styles/ece247_final_report.pdf), [06huange](https://github.com/06huange/EMG-to-Text-Transcription/blob/main/paper/Keystroke_Decoding_from_Surface_EMG.pdf), [JustinFCalderon (team report)](https://github.com/JustinFCalderon/semg-keystroke-decoding/blob/main/docs/c247a-final-report.pdf), [Dan7HE](https://github.com/Dan7HE/247/blob/main/cs247_final_project.pdf), [KianBaghai](https://github.com/KianBaghai/emg2qwerty/blob/main/ECE_C147A_Final_Project.pdf), [alicehjjung](https://github.com/alicehjjung/emg2qwerty/blob/main/C147_247A_Final_Report.pdf), [maitreyi03](https://github.com/maitreyi03/emg2qwerty/blob/main/247A_Project_Report.pdf), [shzcuber](https://github.com/shzcuber/emg2qwerty/blob/main/EC_ENGR_C147A_Project_Writeup.pdf)
  - Course project, quarter not stated (uploaded mid/late 2025): [JimmyHou123](https://github.com/JimmyHou123/emg2qwerty/blob/main/ECE_C147_Final_Project.pdf), [TravisHaa](https://github.com/TravisHaa/C147EMG2QWERTY/blob/main/Report.pdf), [LYMoniqueWong](https://github.com/LYMoniqueWong/emg2qwerty/blob/main/Project_Writeup.pdf), [varunagarwal004](https://github.com/varunagarwal004/sEMG_Keystroke_prediction/blob/main/KeystrokePrediction_Research_Paper.pdf)
- Winter 2026 repos whose README has results but where I found no report PDF: [mingwen1022/emg2qwerty_247a](https://github.com/mingwen1022/emg2qwerty_247a) (mirrored at [Han3373/ECE247A-DL-emg2qwerty](https://github.com/Han3373/ECE247A-DL-emg2qwerty)), [kexin0712/emg2qwerty-project](https://github.com/kexin0712/emg2qwerty-project), [carloskikotrevino](https://github.com/carloskikotrevino/emg2qwerty), [ta1cy](https://github.com/ta1cy/emg2qwerty), [RonitBarman](https://github.com/RonitBarman/emg2qwerty), [kallurinikhita](https://github.com/kallurinikhita/Hybrid-Architectures-for-Keystroke-Prediction-from-Surface-Electromyography), [lesssslieeee7777-boop](https://github.com/lesssslieeee7777-boop/emg2qwerty-main/blob/main/RUNBOOK_RESULTS_CLEAN.txt), [8Dis-like](https://github.com/8Dis-like/sEMG2QWERTY), [dsaran-7](https://github.com/dsaran-7/emg2qwerty-aug). Winter 2025 equivalent: [HNO333333 results.md](https://github.com/HNO333333/247-project/blob/main/results.md).
- Reports hosted only on Google Drive (not read): godlikeS97, W25, "EMG to Text: Enhancing Signal Translation through Deep Learning and Data Augmentation" ([repo](https://github.com/godlikeS97/emg2qwerty)); yeutong, W25, "Comparative Analysis of CNN+BiLSTM and Conformer Models" ([repo](https://github.com/yeutong/emg2qwerty_project)). One W25 repo found by web search, [johnxwork/C147-247-Final-Project](https://github.com/johnxwork/C147-247-Final-Project), has only a Drive link to logs.
- Not UCLA but closely related, useful for calibration only. A CMU 11-785 project on the same dataset ([KunwooLeeKay/emg2qwerty](https://github.com/KunwooLeeKay/emg2qwerty), "CMU 11-785 project #19") grew into [arXiv 2511.18213](https://arxiv.org/abs/2511.18213) (offline personalized CER 10.86% → 10.10%, fully causal, with LM-based correction). The UCLA Kao-lab paper SplashNet ([arXiv 2506.12356](https://arxiv.org/abs/2506.12356); authors include Nima Hadidi, the SOTA-track contact in the W25 guideline) reports 5.9% CER after fine-tuning and 36.4% zero-shot. It is a lab paper, not a student project.

### Inferences
- In GitHub terms, "prior offerings" means Winter 2025 and Winter 2026. I found no evidence of a separate Spring or Fall 2025 offering using emg2qwerty. The four reports uploaded mid/late 2025 do not name their quarter.
- Winter 2026 is the closest analogue to Fall 2026. The rubric (7/7/6/4), page limit, required recurrent model and the list of ablation directions are essentially the ones the Fall 2026 team faces. Graders have therefore already seen many "RNN + channels + data + sampling" projects.

### Gaps
- Grades are not public, so I cannot tell which projects scored well. "Outstanding" can only be judged from content.
- Many forks keep their work on non-default branches (e.g., sharonc05, zberman1234, louisquantran, Nikita2662, RonitBarman) or in notebooks and Drive logs. I did not inspect those, so some results are missing.
- Private repos, deleted repos and Drive-only reports are invisible to this method.

## Q2. Project-by-project: architectures, directions, CERs (with settings) and claimed insights

### Takeaway
Nearly every team compared a TDS-Conv baseline against BiLSTM/BiGRU and CNN+RNN hybrids, and most added a Transformer and channel/data/sampling ablations. The few projects with exceptional numbers combined a tuned bidirectional RNN, input downsampling, less augmentation, long training (100–150 epochs), and above all CTC beam search with the provided 6-gram character KenLM.

### Cited Findings

#### Winter 2025
- **LLeon360 (Leon Liu, Rathul Anand)**
  - Architectures: TDS Conv; Transformer Small/Med; RoFormer (rotary) Small; causal pre-norm Transformers; GRU/LSTM, with and without residual connections.
  - Table 1: TDS val 18.96 / test 22.95; Transformer Small val 12.69 / test 33.04*; Transformer Med val 25.76 / test 43.40*; RoFormer Small val 12.23 / test 17.52*. \* = test computed on sliced windows. On the entire unsplit test session the Transformers reached 100% CER.
  - Causal models (val): Causal Transformer Med 13.91; GRU 16.88; LSTM 19.30.
  - GRU with 10-s training windows (hop 40): val 16.71 / test 16.81*.
  - RoFormer hop sweep (500 epochs): val 12.23 / 12.69 / 13.27 / 16.37 at 125 / 100 / 50 / 25 Hz.
  - Claims: spectrograms can go down to 50 Hz without significant degradation; Transformers reached train CER 3.58% but val stayed around 13.9%, i.e. overfitting.
  - — [report](https://github.com/LLeon360/emg2qwerty/blob/main/report.pdf)
- **TheUmairKhan (Justin Bou, Umair Khan, Aashman Rastogi)**
  - Models (val / test, epochs n/s): base 19.96 / 23.47; CNN+BiGRU 15.99 / 22.65; Conformer 13.91 / 17.61; Binary-CNN+GRU for efficiency 24.57 / 22.76.
  - Added Levenshtein spell-check post-processing to improve WER.
  - Modified the test dataloader to window the test session, because attention over the whole session needed huge memory.
  - — [report](https://github.com/TheUmairKhan/emg2qwerty-neural-decoder/blob/main/emg2qwerty_neural_decoder.pdf)
- **HNO333333** (Winter 2025 fork; results file, greedy)
  - Baseline, 150 epochs: val 18.94 / test 21.96.
  - "whisper_base" encoder: val 19.30 / test 22.37.
  - Conformer: val 12.47 / test 15.09 (best checkpoint epoch 136).
  - Conformer with window_length 4000: val 13.33 / test 14.74 (their best test).
  - Conformer with 2× downsampling: 16.59 / 16.80. Band-separated variants and n_fft 8 were worse.
  - — [results.md](https://github.com/HNO333333/247-project/blob/main/results.md)
- **nickjcsmith (solo)**, 100 epochs: TDSConv val 18.742 / test 21.828; GRU val 14.510 / test 14.977; LSTM val 14.555 / test 15.085. Transformers gave no improvement. LSTM had a lower deletion rate; GRU had lower substitution and insertion rates. — [report](https://github.com/nickjcsmith/emg2qwerty/blob/main/NS_C147_Report.pdf)
- **yoyo-xyy (Yuanyuan Xue)**, 50 epochs
  - Baseline val 19.74 / test 22.41; 4-layer BiLSTM val 19.61 / test 20.81.
  - GRU-CNN (2 conv layers + 3-layer BiGRU 512): val 16.44 / test 16.68.
  - Transformer: val 14.86 but test 40.80 (overfit).
  - Val CER sat at 100 for epochs 1–9 (baseline) and 1–16 (LSTM) before dropping.
  - — [report](https://github.com/yoyo-xyy/emg2qwerty-project-models/blob/main/project_report.pdf), [README](https://github.com/yoyo-xyy/emg2qwerty-project-models)
- **YigitTurali (M. Y. Turali, K. Sharma)**: CNN/RNN/Transformer variants, all 150 epochs. Best was CNN-LSTM, reaching "CER of 15.776" at 200 epochs (split not stated in the extracted text). No meaningful gain from 150 to 200 epochs. Some models' val CER plateaued at 100, which the authors read as decoding/alignment issues. — [report](https://github.com/YigitTurali/emg2qwerty/blob/main/247_Project_report.pdf)
- **aseseri (Abby Seseri, solo)**, 30 epochs
  - Baseline val 28.44 / test 28.79.
  - "TDSLSTMEncoderModified" (hidden 512, dropout 0.2, LayerNorm): val 20.47 / test 21.68.
  - BiGRU 27.11 / 28.16. CNN-RNN collapsed: 71.13 / 74.86.
  - 16→8 channels was worse. Disclosed use of AI-generated code.
  - — [README](https://github.com/aseseri/emg2qwerty), [report](https://github.com/aseseri/emg2qwerty/blob/main/Project_Report.pdf)
- **zberman1234 (Zach Berman, solo)**, 30 epochs
  - Training sessions 11 / 13 / 16 → CER 58.27 / 33.89 / 29.98.
  - Chose 13 sessions as the baseline for compute reasons.
  - "Spatially conscious" CNN modules that encode the electrode layout: CER 33.89 → 24.39 with 2.9M vs 5.3M params.
  - — [report](https://github.com/zberman1234/emg2qwerty/blob/main/Report.pdf)
- **tt219493 (Tommy Thach, solo)**: targeted real-time use with **300 ms windows**, 30 epochs.
  - TDS sandwiched between attention blocks (Conformer-like): val 37.0 / test 45.0, vs baseline at 300 ms val 56.1 / test 58.7.
  - Band-pass filtering at 400–500 Hz did not help.
  - — [report](https://github.com/tt219493/emg2qwerty/blob/main/report.pdf), [README](https://github.com/tt219493/emg2qwerty)
- **lakshman8664 (Agrawal, Sundaram, Sivakumar, Lu)**: Conv+Transformer, **Conv+GPT-2(small)**, LSTM/GRU+CNN, Transformer+GRU+CNN.
  - Baseline val 20.69 at 50 epochs. Best conv(4)+2-Transformer val 18.18; another variant val 17.39.
  - GPT-2 encoder "similar performance with naive".
  - Channel study 4/8/16 used the 2×Transformer+4×GRU+4×Conv model. Test values are only in figures.
  - — [report](https://github.com/lakshman8664/ECE_C247_Final_Project/blob/master/C247_Project_Report.pdf)
- **agustincosta (Agustín Costa, solo; fork created 2025-02-26)**
  - Multi-scale TDS convolutions: "CER from 20.79% to 15.25%" with +7% params (150 epochs with early stopping; split n/s).
  - An autoencoder compressing the 32-channel input to 16 hurt, as did the combination of both.
  - — [report](https://github.com/agustincosta/emg2qwerty/blob/main/report/report.pdf)
- **Code/README-only Winter 2025 projects**:
  - [godlikeS97](https://github.com/godlikeS97/emg2qwerty): 20–450 Hz band-pass filter, cross-channel mixing augmentation, cross-architecture experiment folders, Conformer script.
  - [hua-777](https://github.com/hua-777/emg2qwerty): Poisson-noise augmentation.
  - [tr-vs/emg2qwerty-priv](https://github.com/tr-vs/emg2qwerty-priv): Optuna HPO best configs for LSTM, TDS, Transformer and Hybrid.
  - [kelseyyll](https://github.com/kelseyyll/emg2qwerty): dynamic channel selection, TDS-GRU, TDS-Transformer.
  - [sharonc05](https://github.com/sharonc05/emg2qwerty): CNN+LSTM best; CNN+GRU, CNN+Transformer and augmentation branches.

#### Winter 2026
- **mingwen1022 (Haneol Choi, Ming Wen, Jake Engelberg, Shu Han Ho)**: most systematic prior project; every row maps to a log directory.
  - 40-epoch val sweep, greedy: TDS 22.55; BiRNN 51.66; BiLSTM h384 19.87; BiLSTM h512/L3 17.88; BiGRU 20.56; TDS+BiLSTM 17.17; BiLSTM+Transformer 17.32; Conformer 30.77; Transformer (d768, L4) 19.87.
  - 150 epochs, val / test: TDS 18.94 / 22.17; BiLSTM h384 14.55 / 15.76; **BiGRU h384 16.26 / 53.90**; BiLSTM h512 15.91 / 22.80.
  - Frame rate (BiLSTM, 40 epochs, val / test): 250 Hz 26.47 / 25.14 → 125 Hz 19.87 / 20.08 → 62.5 Hz 17.50 / 16.99 → **41.7 Hz (hop 48) 17.01 / 17.59** → 31.25 Hz 17.68 / 17.53.
  - Context: window 16000 with padding [900, 100] was best.
  - Regularization (BiGRU, hop 48): dropout 0.5 best. **Removing SpecAugment** improved the 150-epoch result from val 13.03 / test 13.59 to **val 11.87 / test 11.89 (greedy)**.
  - Raw-signal CNN front end + BiGRU (no spectrogram; 120 epochs): **val 9.93 / test 11.48 (greedy)**.
  - **CTC beam search (beam 50) + 6-gram character LM**: BiGRU val 7.33 / **test 6.81**; Raw-CNN+BiGRU val 6.72 / test 6.94.
  - Channel ablation (40 epochs, test, 16/12/8/4 channels per band): BiLSTM 20.08 / 22.63 / 26.35 / 37.97; Transformer 20.94 / 26.94 / 30.14 / 74.53.
  - Data ablation (40 epochs, test, 16/8/4/2 sessions): BiLSTM 20.08 / 33.46 / ~100 / ~100; Transformer 20.94 / 27.44 / 41.60 / 70.44. The Transformer degraded more gracefully with little data.
  - — [README](https://github.com/mingwen1022/emg2qwerty_247a)
- **kexin0712**: BiLSTM (lr 2.5e-4, hidden 448, dropouts, grad-clip 1.0) with weakened SpecAugment, Gaussian noise, "temporal attenuation" augmentation and **2× temporal downsampling**, decoded with **beam search + 6-gram char KenLM**: val 9.24 / **test 7.74**. Also tried GRU, Transformer, BiLSTM+TDS, magnitude warping, and downsample factors 1/2/3/4/6. — [README](https://github.com/kexin0712/emg2qwerty-project)
- **cweihan01 (Teo, Sanjith, Tan, Chua)**
  - Stage 1, 40 epochs (test / val): CNN+BiGRU 17.44 / 16.62; CNN+BiLSTM 19.65 / 18.54; BiLSTM 20.49 / 20.76.
  - Stage 2, 40 epochs: **downsample ×2 → 14.57 / 13.00**; 12 channels 18.59 / 17.59; 8 channels 23.73 / 21.89; wider band rotation 19.78 / 17.72; more noise 18.39 / 18.19.
  - Final, 150 epochs (CNN+BiGRU, downsample 2): **test 11.152 / val 11.741**. The report mentions no beam search. Baseline test 24.77 at 40 epochs.
  - — [report](https://github.com/cweihan01/emg2qwerty/blob/main/Final_Report.pdf)
- **Dan7HE / Guanhua-martin-Chen (Tao, Zhu, He, Chen)**
  - TDS test 22.39 (greedy).
  - CNN+Transformer: val 14.71 / test 16.57.
  - CNN+residual-BiLSTM: greedy val 14.44 / test 15.06; **beam search val 9.70 / test 11.80**.
  - Without augmentation: val 14.49 / test 15.34. 8 channels: val 18.37 / test 21.37.
  - — [report](https://github.com/Dan7HE/247/blob/main/cs247_final_project.pdf), [README](https://github.com/Guanhua-martin-Chen/ECE247-emg2qwerty-final)
- **samcby (Bingyu Chen, Shengbo Zhao, Yaxin Wang, Zhengwen Zhu)**
  - Matched 40-epoch budget, test: BiLSTM 13.12; CNN+RNN 13.88; CNN+Transformer 14.90; Transformer 18.12; TDS 19.49.
  - BiLSTM ablations, test: data 25/50/75/100% → 27.32 / 18.98 / 15.50 / 13.12; channels 8/12/16 → 24.44 / 17.38 / 13.12; downsample ×1/×2/×4 → 17.14 / **13.12** / 16.81.
  - Scaled TDS kernel widths with the downsampling factor. Transformers used windowed test inference.
  - — [README](https://github.com/samcby/Decoding-QWERTY-Keystrokes-from-sEMG-Architecture-and-Data-Ablations-on-emg2qwerty), [report](https://github.com/samcby/Decoding-QWERTY-Keystrokes-from-sEMG-Architecture-and-Data-Ablations-on-emg2qwerty/blob/main/Styles/ece247_final_report.pdf)
- **06huange (Huang, Roh, Trinh)**
  - 40 epochs (val / test): TDS 25.92 / 27.93; CNN 44.26 / 48.48; LSTM 22.99 / 21.72; CNN+LSTM 19.74 / 20.92; Transformer 88.04 / 89.48; Transformer+CNN front end 17.32 / 20.44; Conformer 13.62 / 15.74.
  - 150 epochs: **Conformer with Gaussian noise 0.005: val 12.25 / test 13.40**; TDS 19.47 / 23.32.
  - Sampling: 1000 Hz 13.98 / 15.74; 500 Hz 24.94 / 23.08; **250 Hz about 96** because emission length fell below target length, which makes CTC invalid.
  - The abstract and README call 13.62 a "test CER", but Table 1 lists it as the 40-epoch val CER.
  - — [report](https://github.com/06huange/EMG-to-Text-Transcription/blob/main/paper/Keystroke_Decoding_from_Surface_EMG.pdf), [README](https://github.com/06huange/EMG-to-Text-Transcription)
- **JustinFCalderon / kmoses02 (Leung, Calderon, Moses, Dunn)**: CNN, LSTM, CNN+LSTM, GRU, GRU with temporal attention ("RAU"), Inception-GRU, CNN+GRU.
  - The report gives a best GRU test CER of 13.54 and GRU-RAU 17.72.
  - The author's public repo keeps only reproducible runs (50 epochs, greedy): BiGRU without augmentation val 14.98 / test 16.30; with default augmentation val 17.97 / test 18.54.
  - Insight: augmentation acted as a regularizer (the val–test gap halved) but still cost accuracy on a single-user split.
  - The author states the report's 13.54 cannot be reproduced from surviving artifacts.
  - — [README](https://github.com/JustinFCalderon/semg-keystroke-decoding), [report](https://github.com/JustinFCalderon/semg-keystroke-decoding/blob/main/docs/c247a-final-report.pdf), [team repo](https://github.com/kmoses02/emg2qwerty_FinalProject)
- **carloskikotrevino (Venkatramani, Trevino, Chally, Malik)**, train / val / test: TDS 22.05 / 22.62 / 23.80; BiGRU 12.80 / 17.10 / 17.33; CNN+BiGRU 6.08 / 15.97 / 15.32; **CNN+BiLSTM 4.22 / 13.98 / 14.96**. The Transformer/ViT attempt was unstable and left out. — [README](https://github.com/carloskikotrevino/emg2qwerty)
- **ta1cy (Zhuotong Li, Ethan Cheng, Ahmad Khan)**: 8 encoders (RNN, LSTM, GRU, Transformer, and CNN+ variants of each). Best CNN+GRU **test 14.26 after 130 epochs** (DER 1.25, IER 3.07, SER 9.94). — [README](https://github.com/ta1cy/emg2qwerty)
- **RonitBarman**, greedy test: CNN-GRU 14.50; LSTM 15.45; CNN 22.45; Transformer 22.87. — [README](https://github.com/RonitBarman/emg2qwerty)
- **shzcuber / phoebechen88 (P. Chen, O. Johnson, B. Yu, S. Zhuang)**, test: 3-layer BiGRU 14.55; Transformer 15.98; CNN-RNN 16.16; LSTM 17.81; TDS about 24.50. Gaussian noise was the best of random gain, channel dropout and noise. — [report](https://github.com/shzcuber/emg2qwerty/blob/main/EC_ENGR_C147A_Project_Writeup.pdf)
- **KianBaghai (Baghai, Gupta, Ke, Singh)**: shared CNN front end with uni/bi LSTM/GRU. BiLSTM best: **val 15.37 / test 14.84 at 150 epochs**. Unidirectional RNNs were close to the baseline. The Transformer was hurt because test feeds full sessions without windowing. — [report](https://github.com/KianBaghai/emg2qwerty/blob/main/ECE_C147A_Final_Project.pdf)
- **alicehjjung / rshri2004 (Jung, Tan, Nidhi, Velazquez)**, 100 epochs, val / test: TDS 19.21 / 22.28; LSTM 26.87 / 27.80; BiLSTM 15.49 / 18.10; TDS+BiLSTM 14.75 / 17.86; Transformer 44.30 / 48.92. Adding amplitude-scaling augmentation reduced test to 16.72. Framed around a limited-resource setting (1 T4 GPU). — [README](https://github.com/rshri2004/emg2qwerty), [report](https://github.com/alicehjjung/emg2qwerty/blob/main/C147_247A_Final_Report.pdf)
- **maitreyi03 (Pareek, Galal, Hasegawa-Johnson)**: CNN+BiGRU best at CER 17.12 ("best setting"); best lr 1e-3 with batch 16. Fewer channels, less data or a lower sampling rate each raised CER. The Transformer generalized poorly to the test session. — [report](https://github.com/maitreyi03/emg2qwerty/blob/main/247A_Project_Report.pdf)
- **kallurinikhita (Thorssell, McKim, Kalluri, Sarmiento)**: up to 80 epochs with early stopping, test: baseline 21.89; CNN+RNN 20.92; CNN+GRU 21.44; CNN+BiLSTM 20.66; CNN+TCN+BiLSTM 21.37. Optimized CNN-BiLSTM (dropout after CNN, scaled features) reached **test 17.72**. — [README](https://github.com/kallurinikhita/Hybrid-Architectures-for-Keystroke-Prediction-from-Surface-Electromyography)
- **lesssslieeee7777-boop** (results runbook, 40 epochs)
  - Val / test: TDS 22.80 / 24.25; BiLSTM 22.66 / 23.19; **GRU 22.35 / 52.58**; RNN 79.31 / 79.94; TDS+BiLSTM 16.46 / 16.51; Transformer **test 100.0** even with chunked evaluation.
  - SpecAugment off was best: test 16.47 vs weak 17.33 vs strong 18.33.
  - Band rotation had low impact.
  - Total channels 24/16/12/8/4 → test 20.21 / 18.72 / 20.83 / 22.74 / 67.30.
  - — [runbook](https://github.com/lesssslieeee7777-boop/emg2qwerty-main/blob/main/RUNBOOK_RESULTS_CLEAN.txt)
- **8Dis-like**: TDS, **1D ResNet on raw sEMG**, TDS+BiGRU/BiLSTM, deep residual BiGRU, Transformer, Conformer, and physics-motivated augmentation (electrode rotation, inter-cuff time misalignment, contact variability). The extra augmentation raised CER: CNN/RNN-LSTM 13.33% → 14.37%; CNN/RNN-GRU 15.77% → 17.33% (split n/s). Exported an ONNX model. — [README](https://github.com/8Dis-like/sEMG2QWERTY), [augmentation analysis](https://github.com/8Dis-like/sEMG2QWERTY/blob/main/Markdowns/augmentation_analysis.md)
- **Unusual Winter 2026 ideas, code only (no numbers found)**:
  - [Nick-Abuzalaf](https://github.com/Nick-Abuzalaf/ECE_C247_emg2qwerty): log-mel spectrogram; learnable filter-bank (not in final); a "negative latency" dataset that offsets label windows to test predicting keys before they happen.
  - [EvanGarcia25](https://github.com/EvanGarcia25/emg_classification): L1-regularized channel gates with automatic channel selection, hard-thresholded after training.
  - [EdwardoSunny](https://github.com/EdwardoSunny/C147-emg2qwerty): Conformer + beam-search LM decoder; phase-randomized spectrogram augmentation.
  - [idkac](https://github.com/idkac/emg2qwerty): a single `effective_sample_rate_hz` override that consistently rescales the resampler, jitter, STFT window/hop and model input size.
  - [gigichen880](https://github.com/gigichen880/W26-ECE147-emg2qwerty): random K-of-16 channel subset, also applied at validation.
  - [Boyuedu](https://github.com/Boyuedu/emg2qwerty-keystroke-prediction): ChannelDropout, GainJitter, Adam vs AdamW, greedy vs beam.
  - [dsaran-7](https://github.com/dsaran-7/emg2qwerty-aug): noise, amplitude-scale and channel-dropout augmentation, test 26.28 at 40 epochs vs baseline 22.09 at 150 epochs (budget-confounded, as the authors note).

#### Course projects with unstated quarter (uploaded mid/late 2025)
- **JimmyHou123 (Hou, Li, Hu)**
  - Best pipeline: BiLSTM (hidden 256, 2 layers, dropout 0.2) + "down-up" resampling noise augmentation (2 kHz→1 kHz→2 kHz, added to the training set) + random temporal cropping of the log-spectrogram (crop 25), 150 epochs: **train 9.87 / val 12.27 / test 11.80**. Baseline at 150 epochs: val 18.91 / test 22.17.
  - Hop 16 was best among hop lengths tried.
  - — [report](https://github.com/JimmyHou123/emg2qwerty/blob/main/ECE_C147_Final_Project.pdf)
- **varunagarwal004 (Lowrance, Arkannezhad, Fidansoy, Agarwal)**
  - GRU+CNN val 14.53 / test 14.42 (the abstract says 14.15). Without augmentation: val 12.07 / test 16.77. Baseline 19.65 / 22.67.
  - 30-epoch resampling sweep: 1 kHz 83.96 / 78.4 … 2 kHz 29.35 / 29.19; 2.5 kHz 42.84 / 41.92.
  - 128 STFT bins emphasizing 0–300 Hz was best.
  - Trained on 3 users: test 19.72. Unseen user: test 71.06.
  - — [README](https://github.com/varunagarwal004/sEMG_Keystroke_prediction), [report](https://github.com/varunagarwal004/sEMG_Keystroke_prediction/blob/main/KeystrokePrediction_Research_Paper.pdf)
- **TravisHaa (Chen, Ha, Zhang, Zhu)**, 40 epochs, test / val: CNN+GRU 19.84 / 19.89; + Gaussian noise **19.45 / 19.54**; at 1 kHz 23.34 / 30.15; with a 30 Hz "frequency smoothing" low-pass 33.20 / 33.91. — [report](https://github.com/TravisHaa/C147EMG2QWERTY/blob/main/Report.pdf)
- **LYMoniqueWong (Jiang, Xu, Tao, Wong)**: TDS+LSTM best, val 15.5 / test 16. Spatial-warping augmentation hurt at 150 epochs (val 19.14 → 23.81; test 22.04 → 24.59). InstanceNorm instead of BatchNorm gave val 18.83 / test 21.20 vs 19.14 / 22.04. — [report](https://github.com/LYMoniqueWong/emg2qwerty/blob/main/Project_Writeup.pdf)
- **shank959** (README only; course origin probable but not verified)
  - LSTM and CNN+LSTM "collapse… where the model predicted blanks", which persisted despite lr/optimizer/depth changes. CNN+GRU (512, 3 layers) gave CER "below twenty percent".
  - The Transformer stayed "near zero" accuracy.
  - Electrode-dropout sweep: CER rose roughly linearly with drop probability.
  - "RunningTimeNormalization" was less batch-size sensitive but slightly worse.
  - Also used beam search with the 6-gram LM.
  - — [README](https://github.com/shank959/EMG-to-QWERTY-Keystroke-Decoding-ML-Model)

### Inferences
- The modal project is "TDS baseline vs BiLSTM/BiGRU vs CNN+RNN (± Transformer) + channels/data/sampling ablations + one or two augmentations". Its typical best result is a greedy test CER of roughly 14–18% after 40–150 epochs.
- The three teams with sub-10% test CER (mingwen1022 6.81, kexin0712 7.74) and Dan7HE's 11.80 all used beam search with the LM. Decoding is the single largest lever that most teams left untouched.

### Gaps
- Several reports do not state epochs or splits for every number (TheUmairKhan, YigitTurali, agustincosta, maitreyi03). I marked these "n/s" rather than guessing.
- I could not verify the shzcuber, RonitBarman, ta1cy or carloskikotrevino numbers beyond their own README/report. Most are single-seed.

## Q3. Aggregate picture: typical CER range, best results and their recipes, common vs rare directions, recurring pitfalls

### Takeaway
- Typical results: students' TDS reproductions land at about 19–26 val / 22–25 test CER, and typical best models at about 13–18 test CER (greedy).
- Best greedy results: about 11.2–11.9 test CER (cweihan01, JimmyHou123, mingwen1022).
- Best overall: 6.8–7.7 test CER, only with beam search + 6-gram LM.
- Common directions, and so not differentiating: RNN/hybrid comparisons, monotone channel and data ablations, and Gaussian-noise or amplitude augmentation.
- Rare directions: raw-waveform front ends, LM decoding, frame-rate/context analysis tied to CTC, failure analysis of the test protocol, causal or short-window real-time decoding, learned channel selection, and few-data cross-user experiments.

### Cited Findings
- **Students' TDS baseline reproductions** (greedy):
  - test 21.83 at 100 epochs ([nickjcsmith](https://github.com/nickjcsmith/emg2qwerty/blob/main/NS_C147_Report.pdf))
  - test 21.96 at 150 epochs ([HNO333333](https://github.com/HNO333333/247-project/blob/main/results.md))
  - val 18.94 / test 22.17 at 150 epochs ([mingwen1022](https://github.com/mingwen1022/emg2qwerty_247a))
  - val 22.62 / test 23.80 ([carloskikotrevino](https://github.com/carloskikotrevino/emg2qwerty))
  - val 22.80 / test 24.25 at 40 epochs ([lesssslieeee7777-boop](https://github.com/lesssslieeee7777-boop/emg2qwerty-main/blob/main/RUNBOOK_RESULTS_CLEAN.txt))
  - test 24.77 at 40 epochs ([cweihan01](https://github.com/cweihan01/emg2qwerty/blob/main/Final_Report.pdf))
  - val 25.92 / test 27.93 at 40 epochs; 19.47 / 23.32 at 150 epochs ([06huange](https://github.com/06huange/EMG-to-Text-Transcription/blob/main/paper/Keystroke_Decoding_from_Surface_EMG.pdf))
  - For comparison, the guideline quotes val CER of about 30 after 40 epochs on Colab ([W26 guideline](https://github.com/idkac/emg2qwerty/blob/main/26W_ECE147_247_FinalProject.pdf)).
- **Best-reported test CERs, ranked (only one sub-10 setting each):**

| Rank | Team | Test CER | Recipe | Source |
|---|---|---|---|---|
| 1 | mingwen1022 (W26) | 6.81 (val 7.33) | BiGRU, dropout 0.5, no SpecAugment, hop 48, 16k window, 150 epochs, beam 50 + 6-gram char LM | [README](https://github.com/mingwen1022/emg2qwerty_247a) |
| 2 | kexin0712 (W26) | 7.74 (val 9.24) | BiLSTM, 2× downsample, mild augmentation, beam + LM | [README](https://github.com/kexin0712/emg2qwerty-project) |
| 3 | cweihan01 (W26) | 11.15 (val 11.74) | CNN+BiGRU, 2× downsample, 150 epochs, greedy | [report](https://github.com/cweihan01/emg2qwerty/blob/main/Final_Report.pdf) |
| 4 | mingwen1022 | 11.48 | Raw-CNN+BiGRU, greedy | [README](https://github.com/mingwen1022/emg2qwerty_247a) |
| 5 | JimmyHou123 | 11.80 | BiLSTM + down-up augmentation + random crop, 150 epochs | [report](https://github.com/JimmyHou123/emg2qwerty/blob/main/ECE_C147_Final_Project.pdf) |
| 5 | Dan7HE (W26) | 11.80 | CNN+BiLSTM + beam search; 15.06 greedy | [report](https://github.com/Dan7HE/247/blob/main/cs247_final_project.pdf) |
| 7 | mingwen1022 | 11.89 | BiGRU, greedy | [README](https://github.com/mingwen1022/emg2qwerty_247a) |
| 8 | samcby (W26) | 13.12 | BiLSTM, 40 epochs | [README](https://github.com/samcby/Decoding-QWERTY-Keystrokes-from-sEMG-Architecture-and-Data-Ablations-on-emg2qwerty) |
| 9 | 06huange (W26) | 13.40 | Conformer, 150 epochs | [report](https://github.com/06huange/EMG-to-Text-Transcription/blob/main/paper/Keystroke_Decoding_from_Surface_EMG.pdf) |
| 10 | Winter 2025 best greedy | 14.74–14.98 | HNO333333 Conformer with 4000-sample window; nickjcsmith GRU | [HNO333333](https://github.com/HNO333333/247-project/blob/main/results.md); [nickjcsmith](https://github.com/nickjcsmith/emg2qwerty/blob/main/NS_C147_Report.pdf) |

- **Architecture winners.** Bidirectional RNNs (BiGRU/BiLSTM, often behind a 1D-CNN or TDS front end) won in most teams: [samcby](https://github.com/samcby/Decoding-QWERTY-Keystrokes-from-sEMG-Architecture-and-Data-Ablations-on-emg2qwerty), [carloskikotrevino](https://github.com/carloskikotrevino/emg2qwerty), [ta1cy](https://github.com/ta1cy/emg2qwerty), [RonitBarman](https://github.com/RonitBarman/emg2qwerty), [shzcuber](https://github.com/shzcuber/emg2qwerty/blob/main/EC_ENGR_C147A_Project_Writeup.pdf), [KianBaghai](https://github.com/KianBaghai/emg2qwerty/blob/main/ECE_C147A_Final_Project.pdf), [nickjcsmith](https://github.com/nickjcsmith/emg2qwerty/blob/main/NS_C147_Report.pdf). Unidirectional RNNs were close to the baseline ([KianBaghai](https://github.com/KianBaghai/emg2qwerty/blob/main/ECE_C147A_Final_Project.pdf); [alicehjjung LSTM 27.80](https://github.com/alicehjjung/emg2qwerty/blob/main/C147_247A_Final_Report.pdf)). Conformers won in a few teams ([06huange](https://github.com/06huange/EMG-to-Text-Transcription/blob/main/paper/Keystroke_Decoding_from_Surface_EMG.pdf), [TheUmairKhan](https://github.com/TheUmairKhan/emg2qwerty-neural-decoder/blob/main/emg2qwerty_neural_decoder.pdf), [HNO333333](https://github.com/HNO333333/247-project/blob/main/results.md)). Plain Transformers usually underperformed or failed at test time ([lesssslieeee7777-boop](https://github.com/lesssslieeee7777-boop/emg2qwerty-main/blob/main/RUNBOOK_RESULTS_CLEAN.txt); [alicehjjung](https://github.com/alicehjjung/emg2qwerty/blob/main/C147_247A_Final_Report.pdf); [yoyo-xyy](https://github.com/yoyo-xyy/emg2qwerty-project-models/blob/main/project_report.pdf)).
- **Moderate downsampling helped several teams; aggressive downsampling breaks CTC.**
  - Helped: BiLSTM test 17.14 → 13.12 with 2× ([samcby](https://github.com/samcby/Decoding-QWERTY-Keystrokes-from-sEMG-Architecture-and-Data-Ablations-on-emg2qwerty)); CNN+BiGRU 17.44 → 14.57 ([cweihan01](https://github.com/cweihan01/emg2qwerty/blob/main/Final_Report.pdf)); best frame rate 41.7–62.5 Hz ([mingwen1022](https://github.com/mingwen1022/emg2qwerty_247a)); 50 Hz without significant degradation ([LLeon360](https://github.com/LLeon360/emg2qwerty/blob/main/report.pdf)).
  - Broke CTC: 250 Hz raw sampling gave about 96 CER because emission length fell below target length ([06huange](https://github.com/06huange/EMG-to-Text-Transcription/blob/main/paper/Keystroke_Decoding_from_Surface_EMG.pdf)).
  - Counter-evidence: 1 kHz raw resampling hurt ([TravisHaa](https://github.com/TravisHaa/C147EMG2QWERTY/blob/main/Report.pdf); [varunagarwal004](https://github.com/varunagarwal004/sEMG_Keystroke_prediction/blob/main/KeystrokePrediction_Research_Paper.pdf)), and hop 16 was best for [JimmyHou123](https://github.com/JimmyHou123/emg2qwerty/blob/main/ECE_C147_Final_Project.pdf).
- **Augmentation often hurt single-user accuracy.**
  - Removing SpecAugment helped: 13.59 → 11.89 test ([mingwen1022](https://github.com/mingwen1022/emg2qwerty_247a)); SpecAugment off was best ([lesssslieeee7777-boop](https://github.com/lesssslieeee7777-boop/emg2qwerty-main/blob/main/RUNBOOK_RESULTS_CLEAN.txt)).
  - Turning augmentation off helped: val 17.97 → 14.98, test 18.54 → 16.30 ([JustinFCalderon](https://github.com/JustinFCalderon/semg-keystroke-decoding)).
  - Extra physics-based augmentation hurt ([8Dis-like](https://github.com/8Dis-like/sEMG2QWERTY/blob/main/Markdowns/augmentation_analysis.md)), as did spatial warping ([LYMoniqueWong](https://github.com/LYMoniqueWong/emg2qwerty/blob/main/Project_Writeup.pdf)).
  - Small gains: Gaussian noise ([shzcuber](https://github.com/shzcuber/emg2qwerty/blob/main/EC_ENGR_C147A_Project_Writeup.pdf); [TravisHaa](https://github.com/TravisHaa/C147EMG2QWERTY/blob/main/Report.pdf)), amplitude scaling ([alicehjjung](https://github.com/alicehjjung/emg2qwerty/blob/main/C147_247A_Final_Report.pdf)), down-up resampling + cropping ([JimmyHou123](https://github.com/JimmyHou123/emg2qwerty/blob/main/ECE_C147_Final_Project.pdf)).
- **Channel and data ablations are monotone and widely replicated.** Fewer channels or sessions consistently raised CER, with 4 channels per band collapsing in some runs. — [samcby](https://github.com/samcby/Decoding-QWERTY-Keystrokes-from-sEMG-Architecture-and-Data-Ablations-on-emg2qwerty); [mingwen1022](https://github.com/mingwen1022/emg2qwerty_247a); [lesssslieeee7777-boop](https://github.com/lesssslieeee7777-boop/emg2qwerty-main/blob/main/RUNBOOK_RESULTS_CLEAN.txt); [cweihan01](https://github.com/cweihan01/emg2qwerty/blob/main/Final_Report.pdf); [06huange](https://github.com/06huange/EMG-to-Text-Transcription/blob/main/paper/Keystroke_Decoding_from_Surface_EMG.pdf); [zberman1234](https://github.com/zberman1234/emg2qwerty/blob/main/Report.pdf)
- **Rare or creative directions (one or two teams each):**
  - Beam search + KenLM: [mingwen1022](https://github.com/mingwen1022/emg2qwerty_247a), [kexin0712](https://github.com/kexin0712/emg2qwerty-project), [Dan7HE](https://github.com/Dan7HE/247/blob/main/cs247_final_project.pdf), [EdwardoSunny](https://github.com/EdwardoSunny/C147-emg2qwerty), [Boyuedu](https://github.com/Boyuedu/emg2qwerty-keystroke-prediction)
  - Raw-sEMG CNN front ends: [mingwen1022](https://github.com/mingwen1022/emg2qwerty_247a), [8Dis-like](https://github.com/8Dis-like/sEMG2QWERTY)
  - RoFormer and causal Transformers, sequence-length generalization: [LLeon360](https://github.com/LLeon360/emg2qwerty/blob/main/report.pdf)
  - 300 ms real-time windows: [tt219493](https://github.com/tt219493/emg2qwerty/blob/main/report.pdf)
  - Binary CNN for efficiency, Levenshtein spell-check: [TheUmairKhan](https://github.com/TheUmairKhan/emg2qwerty-neural-decoder/blob/main/emg2qwerty_neural_decoder.pdf)
  - Multi-scale TDS and autoencoder channel compression: [agustincosta](https://github.com/agustincosta/emg2qwerty/blob/main/report/report.pdf)
  - Electrode-layout-aware CNN: [zberman1234](https://github.com/zberman1234/emg2qwerty/blob/main/Report.pdf)
  - GPT-2 and Whisper-style encoders: [lakshman8664](https://github.com/lakshman8664/ECE_C247_Final_Project/blob/master/C247_Project_Report.pdf), [HNO333333](https://github.com/HNO333333/247-project/blob/main/results.md)
  - Negative-latency prediction, learnable filterbank: [Nick-Abuzalaf](https://github.com/Nick-Abuzalaf/ECE_C247_emg2qwerty)
  - Learned L1 channel gating: [EvanGarcia25](https://github.com/EvanGarcia25/emg_classification)
  - Multi-user and unseen-user tests: [varunagarwal004](https://github.com/varunagarwal004/sEMG_Keystroke_prediction)
  - Context-window and padding ablation: [mingwen1022](https://github.com/mingwen1022/emg2qwerty_247a)
  - Optuna HPO: [tr-vs](https://github.com/tr-vs/emg2qwerty-priv)
  - Band-pass filtering and cross-channel mixing: [godlikeS97](https://github.com/godlikeS97/emg2qwerty)
- **Recurring pitfalls:**
  1. Transformers fail on whole-session test. [LLeon360](https://github.com/LLeon360/emg2qwerty/blob/main/report.pdf) got 100% CER unsplit; [lesssslieeee7777-boop](https://github.com/lesssslieeee7777-boop/emg2qwerty-main/blob/main/RUNBOOK_RESULTS_CLEAN.txt) got test 100 even chunked. [TheUmairKhan](https://github.com/TheUmairKhan/emg2qwerty-neural-decoder/blob/main/emg2qwerty_neural_decoder.pdf) and [samcby](https://github.com/samcby/Decoding-QWERTY-Keystrokes-from-sEMG-Architecture-and-Data-Ablations-on-emg2qwerty/blob/main/Styles/ece247_final_report.pdf) switched to windowed test inference because of attention memory.
  2. Val/test divergence on the single val session. BiGRU val 16.26 → test 53.90 ([mingwen1022](https://github.com/mingwen1022/emg2qwerty_247a)); GRU val 22.35 → test 52.58 ([lesssslieeee7777-boop](https://github.com/lesssslieeee7777-boop/emg2qwerty-main/blob/main/RUNBOOK_RESULTS_CLEAN.txt)); Transformer val 14.86 → test 40.80 ([yoyo-xyy](https://github.com/yoyo-xyy/emg2qwerty-project-models/blob/main/project_report.pdf)).
  3. CTC blank phase or collapse. Val CER stuck at 100 for 9–16 epochs ([yoyo-xyy](https://github.com/yoyo-xyy/emg2qwerty-project-models/blob/main/project_report.pdf)); persistent blank collapse with LSTMs ([shank959](https://github.com/shank959/EMG-to-QWERTY-Keystroke-Decoding-ML-Model)); val plateau at 100 ([YigitTurali](https://github.com/YigitTurali/emg2qwerty/blob/main/247_Project_report.pdf)); BiLSTM about 100 with 4 or fewer sessions ([mingwen1022](https://github.com/mingwen1022/emg2qwerty_247a)).
  4. Unequal epoch budgets confound comparisons ([dsaran-7](https://github.com/dsaran-7/emg2qwerty-aug)).
  5. Reporting inconsistencies: val labeled as test ([06huange](https://github.com/06huange/EMG-to-Text-Transcription/blob/main/paper/Keystroke_Decoding_from_Surface_EMG.pdf)); README vs abstract mismatch ([varunagarwal004](https://github.com/varunagarwal004/sEMG_Keystroke_prediction)); report numbers not reproducible from artifacts ([JustinFCalderon](https://github.com/JustinFCalderon/semg-keystroke-decoding)).
  6. Severe train/val gaps for hybrids, e.g. train 4.22 vs test 14.96 ([carloskikotrevino](https://github.com/carloskikotrevino/emg2qwerty)).

### Inferences
- Given that the Fall 2026 rubric equals Winter 2026's, the following were the median project of Winter 2026 and earn little creativity credit on their own:
  - an RNN/hybrid comparison
  - monotone channel, data or sampling curves
  - a Gaussian-noise augmentation
- Differentiators that prior teams rarely did well:
  1. Report greedy and LM-beam CER side by side, plus a beam-width/LM-weight analysis. Only about 3 teams did LM decoding, and they hold the top numbers.
  2. Explain why moderate downsampling helps RNN+CTC (sequence length vs blank/emission ratio vs CTC length constraint) instead of just plotting it.
  3. Make the evaluation protocol explicit and consistent: full-session vs windowed test, with the same protocol for every model. Analyze the GRU/Transformer full-session test failures.
  4. Use raw-waveform or learnable front ends, or causal/streaming models with latency analysis.
  5. Run multiple seeds and give confidence intervals; nobody did.
  6. Use learned channel selection (which electrodes matter) rather than first-N truncation.
  7. Analyze augmentation against a mechanism: single-user, low-shift data, where augmentation trades bias for variance.
- An honest calibration target for Fall 2026: below about 13 greedy test CER is top-tier; below about 11 greedy, or below about 7 with LM, would match or beat the best public prior result. Always state decoding and epochs.
- Two GRU runs collapsed on the full-session test while validating fine (mingwen1022, lesssslieeee7777-boop). One hypothesis, not verified by either team, is drift of the recurrent state over very long unwindowed test sequences. That is a cheap, insight-rich thing to test, for example by windowed vs full-session inference.

### Gaps
- Numbers are not strictly comparable: different epochs (30–500), test protocols (full-session vs sliced), seeds and hardware. No team reported variance.
- I could not tell how many teams used the provided 6-gram LM without saying so. Some READMEs show beam-decoding commands without results ([Ygali04](https://github.com/Ygali04/C147-project-sEMG-ML), [Boyuedu](https://github.com/Boyuedu/emg2qwerty-keystroke-prediction)).

## Q4. Did any project discover issues with the setup (leakage via the generic checkpoint, test-time windowing differences, etc.)?

### Takeaway
I found no prior project that reports data leakage or that fine-tuned the released generic checkpoint. Several projects did find setup issues:
- the mismatch between windowed training and full-session test, which breaks Transformers and makes their test numbers incomparable
- attention memory at test time
- CTC emission-length violations under aggressive downsampling
- val/test divergence from a single validation session
- the guideline's baseline being pessimistic

### Cited Findings
- **No leakage mentions.** A full-text search of the 23 student reports for "leak*" found nothing. The only report that discusses the generic model cites its >50% CER on unseen users as motivation for personalization. — [maitreyi03 report](https://github.com/maitreyi03/emg2qwerty/blob/main/247A_Project_Report.pdf)
- **Test-time windowing.**
  - The baseline test loader feeds whole sessions without windowing while training uses fixed windows with padding. Noted by [nickjcsmith](https://github.com/nickjcsmith/emg2qwerty/blob/main/NS_C147_Report.pdf), [varunagarwal004](https://github.com/varunagarwal004/sEMG_Keystroke_prediction) and [KianBaghai](https://github.com/KianBaghai/emg2qwerty/blob/main/ECE_C147A_Final_Project.pdf).
  - Transformers trained on 4-s windows reached 100% CER on the unsplit test session. The authors attribute this to unseen positional ranges, tried rotary embeddings, and report sliced-window test metrics with an asterisk. — [LLeon360](https://github.com/LLeon360/emg2qwerty/blob/main/report.pdf)
  - Teams rewrote the test dataset to use window length + padding because attention over whole sessions needed too much memory. — [TheUmairKhan](https://github.com/TheUmairKhan/emg2qwerty-neural-decoder/blob/main/emg2qwerty_neural_decoder.pdf); [samcby](https://github.com/samcby/Decoding-QWERTY-Keystrokes-from-sEMG-Architecture-and-Data-Ablations-on-emg2qwerty/blob/main/Styles/ece247_final_report.pdf)
- **Context and padding matter.** Changing training windows and padding (16000 samples, padding [900, 100]) moved the BiLSTM from val 17.01 / test 17.59 to val 15.13 / test 16.27 at 40 epochs ([mingwen1022](https://github.com/mingwen1022/emg2qwerty_247a)). A Conformer with window 4000 gave the best test ([HNO333333](https://github.com/HNO333333/247-project/blob/main/results.md)). 10-s GRU windows beat 4-s ones ([LLeon360](https://github.com/LLeon360/emg2qwerty/blob/main/report.pdf)).
- **CTC length constraint.** At 250 Hz, some examples had emission length < target length, which made samples invalid (NaN loss, CER about 96). — [06huange](https://github.com/06huange/EMG-to-Text-Transcription/blob/main/paper/Keystroke_Decoding_from_Surface_EMG.pdf)
- **Pessimistic guideline baseline.** The guideline quotes val CER of about 30 after 40 epochs ([W26 guideline](https://github.com/idkac/emg2qwerty/blob/main/26W_ECE147_247_FinalProject.pdf)), but students measured TDS val of about 22–26 at 40 epochs ([lesssslieeee7777-boop](https://github.com/lesssslieeee7777-boop/emg2qwerty-main/blob/main/RUNBOOK_RESULTS_CLEAN.txt); [carloskikotrevino](https://github.com/carloskikotrevino/emg2qwerty); [06huange](https://github.com/06huange/EMG-to-Text-Transcription/blob/main/paper/Keystroke_Decoding_from_Surface_EMG.pdf); [mingwen1022](https://github.com/mingwen1022/emg2qwerty_247a)). One team notes its TDS val 18.96 lies within the paper's 15.65 ± 5.95 for TDS from random init without an LM. — [LLeon360](https://github.com/LLeon360/emg2qwerty/blob/main/report.pdf)
- **Reproducibility caveat.** One W26 team member publicly re-reported his arm of the project and kept only results traceable to artifacts. His best reproducible GRU test is 16.30, vs 13.54 in the course report. — [JustinFCalderon](https://github.com/JustinFCalderon/semg-keystroke-decoding)
- **Related UCLA lab context (not a student project).** SplashNet attributes cross-user errors to mismatched signal statistics. It introduces Rolling Time Normalization, Aggressive Channel Masking, a Split-and-Share per-hand encoder and 33→6 frequency bands, and reports 5.9% CER fine-tuned and 36.4% zero-shot. — [arXiv 2506.12356](https://arxiv.org/abs/2506.12356)

### Inferences
- The windowed-train vs full-session-test asymmetry is the most consequential "setup issue" in prior work. A Fall 2026 team that (a) documents it, (b) evaluates every model under both protocols, and (c) explains the GRU and Transformer failures would offer genuine insight few predecessors gave.
- Since nobody tested fine-tuning from the generic checkpoint, it is unexplored territory. Check first whether subject 89335547 is excluded from the generic model's training users, otherwise any gain could be leakage, and disclose it clearly as a different (pretrained) setting from training from scratch.

### Gaps
- I did not verify from primary sources whether subject 89335547's sessions are excluded from the released generic checkpoint's training set. This should be checked against the emg2qwerty paper and its config/user split files before any fine-tuning experiment.
- Drive-hosted reports and logs, and non-default branches, were not inspected, so a setup issue could have been found there and not reported here.
