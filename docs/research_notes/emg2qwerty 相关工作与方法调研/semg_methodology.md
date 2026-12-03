# sEMG decoding methodology for designing emg2qwerty ablations: sampling rate, electrodes and channel selection, cross-session robustness, augmentation, data efficiency, input representations

Legend used in every bullet: **[Discrete]** = windowed gesture/movement classification; **[Continuous]** = continuous regression (joint angles, wrist velocity); **[Sequence]** = sequence decoding with CTC or similar (handwriting, keystrokes); **[Signal]** = signal or hardware property, not a decoding result. **UNVERIFIED** = I could not read the primary text, and the number comes only from a search-engine summary. Almost all quantitative evidence on sampling rate, electrode count and augmentation comes from **[Discrete]** prosthetics or gesture studies. How well it carries over to continuous keystroke decoding with CTC is uncertain unless stated otherwise.

## 1. Sampling rate: spectral content of sEMG, accuracy vs. sampling rate, and downsampling practice

### Takeaway
Most surface-EMG power lies in roughly 50–150 Hz, but there is meaningful energy up to ~400–500 Hz. Meta's wrist hardware is built for a wider band: 2 kHz sampling, an analog band of about 20–850 Hz, and features that extend to 1 kHz. In discrete classification, going from 1 kHz to 500 Hz typically costs ~1–2 accuracy points (about 2 for amputees). At 400 Hz the loss is about 1.3–2.8 points. Going from 1 kHz to 200 Hz (Myo-like) costs 2–56 points depending on the features, and spectral or time-series features suffer most. No published study measures sampling rate against performance for continuous or sequence sEMG decoding, so the emg2qwerty ablation would itself be new evidence.

### Cited Findings
#### Spectral content and hardware bandwidth
- [Signal] Phinyomark et al. note that "the spectra of EMG signals are distributed within a range of 20–500 Hz". They also state that "the dominant energy of surface EMG signals is in the range of 50–150 Hz", and that their experiments reaffirm "important signal energy exists at higher frequencies". — [Phinyomark, Khushaba & Scheme 2018, "Feature Extraction and Selection for Myoelectric Control Based on Wearable EMG Sensors", Sensors 18(5):1615, doi:10.3390/s18051615](https://doi.org/10.3390/s18051615)
- [Signal] The 200 Hz, 8-bit Myo armband "is not suited to record high quality sEMG signal data including the full power spectrum of sEMG (that can include frequencies of up to 300-500 Hz) but it still carries most of the information required for hand movement classification". — [Pizzolato et al. 2017, "Comparison of six electromyography acquisition setups on hand movement classification tasks", PLoS ONE 12(10):e0186132](https://doi.org/10.1371/journal.pone.0186132)
- [Signal, hardware rationale] Meta's sEMG-RD wristband:
  - Recording: dry electrodes, "Each channel is sampled at 2000 Hz", input-referred noise 2.46 μVrms, dynamic range about 65.5 dB.
  - Electrode layout: 48 pogo-pin electrodes, 6.5 mm in diameter, configured as 16 bipolar channels aligned proximo-distally. Paired sensing electrodes are 20 mm apart centre to centre.
  - Electrode–skin robustness: very high input impedance (~10 pF in parallel with 10 TΩ) gives "excellent signal robustness against large variations of electrode-skin impedance".
  - Sizes and spacing: made in four sizes with circumferential inter-electrode spacing of 10.6/12/13/15 mm, "approaching the spatial bandwidth of EMG signals at the forearm (~5–10 mm)". A gap sits over the ulna, where muscle density is low.
  - The device was optimized to sense putative motor-unit action potentials (MUAPs) at the wrist.
  - Source: [Kaifosh, Reardon & CTRL-labs at Reality Labs 2025, "A generic non-invasive neuromotor interface for human-computer interaction", Nature 645:702–711, doi:10.1038/s41586-025-09255-w](https://doi.org/10.1038/s41586-025-09255-w) (full text: [PMC12443603](https://pmc.ncbi.nlm.nih.gov/articles/PMC12443603/))
- [Signal] emg2pose describes the same wristband family:
  - 16 channels at 2 kHz, 12-bit, with an analog band-pass of "−3 dB cutoffs at 20 Hz and 850 Hz". For comparison, the Myo has 8 channels at 200 Hz and 8 bits.
  - Inconsistencies in the arXiv HTML: one passage reads "22 kHz", almost certainly a typo or extraction artifact given the datasheet's "2 kHz". The datasheet also mentions a 40 Hz high-pass.
  - Source: [Salter et al. 2024, "emg2pose: A Large and Diverse Benchmark for Surface Electromyographic Hand Pose Estimation", NeurIPS 2024 Datasets & Benchmarks, arXiv:2412.02725](https://arxiv.org/abs/2412.02725)
- [Sequence/Continuous] Meta's production features ("MPF", multivariate power frequency):
  - Pre-processing: a 40 Hz 4th-order Butterworth high-pass ("motivated by the need to remove motion artifacts").
  - Spectral estimate: 64-sample (32 ms) DFTs at stride 10, used to estimate the cross-spectral density.
  - Six frequency bins: 0–62.5, 62.5–125, 125–250, 250–375, 375–687.5 and 687.5–1,000 Hz. Half the bins cover content above 250 Hz.
  - Output: log-matrix features at 50 Hz, a 384-dimensional vector per 80 ms window for handwriting.
  - Source: [Kaifosh et al. 2025, Nature](https://pmc.ncbi.nlm.nih.gov/articles/PMC12443603/)
- [Discrete] Meta's first-layer 1-D convolution filters, trained on raw 2 kHz sEMG, "appear to form a coarse basis set spanning the statistics of MUAPs". They show "general similarity in temporal frequency content and spatial envelope" with putative MUAPs. Per-filter peak frequencies appear only in an Extended Data figure, and I did not extract them. — [Kaifosh et al. 2025, Nature](https://pmc.ncbi.nlm.nih.gov/articles/PMC12443603/)
- [Discrete, wrist vs. forearm] Botros et al. recorded wrist and forearm EMG at the same time in 21 subjects performing 17 gestures. Wrist EMG had significantly higher (p<0.05) signal-quality metrics for fine finger gestures and comparable quality for wrist gestures. Wrist-trained classifiers reached 92.1% (single-finger), 91.2% (multi-finger) and 94.7% (wrist gestures). — [Botros, Phinyomark & Scheme 2022, "Electromyography-Based Gesture Recognition: Is It Time to Change Focus From the Forearm to the Wrist?", IEEE Trans. Industrial Informatics, doi:10.1109/TII.2020.3041618](https://doi.org/10.1109/TII.2020.3041618)
- [Signal] GRABMyo dataset: 43 participants, 3 days (days 1, 8, 29), 16 forearm + 12 wrist electrodes, sampled at 2048 Hz and band-pass filtered 10–500 Hz. — [Pradhan, He & Jiang 2022, Scientific Data 9:733](https://doi.org/10.1038/s41597-022-01836-y)
- [Signal] Myo armband specifications as summarized by Zhang et al.: 8 channels, 8-bit ADC, 200 samples/s, bandwidth 5–100 Hz. The 3DC armband: 10-bit, 1000 samples/s, 20–500 Hz. — [Zhang et al. 2023, "High-Performance Surface Electromyography Armband Design for Gesture Recognition", Sensors 23(10):4940](https://doi.org/10.3390/s23104940)

#### Accuracy vs. sampling rate (all [Discrete])
- Li et al. 2010 (11 arm/hand movement classes):
  - 1 kHz → 500 Hz reduced average accuracy by 0.8 points (5 able-bodied subjects) and 2.2 points (2 transradial amputees).
  - 400 Hz reduced it by 1.3 and 2.8 points.
  - The authors conclude that 400–500 Hz "would be optimal".
  - Source: [Li G, Li Y, Zhang Z, Geng Y, Zhou R 2010, "Selection of sampling rate for EMG pattern recognition based prosthesis control", IEEE EMBC, doi:10.1109/IEMBS.2010.5626224](https://doi.org/10.1109/IEMBS.2010.5626224)
- Li et al. 2011 (11 classes, able-bodied subjects plus transradial (TR) and shoulder-disarticulation (SD) amputees):
  - 500 Hz instead of 1 kHz dropped accuracy by about 2.0 points in amputees.
  - Raising the high-pass cut-off from 5 to 60 Hz changed accuracy by −0.1 (able-bodied), +0.1 (TR) and +0.4 (SD) points.
  - 500 Hz combined with a 60 Hz high-pass lost about 2.3 (TR) and 0.4 (SD) points compared with 1 kHz and 5 Hz.
  - Source: [Li G, Li Y, Yu L, Geng Y 2011, "Conditioning and sampling issues of EMG signals in motion recognition of multifunctional myoelectric prostheses", Ann. Biomed. Eng. 39(6):1779–1787](https://doi.org/10.1007/s10439-011-0265-x)
- Phinyomark et al. 2018:
  - Data: four datasets. Two able-bodied sets recorded at 4 kHz, one amputee set at 2 kHz, and one Myo set at 200 Hz. The first three were downsampled to 1000 and 200 Hz "using an anti-aliasing FIR low-pass filter".
  - Method: linear SVM with 10-fold cross-validation, evaluating 26 single features and 8 multi-feature sets.
  - Overall result: accuracies "drop significantly (p<0.05) from 2% to 56% depending on the evaluated features", worst for transradial amputees, for whom "no number of existing features can be combined to compensate for this loss in higher-frequency content".
  - Hudgins time-domain (TD) set, 1000 → 200 Hz: 98.3→93.9 (limb position), 98.2→92.7 (forearm orientation), 99.1→96.8 (contraction intensity, able-bodied), 89.8→78.4 (contraction intensity, amputees). Mean 96.3→90.4.
  - Feature groups: autoregressive (AR) and cepstral features scored 89–91% at 1 kHz but lost more than 35 points at 200 Hz. Amplitude and power features degraded least.
  - Example: zero-crossing (ZC) features separated thumb flexion from index flexion at 1 kHz but not at 200 Hz.
  - New feature sets for low-rate systems: TD4 (LS, MFL, MSR, WAMP) beat Hudgins TD by 1.8–3.4 points; TD9 beat the best prior set by 3.5–5.5 points.
  - Source: [Phinyomark et al. 2018](https://doi.org/10.3390/s18051615)
- Earlier studies summarized by Phinyomark et al.: accuracy with multiple TD features "dramatically decrease[s]" below 200 Hz (Chen et al. 2017), 400 Hz (Li et al. 2011) or 600 Hz (Li Y et al. 2014, stroke patients). — [Phinyomark et al. 2018](https://doi.org/10.3390/s18051615), citing [Chen, Zhang, Zhang, Fang, Liu & Yao 2017, IEEE SMC, doi:10.1109/SMC.2017.8122765](https://doi.org/10.1109/SMC.2017.8122765) and [Li Y, Chen X, Zhang X, Zhou P 2014, Med. Eng. Phys. 36(6):754–760](https://doi.org/10.1016/j.medengphy.2014.01.005)
- **UNVERIFIED** (search summary only; the paper was not readable): Chen et al. 2017 reportedly found 400 Hz comparable to 1 kHz (−0.43 points KNN, −0.83 points SVM; 99.40% / 98.67%), a loss of more than 2 points at 200 Hz, and a steep fall from 200 to 100 Hz (to 95.51%). — [Chen et al. 2017](https://doi.org/10.1109/SMC.2017.8122765)
- **UNVERIFIED** (search summary only): Too et al. 2019 compared spectrogram-based classification at several rates. With added white noise, 256 and 512 Hz showed larger performance drops, and the authors caution against going below 1024 Hz. — [Too, Abdullah, Saad, Mohd Ali & Zawawi 2019, J. Electr. Eng. Technol., doi:10.1007/s42835-019-00083-3](https://doi.org/10.1007/s42835-019-00083-3)
- [Signal, kinesiology amplitude/timing measures, pre-2008] Ives & Wigglesworth 2003:
  - Setup: triceps recordings in 8 subjects, band-passed 20 Hz–2 kHz and sampled at 6 kHz, then resampled to 3 kHz, 1 kHz, 500 Hz and 250 Hz *without* an anti-aliasing filter.
  - Oversampling gave "no significant changes" in amplitude or timing measures. "minor undersampling at half the Nyquist rate was sufficient" for the smoothed signal, but going below that gave poor representation.
  - Source: [Ives & Wigglesworth 2003, Clinical Biomechanics 18(6):543–552](https://doi.org/10.1016/S0268-0033(03)00089-5)
- [Discrete, confounded hardware comparison] Same 41 movements across acquisition setups. Delsys Trigno scored 74.01±7.59% (10 matched subjects). Cometa+Dormo scored 69.13±7.77%, and two Myo bands (16 channels at 200 Hz) 69.04±5.24%. One Myo (8 channels) scored 55.31% (upper) or 54.76% (lower). Otto Bock (amplified, RMS-rectified) scored 65.26%. These numbers confound electrode type, channel count and sampling rate. — [Pizzolato et al. 2017](https://doi.org/10.1371/journal.pone.0186132)
- [Discrete] Low sampling rate is not always limiting for easy tasks: Myo ConvNets reached about 97–98% on 7 gestures but only about 62–69% on 18 NinaPro DB5 gestures. — [Côté-Allard et al. 2019, IEEE TNSRE 27(4):760–771](https://doi.org/10.1109/TNSRE.2019.2896269) (numbers from [ar5iv full text](https://ar5iv.labs.arxiv.org/html/1801.07756))
- [Discrete] Eddy et al. used the 200 Hz Myo and note that "EMG is typically known to contain frequency information up to 500 Hz". They suggest that higher-rate devices could support higher temporal resolution. — [Eddy, Campbell, Bateman & Scheme 2024, Front. Bioeng. Biotechnol. 12:1463377](https://doi.org/10.3389/fbioe.2024.1463377)

#### Downsampling practice
- `scipy.signal.decimate` "Downsample[s] the signal after applying an anti-aliasing filter":
  - The default filter is an order-8 Chebyshev type I IIR; an FIR option exists.
  - `zero_phase=True` (filtfilt) is the default and is recommended, "since a phase shift is generally not desired".
  - "it is recommended to call decimate multiple times for downsampling factors higher than 13".
  - `resample_poly` (polyphase FIR) is the listed alternative.
  - Source: [SciPy documentation, scipy.signal.decimate](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.decimate.html)
- Phinyomark et al. applied an anti-aliasing FIR low-pass before downsampling. Ives & Wigglesworth resampled without one; that was acceptable only for amplitude and timing envelopes. — [Phinyomark et al. 2018](https://doi.org/10.3390/s18051615); [Ives & Wigglesworth 2003](https://doi.org/10.1016/S0268-0033(03)00089-5)
- High-pass choice: 60 Hz removes "most of motion artifacts and power-line interferences" at negligible cost to accuracy ([Li et al. 2011](https://doi.org/10.1007/s10439-011-0265-x)). Meta uses 40 Hz for motion artifacts ([Kaifosh et al. 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12443603/)).

### Inferences
- Expected direction for emg2qwerty, based on discrete-classification evidence plus Meta's design choices:
  - **2 kHz → 1 kHz** (Nyquist 500 Hz) keeps the classic 20–500 Hz sEMG band, so the CER change is probably small. Meta's analog band (to 850 Hz) and MPF bins (to 1 kHz) hint that some useful content lies above 500 Hz, so the change may not be zero.
  - **500 Hz** (Nyquist 250 Hz) removes 250–500 Hz content. Gesture studies show about 1–3 points lost at 400–500 Hz, so expect a moderate CER increase.
  - **250 Hz** (Nyquist 125 Hz) cuts into the dominant 50–150 Hz band. This is close to the Myo regime, where TD features lost 2–11 points and AR/cepstral features more than 35. Expect a clear CER increase.
  - Keystrokes involve fine finger movements, where wrist signals are most informative (Botros 2022), and short MUAP bursts. Losses could therefore exceed those of coarse-gesture studies. This is an inference, not a measured result.
- Ablation design, keeping 125 Hz frames:
  - Keep the analysis window (32 ms) and hop (8 ms) fixed in *time*: n_fft/hop = 64/16 at 2 kHz, 32/8 at 1 kHz, 16/4 at 500 Hz, 8/2 at 250 Hz. That gives 33/17/9/5 frequency bins at a constant 31.25 Hz resolution.
  - The per-band MLP input size then changes. To avoid confounding information loss with model capacity, either zero-pad to 33 bins, or add a "bandwidth-only" control: low-pass the 2 kHz signal at 500/250/125 Hz while keeping 2 kHz sampling and n_fft 64.
  - Optionally add a test-time "band-zeroing" analysis (zero bins above X Hz in a model trained at full band). It shows how much the trained model *relies* on high frequencies; retraining shows how much information is *available*.
- Implementation: use anti-aliased, zero-phase decimation (`decimate` in stages, or `resample_poly`) and apply the same high-pass after resampling. Note that at 250 Hz, a 40 Hz high-pass leaves only about 40–125 Hz.
- An RMS or amplitude-envelope baseline at each rate is a useful reference, because amplitude features are the most robust to downsampling (Phinyomark 2018).

### Gaps
- I found no study of sampling rate vs. performance for continuous or sequence sEMG decoding. emg2pose, the Nature 2025 paper, MyoCodec (2026) and "Typing Matters" (2026) report none.
- I found no quantitative spectral statistics specific to wrist sEMG (for example median or peak frequency during typing). The full text of Botros 2022 and Meta's Extended Data figure on filter peak frequencies were not extracted.
- The Chen 2017 and Too 2019 numbers are unverified. The scanned PDF of Chen 2017 was unreadable, and the Springer page was blocked.
- Classic recommendations (SENIAM/ISEK) were not retrieved. For Merletti & Muceli's 2019 best-practice tutorial on electrode size, distance and arrays ([J. Electromyogr. Kinesiol. 49:102363](https://doi.org/10.1016/j.jelekin.2019.102363)) I saw only the abstract, which has no numbers.

## 2. Electrodes and channels: number, placement and density, and channel-selection methods

### Takeaway
In prosthetics-style classification, a *well-chosen* subset of about 4–12 electrodes often comes within about 1–2 points of full high-density (HD) grids. *Evenly spaced* reductions hurt more. For many-class or fine-grained tasks, halving the channels costs about 3–14 points: 8 vs. 16 Myo channels gave 55% vs. 69% on 41 movements, and 8 → 16 armband channels added 3–5 points. Electrode density interacts with shift: denser arrays help without shift but can hurt under perpendicular (circumferential) shift. Standard selection methods are sequential forward selection (SFS), the Fisher–Markov selector, multi-class common spatial patterns (MCCSP) and mutual information. Differentiable concrete or Gumbel-softmax selectors are validated on EEG, but I found no peer-reviewed sEMG application. Training with channel dropout is essential if channels can be missing at test time.

### Cited Findings
#### Accuracy vs. number and placement of electrodes
- [Discrete] Targeted muscle reinnervation (TMR), 4 amputees with HD EMG: 12 selected bipolar electrodes gave 93.0±3.3% for 16 movement intents, "just 1.2% lower" than the full HD set. A practical clinical placement protocol gave 88.7±4.5%. — [Huang, Zhou, Li & Kuiken 2008, IEEE TNSRE 16(1):37–45](https://doi.org/10.1109/TNSRE.2007.910282)
- [Discrete, real-time] 5 transradial amputees: 93.1±4.1% for 6 movements, and 91.5±4.9% with only 6 optimally placed electrodes. With 10 movements accuracy was 84.4±7.2%. — [Li, Schultz & Kuiken 2010, IEEE TNSRE 18(2):185–192](https://doi.org/10.1109/TNSRE.2009.2039619)
- [Discrete] Daley et al., HD EMG with 8 normally limbed subjects and 4 transradial amputees:
  - Healthy subjects: reducing to 8 electrodes "did not affect accuracy significantly when those electrodes were optimally placed, but did reduce accuracy significantly when those electrodes were distributed evenly".
  - Amputees: going down to 4 electrodes did not reduce accuracy, whether the electrodes were evenly spaced or optimally placed.
  - Source: [Daley, Englehart, Hargrove & Kuruganti 2012, J. Electromyogr. Kinesiol. 22(3):478–484](https://doi.org/10.1016/j.jelekin.2011.12.012)
- [Discrete] Subsets of 6 channels gave accuracy similar to the full set: 98% for 15 finger-movement classes in 10 intact subjects, and 90% for 12 classes in 6 amputees. — [Al-Timemy, Bugmann, Escudero & Outram 2013, IEEE JBHI 17(3):608–618](https://doi.org/10.1109/JBHI.2013.2249590)
- [Discrete] Single vs. double Myo (8 vs. 16 channels, 200 Hz), 41 movements: 55.31% vs. 69.04%. — [Pizzolato et al. 2017](https://doi.org/10.1371/journal.pone.0186132)
- [Discrete] 16-channel armband at 2 kHz, 30 subjects, 10 gestures. Going from 8 to 16 channels raised accuracy by 5.2 (time-domain image CNN), 5.3 (spectral image) and 3.2 points (feature-enhanced spectral image). — [Zhang et al. 2023, Sensors 23(10):4940](https://doi.org/10.3390/s23104940)
- [Discrete, wrist-worn, preprint] Thumb gestures with HD and low-density wrist systems:
  - Extensor-side electrodes beat flexor-side: HD 0.871 vs. 0.821; low-density 0.769 vs. 0.705.
  - Monopolar beat bipolar: 15-channel HD monopolar 0.885 vs. low-density bipolar 0.823.
  - Adding channels helps with "diminishing returns"; electrode placement and referencing matter more than sheer count.
  - Source: [Zhong, Ma & Nazarpour 2026, arXiv:2604.04623](https://arxiv.org/abs/2604.04623)
  - UNVERIFIED (search summary): no significant difference between 15 and 12 channels, but significant drops at ≤10.
- [Discrete] HD grids, 7 able-bodied subjects and 1 amputee, ~95% for 9 classes:
  - When even one channel was noisy, accuracy dropped by about 10 points for every method.
  - Spatial-correlation (variogram) features were less sensitive to ±1 cm shift. They could also be applied to a subset of high-quality channels *without retraining*, whereas classic features need retraining when channels are omitted.
  - Source: [Stango, Negro & Farina 2015, IEEE TNSRE 23(2):189–198](https://doi.org/10.1109/TNSRE.2014.2366752)
- [Discrete] Electrode density × shift, four density levels with 10 mm shifts:
  - Without shift, "increasing electrode density significantly improved the classification performance".
  - With a shift perpendicular to the muscle fibres, increasing density "resulted in deterioration".
  - With a parallel shift the effect was mixed.
  - Source: [He, Sheng, Zhu & Jiang 2019, IEEE JBHI 23(1):156–163](https://doi.org/10.1109/JBHI.2018.2805760)
- [Discrete] Electrodes oriented parallel to the muscle fibres outperformed perpendicular ones (p<0.01). Shifts perpendicular to the fibres hurt far more than parallel shifts. Larger detection surfaces reduced sensitivity to perpendicular shifts (in accuracy, though not in real-time controllability). — [Young, Hargrove & Kuiken 2011, IEEE TBME 58(9):2537–2544](https://doi.org/10.1109/TBME.2011.2159216)
- [Signal] Meta chose 10.6–15 mm circumferential spacing to approach the forearm's ~5–10 mm EMG spatial bandwidth, with a 20 mm bipolar pitch along the forearm axis. — [Kaifosh et al. 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12443603/)
- [Datasets for channel or day studies] Hyser: 20 subjects × 2 days, 256-channel HD-sEMG, 34 gestures, plus finger-force sub-datasets ([Jiang et al. 2021, IEEE TNSRE 29:1035–1046](https://doi.org/10.1109/TNSRE.2021.3082551)). CapgMyo: 8×16 array, 1 kHz, 23 participants ([Du et al. 2017, Sensors 17(3):458](https://doi.org/10.3390/s17030458)). GRABMyo: forearm + wrist, 3 days ([Pradhan et al. 2022](https://doi.org/10.1038/s41597-022-01836-y)).

#### Channel-selection methods
- [Discrete] Wrapper and ranking methods used in EMG include sequential forward selection (SFS) and the Fisher–Markov selector (FMS). Both depend on the chosen features and classifier. A new method, multi-class common spatial patterns (MCCSP), is independent of features and classifier. On HD-EMG from 12 patients with mild traumatic brain injury, it classified better than SFS and FMS, across two electrode configurations, two feature sets and two classifiers, and produced a fixed channel combination. — [Geng, Zhang, Zhang & Li 2014, BioMedical Engineering OnLine 13:102](https://doi.org/10.1186/1475-925X-13-102)
- [Discrete] SFS-style electrode selection was used in Huang 2008 and Li 2010, both cited above. Phinyomark 2018 used SFS at the *feature* level.
- [EEG, differentiable] Strypsteen & Bertrand 2021:
  - Method: a concrete selector layer (Gumbel-softmax relaxation) learns channel selection jointly with the network weights by backpropagation.
  - A regularizer prevents the layer from selecting the same channel twice, which was "often observed".
  - Tested on motor-execution EEG and auditory attention decoding, it performed "at least as well as (and often better than)" the task-specific baselines (mutual information; greedy forward selection).
  - Source: [Strypsteen & Bertrand 2021, J. Neural Eng., doi:10.1088/1741-2552/ac115d](https://doi.org/10.1088/1741-2552/ac115d) ([arXiv:2102.09050](https://arxiv.org/abs/2102.09050))
  - A later stereo-EEG (SEEG) paper notes that the number of selected channels must be fixed in advance for Gumbel selection (search summary).
- [General ML] Concrete autoencoders: a "concrete selector layer" built on Concrete random variables (continuous relaxations of one-hot vectors) is trained end to end and replaced by a discrete argmax selection at test time. — [Balın, Abid & Zou 2019, ICML (dblp: conf/icml/BalinAZ19; the arXiv version lists Abid first), arXiv:1901.09346](https://arxiv.org/abs/1901.09346)
- [Discrete, HD-sEMG, ICASSP 2024] Training on "collections of input channel subsets", plus augmenting with data from different electrode locations, "increases robustness against electrode shift" and gives "significantly higher intersession performance". This is random rather than learned subset selection; the abstract has no numbers. — [Pereira, Chalatsis, Hodossy & Farina 2024, arXiv:2401.02773](https://arxiv.org/abs/2401.02773)
- [Discrete, HD-sEMG] Channel-dropout robustness: Tyacke et al. 2023 (preprint), 19 subjects, 2×64-electrode grids, 2048 Hz, 65 gestures; dropped channels are zeroed for the whole recording.

  | Model | Clean accuracy (no augmentation) | 10% channels dropped | 25% channels dropped | With combined dropout augmentation (0 / 10 / 25% dropped) |
  |---|---|---|---|---|
  | 3D CNN | 0.794 | 0.423 | 0.204 | 0.747 / 0.732 / 0.698 |
  | CapsNet | 0.876 | 0.498 | 0.188 | 0.869 / 0.856 / 0.830 |

  — [Tyacke, Gupta, Patel, Katoch & Atashzar 2023, arXiv:2309.11086](https://arxiv.org/abs/2309.11086)
- [Discrete, HD-sEMG, preprint] Masked-autoencoder pre-training with random channel masking (random block, temporal, sensor-wise and multi-scale masks) to mitigate electrode shift. The abstract gives no numbers. — [Laamerad, Shabanpour, Islam & Mohammadi 2024, arXiv:2410.17261](https://arxiv.org/abs/2410.17261)
- **UNVERIFIED** (search summaries only): attention-based selection in sEMG.
  - PCS-EMGNet (Applied Sciences 2024) uses "channel selection units" with partial convolution ([doi:10.3390/app14083389](https://doi.org/10.3390/app14083389)).
  - A channel-attention method reportedly achieved 95.83% with 4 channels for 8 hand movements, about the same as 6 channels ([Intelligence & Robotics 2025](https://www.oaepublish.com/articles/ir.2025.15)).

### Inferences
- **16/8/4/2 electrodes per band.** Keystroke decoding is many-class and fine-grained, so expect behaviour closer to the "halving costs 3–14 points" evidence (Pizzolato 2017; Zhang 2023) than to the "6 optimal electrodes ≈ full grid" prosthetics results.
  - Compare *evenly spaced* subsets with *selected* subsets: Daley 2012 found the two differ significantly in healthy subjects.
  - Retrain for each configuration, or train with channel dropout. Zeroing channels at test time in a model trained on all 16 can be catastrophic (Tyacke 2023: 0.876 → 0.498 with 10% of channels dropped).
- **Interaction with the rotation-invariant MLP (inference).**
  - Assumption: emg2qwerty bands share the sEMG-RD geometry, with 10.6–15 mm spacing.
  - Keeping every other electrode makes the spacing about 21–30 mm; keeping every fourth makes it about 42–60 mm. Both are well above the ~5–10 mm spatial bandwidth, so the array spatially aliases.
  - A ±1-index "rotation" in a subsampled array then equals a ±2 or ±4 physical-slot shift. The rotation offsets should be reconsidered for reduced arrays, or reported as a confound.
  - Under perpendicular shift, *denser* arrays can do worse (He 2019). So the 16-electrode configuration is not automatically the most robust across sessions.
- **Learnable electrode gating.**
  - Option 1: a concrete or Gumbel selector with fixed K, temperature annealing and a duplicate penalty (Strypsteen & Bertrand 2021; Balın, Abid & Zou 2019).
  - Option 2: L1 or group-lasso gates on per-electrode input gains. I found no sEMG evidence for this.
  - Baselines: evenly spaced subsets, and greedy forward selection by validation CER (costly, since each step retrains).
  - Report selection stability across seeds and across sessions.
  - Caveat (inference): the band is re-donned with arbitrary rotation, so an electrode *index* is not tied to a fixed anatomical site across sessions. Per-index selections may not transfer. Rotation-consistent selections (for example, every k-th electrode with a learned phase) may be more meaningful.
- **One hand only.** I found no direct evidence. Characters typed by the unobserved hand can only be decoded from indirect cues, so expect a large, asymmetric CER increase concentrated on that hand's keys. Report per-hand character error.

### Gaps
- I found no peer-reviewed application of Gumbel or concrete selectors, or group-lasso gates, to sEMG electrode selection. Attention-based sEMG selection results were seen only in search summaries.
- I found no study of electrode count or one-hand ablations for continuous or sequence decoding (keystrokes, handwriting).
- Huang 2008 was found in Europe PMC; Daley 2012 and Merletti & Muceli 2019 only as abstracts. Effect sizes for intermediate electrode counts (accuracy-vs-count curves) were not extracted from full texts.

## 3. Cross-session variability: causes, size of the drop, and mitigations

### Takeaway
Single-session models typically lose about 10–30 points (or double their error) across days or re-donnings:
- 27% lower cross-acquisition accuracy (NinaPro DB6);
- 9% within-day vs. 22% between-day error (7-day study);
- 90% intra-session vs. 59% inter-session on CSL-HDEMG.

Main causes are electrode shift, behavioural or learning changes, and contact or impedance changes; electrode shift perpendicular to the muscle fibres, i.e. circumferential rotation for a wristband, is the most damaging. Fatigue matters least. Mitigations with evidence: training on many sessions or days; shift or rotation augmentation and invariant architectures; test-time batch-norm adaptation (AdaBN); seconds-scale recalibration or fine-tuning; and large multi-user pre-training.

### Cited Findings
#### Size of the drop
- [Discrete] NinaPro DB6: 10 subjects, 7 grasps × 12 repetitions, twice a day for 5 days; MAV+WL features with a random forest. Training and testing on different acquisitions was "on average 27.03% lower" than on the same acquisition, with large inter-subject variability. — [Palermo et al. 2017, IEEE ICORR, doi:10.1109/ICORR.2017.8009405](https://doi.org/10.1109/ICORR.2017.8009405)
- [Discrete] 10 able-bodied subjects and 6 transradial amputees over 7 days:
  - ANN classification error was 9.12±7.38% within a day vs. 21.88±4.14% between days (leave-one-day-out, surface EMG).
  - Performance on the last day was better than on the first.
  - "training ANN on multiple days might allow capturing time-dependent variability".
  - Source: [Waris et al. 2019, IEEE JBHI 23(4):1526–1534](https://doi.org/10.1109/JBHI.2018.2864335)
- [Discrete, HD] Inter-session results from Du et al. 2017:
  - CSL-HDEMG (Amma et al., CHI 2015; 192 electrodes, 2048 Hz, 27 gestures): 90.4% intra-session vs. 58.9% inter-session with majority voting. Amma's GMM-based shift calibration raised inter-session accuracy to 75.4%.
  - Du's ConvNet: 62.7% inter-session, and 82.3% with AdaBN (unsupervised adaptation of batch-norm statistics on unlabeled new-session data). AdaBN accuracy "peaks after observing approximately 5% of the calibration data", about 10 s.
  - CapgMyo DB-b: 98.6% intra-session vs. 47.9% inter-session, 63.3% with adaptation.
  - Source: [Du, Jin, Wei, Hu & Geng 2017, Sensors 17(3):458](https://doi.org/10.3390/s17030458)
- [Discrete] Data recorded over 21 days: "the classification accuracy of initially trained pattern matching algorithms might degrade on subsequent data". — [Kaufmann, Englehart & Platzner 2010, IEEE EMBC, doi:10.1109/IEMBS.2010.5627288](https://doi.org/10.1109/IEMBS.2010.5627288)
- [Discrete] Over 11 days, error when training on one day and testing on the next "decreased exponentially but plateaued after four days for able-bodied subjects and six to nine days for amputees". This reflects user adaptation. — [He, Zhang, Jiang, Sheng, Farina & Zhu 2015, J. Neural Eng. 12(4):046005](https://doi.org/10.1088/1741-2560/12/4/046005)
- [Discrete] Myo armband, 7 subjects, 15 days × 2 sessions: a CNN on raw EMG beat LDA and SSAE-r within session, between sessions, between days and leave-one-day-out (p<0.001). — [Zia ur Rehman et al. 2018, Sensors 18(8):2497](https://doi.org/10.3390/s18082497)
- [Discrete] **Partially verified** (abstract as summarized by search): armband sEMG is adequate for short-term but not long-term use with conventional algorithms, because "Sensor placement shifts cause significant reduction in recognition accuracy". Tested on 22 forearm motions; adaptation is needed. — [Kanoga, Kanemura & Asoh 2020, Biomed. Signal Process. Control (dblp record)](https://dblp.uni-trier.de/rec/journals/bspc/KanogaKA20.html)
- [Discrete] Côté-Allard 14-day use case: average first-session accuracy 95.42%. Accuracy degraded over 14 days without feedback, while users given real-time feedback were "seemingly able to counteract this degradation". — [Côté-Allard et al. 2019](https://doi.org/10.1109/TNSRE.2019.2896269) ([ar5iv](https://ar5iv.labs.arxiv.org/html/1801.07756))
- [Discrete/Sequence, wrist] Meta: "pronounced variability in the sEMG for the same action across different participants and band donnings". sEMG activations "became progressively more distinct across different band placements and individuals". In data collection, participants "remove and slightly reposition the sEMG wristband" between sessions to enable generalization across positions. — [Kaifosh et al. 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12443603/)
- [Continuous, wrist] emg2pose: held-out-user test sets "constitute new device placements". For the vemg2pose model, regression error rose from 12.2° (unseen user) to 15.8° (unseen user and stage), and tracking error from 7.7° to 11.0°. — [Salter et al. 2024](https://arxiv.org/abs/2412.02725)
- [Sequence, emg2qwerty, preprint] Initializing the decoder's recurrent state from another session of the same user gave 26.07 CER, vs. 25.24 from a cold start and 28.90 from another user's session. Resetting only the causal normaliser every 4 s added +5.19 CER, and every 32 s +1.00. This suggests running normalization statistics matter. — [Durgam, Siddiqui, Shah & Fu 2026, "Typing Matters", arXiv:2611.18464](https://arxiv.org/abs/2611.18464)

#### Causes
- [Discrete] Electrode shift:
  - Displacements "adversely affect classification accuracy". Training at plausible displaced positions mitigates the effect, and TD+AR features are least affected (findings as summarized by search; abstract numbers not retrieved). — [Hargrove, Englehart & Hudgins 2008, Biomed. Signal Process. Control 3(2):175–180](https://doi.org/10.1016/j.bspc.2007.11.005)
  - Perpendicular shifts are much worse than parallel ones ([Young et al. 2011](https://doi.org/10.1109/TBME.2011.2159216)). Density interacts with 10 mm shifts ([He et al. 2019](https://doi.org/10.1109/JBHI.2018.2805760)).
- [Discrete] Tkach et al. tested three disturbances: electrode location shift, varied effort, and fatigue.
  - Electrode shift and varied effort "significantly reduced the classification accuracy for most of the features"; fatigue had "the smallest effect".
  - AR and cepstral coefficients were the most robust TD features. The most stable 4-feature set was at least 16.0 points better than the least stable.
  - Source: [Tkach, Huang & Kuiken 2010, J. NeuroEng. Rehabil. 7:21](https://doi.org/10.1186/1743-0003-7-21)
- [Signal] Sweat "dampens the amplitude of the EMG signal in a predictable way", by about 2–3% per 0.02 mm sweat layer, while mean frequency "was not influenced". — [Abdoli-Eramaki, Damecour, Christenson & Stevenson 2012, J. Electromyogr. Kinesiol. 22(6):908–913](https://doi.org/10.1016/j.jelekin.2012.04.009)
- [Discrete] Ameri et al. list skin impedance variation and learning effects as confounds alongside electrode shift. — [Ameri, Akhaee, Scheme & Englehart 2020, IEEE TNSRE 28(2):370–379](https://doi.org/10.1109/TNSRE.2019.2962189)
- [Discrete] Movement speed: compared with default speeds, slow gestures degraded accuracy by 8.4% (d=0.84) and 10.8% (d=1.12). — [Eddy et al. 2024](https://doi.org/10.3389/fbioe.2024.1463377)
- [Review] Overview of confounds and best practices in EMG pattern recognition: [Scheme & Englehart 2011, J. Rehabil. Res. Dev. 48(6):643–659](https://doi.org/10.1682/JRRD.2010.09.0177)

#### Mitigations
- [Discrete, HD] Shift augmentation:
  - Randomly shifting HD images by one pixel raised inter-session accuracy from 62.7% to 68.3% without adaptation, and from 82.3% to 85.0% with AdaBN ([Du et al. 2017](https://doi.org/10.3390/s17030458)).
  - Simulated-shift augmentation plus a dilated CNN on a 10×10 grid (10 subjects, 6 tasks) reached a mean 95.34% under actual shifts, outperforming common methods ([Wu, Zhang, Wang, Chen & Chen 2020, IEEE TNSRE 28(12):2637–2646](https://doi.org/10.1109/TNSRE.2020.3030931)).
- [Discrete] Shift-robust features:
  - Variogram spatial features ([Stango et al. 2015](https://doi.org/10.1109/TNSRE.2014.2366752)).
  - Common spatial patterns (CSP) features "significantly improved the robustness against electrode shift" (abstract via search summary) ([Pan, Zhang, Jiang, Sheng & Zhu 2015, J. NeuroEng. Rehabil. 12:110](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4668610/)).
- [Sequence/Continuous, wrist] Meta's "rotational-invariance module" applies a fully connected layer to channels "discretely rotated by +1, 0 and −1 channels" and averages the outputs. — [Kaifosh et al. 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12443603/)
- [Discrete] Recalibration and transfer:
  - After a shift of about 2.5 cm in 13 subjects, fine-tuning a pretrained CNN with "a few seconds for each class" beat training from scratch, an SVM, and LDA/QDA adaptation ([Ameri et al. 2020](https://doi.org/10.1109/TNSRE.2019.2962189)).
  - A self-recalibrating spectrogram CNN gained about 10.18 points (intact subjects, 50 movements) and about 2.99 points (amputees, 10 movements), averaged over 5 sessions ([Zhai, Jelfs, Chan & Tin 2017, Front. Neurosci. 11:379](https://doi.org/10.3389/fnins.2017.00379)).
- [Discrete] Large cross-user models (306 training users) "can effectively generalize to new datasets and mitigate the impact of common confounding factors", including cross-day use and limb position. — [Eddy et al. 2024](https://doi.org/10.3389/fbioe.2024.1463377)

### Inferences
- emg2qwerty's 16 single-subject sessions are separate donnings across several days. Training on more sessions therefore mainly adds *placement diversity*, consistent with the multi-day training benefit (Waris 2019) and the shift-augmentation gains (Du 2017).
- If the bands share sEMG-RD geometry, the ±1-electrode band-rotation augmentation emulates a circumferential shift of about 10.6–15 mm. That is perpendicular to the forearm muscle fibres, the most damaging shift direction (Young 2011; He 2019 tested 10 mm). Expect rotation augmentation or invariance to matter most in cross-session evaluation and less within a session.
- Sub-electrode or fractional rotations (for example 5 mm) and proximo-distal shifts are not covered by integer rotation. Interpolating between neighbouring channels is an untested idea worth trying.
- Cheap mitigations to add as ablations:
  - per-session, per-channel normalization of log-spectrograms. Sweat and contact changes mostly scale amplitude (Abdoli-Eramaki 2012), which appears as an additive offset in the log domain.
  - test-time adaptation of batch-norm statistics (AdaBN) on unlabeled test-session data (Du 2017).
  - short supervised fine-tuning on the first minutes of a held-out session (Ameri 2020).
- Evaluate on held-out *sessions*, not random windows within sessions. The within- vs. between-session gap is typically 2× in error.

### Gaps
- I found no study quantifying cross-session degradation for *continuous keystroke* decoding on the same user. The closest are the Nature 2025 qualitative band-placement analyses and emg2pose's user/placement generalization.
- Kanoga 2020 and Hargrove 2008 were seen only through search or citation summaries; their effect sizes were not retrieved.
- Côté-Allard et al. 2020 ("Unsupervised Domain Adversarial Self-Calibration…", IEEE Access) could not be retrieved because of API rate limits.

## 4. Data augmentation for sEMG: what helps, what hurts

### Takeaway
sEMG augmentation results are mixed and depend on the task. Most evidence is for **[Discrete]** classification.

| Effect | Augmentations |
|---|---|
| Reliable gain | overlapping or sliding windows |
| Gain of about 1–2 points over a strong baseline | magnitude warping, wavelet decomposition |
| Clear gain for HD grids under shift | spatial or electrode-shift augmentation (+2.7 to +5.6 points) |
| Essential for missing-channel robustness, at a small cost in clean accuracy | channel dropout |
| No benefit or harm | Gaussian noise; simulated electrode displacement and fatigue (Myo, 7 gestures); synthetic sEMG models; in generic time-series work, sign-flip "rotation", permutation and time warping |

For **[Sequence]** sEMG, Meta uses SpecAugment and rotation invariance, but I found no published per-component ablation.

### Cited Findings
- [Discrete] Tsinganos et al. 2020:
  - Data: NinaPro DB1 (10 channels, 27 subjects, 52+1 gestures, 100 Hz RMS) and putEMG (3×8 channels, 44 subjects, 7+1 gestures, subsampled to 100 Hz). Model: CNN (AtzoriNet*).
  - Baselines on NinaPro: non-overlapping windows 0.6305; overlapping windows 0.7273.
  - Magnitude warping was best at 0.7443, about +1.7 points over the overlapping baseline. The headline "up to 16%" gain is measured against the non-overlapping baseline: over 11 points on NinaPro and over 16 points on putEMG.
  - A synthetic-sEMG-model augmentation (SS1) *reduced* accuracy, from 0.6937 at augmentation ratio R=1 to 0.5786 at R=9.
  - On the state-of-the-art WeiNet (baseline 0.8480), magnitude warping gave +1 point, while wavelet decomposition "performed worse than the baseline".
  - Accuracy "never decreases significantly except in one case".
  - Source: [Tsinganos, Cornelis, Cornelis, Jansen & Skodras 2020, Sensors 20(17):4892](https://doi.org/10.3390/s20174892)
- [Discrete] Côté-Allard et al. 2019, Appendix A (Myo, 19 participants, spectrogram ConvNet, baseline 95.62%):

  | Augmentation | Accuracy | Effect |
  |---|---|---|
  | Gaussian noise | 93.33% | lower, not significant |
  | Simulated muscle fatigue | 95.75% | no significant change |
  | Electrode displacement | 95.80% | no significant change |
  | Sliding window | 96.14% | significant, p=0.0054 |
  | All combined | 95.37% | no significant change |

  Only sliding windows were kept. — [Côté-Allard et al. 2019](https://doi.org/10.1109/TNSRE.2019.2896269) ([ar5iv full text](https://ar5iv.labs.arxiv.org/html/1801.07756))
- [Discrete] Tsinganos' literature review adds:
  - Gaussian noise (Atzori 2016; Geng 2016) and HD electrode shift (Du 2017) "have provided limited gains".
  - Circular rotation of the eight Myo electrodes was a *successful* augmentation for EMG-based user authentication (EmgAuth, Fan et al., PerCom 2020).
  - GANs and style transfer have been used to simulate Parkinsonian EMG (Zanini & Colombini 2020).
  - Source: [Tsinganos et al. 2020](https://doi.org/10.3390/s20174892); see also [Zanini & Colombini 2020, Sensors 20(9):2605](https://doi.org/10.3390/s20092605)
- [Discrete, HD] Spatial-shift augmentation: +5.6 points inter-session without adaptation and +2.7 with adaptation ([Du et al. 2017](https://doi.org/10.3390/s17030458)); 95.34% under actual shifts ([Wu et al. 2020](https://doi.org/10.1109/TNSRE.2020.3030931)); channel-subset and location augmentation ([Pereira et al. 2024](https://arxiv.org/abs/2401.02773)).
- [Discrete, HD] Channel-dropout augmentation (zeroing channels):
  - Without it, accuracy collapsed when channels were missing: CapsNet 0.876 → 0.498 at 10% dropped and 0.188 at 25%.
  - With combined-rate dropout training: 0.869 / 0.856 / 0.830 at 0 / 10 / 25% dropped. For the 3D CNN, clean accuracy fell from 0.794 to 0.747.
  - Training at a 50% dropout rate alone was a cheaper compromise.
  - Source: [Tyacke et al. 2023](https://arxiv.org/abs/2309.11086)
- [Sequence, wrist] For sEMG handwriting with CTC, Meta "used the ASR technique of SpecAugment, which applies time- and frequency-aligned masks to these spectral features during training". The paper reports no SpecAugment ablation. — [Kaifosh et al. 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12443603/); original method: [Park et al. 2019, "SpecAugment", Interspeech, arXiv:1904.08779](https://arxiv.org/abs/1904.08779)
- [Sequence, emg2qwerty, preprint] A strong 2026 emg2qwerty recipe uses:
  - zeroing 55% of feature columns in two-thirds of minibatches;
  - band rotation;
  - alignment jitter up to 60 ms;
  - SpecAugment with 3 time masks and 2 frequency masks.

  It reports no with/without ablation. — [Durgam et al. 2026, arXiv:2611.18464](https://arxiv.org/abs/2611.18464)
- [Discrete, wearable accelerometer] "Appropriate augmentation improves the classification performance from 77.54% to 86.88%". Methods included jittering, scaling, rotation, permutation, time warping and magnitude warping. — [Um et al. 2017, ICMI, arXiv:1706.00527](https://arxiv.org/abs/1706.00527)
- [Generic time series] Iwana & Uchida 2021 evaluated 12 augmentation methods on 128 UCR datasets with 6 network types.
  - Window warping is recommended as "a general, easy-to-use, and effective method".
  - Sign-flip "rotation" lowered accuracy for every model (e.g., ResNet about −3.4, LSTM about −3.8, BLSTM about −4.8 points). Permutation and time warping significantly hurt several models.
  - "LSTM-FCN does not respond well to data augmentation", while VGG often benefited.
  - Gains were larger for smaller training sets.
  - Caveat: the point changes were derived from average accuracies in the arXiv version; check them against the PLoS ONE tables.
  - Source: [Iwana & Uchida 2021, PLoS ONE 16(7):e0254841](https://doi.org/10.1371/journal.pone.0254841) ([arXiv version](https://ar5iv.labs.arxiv.org/html/2007.15951))
- [Discrete] Hargrove 2008's remedy, recording training data at plausible displaced electrode positions, is a physical form of shift augmentation. Young et al. call it inconvenient because electrodes must be moved during training. — [Hargrove et al. 2008](https://doi.org/10.1016/j.bspc.2007.11.005); characterization from search summary of [Young et al. 2011](https://doi.org/10.1109/TBME.2011.2159216)

### Inferences
- For CTC keystroke decoding, random cropping of long windows plays the role of the "sliding window" augmentation that reliably helps in classification.
  - SpecAugment and inter-band temporal jitter come from ASR practice and are reasonable defaults.
  - Time masks should be shorter than a typical keystroke burst, or they will delete label-bearing events.
- Expect augmentation gains to be largest in the 1–2-session regime and to shrink with 16 sessions. Côté-Allard's transfer-learning gains shrink with data, and Iwana found larger gains for small training sets. Run augmentation ablations at more than one data size.
- Plain Gaussian noise on raw EMG is unlikely to help (Côté-Allard 2019; Tsinganos' review).
- **Amplitude scaling** is physically motivated by sweat, contact and impedance, which mainly change amplitude. A per-channel random gain on raw EMG becomes a per-channel additive offset on the log-spectrogram. If the model already normalizes per channel, the effect may vanish; test it.
- **Channel dropout** doubles as robustness training for missing contacts and as a way to train one model usable across electrode subsets. Expect a small clean-accuracy cost.
- **Mixup** has no sEMG evidence I could find and is ill-defined for CTC label sequences. Low priority.

### Gaps
- I found no published sEMG paper with ablations of SpecAugment, band rotation or temporal jitter for sequence or CTC decoding. emg2qwerty's own ablations may be covered in the other researchers' notes.
- I found no peer-reviewed evidence on mixup for sEMG.
- GAN or diffusion synthetic-sEMG augmentation for decoding was not quantified here; one 2026 flow-matching preprint only mentions such prior work.

## 5. Training-data efficiency: learning curves, days vs. hours, transfer and few-shot calibration

### Takeaway
Within-user accuracy rises steeply over the first few repetitions or sessions and then saturates. Data from *more days or sessions* improves cross-session robustness more than extra data from one day, and between-day error plateaus after about 4 days of practice. Cross-user pre-training plus fine-tuning gives the largest gains in the lowest-data regime. At scale, Meta reports power-law scaling with the number of participants. For a 25-participant handwriting model, 20 minutes of a user's own data was worth about 14,000 minutes of extra generic data; that advantage shrinks as generic data grows.

### Cited Findings
- [Discrete] Côté-Allard et al. 2019, learning curves (accuracy without → with transfer learning, TL):

  | Dataset | Training data | Raw ConvNet | Spectrogram ConvNet | CWT ConvNet |
  |---|---|---|---|---|
  | Myo, 7 gestures, 17 participants | 1 cycle | 89.04 → 92.46% | 88.51 → 93.93% | 89.02 → 94.69% |
  | Myo, 7 gestures, 17 participants | 4 cycles | 97.08 → 97.39% | 97.14 → 97.85% | 97.95 → 98.31% |
  | NinaPro DB5, 18 gestures, 10 participants | 1 repetition | 46.06 → 49.41% | 45.59 → 47.39% | 42.47 → 48.33% |
  | NinaPro DB5, 18 gestures, 10 participants | 4 repetitions | 66.32 → 68.98% | 63.60 → 65.10% | 61.89 → 65.57% |

  Transfer learning (pre-training on 19 other users) improved all networks significantly. Gains were largest with the least data: +3.4 to +5.7 points at 1 cycle vs. +0.3 to +0.7 at 4 cycles on the Myo dataset. — [Côté-Allard et al. 2019](https://doi.org/10.1109/TNSRE.2019.2896269) ([ar5iv](https://ar5iv.labs.arxiv.org/html/1801.07756))
- [Discrete] Day-to-day error plateaued after about 4 days (able-bodied subjects) or 6–9 days (amputees) ([He et al. 2015](https://doi.org/10.1088/1741-2560/12/4/046005)). Waris 2019 suggests training on multiple days reduces the need for recalibration ([Waris et al. 2019](https://doi.org/10.1109/JBHI.2018.2864335)). Earlier acquisitions "can be used to train the classification algorithms" ([Palermo et al. 2017](https://doi.org/10.1109/ICORR.2017.8009405)).
- [Discrete] EMG-EPN612 (612 users, Myo at 200 Hz, 6 gestures), Eddy et al. 2024:
  - A zero-shot cross-user model reached 93.0% on 306 unseen users.
  - Cross-user accuracy "first surpassed 90% at 150 subjects (with 30 repetitions per gesture)", and 92% at 250 subjects (67.5 h), "nearly double the amount of data for a 2% improvement". The curve had not plateaued.
  - Transfer learning lifted the worst ("outlier") users by about 16 points, and beat user-dependent models at equal end-user burden (about 97% vs. 95% with 10 repetitions).
  - Source: [Eddy et al. 2024](https://doi.org/10.3389/fbioe.2024.1463377)
- [Sequence, wrist handwriting with CTC] Meta, Nature 2025:
  - Offline performance follows "a power law both as a function of parameters and data quantity".
  - Fine-tuning on 20 min of a user's data improved median performance by 16%, even for generic models trained on 6,400 participants.
  - For the 25-participant (1,900 min) model, "personalization with 20 min of data from the target participant was equivalent to training a generic model with 14,000 min of additional data from other participants" (7×). For the 200-participant model the equivalent was only about 1 min.
  - Personalizing on one user and testing on another usually *hurt*: it helped only 7% of pairs, with an average relative decrease of 8.86%.
  - Early stopping mitigates regressions for users who already do well.
  - Source: [Kaifosh et al. 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12443603/)
- [Continuous, wrist] emg2pose: tracking error falls as the number of training users or stages grows (figure only, no values in text). Training set: 158 users, 250.9 h. — [Salter et al. 2024](https://arxiv.org/abs/2412.02725)
- [Discrete] Few-shot learning, FS-HGR, 5-way 5-shot:
  - NinaPro DB2: 85.94% on new repetitions, 81.29% on new subjects, 73.36% on new gestures.
  - NinaPro DB5: 64.65% on new subjects.
  - Source: [Rahimian et al. 2021, IEEE TNSRE 29:1004–1015](https://doi.org/10.1109/TNSRE.2021.3077413)
- [Discrete] Calibration budgets: "a few seconds for each class" for transfer-learning recalibration after a shift ([Ameri et al. 2020](https://doi.org/10.1109/TNSRE.2019.2962189)); about 10 s of unlabeled data for AdaBN ([Du et al. 2017](https://doi.org/10.3390/s17030458)).
- [Discrete] With about 50 movements in 67 intact subjects and 11 amputees, simple CNNs matched the *average* classical method but not the best ones. — [Atzori, Cognolato & Müller 2016, Front. Neurorobot. 10:9](https://doi.org/10.3389/fnbot.2016.00009)

### Inferences
- **1/2/4/8/16-session ablation.**
  - Expect roughly power-law improvement. Plot CER against log(sessions), fit CER ≈ a·N^(−b) + c, and keep the test sessions fixed.
  - Average over several random session subsets. *Which* days are included matters, since day-to-day user adaptation plateaus around day 4 (He 2015).
  - Add a "hours-matched" control, for example 8 sessions × half duration vs. 4 full sessions. This separates the effect of placement diversity from sheer data quantity.
- Augmentation and transfer gains should be largest at 1–2 sessions (Côté-Allard 2019). An optional comparison is fine-tuning the public emg2qwerty generic checkpoint vs. training from scratch. Meta's evidence predicts a large benefit at low personal-data budgets.

### Gaps
- I found no published learning curve against the number of *sessions* for a single user in continuous or sequence sEMG decoding. Meta's curves are over participants and over minutes of personalization data.
- emg2qwerty's own scaling and personalization results are left to the emg2qwerty-focused notes.

## 6. Input representations: hand-crafted TD features vs. spectrograms/STFT vs. wavelets vs. raw waveform with learned filterbanks

### Takeaway
Spectral, wavelet and raw-waveform CNN inputs usually land within a few points of each other. Which one wins varies by dataset: continuous wavelet transform (CWT) inputs did best on Myo 7-gesture data, raw inputs did best on NinaPro DB5. Classic time-domain (TD) features (MAV, RMS, WL, ZC, SSC) stay competitive for easy, low-channel tasks; learned representations win on harder tasks and benefit more from cross-user data. At low sampling rates, frequency-shape and time-series-model features degrade most and amplitude features least. In Meta's wrist work, multivariate cross-spectral (MPF) features beat RMS features, and learned raw filters converge to MUAP-like bases. A 2026 preprint finds compact learned codec tokens beat the log-spectrogram on emg2qwerty.

### Cited Findings
- [Discrete] Classic TD feature set (mean absolute value, zero crossings, slope sign changes, waveform length). — [Hudgins, Parker & Scott 1993, IEEE TBME 40(1):82–94](https://doi.org/10.1109/10.204774) (foundational, before 2008; not re-read here)
- [Discrete] Feature groups (amplitude/power, nonlinear complexity and frequency, time-series modelling, unique) and how each behaves at 200 vs. 1000 Hz: see Section 1. — [Phinyomark et al. 2018](https://doi.org/10.3390/s18051615)
- [Discrete] Raw vs. spectrogram vs. CWT ConvNets against classical baselines (Côté-Allard et al. 2019):
  - Myo, 7 gestures, 4 cycles, no transfer learning: raw 97.08%, spectrogram 97.14%, CWT 97.95%; classical LDA 97.61% (TD) and 98.14% (enhanced TD).
  - NinaPro DB5, 18 gestures, 4 repetitions: raw 66.32%, spectrogram 63.60%, CWT 61.89%; best classical 62.30% (SampEn pipeline, RF) and 59.91% (TD, RF).
  - With transfer learning, CWT reached 98.31% on Myo and raw reached 68.98% on NinaPro.
  - Source: [Côté-Allard et al. 2019](https://doi.org/10.1109/TNSRE.2019.2896269) ([ar5iv](https://ar5iv.labs.arxiv.org/html/1801.07756))
- [Discrete] Multi-view CNNs fusing classical feature sets beat single-view methods on 11 sparse multichannel sEMG databases. — [Wei, Dai, Wong, Hu, Kankanhalli & Geng 2019, IEEE TBME 66(10):2964–2973](https://doi.org/10.1109/TBME.2019.2899222)
- [Discrete, HD] "Instantaneous" HD-sEMG images without windowed features: 89.3% from a single frame and 99.0% with 40-frame majority voting at 1 kHz (8 gestures). — [Geng et al. 2016, Scientific Reports 6:36571](https://doi.org/10.1038/srep36571)
- [Discrete, multi-day] A CNN on raw Myo EMG beat LDA with handcrafted features across days. — [Zia ur Rehman et al. 2018](https://doi.org/10.3390/s18082497)
- [Discrete] Under disturbances (electrode shift, effort, fatigue), AR and cepstral coefficients were the most stable TD features ([Tkach et al. 2010](https://doi.org/10.1186/1743-0003-7-21)). The same features are the most damaged by downsampling to 200 Hz ([Phinyomark et al. 2018](https://doi.org/10.3390/s18051615)).
- [Discrete] Spectral-image CNN 95.9% vs. time-domain image CNN 93.9% (16 channels). Feature-enhanced spectral images added at least 3 points over conventional spectral images. — [Zhang et al. 2023](https://doi.org/10.3390/s23104940)
- [Discrete] Spectrogram-input CNNs support self-recalibration across sessions. — [Zhai et al. 2017](https://doi.org/10.3389/fnins.2017.00379)
- [Continuous, wrist] "Multivariate power frequency features improve wrist decoder performance over root mean square power features" (p<10⁻⁴, n=22 held-out participants, 4.4M-parameter models; values shown only in a figure). — [Kaifosh et al. 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12443603/)
- [Discrete, wrist] Meta's discrete-gesture model uses a learned 1-D convolution on 2 kHz sEMG (16 channels × 21 timesteps, i.e. about 10 ms filters). The learned filters resemble MUAPs in temporal frequency content and spatial envelope. — [Kaifosh et al. 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12443603/)
- [Continuous, wrist] emg2pose models:
  - vemg2pose: a causal strided convolutional featurizer (time-depth-separable convolutions) maps 2 kHz raw sEMG to 50 Hz features, followed by an LSTM. It had the lowest errors of the three baselines.
  - SensingDynamics: additionally takes a 20 Hz low-pass-filtered sEMG input.
  - Source: [Salter et al. 2024](https://arxiv.org/abs/2412.02725)
- [Sequence, emg2qwerty, preprint] MyoCodec (Table 3, CER %):

  | Representation | Frame rate | Bits per channel | Greedy CER, seen / unseen users | Beam + LM CER, seen / unseen users |
  |---|---|---|---|---|
  | Log-spectrogram | 125 Hz | ≤132k (float32) | 24.02 / 52.98 | 16.86 / 48.57 |
  | MyoCodec tokens | 50 Hz | 2.4k/s | 18.43 / 50.47 | 12.74 / 45.77 |
  | BioCodec | 27.8 Hz | — | 18.52 / 51.87 | — |
  | TinyMyo | 100 Hz | — | 21.16 / 50.02 | — |

  The representations differ in rate, bitrate and pre-training, so this does *not* isolate the effect of sampling rate. — [Lee, Avramidis, Lee, Feng, Dehak & Narayanan 2026, "MyoCodec", arXiv:2609.36687](https://arxiv.org/abs/2609.36687)

### Inferences
- emg2qwerty's log-spectrogram (n_fft 64 at 2 kHz, so 33 bins of 31.25 Hz up to 1 kHz) is a per-channel analogue of Meta's MPF features, without cross-channel terms. Representation ablations worth adding:
  - (a) an RMS/MAV envelope baseline, to measure how much the model relies on spectral shape rather than amplitude;
  - (b) cross-channel covariance or cross-spectral features, Meta-style, binned coarsely;
  - (c) a learned raw-waveform front-end, as in emg2pose and Meta's discrete-gesture model.
- These interact with the sampling-rate ablation. Spectral representations lose bins as the sampling rate drops, while amplitude features degrade least (Phinyomark 2018). The gap between the envelope baseline and the spectrogram model at each rate shows how much high-frequency spectral shape matters for keystrokes.
- Evidence that representation choice matters by only a few points in classification suggests that, for a course project, input-representation changes are probably lower-yield than augmentation and normalization for cross-session robustness. This is an inference.

### Gaps
- I found no controlled comparison of raw-waveform vs. spectrogram vs. wavelet inputs for *sequence or CTC* sEMG decoding with model size held constant.
- I found no sEMG study using SincNet-style or parametric learned filterbanks. A targeted search was not run, for lack of time.
- The Nature 2025 MPF-vs-RMS effect size is shown only in a figure, so the exact numbers were not extracted.
