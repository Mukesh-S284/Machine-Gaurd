# MachineGuard AI: An End-to-End, Security-Hardened Platform for Real-Time Industrial Acoustic Fault Detection

**Mukesh S**  
Department of Electronics and Communication Engineering  
VSB College of Engineering and Technical Campus  
Email: `mukeshspc28@gmail.com`  
Repository: https://github.com/Mukesh-S284/Machine-Gaurd  
Live Deployment: https://machineguard-ai-app.streamlit.app/

---

## Abstract

Unplanned downtime in rotating and actuated industrial machinery incurs substantial maintenance costs, energy losses, and operational safety risks. While acoustic condition monitoring offers a non-invasive pathway to early anomaly screening, many existing academic prototypes rely on single-model assumptions across heterogeneous machine classes, suffer from segment-level data leakage, omit real-time browser acquisition, or lack multi-tenant security and honest model-availability reporting. This paper presents **MachineGuard AI**, a production-ready, full-stack industrial acoustic predictive-maintenance platform uniting offline WAV diagnostics and continuous WebRTC microphone monitoring through a single validated preprocessing and feature-extraction pipeline. The system organizes industrial equipment into 12 primary categories (plus an extensible *Other* category), governed by a strict category-specific model registry that gates inference behind metadata, schema, sample-rate, and held-out evaluation checks. Nine categories are trained and evaluated on **836 genuine, CRC32-verified recordings** (4,180 analysis segments) sourced from Hitachi MIMII DUE and DCASE 2023/2024 Task 2 using leak-free `GroupShuffleSplit` partitioning by recording identifier, while four categories lacking freely downloadable acoustic fault corpora are explicitly retained as *Training Required*. On held-out test sets, the best model achieves **94.7% accuracy, 94.4% F1-score, 0.966 ROC-AUC, and 0.054 Brier score** on *Electric Motors* (DCASE 2024 `BrushlessMotor`, RBF SVM), followed by *Pumps* (75.7% F1), *Valves* (69.1% F1, 0.789 AUC), and *CNC / Machining* (68.7% F1, 0.783 AUC). The platform further incorporates Argon2id authentication, SHA-256 server-side session management, per-user ownership isolation, an isolated read-only *Demo Mode*, cooldown-deduplicated alerting, a local SQL-backed AI Maintenance Copilot with high-DPI PNG chart exports, and ReportLab PDF/ZIP reporting—verified by **39 automated pytest cases**.

**Index Terms** — Acoustic condition monitoring, predictive maintenance, anomalous sound detection, MIMII DUE, DCASE, WebRTC, MFCC, model registry, Argon2id, industrial IoT.

---

## I. Introduction

Industrial plants rely continuously on electric motors, centrifugal pumps, cooling fans, compressors, gearboxes, pneumatic valves, robotic arms, and machining centers. Mechanical degradation—such as bearing wear, blade fouling, cavitation, lubrication starvation, misalignment, and valve chatter—frequently manifests in subtle acoustic shifts long before catastrophic seizure occurs. Unlike contact-mounted piezoelectric accelerometers, non-invasive acoustic microphones can screen multiple assets remotely at low hardware cost.

However, translating anomalous sound detection (ASD) research into dependable engineering software remains challenging due to four recurring gaps:

1. **Cross-category generalization fallacy:** Applying one classifier indiscriminately across acoustically distinct equipment (e.g., high-speed brushless motors vs. intermittent pneumatic valves) degrades precision and triggers false alarms.
2. **Segment-level data leakage:** Splitting overlapping time windows from the same recording across training and test sets inflates reported accuracy without reflecting generalization to unseen recordings or machines.
3. **Disconnected prototypes:** Most studies deliver standalone notebooks rather than full systems supporting live browser audio capture, prediction smoothing, alert deduplication, audit trails, and downloadable diagnostic reports.
4. **Misleading readiness and weak security:** Prototypes often display unverified fault labels, fabricated sample data, or uncalibrated probabilities as definitive diagnoses, and lack authentication or multi-user data isolation.

**MachineGuard AI** addresses these gaps with a modular, transparent, security-hardened software platform. Its primary contributions are:

- A **unified dual-mode acoustic pipeline** supporting both validated offline `.wav` uploads and thread-safe real-time browser WebRTC microphone monitoring with identical preprocessing (`16 kHz` mono, DC removal, optional Butterworth high-pass filtering, peak normalization) and feature schemas (`base120` and `rich236`).
- A **strict category-specific model registry** across 12+1 industrial categories that enforces metadata integrity, feature-schema matching, sample-rate bounds, trusted artifact paths, and verified held-out evaluation before enabling predictions.
- **Reproducible, leak-free benchmarking** on 836 real CRC32-verified public recordings from MIMII DUE and DCASE 2023/2024 Task 2 using `GroupShuffleSplit(recording_id)` and conditional 3-fold shuffled `StratifiedKFold` Platt calibration.
- **Production software engineering**, including Argon2id authentication, SHA-256 hashed server-side sessions, DB-backed rate limiting, per-user data ownership isolation, an isolated ephemeral *Demo Mode*, cooldown-gated alerts, an embedded AI Maintenance Copilot with PNG chart generation, ReportLab PDF/ZIP exports, and 39 automated tests.

---

## II. Related Work

Public benchmarks have catalyzed reproducible industrial ASD research. Purohit *et al.* introduced the **MIMII** dataset covering fans, pumps, sliders, and valves recorded under factory noise at multiple SNR levels [1]. Tanabe *et al.* extended this effort with **MIMII DUE** [2], introducing domain-shifted operating conditions across five machine types including gearboxes. The annual **DCASE Task 2** challenge [3], [4] standardized first-shot unsupervised anomalous sound detection across additional classes such as `BrushlessMotor`, `RoboticArm`, `AirCompressor`, and `bandsaw`, establishing evaluation protocols centered on unseen machine conditions.

Classical acoustic descriptors—specifically Mel-Frequency Cepstral Coefficients (MFCCs), spectral centroid, bandwidth, rolloff, zero-crossing rate, and chroma features—extracted via open-source libraries such as Librosa [5] remain strong, interpretable, CPU-friendly baselines when paired with regularized classifiers including Support Vector Machines (SVMs), Random Forests, and *k*-Nearest Neighbors (KNN) in Scikit-learn [6]. In small-sample industrial subsets (80–120 recordings per category), carefully partitioned tabular spectral models avoid the overfitting and GPU deployment barriers associated with deep convolutional backbones while providing sub-100 ms CPU inference latency compatible with real-time browser streaming.

Prior works also highlight the importance of probability calibration [7] and group-aware validation splits [8] to prevent overly confident predictions and intra-recording leakage. MachineGuard AI integrates these methodological principles directly into an operational web architecture.

---

## III. System Architecture

MachineGuard AI separates presentation, access control, real-time audio buffering, feature extraction, model governance, and persistence into decoupled Python modules (Fig. 1).

![MachineGuard AI System Architecture](figures/fig1_architecture.png)  
*Fig. 1. End-to-end architecture of MachineGuard AI uniting access control, isolated demo sandbox, dual acoustic ingestion modes, unified preprocessing/feature extraction, strict model registry, background inference engine, SQLite ORM persistence, and exports.*

### A. Layered Software Stack

- **Presentation Layer (`app.py`, `pages/`):** A 12-page protected Streamlit interface (`Workspace Hub`, `Dashboard`, `Machine Categories`, `AI Copilot`, `Audio Upload`, `Live Monitoring`, `Detection Results`, `Detection History`, `Alerts`, `Machine Management`, `Model Performance`, `Settings`) paired with 3 public routes (`Landing`, `Sign In`, `Create Account`). Lazy per-page `importlib` loading keeps public views fast by deferring heavy scientific imports (`librosa`, `scipy`, `matplotlib`, `aiortc`).
- **REST Backend (`backend/main.py`):** A FastAPI service exposing endpoints for authentication (`/auth/*`), health monitoring (`/health`), category readiness (`/categories`), machine CRUD (`/machines`), multipart audio analysis (`/audio/analyze`), alerts (`/alerts`), model registry (`/models`), Copilot queries (`/copilot/ask`), and PDF/CSV/ZIP exports.
- **Core Signal & ML Layer (`src/`):** Reusable modules for WAV validation/preprocessing (`audio_processing.py`), deterministic feature extraction (`feature_extraction.py`), trusted model registry (`model_registry.py`), unified inference (`prediction.py`), ring-buffered WebRTC capture (`audio_capture.py`), and background real-time execution (`realtime_engine.py`).
- **Persistence Layer (`src/models.py`, `src/database.py`):** An 11-table SQLAlchemy schema on SQLite in Write-Ahead Logging (WAL) mode with foreign keys enabled: `users`, `auth_sessions`, `login_attempts`, `machine_categories`, `machines`, `monitoring_sessions`, `detections`, `alerts`, `model_registry`, `model_evaluations`, and `app_settings`.

### B. Security, Authentication, and Demo Isolation

To support real plant users and public portfolio evaluation simultaneously, MachineGuard AI implements strict multi-tenant access control:

- **Password storage:** Passwords are hashed using **Argon2id** (`argon2-cffi`, automatic per-user random salt, constant-time verification, automatic rehash detection). Plaintext passwords are never logged or stored.
- **Session security:** Successful sign-in generates a 256-bit random opaque token (`secrets.token_urlsafe(32)`). Only its **SHA-256 hex digest** is persisted inside `auth_sessions` with explicit expiration (12 hours standard; 14 days with *Remember Me*). Logout revokes the server-side record immediately.
- **Abuse & enumeration defenses:** A DB-backed sliding-window rate limiter blocks repeated failures (`5` failed attempts per `15` minutes per normalized email). Unknown email logins execute a dummy Argon2id verification to equalize timing, and password-reset responses are strictly identical regardless of account existence. No fake email-sent confirmation is displayed when SMTP is unconfigured.
- **Per-user ownership isolation:** Nullable indexed `owner_user_id` foreign keys isolate `machines`, `monitoring_sessions`, `detections`, and `alerts` across registered accounts. Authenticated API requests scope all queries and mutations to the token holder (`404` on cross-user access).
- **Isolated Demo Mode:** Clicking *Try Live Demo* launches an ephemeral in-memory session (`src/demo_data.py`) containing 8 clearly tagged `[SAMPLE]` machines, 10 sample detections, and 2 unresolved sample alerts. Write and destructive actions (`Register Machine`, `Edit`, `Delete`, `Mark Resolved`, `Settings`) are disabled, and zero rows are written to real user tables.

---

## IV. Audio Processing & Feature Engineering Methodology

Training, offline WAV upload, and live WebRTC monitoring execute identical signal transformations so feature distributions remain consistent across operating modes.

### A. Input Validation and Preprocessing

Uploaded recordings undergo strict validation (`validate_wav_input`) prior to decoding: extension filtering (`.wav` only), byte-size limit (`25 MB` default), `RIFF/WAVE` header check, `soundfile` decoding, sample-rate/channel checks, finite-value enforcement (rejecting `NaN`/`Inf`), and duration bounds (`0.25 s` to `300 s`). Filename sanitization blocks path traversal.

Valid signals $x[n]$ are transformed to mono $x_{\text{mono}}[n]$, DC-centered via

$$\tilde{x}[n] = x_{\text{mono}}[n] - \frac{1}{N}\sum_{k=0}^{N-1} x_{\text{mono}}[k],$$

polyphase-resampled (`scipy.signal.resample_poly`) to the model's exact target rate $f_s = 16\,\text{kHz}$, optionally zero-phase Butterworth high-pass filtered (4th order SOS), and peak-normalized to target amplitude `0.95` while leaving silence (`peak < 1e-6`) unamplified. Waveforms are segmented into overlapping windows of length $T_w = 2.0\,\text{s}$ ($32{,}000$ samples) with hop $T_h = 1.0\,\text{s}$ ($16{,}000$ samples).

### B. Acoustic Feature Extraction (`base120` & `rich236`)

For each window (with FFT size $N_{\text{FFT}} = 1024$ and hop length $H = 512$), MachineGuard AI extracts frame-level acoustic descriptors and aggregates four summary statistics (`mean`, `std`, `min`, `max`):

- **Baseline Schema (`base120`, 120 dimensions):**
  - 13 Mel-Frequency Cepstral Coefficients (`mfcc_1..13`) → 52 features
  - RMS energy, spectral centroid, spectral bandwidth, zero-crossing rate, spectral rolloff → 20 features
  - 12-bin STFT chroma representation (`chroma_1..12`) → 48 features
- **Extended Schema (`rich236`, 236 dimensions):**
  - All `base120` features (120)
  - 13 first-order temporal delta-MFCCs (`mfcc_delta_1..13`) → 52 features
  - 16 pooled log-mel energy bands (`log_mel_band_1..16`) → 64 features

Each model saves its exact `preprocessing_config`, `feature_config`, and ordered `feature_names` vector inside `metadata.json`. During inference, the registry refuses to load any artifact whose saved `feature_names` deviate from `build_feature_names(feature_config)`, preventing silent schema drift.

### C. Real-Time WebRTC Engine

Real-time capture decouples browser audio callbacks from ML inference via a thread-safe ring buffer (`AudioFrameBuffer`, max `12 s` capacity). Incoming PyAV frames are converted to mono float32, resampled to `16 kHz`, checked for finiteness, and appended under a lightweight lock. A background worker thread consumes `2.0 s` windows every `1.0 s`, checks RMS energy against a configurable silence threshold (`0.002`), executes inference, and smooths abnormal probabilities across `k = 3` consecutive windows:

$$\bar{p}_t = \frac{1}{k}\sum_{i=0}^{k-1} p_{t-i}, \qquad \hat{y}_t = \begin{cases}\text{Abnormal}, & \bar{p}_t \ge \tau \\ \text{Normal}, & \bar{p}_t < \tau\end{cases}$$

Alert creation is deduplicated using a configurable cooldown window (`60 s` default) to eliminate repetitive alert storms. The UI enforces truthful state transitions (`Waiting for microphone permission`, `Connecting`, `Connected`, `Processing audio`, `Monitoring`, `Abnormality detected`, `Microphone disconnected`, `Model unavailable`, `Monitoring stopped`) and disables `START MONITORING` until `webrtc_ctx.state.playing` is confirmed.

---

## V. Datasets and Experimental Setup

### A. Verified Public Industrial Corpora

To avoid multi-gigabyte unnecessary downloads, `training/fetch_dcase_eval_subset.py` performs polite HTTP Range reads directly over ZIP central directories on Zenodo, verifies CRC32 checksums per recording, and joins official `nttcslab` ground-truth evaluation CSV labels. Table I summarizes the **836 genuine recordings** (4,180 windows) used to train and evaluate the active models.

| Category | Public Corpus & Machine Class | Recordings (N / Abn) | Train / Test Segments | Features |
| :--- | :--- | :---: | :---: | :---: |
| Electric Motors | DCASE 2024 `BrushlessMotor` | 120 (60 / 60) | 450 / 150 | `base120` |
| Pumps | MIMII DUE `pump` | 100 (50 / 50) | 375 / 125 | `base120` |
| Valves | MIMII DUE `valve` | 95 (50 / 45) | 355 / 120 | `base120` |
| CNC Machines | DCASE 2023 `bandsaw` (baseline) | 80 (40 / 40) | 300 / 100 | `base120` |
| Industrial Robots | DCASE 2024 `RoboticArm` | 80 (40 / 40) | 300 / 100 | `rich236` |
| Gearboxes | MIMII DUE `gearbox` | 80 (40 / 40) | 300 / 100 | `base120` |
| Linear Systems | MIMII DUE `slider` | 80 (40 / 40) | 300 / 100 | `rich236` |
| Fans & Blowers | MIMII DUE `fan` | 120 (60 / 60) | 450 / 150 | `rich236` |
| Compressors | DCASE 2024 `AirCompressor` | 81 (42 / 39) | 300 / 105 | `rich236` |
| **Total (9 / 12)** | **MIMII DUE + DCASE 2023/2024** | **836** | **3,130 / 1,050** | — |

Four categories remain honestly marked **`Training Required`** with predictions disabled: `conveyor_systems` (no WAV files present in inspected Zenodo record), `hydraulic_systems` (available ZeMA dataset is tabular pressure/flow CSV, not WAV), `generators` (no freely downloadable labelled fault WAV corpus located), and `other` (site-specific equipment).

### B. Leak-Free Splitting, Model Selection, and Calibration

Every category was partitioned at the **recording level** (`GroupShuffleSplit` on `recording_id`, 75% train / 25% held-out test), ensuring zero overlapping windows from the same recording appear in both splits. Candidate estimators—`RandomForestClassifier`, `SVC` (RBF kernel, balanced class weights), `KNeighborsClassifier`, and `IsolationForest` (where applicable)—were evaluated on identical splits.

During development, naive unshuffled `CalibratedClassifierCV` inverted probabilities on the *Pumps* Random Forest (dropping AUC from 0.732 to 0.298). The training pipeline was therefore hardened to shuffle training indices deterministically, use 3-fold shuffled `StratifiedKFold` sigmoid calibration, avoid double-calibrating SVCs, and retain calibration **only** when held-out AUC, F1, and Brier score are not degraded. Consequently, 6 of 9 active models ship calibrated while 3 (*Industrial Robots*, *Linear Systems*, *Compressors*) transparently report uncalibrated scores.

---

## VI. Experimental Results and Analysis

Table II presents the complete held-out evaluation results across all 9 active category models, sorted by F1-score.

| Category | Winning Model | Cal. | Acc (%) | Prec (%) | Rec (%) | F1 (%) | ROC-AUC | Brier |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Electric Motors** | SVM (RBF) | Yes | **94.7** | **98.6** | 90.7 | **94.4** | **0.966** | **0.054** |
| **Pumps** | Random Forest | Yes | 71.2 | 76.7 | 74.7 | 75.7 | 0.726 | 0.223 |
| **Valves** | SVM (RBF) | Yes | 71.7 | 84.4 | 58.5 | 69.1 | 0.789 | 0.211 |
| **CNC Machines** | SVM (RBF) | Yes | 69.0 | 87.2 | 56.7 | 68.7 | 0.783 | 0.218 |
| **Industrial Robots** | Random Forest | No | 62.0 | 54.7 | **91.1** | 68.3 | 0.686 | 0.232 |
| **Linear Systems** | Random Forest | No | 58.0 | 66.1 | 61.7 | 63.8 | 0.617 | 0.237 |
| **Gearboxes** | Random Forest | Yes | 62.0 | 75.0 | 55.0 | 63.5 | 0.698 | 0.235 |
| **Fans & Blowers** | SVM (RBF) | Yes | 51.3 | 59.4 | 44.7 | 51.0 | 0.469 | 0.345 |
| **Compressors** | KNN | No | 49.5 | 39.3 | 60.0 | 47.5 | 0.527 | 0.307 |

![Model Leaderboard](figures/fig3_leaderboard.png)  
*Fig. 2. Comparison of held-out Accuracy (%), F1-Score (%), and ROC-AUC ($\times 100$) across all nine active industrial categories.*

### A. Confusion Matrix Analysis

Fig. 3 details held-out confusion matrices for the four strongest categories.

![Confusion Matrices](figures/fig2_confusion_matrices.png)  
*Fig. 3. Held-out test-set confusion matrices for Electric Motors, Pumps, Valves, and CNC / Machining.*

- **Electric Motors (`BrushlessMotor`):** Achieves near-production screening quality with only **1 false positive** out of 75 normal segments (`98.7%` specificity) and **68 / 75** abnormal segments detected (`90.7%` recall), accompanied by strong probability calibration (`Brier = 0.054`).
- **Pumps (`pump`):** Balanced error profile (`33` TN, `17` FP, `19` FN, `56` TP) with `74.7%` recall and `75.7%` F1-score, confirming robustness of Random Forest ensembles on stationary fluid-flow noise.
- **Valves (`valve`) & CNC / Machining (`bandsaw`):** Both RBF SVMs exhibit **high precision** (`84.4%` and `87.2%`) and strong ranking discrimination (`AUC = 0.789` and `0.783`), but conservative recall (`58.5%` and `56.7%`) because transient actuation anomalies occupy only brief sub-segments of 10-second clips.
- **Industrial Robots (`RoboticArm`):** Adding delta-MFCCs and log-mel bands (`rich236`) drove recall up to **`91.1%`** (`41 / 45` abnormal segments flagged), useful for safety-first screening despite elevated false positives (`34` FP).
- **Challenging Low-SNR Classes (`Fans & Blowers`, `Compressors`):** Stationary broadband airflow masks subtle blade/valve faults under simple aggregated summary statistics (`AUC = 0.469` and `0.527`), clearly illustrating why sequence-level or spectrogram-based deep architectures remain necessary for these two categories.

### B. Acoustic Signal Visualization

Figs. 4 and 5 show genuine preprocessed time-frequency and spectral diagnostics generated directly by MachineGuard AI's Copilot visualization engine from a real DCASE 2024 `BrushlessMotor` recording.

![Waveform and Spectrogram](figures/fig4_waveform_spectrogram.png)  
*Fig. 4. Real mono preprocessed waveform and STFT dB spectrogram generated from an abnormal DCASE 2024 BrushlessMotor recording.*

![FFT Spectrum](figures/fig5_fft_spectrum.png)  
*Fig. 5. Real FFT magnitude spectrum highlighting dominant frequency peaks for maintenance inspection.*

### C. Software Verification & Performance

The platform was verified across unit, integration, security, and UI layers:

- **Automated Test Suite (`pytest`):** **39 / 39 tests passing** covering WAV validation/sanitization, feature schema invariance, SQLite CRUD, alert cooldown deduplication, strict model-registry gating (`unevaluated`, `schema mismatch`, `missing artifact`), ring-buffer resampling/overflow, `Abnormality detected` state tracking, CSV/PDF/ZIP report generation, AI Copilot commands, FastAPI endpoints, Argon2id hashing, rate limiting, session expiration/revocation, per-user ownership isolation, and demo separation.
- **Runtime Latency Optimization:** Lazy per-page module imports, on-demand PDF/ZIP/CSV generation, mtime-cached JSON metadata reads, 5-minute evaluation caching, and stale-threshold (`300 s`) session `last_seen_at` writes reduced warm page-switch latency in local `AppTest` benchmarks to **118.7 ms** (*Machine Categories*), **126.2 ms** (*Settings*), **135.1 ms** (*Alerts*), **167.9 ms** (*Detection History*), **169.3 ms** (*Machine Management*), and **211.1 ms** (*Dashboard*).

---

## VII. Limitations & Safety Considerations

1. **Binary screening only:** Active models classify `Normal` vs. `Abnormal`. Specific fault-class diagnosis (e.g., inner-race bearing defect vs. rotor unbalance) requires verified multiclass datasets and is explicitly never advertised for binary models.
2. **Domain shift & background factory noise:** Public benchmark performance does not guarantee identical accuracy on unseen plant microphones, mounting distances, or ambient reverberation. On-site recalibration with target-machine recordings is recommended before operational reliance.
3. **Weak separation on broadband classes:** *Fans & Blowers* (`AUC = 0.469`) and *Compressors* (`AUC = 0.527`) underperform using summary-statistic tabular features; they should be treated as baseline benchmarks only.
4. **Incomplete category coverage:** Four categories (`conveyor_systems`, `hydraulic_systems`, `generators`, `other`) remain `Training Required`.
5. **Deployment & email constraints:** Free cloud tiers (Streamlit Community Cloud) use ephemeral storage that resets SQLite files on container restart; durable production records require managed PostgreSQL or persistent volumes. Outbound email verification and password-reset delivery require configuring an external SMTP provider.
6. **Safety disclaimer:** MachineGuard AI is a predictive-maintenance decision-support screening tool. Outputs are not guaranteed fault diagnoses and do not replace qualified physical inspection or lockout/tagout (LOTO) safety procedures.

---

## VIII. Future Work

- **Deep Spectrogram & Self-Supervised Backbones:** Evaluate lightweight MobileNet/CNN or pre-trained audio embeddings on log-mel spectrograms to capture transient fault patterns in *Fans & Blowers*, *Compressors*, and *Valves*.
- **Dataset Expansion:** Acquire and curate peer-reviewed industrial WAV datasets for *Conveyor Systems*, *Hydraulic Systems*, and *Generators* to complete all 12 primary categories.
- **Multiclass Fault Classification & RUL:** Incorporate verified fault-mode labels (bearing, cavitation, looseness, imbalance) and run-to-failure prognostics where labelled corpora permit.
- **Edge & Production Hardening:** Add managed PostgreSQL persistence, SMTP verification/reset integration, TURN relay provisioning for strict corporate NATs, and optional edge deployment on Raspberry Pi / embedded Linux nodes near plant assets.

---

## IX. Conclusion

MachineGuard AI demonstrates how anomalous sound detection research can be delivered as a complete, truthful, and security-hardened predictive-maintenance web application. By combining a unified offline/WebRTC signal pipeline, strict schema-and-evaluation model gating, leak-free recording-level benchmarking across 836 real industrial recordings, Argon2id multi-tenant security, an isolated recruiter-ready *Demo Mode*, and automated testing (39/39 passing), the system bridges academic audio ML with practical industrial software engineering.

---

## References

[1] H. Purohit, R. Tanabe, T. Ichige, T. Endo, Y. Nikaido, K. Suefusa, and Y. Kawaguchi, "MIMII dataset: Sound dataset for malfunctioning industrial machine investigation and inspection," in *Proc. Detection and Classification of Acoustic Scenes and Events (DCASE) Workshop*, 2019, pp. 209–213.  
[2] R. Tanabe, H. Purohit, K. Dohi, T. Endo, Y. Nikaido, T. Nakamura, and Y. Kawaguchi, "MIMII DUE: Sound dataset for malfunctioning industrial machine investigation and inspection with domain shifts due to changes in operational and environmental conditions," in *Proc. IEEE Workshop on Applications of Signal Processing to Audio and Acoustics (WASPAA)*, 2021, pp. 21–25.  
[3] K. Dohi, K. Imoto, N. Harada, D. Niizumi, Y. Koizumi, T. Nishida, H. Purohit, R. Tanabe, T. Endo, and Y. Kawaguchi, "Description and discussion on DCASE 2023 Challenge Task 2: First-shot unsupervised anomalous sound detection for machine condition monitoring," in *Proc. DCASE Workshop*, 2023.  
[4] N. Harada, D. Niizumi, D. Takeuchi, Y. Ohishi, M. Yasuda, and S. Saito, "ToyADMOS2 / DCASE 2024 Task 2 first-shot anomalous sound detection benchmark," *DCASE Challenge Technical Report*, 2024.  
[5] B. McFee, C. Raffel, D. Liang, D. P. W. Ellis, M. McVicar, E. Battenberg, and O. Nieto, "librosa: Audio and music signal analysis in Python," in *Proc. 14th Python in Science Conf. (SciPy)*, 2015, pp. 18–25.  
[6] F. Pedregosa *et al.*, "Scikit-learn: Machine learning in Python," *J. Mach. Learn. Res.*, vol. 12, pp. 2825–2830, 2011.  
[7] J. Platt, "Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods," in *Advances in Large Margin Classifiers*, MIT Press, 1999, pp. 61–74.  
[8] A. Kapoor and A. Narayanan, "Leakage and the reproducibility crisis in machine-learning-based science," *Patterns*, vol. 4, no. 9, 2023.  
[9] A. Biryukov, D. Dinu, and D. Khovratovich, "Argon2: New generation of memory-hard functions for password hashing and other applications," in *Proc. IEEE European Symposium on Security and Privacy (EuroS&P)*, 2016, pp. 292–302.  
[10] OWASP Foundation, "Password Storage Cheat Sheet," *OWASP Cheat Sheet Series*, 2024. [Online]. Available: https://cheatsheetseries.owasp.org/cheatsheets/Password_Storage_Cheat_Sheet.html
