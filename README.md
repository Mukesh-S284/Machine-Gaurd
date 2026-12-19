<div align="center">

<img src="assets/banner.png" alt="MachineGuard AI Banner" width="100%" />

# MachineGuard AI

**AI-Powered Real-Time Industrial Machine Fault Detection & Predictive-Maintenance Platform**

*Screen industrial motors, pumps, valves, gearboxes, robots, compressors, and machining centers using recorded WAV audio or live browser WebRTC microphones — with an interactive AI Maintenance Copilot, high-DPI PNG chart engine, and 1-click PDF/ZIP reports.*

<p>
  <a href="https://machineguard-ai-app.streamlit.app/">
    <img src="https://img.shields.io/badge/LIVE_PREVIEW-TRY_NOW-F97316?style=for-the-badge&logo=streamlit&logoColor=white" alt="Live Preview" />
  </a>
  <img src="https://img.shields.io/badge/RELEASE-V1.2.0-062849?style=for-the-badge" alt="Release v1.2.0" />
  <img src="https://img.shields.io/badge/PYTHON-3.11_%7C_3.12_%7C_3.13-0284C7?style=for-the-badge&logo=python&logoColor=white" alt="Python Versions" />
  <img src="https://img.shields.io/badge/MODELS-9%2F12_TRAINED-059669?style=for-the-badge" alt="Models 9/12" />
  <img src="https://img.shields.io/badge/TESTS-39_PASSED-10B981?style=for-the-badge" alt="Tests Passed" />
  <img src="https://img.shields.io/badge/LICENSE-MIT-65A30D?style=for-the-badge" alt="MIT License" />
  <img src="https://img.shields.io/badge/PRS-WELCOME-0EA5E9?style=for-the-badge" alt="PRs Welcome" />
</p>

<p>
  <strong>🌐 Live App:</strong> <a href="https://machineguard-ai-app.streamlit.app/">https://machineguard-ai-app.streamlit.app/</a>
  <em>(Click <strong>Try Live Demo</strong> — no signup required)</em>
</p>

<p>
  <a href="https://machineguard-ai-app.streamlit.app/"><strong>Live Demo</strong></a> &bull;
  <a href="#-quick-start">Quickstart</a> &bull;
  <a href="#-screenshots--feature-showcase">Screenshots</a> &bull;
  <a href="#-ai-maintenance-copilot">AI Copilot</a> &bull;
  <a href="#-trained-model-coverage">Models</a> &bull;
  <a href="#-architecture">Architecture</a> &bull;
  <a href="#-rest-api">REST API</a> &bull;
  <a href="#-docker--cloud-deployment">Deploy</a>
</p>

</div>

---

## ⚡ Quick Start

### Windows (One-Command Launcher)

```powershell
git clone https://github.com/Mukesh-S284/Machine-Gaurd.git
cd Machine-Gaurd
.\start_app.bat
```

### Linux / macOS

```bash
git clone https://github.com/Mukesh-S284/Machine-Gaurd.git
cd Machine-Gaurd
chmod +x start_app.sh
./start_app.sh
```

### Manual Setup (Any OS)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
Copy-Item .env.example .env         # Linux/macOS: cp .env.example .env

# Terminal 1 — FastAPI REST Backend
uvicorn backend.main:app --host 127.0.0.1 --port 8000

# Terminal 2 — Streamlit Light-Industrial UI (Navy & Safety Orange)
streamlit run app.py --server.port 8501 --server.address 127.0.0.1
```

Open:
- **Workspace Hub / Frontend UI:** `http://localhost:8501`
- **Interactive FastAPI Docs:** `http://localhost:8000/docs`
- **Health Check:** `http://localhost:8000/health`

---

## 📸 Screenshots & Feature Showcase

| Feature | Preview |
|---|---|
| **🏢 Project Workspace Hub** | <img src="assets/screenshots/workspace_hub.png" alt="Workspace Hub" width="680" /><br/>*Centered mode switcher launching Offline Audio Analysis, Live Acoustic Monitor, and AI Maintenance Copilot, paired with 1-click **Fleet PDF**, **Project Bundle (.zip)**, and **CSV** exports.* |
| **🤖 Floating Global AI Assistant** | <img src="assets/screenshots/floating_assistant.png" alt="Floating AI Assistant" width="680" /><br/>*Always-on bottom-right branded MachineGuard AI emblem assistant across every page — draggable, expandable, persistent across navigation, renders formatted HTML tables & inline PNG charts via `POST /copilot/ask` (with automatic local SQL telemetry fallback).* |
| **🤖 AI Maintenance Copilot & Custom Viz Engine** | <img src="assets/screenshots/ai_copilot_models.png" alt="AI Copilot Leaderboard" width="680" /><br/>*Real-time streaming chat with subtle blinking `Thinking…` status, quick slash command chips & category picker, local SQL telemetry analysis (zero API key required, optional BYO-LLM), and high-DPI Matplotlib PNG charts with **1-click `Download PNG`** buttons.* |
| **📊 Model Leaderboard (Held-Out)** | <img src="assets/screenshots/model_leaderboard.png" alt="Model Leaderboard Chart" width="680" /><br/>*Auto-generated comparison of Accuracy, F1-Score, and ROC-AUC across all 9 trained industrial categories from verified `GroupShuffleSplit(recording_id)` evaluations.* |
| **🏭 12+1 Machine Categories** | <img src="assets/screenshots/machine_categories.png" alt="Machine Categories" width="680" /><br/>*Independent per-category model registry cards covering Electric Motors, Pumps, Fans & Blowers, Compressors, Gearboxes, Conveyors, Valves, CNC Machines, Hydraulics, Linear Systems, Industrial Robots, Generators, and Other.* |
| **📈 Model Performance Dashboard** | <img src="assets/screenshots/model_performance.png" alt="Model Performance" width="680" /><br/>*Real held-out Accuracy, Precision, Recall, F1-Score, ROC-AUC, Brier Score, Confusion Matrix, Train/Test Class Distribution, and Algorithm Comparison charts.* |
| **🎧 Acoustic Waveform, Spectrogram & FFT** | <img src="assets/screenshots/acoustic_waveform_spectrogram.png" alt="Waveform & Spectrogram" width="680" /><br/>*Preprocessed mono waveform + STFT dB spectrogram generated directly from real uploaded or reference WAV recordings (example above: DCASE 2024 `BrushlessMotor` abnormal recording).* |

---

## 🤖 AI Maintenance Copilot

Works **100% locally with zero API key** by querying your live SQLite database and retained audio files — or optionally connects to **Gemini**, **NVIDIA NIM**, **OpenAI**, or **Local Ollama** (OpenAI-compatible endpoint configured at runtime, never hardcoded or logged).

| Command | Action |
|---|---|
| `/summary` | Fleet operations summary + category readiness & event breakdown PNG |
| `/models` | Full trained model registry table + leaderboard PNG chart |
| `/compare <category>` | Algorithm comparison (`Random Forest`, `SVM`, `KNN`, `Isolation Forest`) |
| `/alerts` | Active unresolved alerts + severity breakdown chart |
| `/machines` | Registered machines inventory & health status |
| `/timeline` | 14-day Normal vs Abnormal detection timeline PNG |
| `/spectrum <category>` | Real FFT frequency spectrum + dominant peak PNG |
| `/waveform <category>` | High-res waveform + STFT spectrogram PNG |
| `/help` | Full command list and example natural-language prompts |

---

## 🏭 Trained Model Coverage

Trained on **836 genuine, CRC32-verified WAV recordings** from **Hitachi MIMII DUE** (Zenodo `4740355`) and **DCASE 2023/2024 Task 2** (Zenodo `7860847`, `11363076` + official `nttcslab` ground-truth CSV labels). All **9** active versioned artifacts total **17.87 MB** and ship inside `models/` so fresh clones and cloud deployments work immediately (auto-importing `evaluation.json` into SQLite on startup).

| Category | Dataset Source | Recs (N / Abn) | Features | Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Brier |
|---|---|---|---|---|---|---|---|---|---|---|
| **Electric Motors** | DCASE 2024 `BrushlessMotor` | 120 (60 / 60) | `base120` | SVM (RBF) | **94.7%** | **98.6%** | **90.7%** | **94.4%** | **0.966** | **0.054** |
| **Pumps** | MIMII DUE `pump` | 100 (50 / 50) | `base120` | Random Forest | **71.2%** | 76.7% | 74.7% | **75.7%** | 0.726 | 0.223 |
| **Valves** | MIMII DUE `valve` | 95 (50 / 45) | `base120` | SVM (RBF) | **71.7%** | 84.4% | 58.5% | **69.1%** | **0.789** | 0.211 |
| **CNC / Machining** | DCASE 2023 `bandsaw` baseline | 80 (40 / 40) | `base120` | SVM (RBF) | **69.0%** | 87.2% | 56.7% | **68.7%** | **0.783** | 0.218 |
| **Industrial Robots** | DCASE 2024 `RoboticArm` | 80 (40 / 40) | `rich236` | Random Forest | 62.0% | 54.7% | **91.1%** | 68.3% | 0.686 | 0.232 |
| **Gearboxes** | MIMII DUE `gearbox` | 80 (40 / 40) | `base120` | Random Forest | 62.0% | 75.0% | 55.0% | 63.5% | 0.698 | 0.235 |
| **Linear Systems** | MIMII DUE `slider` | 80 (40 / 40) | `rich236` | Random Forest | 58.0% | 66.1% | 61.7% | 63.8% | 0.617 | 0.237 |
| **Fans & Blowers** | MIMII DUE `fan` | 120 (60 / 60) | `rich236` | SVM (RBF) | 51.3% | 59.4% | 44.7% | 51.0% | 0.469 | 0.345 |
| **Compressors** | DCASE 2024 `AirCompressor` | 81 (42 / 39) | `rich236` | K-Nearest Neighbors | 49.5% | 39.3% | 60.0% | 47.5% | 0.527 | 0.307 |

*Honest limitations:*
- **4 categories remain `Training Required / Model Not Available`**: `conveyor_systems`, `hydraulic_systems`, `generators`, and `other` (no freely downloadable peer-reviewed industrial WAV fault dataset was available during setup). Add real recordings under `dataset/<slug>/normal/` and `dataset/<slug>/abnormal/` and run `training/prepare_dataset.py` + `training/train_model.py`.
- `base120`: MFCC (13), RMS, Spectral Centroid, Bandwidth, ZCR, Rolloff, Chroma (12) × `{mean, std, min, max}`. `rich236` adds delta-MFCC (13) and 16 log-mel frequency bands.
- All models perform **binary screening** (`Normal` vs `Abnormal`); specific fault-class labels are only displayed when a verified multiclass model is registered.
- Calibration is applied only when 3-fold shuffled `StratifiedKFold` sigmoid calibration does not degrade held-out AUC, F1, or Brier score.

---

## 🏗️ Architecture

```mermaid
flowchart LR
    U["Browser / Plant Engineer"] -->|HTTP / HTTPS| UI["Streamlit UI (12 Pages)"]
    U -->|WebRTC Audio| WC["AudioFrameBuffer (Ring Buffer)"]
    U -->|REST Clients| API["FastAPI Backend (:8000)"]

    UI --> AP["Audio Validation & Preprocessing"]
    WC --> RT["Background Realtime Engine (Smoothing + Cooldown)"]
    API --> AP

    AP --> FE["Feature Extraction (base120 / rich236)"]
    RT --> FE
    FE --> MR["Category Model Registry (9 Active Models)"]
    MR --> DB[("SQLite / SQLAlchemy (8 Tables)")]

    UI --> CP["AI Copilot & Matplotlib PNG Engine"]
    CP --> DB
    UI --> RP["ReportLab PDF & ZIP Bundle Exporter"]
    API --> RP
    RP --> DB
```

---

## 🔌 REST API

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/auth/register` | Create a new user account (Argon2id hash, email normalization) |
| `POST` | `/auth/login` | Authenticate credentials with DB-backed rate limiting |
| `POST` | `/auth/logout` | Revoke server-side Bearer session token |
| `GET` | `/auth/me` | Return authenticated user profile (`401` if invalid/expired) |
| `POST` | `/auth/password-reset` | Non-enumerating password reset notice |
| `GET` | `/health` | Service, database, and model availability status |
| `GET` | `/dashboard/summary` | Live fleet aggregate KPIs and distributions |
| `GET` | `/categories` / `/categories/{slug}` | All 12+1 categories & independent model readiness |
| `GET/POST` | `/machines` | List or register industrial machines |
| `GET/PUT/DELETE` | `/machines/{id}` | Inspect, update, or delete a machine |
| `POST` | `/audio/analyze` | Multipart `.wav` validation, inference & optional DB persistence |
| `GET` | `/detections` / `/detections/{id}` | Historical detection records |
| `GET` | `/detections/{id}/report/pdf` | Download single-detection PDF report |
| `GET` | `/detections/export/csv` | Export filtered detections CSV |
| `GET` | `/reports/fleet/pdf` | Download executive Fleet Summary PDF |
| `GET` | `/reports/bundle/zip` | Download full project export bundle (`.zip`) |
| `GET/PUT` | `/alerts` / `/alerts/{id}/resolve` | Triage and resolve anomaly alerts |
| `GET` | `/models` / `/models/{category}` | Model registry & real held-out evaluation records |
| `GET` | `/monitoring/sessions` | Recorded live monitoring session logs |
| `GET/PUT` | `/settings` / `/settings/{key}` | Validated application settings |
| `POST` | `/copilot/ask` | Real-time AI Assistant query returning markdown + base64 PNG charts |

---

## 🧪 Testing & CI

```powershell
pytest -v
```

- **39 automated tests** passing (`test_audio_processing`, `test_feature_extraction`, `test_database`, `test_prediction`, `test_realtime_engine`, `test_reports`, `test_api`, `test_training_pipeline`, `test_copilot_and_exports`, `test_auth_and_demo`).
- GitHub Actions CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs the full test suite on every push/PR to `main` on Ubuntu + Python 3.11.

---

## ☁️ Docker & Cloud Deployment

### Option 1 — Streamlit Community Cloud (Fastest Free HTTPS Hosting)

1. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
2. Click **Create app** → **Deploy a public app from GitHub**.
3. Select repository `Mukesh-S284/Machine-Gaurd`, branch `main`, and main file path `app.py`.
4. Click **Deploy** — [`packages.txt`](packages.txt) installs `libsndfile1` + `ffmpeg`, `requirements.txt` installs Python dependencies, and all **9** trained model artifacts auto-register into SQLite on first startup.

*(Note: Streamlit Community Cloud runs the Streamlit UI + embedded local SQLite & AI Copilot directly with zero API key needed. For the standalone FastAPI REST service as well, use Render Blueprint or Docker Compose below.)*

### Option 2 — Render Docker Blueprint

1. Go to [dashboard.render.com](https://dashboard.render.com) → **New → Blueprint**.
2. Connect `Mukesh-S284/Machine-Gaurd` — Render reads [`render.yaml`](render.yaml) and builds [`Dockerfile`](Dockerfile) (`python:3.11-slim-bookworm`).

### Option 3 — Local Docker Compose

```bash
docker compose up --build
```

- **HTTPS requirement:** Browser `getUserMedia` microphone access works only over `https://` or `http://localhost`.
- **Storage note:** Mount a persistent disk (or switch `DATABASE_URL` to managed PostgreSQL) on ephemeral cloud tiers so SQLite records and retained uploads persist across restarts.
- **NAT traversal:** Set `WEBRTC_ICE_SERVERS` in `.env` with TURN servers if deploying behind restrictive corporate firewalls.

---

## ⚠️ Safety Disclaimer & License

MachineGuard AI is an acoustic screening and predictive-maintenance decision-support tool. Predictions and anomaly scores are not guaranteed fault diagnoses and do not replace qualified physical inspection or lockout/tagout (LOTO) safety procedures.

Licensed under the [MIT License](LICENSE).
