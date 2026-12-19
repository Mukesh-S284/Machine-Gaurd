# MachineGuard AI

**Intelligent Machine Monitoring. Early Fault Detection.**

MachineGuard AI is a production-quality industrial predictive-maintenance platform that analyzes acoustic recordings and live microphone audio to screen machines for abnormal operating conditions across **12 primary industrial machine categories** (plus **Other**).

> **Safety & Screening Disclaimer:** MachineGuard AI is an acoustic screening and predictive-maintenance decision-support tool. Predictions and anomaly scores are not guaranteed fault diagnoses and do not replace qualified physical inspection or lockout/tagout (LOTO) safety procedures.

---

## Key Capabilities

- **Two Separate Detection Workflows**
  - **Audio Upload & Fault Detection (`pages/upload_detection.py`)**: 11-step offline workflow with strict WAV validation, metadata inspection, audio playback, interactive waveform & spectrogram, unified preprocessing/feature extraction, category-specific model inference, inspection recommendations, and PDF/CSV export.
  - **Real-Time Machine Monitoring (`pages/realtime_monitoring.py`)**: Genuine browser microphone capture via `streamlit-webrtc` / `aiortc` / `av` feeding a thread-safe ring buffer and decoupled background inference worker with prediction smoothing, silence detection, disconnect detection, and alert cooldown deduplication.
- **12+1 Machine Categories with Independent Model Registry**:
  Electric Motors, Pumps, Fans and Blowers, Compressors, Gearboxes and Gear Drives, Conveyor Systems, Valves, CNC Machines, Hydraulic Systems, Slide Rails and Linear Systems, Industrial Robots, Generators, and Other.
  Every category is independently tracked (`Model Available`, `Model Not Available`, `Training Required`, `Evaluation Required`). Missing models never produce fabricated predictions.
- **Full Machine Management (CRUD)** with explicit delete confirmation, health tracking, and machine-specific detection/session history.
- **Leak-Free ML Pipeline (`training/`)**:
  Supports MIMII, MIMII DUE, and custom datasets; verifies labels without silently defaulting unknown files to normal; detects duplicates via SHA-256; splits strictly by machine/recording ID (`GroupShuffleSplit`); compares `RandomForestClassifier`, `SVC`, `KNeighborsClassifier`, and `IsolationForest`; optionally runs `CalibratedClassifierCV` (`sigmoid`) on the training split; registers versioned artifacts and real held-out metrics in SQLite.
- **FastAPI REST Backend (`backend/main.py`)** alongside the **Streamlit UI (`app.py`)**.
- **SQLite + SQLAlchemy Persistence** (8 normalized tables) with CSV and ReportLab PDF exports.
- **Dark Industrial SaaS Interface** with custom CSS, inline SVG icons, Plotly charts, and honest empty states.

---

## Project Structure

```text
├── app.py                       # Streamlit main entry point
├── backend/main.py              # FastAPI REST API
├── pages/                       # 10 separate navigation pages
├── src/                         # Core audio, feature, ML registry, realtime, DB, alerts, reports
├── training/                    # Dataset scanner, manifest builder, trainer, evaluator
├── models/<category_slug>/      # Versioned category-specific trained model artifacts
├── dataset/README.md            # Public dataset setup guide (MIMII / MIMII DUE / custom)
├── uploads/                     # Retained validated WAV recordings
├── reports/                     # Export workspace
├── assets/                      # Logo and dark industrial CSS
└── tests/                       # Pytest unit and integration suite
```

---

## Quick Start (Windows / PowerShell)

```powershell
# Quick one-command launch (Windows):
.\start_app.bat

# Or manually:
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment (optional)
Copy-Item .env.example .env

# 4. Run the Streamlit frontend
streamlit run app.py

# 5. (Optional) Run the FastAPI backend in a second terminal
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

Open:
- Frontend UI: `http://localhost:8501`
- FastAPI Docs: `http://localhost:8000/docs`
- Health Check: `http://localhost:8000/health`

---

## Current Model Coverage (836 Real Industrial Recordings)

All models are trained with strict leak-free recording-level splits (`GroupShuffleSplit(recording_id)`), zero overlapping segment leakage, and reproducible CLI scripts (`training/fetch_mimii_due_subset.py`, `training/fetch_dcase_eval_subset.py`, `training/train_model.py`). All **9** versioned active model artifacts total **17.87 MB** and are included in `models/` so deployments and fresh clones work out of the box (and automatically import `evaluation.json` metrics into SQLite on startup).

| Category | Dataset Source | Recs (N / Abn) | Features | Selected Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Brier |
|---|---|---|---|---|---|---|---|---|---|---|
| **Electric Motors** (`electric_motors`) | DCASE 2024 `BrushlessMotor` | 120 (60 / 60) | `base120` | SVM (RBF) | 94.7% | 98.6% | 90.7% | 94.4% | 0.966 | 0.054 |
| **Pumps** (`pumps`) | MIMII DUE `pump` | 100 (50 / 50) | `base120` | Random Forest | 71.2% | 76.7% | 74.7% | 75.7% | 0.726 | 0.223 |
| **Valves** (`valves`) | MIMII DUE `valve` | 95 (50 / 45) | `base120` | SVM (RBF) | 71.7% | 84.4% | 58.5% | 69.1% | 0.789 | 0.211 |
| **CNC / Machining** (`cnc_machines`) | DCASE 2023 `bandsaw` baseline | 80 (40 / 40) | `base120` | SVM (RBF) | 69.0% | 87.2% | 56.7% | 68.7% | 0.783 | 0.218 |
| **Industrial Robots** (`industrial_robots`) | DCASE 2024 `RoboticArm` | 80 (40 / 40) | `rich236` | Random Forest | 62.0% | 54.7% | 91.1% | 68.3% | 0.686 | 0.232 |
| **Gearboxes** (`gearboxes`) | MIMII DUE `gearbox` | 80 (40 / 40) | `base120` | Random Forest | 62.0% | 75.0% | 55.0% | 63.5% | 0.698 | 0.235 |
| **Linear Systems** (`linear_systems`) | MIMII DUE `slider` | 80 (40 / 40) | `rich236` | Random Forest | 58.0% | 66.1% | 61.7% | 63.8% | 0.617 | 0.237 |
| **Fans & Blowers** (`fans_blowers`) | MIMII DUE `fan` | 120 (60 / 60) | `rich236` | SVM (RBF) | 51.3% | 59.4% | 44.7% | 51.0% | 0.469 | 0.345 |
| **Compressors** (`compressors`) | DCASE 2024 `AirCompressor` | 81 (42 / 39) | `rich236` | K-Nearest Neighbors | 49.5% | 39.3% | 60.0% | 47.5% | 0.527 | 0.307 |

*Notes:*
- `base120`: MFCC (13), RMS, Spectral Centroid, Bandwidth, ZCR, Rolloff, Chroma (12) × `{mean, std, min, max}`.
- `rich236`: adds delta-MFCC (13) and 16 log-mel frequency bands × `{mean, std, min, max}`.
- `cnc_machines` uses DCASE 2023 `bandsaw` industrial cutting/machining recordings as a documented baseline until CNC-lathe/milling-specific audio is supplied.
- On `compressors`, Normal-only `IsolationForest` ranked higher (`0.647` ROC-AUC); on `fans_blowers`, Normal-only `IsolationForest` also achieved higher ranking AUC (`0.607`) — visible in the **Model Performance** comparison chart.
- **Categories remaining `Training Required / Model Not Available` (4):** `conveyor_systems`, `hydraulic_systems`, `generators`, and `other`. No freely downloadable peer-reviewed industrial WAV fault dataset with verified labels was available for those categories during setup (e.g., ZeMA hydraulics is pressure/flow CSV, ToyADMOS is miniature toy audio, and `other` is site-specific).

---

## Training Real Category Models

See [`dataset/README.md`](dataset/README.md) for MIMII / MIMII DUE directory structures.

```powershell
# Validate dataset and produce manifest CSV
python training/prepare_dataset.py --dataset-dir dataset --category fans_blowers

# Train, compare, calibrate, evaluate, and register model in SQLite
python training/train_model.py `
  --manifest dataset/manifest_fans_blowers.csv `
  --category fans_blowers `
  --dataset-source "MIMII DUE dev_data_fan" `
  --calibrate

# Evaluate saved model against a separate held-out directory
python training/evaluate_model.py --category fans_blowers --eval-dir path\to\held_out_eval
```

---

## Running Automated Tests

```powershell
pytest -v
```

Note: Automated tests use synthetic sine/noise WAV signals inside an isolated temporary database strictly to verify software correctness — never as evidence of industrial fault-detection accuracy.

---

## Microphone & HTTPS Requirements

- Browsers allow `getUserMedia` microphone access **only** on `https://` origins or `http://localhost` / `http://127.0.0.1`.
- Cloud deployments **must** terminate TLS/HTTPS so browser microphone permissions function.
- When deploying behind strict corporate NAT/firewalls, configure `WEBRTC_ICE_SERVERS` with a STUN/TURN server JSON array.
- Cloud-hosted apps cannot access a user's microphone directly without explicit browser permission.

---

## Docker & Cloud Deployment

```bash
docker compose up --build
```

Key environment variables (see `.env.example`):
- `DATABASE_URL` — point to a persistent mounted volume (e.g., `sqlite:////app/data/machineguard.db`) or a managed PostgreSQL database on ephemeral cloud hosts.
- `MODELS_DIR`, `UPLOADS_DIR`, `REPORTS_DIR`, `DATASET_DIR` — persistent storage paths.
- `CORS_ALLOWED_ORIGINS` — comma-separated origins allowed to query FastAPI.
- `WEBRTC_ICE_SERVERS` — JSON list of ICE servers for WebRTC audio streaming.

A starter [`render.yaml`](render.yaml) blueprint is included for container deployment on Render. Note: Free ephemeral tiers do not persist local SQLite files across restarts — attach a persistent disk or switch `DATABASE_URL` to a managed database for durable production storage.

---

## Limitations

- Only WAV (`.wav`) recordings are accepted initially to guarantee lossless, verified decoding.
- Binary classification (`Normal` vs `Abnormal`) is the initial target; specific fault classes (e.g. bearing spall vs imbalance) are only displayed when a verified multiclass model is explicitly trained and registered.
- Categories without downloaded real labelled datasets remain honestly marked **Training Required / Model Not Available**.
- Email / external webhook notifications are disabled placeholders requiring future SMTP/integration setup.
