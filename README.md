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

## Current Model Coverage (MIMII DUE, Zenodo 4740355)

Trained via `training/fetch_mimii_due_subset.py` (CRC32-verified HTTP Range subsets) and `training/train_model.py --split-mode recording --calibrate`:

| Category | Recordings | Selected Model | Calibrated | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Brier |
|---|---|---|---|---|---|---|---|---|---|
| Pumps (`pumps`) | 100 (50/50) | Random Forest | Yes | 71.2% | 76.7% | 74.7% | 75.7% | 0.726 | 0.223 |
| Valves (`valves`) | 95 (50/45) | SVM (RBF) | Yes | 71.7% | 84.4% | 58.5% | 69.1% | 0.789 | 0.211 |
| Gearboxes (`gearboxes`) | 80 (40/40) | Random Forest | Yes | 62.0% | 75.0% | 55.0% | 63.5% | 0.698 | 0.235 |
| Linear Systems (`linear_systems`) | 80 (40/40) | Random Forest | No | 57.0% | 65.5% | 60.0% | 62.6% | 0.560 | 0.249 |
| Fans & Blowers (`fans_blowers`) | 120 (60/60) | SVM (RBF) | Yes | 48.0% | 56.4% | 36.5% | 44.3% | 0.525 | 0.334 |

*Note:* The remaining 7 primary categories (`electric_motors`, `compressors`, `conveyor_systems`, `cnc_machines`, `hydraulic_systems`, `industrial_robots`, `generators`) and `other` have no public dataset subset downloaded yet and honestly display **Training Required / Model Not Available**. Cross-section (`GroupShuffleSplit(machine_id)`) evaluation on small 3-section subsets showed heavy MIMII DUE domain shift (~0.50 AUC), so larger per-machine datasets are recommended before relying on cross-plant deployment.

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
