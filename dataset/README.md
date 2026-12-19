# MachineGuard AI — Dataset Setup Guide

MachineGuard AI trains **category-specific** acoustic anomaly/fault models using verified, real labelled industrial machine recordings. Never place fabricated or unlabelled files into training folders as `normal`.

## Recommended Public Datasets

1. **MIMII Dataset (Hitachi)** — https://zenodo.org/records/3384388
   - Categories covered: `fan`, `pump`, `valve`, `slider` (slide rails).
   - Multi-channel 16 kHz WAV recordings at SNR levels `-6 dB`, `0 dB`, `+6 dB`.
   - Note: Individual ZIP archives are large (7–11 GB each).

2. **MIMII DUE Dataset (Hitachi)** — https://zenodo.org/records/4740355
   - Categories covered: `fan`, `pump`, `valve`, `slider`, `gearbox`.
   - Single-channel 16 kHz WAV recordings (~750 MB–1.2 GB per archive).
   - Automated balanced subset fetcher: `python training/fetch_mimii_due_subset.py --category <slug> --per-class 50`

3. **DCASE 2024 Task 2 Evaluation Dataset** — https://zenodo.org/records/11363076 (with official labels from `nttcslab/dcase2024_task2_evaluator`)
   - Categories covered: `electric_motors` (`BrushlessMotor`), `compressors` (`AirCompressor`), `industrial_robots` (`RoboticArm`).
   - Automated balanced subset fetcher: `python training/fetch_dcase_eval_subset.py --category <slug> --per-class 40`

4. **DCASE 2023 Task 2 Evaluation Dataset** — https://zenodo.org/records/7860847 (with official labels from `nttcslab/dcase2023_task2_evaluator`)
   - Categories covered: `cnc_machines` (`bandsaw` industrial cutting/machining baseline).
   - Automated balanced subset fetcher: `python training/fetch_dcase_eval_subset.py --category cnc_machines --per-class 40`

5. **Categories still requiring dedicated labelled WAV datasets:**
   - `conveyor_systems`: belt/roller conveyor idler fault recordings (e.g., mine idler acoustic studies).
   - `hydraulic_systems`: hydraulic power unit / cavitation acoustic WAV recordings.
   - `generators`: diesel / electrical generator normal & fault WAV recordings.
   - `other`: site-specific equipment (cannot have one universal pretrained model without user recordings).

## Supported Directory Structures

The loader (`training/dataset_loader.py`) automatically supports:

### A. Original MIMII layout
```text
dataset/
└── fan/
    ├── id_00/
    │   ├── normal/*.wav
    │   └── abnormal/*.wav
    └── id_02/
        ├── normal/*.wav
        └── abnormal/*.wav
```

### B. MIMII DUE layout
```text
dataset/
└── gearbox/
    ├── train/
    │   └── normal_id_00_00000000.wav
    └── test/
        ├── normal_id_00_00000000.wav
        └── anomaly_id_00_00000000.wav
```

### C. Custom dataset layout
```text
dataset/
└── <category_slug>/
    ├── <machine_id>/
    │   ├── normal/*.wav
    │   └── abnormal/*.wav
    └── (or directly)
        ├── normal/*.wav
        └── abnormal/*.wav
```

Valid `<category_slug>` values:
`electric_motors`, `pumps`, `fans_blowers`, `compressors`, `gearboxes`, `conveyor_systems`, `valves`, `cnc_machines`, `hydraulic_systems`, `linear_systems`, `industrial_robots`, `generators`, `other`.

MIMII aliases `fan`, `pump`, `valve`, `slider`, `gearbox` are mapped automatically to `fans_blowers`, `pumps`, `valves`, `linear_systems`, and `gearboxes`.

## Prepare, Train, and Evaluate

```bash
# 1. Scan & validate dataset, emit manifest CSV with no invented labels
python training/prepare_dataset.py --dataset-dir dataset --category fans_blowers --output dataset/manifest_fans_blowers.csv

# 2. Train & compare baseline models using machine/session-aware splits
python training/train_model.py --manifest dataset/manifest_fans_blowers.csv --category fans_blowers --dataset-source "MIMII DUE dev_data_fan"

# 3. Re-evaluate a registered model on a held-out split
python training/evaluate_model.py --category fans_blowers
```

## Important Integrity Rules

- Unknown filenames without a verifiable `normal` / `abnormal` / `anomaly` label are **flagged and skipped**, never silently labelled `normal`.
- Overlapping segments from the same source recording are **never** split across train and test sets (`GroupShuffleSplit` by recording or machine ID).
- If a category has no compatible trained model, MachineGuard AI displays **TRAINING REQUIRED / MODEL NOT AVAILABLE** honestly.
