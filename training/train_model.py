"""Train, compare, evaluate, version, and register category-specific ML models without leakage."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import soundfile as sf
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.audio_processing import preprocess_audio, segment_audio  # noqa: E402
from src.config import (  # noqa: E402
    CATEGORY_BY_SLUG,
    MODEL_STATUS_AVAILABLE,
    config,
    resolve_category_alias,
)
from src.database import init_db, record_model_evaluation, register_model_entry  # noqa: E402
from src.feature_extraction import extract_features  # noqa: E402
from training.dataset_loader import scan_dataset_directory  # noqa: E402


def _load_manifest_rows(manifest_path: Path, category_slug: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with manifest_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("category_slug") == category_slug:
                row["label"] = int(row["label"])
                row["sample_rate"] = int(row["sample_rate"])
                row["channels"] = int(row["channels"])
                row["duration_sec"] = float(row["duration_sec"])
                rows.append(row)
    return rows


def _build_feature_dataset(
    rows: list[dict[str, Any]],
    preprocessing_config: dict[str, Any],
    feature_config: dict[str, Any],
    max_segments_per_file: int = 5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Extract fixed-window acoustic features while retaining recording and machine group IDs."""
    X_list: list[np.ndarray] = []
    y_list: list[int] = []
    rec_groups: list[str] = []
    machine_groups: list[str] = []
    feature_names: list[str] = []

    win_sec = float(preprocessing_config["window_duration_sec"])
    hop_sec = float(preprocessing_config["hop_duration_sec"])

    for idx, row in enumerate(rows):
        wav_path = Path(row["filepath"])
        if not wav_path.exists():
            continue
        try:
            audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
            processed, target_sr = preprocess_audio(audio, sr, preprocessing_config)
            segments = segment_audio(processed, target_sr, window_duration_sec=win_sec, hop_duration_sec=hop_sec, pad_short=True)
            if not segments:
                continue
            if max_segments_per_file > 0 and len(segments) > max_segments_per_file:
                pick = np.linspace(0, len(segments) - 1, max_segments_per_file, dtype=int)
                segments = [segments[i] for i in pick]
            for seg in segments:
                vec, names = extract_features(seg, target_sr, feature_config)
                X_list.append(vec)
                y_list.append(int(row["label"]))
                rec_groups.append(str(row["recording_id"]))
                machine_groups.append(str(row["machine_id"]))
                if not feature_names:
                    feature_names = names
        except Exception as exc:
            print(f"Skipping {wav_path.name}: {exc}", file=sys.stderr)
            continue

        if (idx + 1) % 50 == 0:
            print(f"Processed {idx + 1}/{len(rows)} recordings...")

    if not X_list:
        raise RuntimeError("Feature extraction produced zero samples.")
    return (
        np.vstack(X_list),
        np.asarray(y_list, dtype=int),
        np.asarray(rec_groups),
        np.asarray(machine_groups),
        feature_names,
    )


def _split_leak_free(
    y: np.ndarray,
    rec_groups: np.ndarray,
    machine_groups: np.ndarray,
    test_size: float = 0.25,
    seed: int = 42,
    split_mode: str = "auto",
) -> tuple[np.ndarray, np.ndarray, str]:
    """Split strictly without overlapping segment leakage.

    - split_mode='machine': forces GroupShuffleSplit by machine_id (cross-machine generalization).
    - split_mode='recording': forces GroupShuffleSplit by recording_id (unseen recordings from fleet).
    - split_mode='auto': uses machine_id when >= 4 distinct machines exist, otherwise recording_id.
    """
    unique_machines = np.unique(machine_groups)
    use_machine = (split_mode == "machine") or (split_mode == "auto" and len(unique_machines) >= 4)
    if use_machine and len(unique_machines) >= 3:
        splitter = GroupShuffleSplit(n_splits=10, test_size=test_size, random_state=seed)
        for tr_idx, te_idx in splitter.split(y, y, groups=machine_groups):
            if len(np.unique(y[tr_idx])) == 2 and len(np.unique(y[te_idx])) == 2:
                return tr_idx, te_idx, "GroupShuffleSplit(machine_id)"

    unique_recs = np.unique(rec_groups)
    if len(unique_recs) < 4:
        raise RuntimeError(f"Insufficient distinct recordings ({len(unique_recs)}) for a held-out split.")
    splitter = GroupShuffleSplit(n_splits=20, test_size=test_size, random_state=seed)
    for tr_idx, te_idx in splitter.split(y, y, groups=rec_groups):
        if len(np.unique(y[tr_idx])) == 2 and len(np.unique(y[te_idx])) == 2:
            return tr_idx, te_idx, "GroupShuffleSplit(recording_id)"

    raise RuntimeError("Could not produce a leak-free train/test split containing both Normal and Abnormal classes.")


def _evaluate_supervised(
    model: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
    labels: list[str] = ["Normal", "Abnormal"],
) -> dict[str, Any]:
    y_pred = model.predict(X_test)
    roc_auc: float | None = None
    brier: float | None = None
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_test)[:, 1]
        if len(np.unique(y_test)) == 2:
            roc_auc = float(roc_auc_score(y_test, probs))
            brier = float(brier_score_loss(y_test, probs))
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1]).tolist()
    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": roc_auc,
        "brier_score": brier,
        "confusion_matrix": cm,
        "labels": labels,
    }


def _evaluate_isolation_forest(
    pipe: Pipeline,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> dict[str, Any]:
    raw_pred = pipe.predict(X_test)
    y_pred = np.where(raw_pred == -1, 1, 0)
    roc_auc: float | None = None
    if hasattr(pipe, "decision_function") and len(np.unique(y_test)) == 2:
        scores = -pipe.decision_function(X_test)
        roc_auc = float(roc_auc_score(y_test, scores))
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1]).tolist()
    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": roc_auc,
        "brier_score": None,
        "confusion_matrix": cm,
        "labels": ["Normal", "Abnormal"],
    }


def train_category_model(
    *,
    category_slug: str,
    rows: list[dict[str, Any]],
    dataset_source: str,
    version: str | None = None,
    sample_rate: int = 16000,
    window_duration_sec: float = 2.0,
    hop_duration_sec: float = 1.0,
    max_segments_per_file: int = 5,
    test_size: float = 0.25,
    calibrate: bool = False,
    split_mode: str = "auto",
    rich_features: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Full leak-free training, model comparison, versioning, and registry update."""
    if category_slug not in CATEGORY_BY_SLUG:
        raise ValueError(f"Unknown category slug: {category_slug}")

    preprocessing_config = {
        "sample_rate": int(sample_rate),
        "mono": True,
        "normalize_audio": bool(config.normalize_audio),
        "highpass_cutoff_hz": 0.0,
        "window_duration_sec": float(window_duration_sec),
        "hop_duration_sec": float(hop_duration_sec),
    }
    feature_config = {
        "sample_rate": int(sample_rate),
        "n_mfcc": int(config.n_mfcc),
        "n_fft": int(config.n_fft),
        "hop_length": int(config.hop_length),
        "include_chroma": bool(config.include_chroma),
        "include_deltas": bool(rich_features),
        "n_mel_bands": 16 if rich_features else 0,
        "stats": ["mean", "std", "min", "max"],
    }

    print(f"Extracting acoustic features for '{category_slug}' from {len(rows)} recordings...")
    X, y, rec_groups, machine_groups, feature_names = _build_feature_dataset(
        rows, preprocessing_config, feature_config, max_segments_per_file=max_segments_per_file
    )

    tr_idx, te_idx, split_strategy = _split_leak_free(
        y, rec_groups, machine_groups, test_size=test_size, seed=seed, split_mode=split_mode
    )
    # Shuffle training rows deterministically so inner CV folds are never ordered by class/section
    rng = np.random.default_rng(seed)
    tr_idx = rng.permutation(tr_idx)
    X_train, y_train = X[tr_idx], y[tr_idx]
    X_test, y_test = X[te_idx], y[te_idx]
    inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)

    class_dist = {
        "train_normal": int(np.sum(y_train == 0)),
        "train_abnormal": int(np.sum(y_train == 1)),
        "test_normal": int(np.sum(y_test == 0)),
        "test_abnormal": int(np.sum(y_test == 1)),
        "total_recordings": int(len(np.unique(rec_groups))),
        "total_machines": int(len(np.unique(machine_groups))),
    }

    candidates: list[tuple[str, str, str, Any]] = [
        (
            "RandomForestClassifier",
            "Random Forest",
            "classifier",
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", RandomForestClassifier(n_estimators=200, max_depth=16, class_weight="balanced", random_state=seed, n_jobs=-1)),
            ]),
        ),
        (
            "SVC",
            "SVM (RBF)",
            "classifier",
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", CalibratedClassifierCV(SVC(kernel="rbf", C=2.0, class_weight="balanced", random_state=seed), cv=inner_cv, ensemble=False)),
            ]),
        ),
        (
            "KNeighborsClassifier",
            "K-Nearest Neighbors",
            "classifier",
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", KNeighborsClassifier(n_neighbors=min(5, max(1, len(y_train) // 4)), weights="distance")),
            ]),
        ),
    ]

    comparison: list[dict[str, Any]] = []
    best_entry: tuple[float, float, float, str, str, str, Any, dict[str, Any]] | None = None

    for algo_id, display_name, mtype, pipe in candidates:
        pipe.fit(X_train, y_train)
        metrics = _evaluate_supervised(pipe, X_test, y_test)
        comparison.append({
            "algorithm": algo_id,
            "model_name": display_name,
            "model_type": mtype,
            **{k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items() if k not in {"confusion_matrix", "labels"}},
        })
        score_key = (metrics["f1_score"], metrics["recall"], metrics["accuracy"])
        if best_entry is None or score_key > best_entry[:3]:
            best_entry = (*score_key, algo_id, display_name, mtype, pipe, metrics)

    # Optional IsolationForest anomaly-detection baseline trained ONLY on Normal training samples
    normal_mask = y_train == 0
    if int(np.sum(normal_mask)) >= 10:
        iso_pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", IsolationForest(n_estimators=200, contamination="auto", random_state=seed, n_jobs=-1)),
        ])
        iso_pipe.fit(X_train[normal_mask])
        iso_metrics = _evaluate_isolation_forest(iso_pipe, X_test, y_test)
        comparison.append({
            "algorithm": "IsolationForest",
            "model_name": "Isolation Forest (Normal-only)",
            "model_type": "anomaly_detector",
            **{k: round(v, 4) if isinstance(v, float) else v for k, v in iso_metrics.items() if k not in {"confusion_matrix", "labels"}},
        })

    assert best_entry is not None
    _, _, _, best_algo, best_name, best_type, best_model, best_metrics = best_entry

    is_calibrated = False
    calibration_method: str | None = None
    if best_algo == "SVC":
        # SVC is already wrapped with 3-fold shuffled sigmoid calibration inside the pipeline
        is_calibrated = True
        calibration_method = "sigmoid (3-fold shuffled StratifiedKFold inside pipeline)"
    elif calibrate and best_type == "classifier" and np.min(np.bincount(y_train)) >= 3:
        cal_model = CalibratedClassifierCV(best_model, method="sigmoid", cv=inner_cv)
        cal_model.fit(X_train, y_train)
        cal_metrics = _evaluate_supervised(cal_model, X_test, y_test)
        raw_brier = best_metrics.get("brier_score")
        cal_brier = cal_metrics.get("brier_score")
        raw_auc = best_metrics.get("roc_auc") or 0.0
        cal_auc = cal_metrics.get("roc_auc") or 0.0
        # Keep calibration only if it does not degrade ranking/F1 or Brier score severely
        if cal_auc >= raw_auc - 0.05 and cal_metrics["f1_score"] >= best_metrics["f1_score"] - 0.08 and (
            raw_brier is None or cal_brier is None or cal_brier <= raw_brier + 0.02
        ):
            best_model = cal_model
            best_metrics = cal_metrics
            is_calibrated = True
            calibration_method = "sigmoid (3-fold shuffled StratifiedKFold on train split)"
        else:
            is_calibrated = False
            calibration_method = None

    model_version = version or f"v{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    out_dir = config.models_dir / category_slug / model_version
    out_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = out_dir / "model.joblib"
    metadata_path = out_dir / "metadata.json"
    eval_path = out_dir / "evaluation.json"

    joblib.dump(best_model, artifact_path)

    metadata = {
        "category_slug": category_slug,
        "version": model_version,
        "model_name": best_name,
        "algorithm": best_algo,
        "model_type": best_type,
        "artifact_filename": "model.joblib",
        "supported_labels": ["Normal", "Abnormal"],
        "label_mapping": {"0": "Normal", "1": "Abnormal"},
        "feature_names": feature_names,
        "preprocessing_config": preprocessing_config,
        "feature_config": feature_config,
        "is_calibrated": is_calibrated,
        "calibration_method": calibration_method,
        "decision_threshold": 0.5,
        "evaluation_completed": True,
        "dataset_source": dataset_source,
        "split_strategy": split_strategy,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "notes": f"Selected from {len(comparison)} compared models by held-out F1-score ({best_metrics['f1_score']:.4f}).",
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    evaluation_payload = {
        "category_slug": category_slug,
        "version": model_version,
        "model_name": best_name,
        "algorithm": best_algo,
        "dataset_source": dataset_source,
        "dataset_info": (
            f"{class_dist['total_recordings']} recordings across {class_dist['total_machines']} machine ID(s); "
            f"{len(X_train)} train / {len(X_test)} test segments."
        ),
        "split_strategy": split_strategy,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "class_distribution": class_dist,
        **best_metrics,
        "comparison": comparison,
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
    }
    eval_path.write_text(json.dumps(evaluation_payload, indent=2), encoding="utf-8")

    init_db()
    reg_entry = register_model_entry(
        category_slug=category_slug,
        model_name=best_name,
        algorithm=best_algo,
        version=model_version,
        artifact_path=str(artifact_path.resolve()),
        metadata_path=str(metadata_path.resolve()),
        status=MODEL_STATUS_AVAILABLE,
        is_active=True,
        is_calibrated=is_calibrated,
        supported_labels=["Normal", "Abnormal"],
        feature_count=len(feature_names),
        sample_rate=sample_rate,
        window_duration_sec=window_duration_sec,
        preprocessing_config=preprocessing_config,
        notes=metadata["notes"],
    )
    record_model_evaluation(
        model_registry_id=reg_entry["id"],
        category_slug=category_slug,
        model_name=best_name,
        version=model_version,
        dataset_source=dataset_source,
        dataset_info=evaluation_payload["dataset_info"],
        split_strategy=split_strategy,
        train_samples=evaluation_payload["train_samples"],
        test_samples=evaluation_payload["test_samples"],
        class_distribution=class_dist,
        accuracy=best_metrics["accuracy"],
        precision=best_metrics["precision"],
        recall=best_metrics["recall"],
        f1_score=best_metrics["f1_score"],
        roc_auc=best_metrics["roc_auc"],
        brier_score=best_metrics["brier_score"],
        confusion_matrix=best_metrics["confusion_matrix"],
        labels=best_metrics["labels"],
        comparison=comparison,
    )

    print(f"Registered model {best_name} ({model_version}) for '{category_slug}'.")
    print(json.dumps(evaluation_payload, indent=2))
    return evaluation_payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Train a category-specific MachineGuard AI model.")
    parser.add_argument("--category", required=True, help="Category slug or alias (e.g. fans_blowers, fan).")
    parser.add_argument("--manifest", default=None, help="Path to manifest CSV generated by prepare_dataset.py.")
    parser.add_argument("--dataset-dir", default=None, help="Scan dataset directory directly if no manifest supplied.")
    parser.add_argument("--dataset-source", default="local_dataset", help="Dataset provenance description.")
    parser.add_argument("--version", default=None, help="Optional explicit model version tag.")
    parser.add_argument("--sample-rate", type=int, default=config.sample_rate)
    parser.add_argument("--window-sec", type=float, default=config.window_duration_sec)
    parser.add_argument("--hop-sec", type=float, default=config.hop_duration_sec)
    parser.add_argument("--max-segments", type=int, default=5)
    parser.add_argument("--test-size", type=float, default=0.25)
    parser.add_argument("--calibrate", action="store_true", help="Fit sigmoid probability calibration on train split.")
    parser.add_argument("--rich-features", action="store_true", help="Add delta-MFCC and 16 log-mel band statistics (236 total features).")
    parser.add_argument("--split-mode", choices=["auto", "machine", "recording"], default="auto", help="Leak-free group split mode.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cat_slug = resolve_category_alias(args.category) or args.category
    if args.manifest:
        rows = _load_manifest_rows(Path(args.manifest), cat_slug)
    elif args.dataset_dir:
        report = scan_dataset_directory(args.dataset_dir, category_filter=cat_slug, source_name=args.dataset_source)
        rows = report.to_rows()
    else:
        print("Provide either --manifest or --dataset-dir.", file=sys.stderr)
        return 1

    if not rows:
        print(f"No validated training recordings found for category '{cat_slug}'.", file=sys.stderr)
        return 1

    train_category_model(
        category_slug=cat_slug,
        rows=rows,
        dataset_source=args.dataset_source,
        version=args.version,
        sample_rate=args.sample_rate,
        window_duration_sec=args.window_sec,
        hop_duration_sec=args.hop_sec,
        max_segments_per_file=args.max_segments,
        test_size=args.test_size,
        calibrate=args.calibrate,
        split_mode=args.split_mode,
        rich_features=args.rich_features,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
