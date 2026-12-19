"""Evaluate a registered category-specific MachineGuard AI model on held-out audio or view saved metrics."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.audio_processing import preprocess_audio, segment_audio  # noqa: E402
from src.config import resolve_category_alias  # noqa: E402
from src.database import init_db, list_model_evaluations  # noqa: E402
from src.feature_extraction import extract_features  # noqa: E402
from src.model_registry import load_model_for_category  # noqa: E402
from training.dataset_loader import scan_dataset_directory  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate a MachineGuard AI category model.")
    parser.add_argument("--category", required=True, help="Category slug or alias.")
    parser.add_argument("--eval-dir", default=None, help="Optional held-out WAV directory to evaluate against.")
    args = parser.parse_args()

    init_db()
    cat_slug = resolve_category_alias(args.category) or args.category
    bundle, msg = load_model_for_category(cat_slug)
    if bundle is None:
        print(f"Model unavailable for '{cat_slug}': {msg}", file=sys.stderr)
        return 1

    if not args.eval_dir:
        evals = list_model_evaluations(category_slug=cat_slug)
        if not evals:
            print("No stored evaluation records found for this category.")
            return 1
        print(json.dumps(evals[0], indent=2, default=str))
        return 0

    report = scan_dataset_directory(args.eval_dir, category_filter=cat_slug, source_name="held_out_eval")
    if not report.valid_records:
        print("No valid labelled WAV recordings found in --eval-dir.", file=sys.stderr)
        return 1

    y_true: list[int] = []
    y_pred: list[int] = []
    probs: list[float] = []

    for rec in report.valid_records:
        audio, sr = sf.read(rec.filepath, dtype="float32", always_2d=True)
        processed, target_sr = preprocess_audio(audio, sr, bundle.preprocessing_config)
        segs = segment_audio(
            processed,
            target_sr,
            window_duration_sec=bundle.preprocessing_config.get("window_duration_sec", 2.0),
            hop_duration_sec=bundle.preprocessing_config.get("hop_duration_sec", 1.0),
            pad_short=True,
        )
        seg_probs: list[float] = []
        seg_preds: list[int] = []
        for seg in segs:
            vec, _ = extract_features(seg, target_sr, bundle.feature_config)
            x = vec.reshape(1, -1)
            if bundle.model_type == "anomaly_detector":
                seg_preds.append(1 if int(bundle.model.predict(x)[0]) == -1 else 0)
            elif hasattr(bundle.model, "predict_proba"):
                p = float(bundle.model.predict_proba(x)[0][1])
                seg_probs.append(p)
                seg_preds.append(1 if p >= bundle.decision_threshold else 0)
            else:
                seg_preds.append(int(bundle.model.predict(x)[0]))
        y_true.append(rec.label)
        if seg_probs:
            mean_p = float(np.mean(seg_probs))
            probs.append(mean_p)
            y_pred.append(1 if mean_p >= bundle.decision_threshold else 0)
        else:
            y_pred.append(1 if sum(seg_preds) > len(seg_preds) / 2.0 else 0)

    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    out = {
        "category_slug": cat_slug,
        "model_name": bundle.model_name,
        "version": bundle.version,
        "eval_recordings": len(yt),
        "accuracy": float(accuracy_score(yt, yp)),
        "precision": float(precision_score(yt, yp, zero_division=0)),
        "recall": float(recall_score(yt, yp, zero_division=0)),
        "f1_score": float(f1_score(yt, yp, zero_division=0)),
        "roc_auc": float(roc_auc_score(yt, probs)) if probs and len(np.unique(yt)) == 2 else None,
        "brier_score": float(brier_score_loss(yt, probs)) if probs and len(np.unique(yt)) == 2 else None,
        "confusion_matrix": confusion_matrix(yt, yp, labels=[0, 1]).tolist(),
    }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
