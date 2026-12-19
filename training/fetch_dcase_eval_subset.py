"""Fetch balanced, CRC32-verified subsets of official DCASE 2023/2024 Task 2 Evaluation datasets.

Maps official nttcslab ground-truth CSV labels strictly verbatim (0 -> normal/, 1 -> abnormal/)
and preserves original WAV filenames and checksums without modifying any audio samples.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import io
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from training.fetch_mimii_due_subset import _download_entry, _fetch_range, _read_zip_directory  # noqa: E402

DCASE_SOURCES: dict[str, dict[str, str]] = {
    "electric_motors": {
        "name": "DCASE 2024 Task 2 BrushlessMotor (Zenodo 11363076)",
        "zip_url": "https://zenodo.org/api/records/11363076/files/eval_data_BrushlessMotor_test.zip/content",
        "gt_csv_url": "https://raw.githubusercontent.com/nttcslab/dcase2024_task2_evaluator/main/ground_truth_data/ground_truth_BrushlessMotor_section_00_test.csv",
        "subfolder": "brushless_motor",
    },
    "compressors": {
        "name": "DCASE 2024 Task 2 AirCompressor (Zenodo 11363076)",
        "zip_url": "https://zenodo.org/api/records/11363076/files/eval_data_AirCompressor_test.zip/content",
        "gt_csv_url": "https://raw.githubusercontent.com/nttcslab/dcase2024_task2_evaluator/main/ground_truth_data/ground_truth_AirCompressor_section_00_test.csv",
        "subfolder": "air_compressor",
    },
    "industrial_robots": {
        "name": "DCASE 2024 Task 2 RoboticArm (Zenodo 11363076)",
        "zip_url": "https://zenodo.org/api/records/11363076/files/eval_data_RoboticArm_test.zip/content",
        "gt_csv_url": "https://raw.githubusercontent.com/nttcslab/dcase2024_task2_evaluator/main/ground_truth_data/ground_truth_RoboticArm_section_00_test.csv",
        "subfolder": "robotic_arm",
    },
    "cnc_machines": {
        "name": "DCASE 2023 Task 2 bandsaw industrial machining (Zenodo 7860847)",
        "zip_url": "https://zenodo.org/api/records/7860847/files/eval_data_bandsaw_test.zip/content",
        "gt_csv_url": "https://raw.githubusercontent.com/nttcslab/dcase2023_task2_evaluator/main/ground_truth_data/ground_truth_bandsaw_section_00_test.csv",
        "subfolder": "bandsaw",
    },
}


def _load_ground_truth_map(gt_csv_url: str) -> dict[str, int]:
    req = urllib.request.Request(gt_csv_url, headers={"User-Agent": "MachineGuardAI/1.0"})
    text = urllib.request.urlopen(req, timeout=30).read().decode("utf-8")
    mapping: dict[str, int] = {}
    for row in csv.reader(io.StringIO(text)):
        if len(row) < 2:
            continue
        fname = row[0].strip()
        try:
            label = int(row[1].strip())
        except ValueError:
            continue
        if fname.endswith(".wav") and label in {0, 1}:
            mapping[fname] = label
    return mapping


def _download_labeled_entry(
    url: str,
    entry: dict[str, Any],
    target_path: Path,
) -> Path:
    if target_path.exists() and target_path.stat().st_size == entry["uncomp_size"]:
        return target_path
    tmp_root = target_path.parent
    tmp_root.mkdir(parents=True, exist_ok=True)
    # Reuse CRC32-verified single-range downloader, then move into exact normal/ or abnormal/ dir
    raw_entry = dict(entry)
    raw_entry["filename"] = target_path.name
    return _download_entry(url, raw_entry, tmp_root)


def fetch_dcase_category(category_slug: str, dataset_dir: Path, per_class: int = 50, workers: int = 2) -> int:
    if category_slug not in DCASE_SOURCES:
        raise ValueError(f"Unsupported category '{category_slug}'. Options: {list(DCASE_SOURCES)}")
    meta = DCASE_SOURCES[category_slug]
    print(f"[{category_slug}] Loading official ground truth labels from {meta['name']}...")
    gt_map = _load_ground_truth_map(meta["gt_csv_url"])
    print(f"[{category_slug}] Ground truth loaded: {len(gt_map)} labelled entries.")

    print(f"[{category_slug}] Reading ZIP central directory from Zenodo...")
    entries = _read_zip_directory(meta["zip_url"])
    normals: list[tuple[dict[str, Any], int]] = []
    abnormals: list[tuple[dict[str, Any], int]] = []
    for e in entries:
        base = Path(e["filename"].replace("\\", "/")).name
        if base not in gt_map:
            continue
        if gt_map[base] == 0:
            normals.append((e, 0))
        else:
            abnormals.append((e, 1))

    normals.sort(key=lambda x: x[0]["filename"])
    abnormals.sort(key=lambda x: x[0]["filename"])
    chosen = normals[:per_class] + abnormals[:per_class]
    est_mb = sum(e["comp_size"] for e, _ in chosen) / (1024 * 1024)
    print(f"[{category_slug}] Selected {len(normals[:per_class])} normal + {len(abnormals[:per_class])} abnormal ({est_mb:.1f} MB compressed).")

    cat_root = dataset_dir / category_slug / meta["subfolder"]
    ok = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = []
        for entry, label in chosen:
            base = Path(entry["filename"].replace("\\", "/")).name
            label_dir = "normal" if label == 0 else "abnormal"
            target_path = cat_root / label_dir / base
            futs.append(pool.submit(_download_labeled_entry, meta["zip_url"], entry, target_path))
        for fut in concurrent.futures.as_completed(futs):
            path = fut.result()
            ok += 1
            if ok % 20 == 0 or ok == len(chosen):
                print(f"[{category_slug}] Downloaded {ok}/{len(chosen)} ({path.parent.name}/{path.name})")
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch verified DCASE 2023/2024 Task 2 labelled WAV subsets.")
    parser.add_argument("--category", required=True, choices=list(DCASE_SOURCES.keys()))
    parser.add_argument("--per-class", type=int, default=50)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--dataset-dir", default=str(BASE_DIR / "dataset"))
    args = parser.parse_args()

    count = fetch_dcase_category(args.category, Path(args.dataset_dir), per_class=args.per_class, workers=args.workers)
    print(f"Done. Total files downloaded/available for {args.category}: {count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
