"""CLI tool to validate an industrial audio dataset and emit a clean manifest CSV."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.config import resolve_category_alias  # noqa: E402
from training.dataset_loader import scan_dataset_directory  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate and prepare MachineGuard AI audio dataset manifest.")
    parser.add_argument("--dataset-dir", type=str, default=str(BASE_DIR / "dataset"), help="Root directory containing audio folders.")
    parser.add_argument("--category", type=str, default=None, help="Optional machine category slug or alias (e.g. fan, fans_blowers).")
    parser.add_argument("--source-name", type=str, default="local_dataset", help="Dataset provenance label.")
    parser.add_argument("--output", type=str, default=None, help="Output manifest CSV path.")
    args = parser.parse_args()

    cat_slug = resolve_category_alias(args.category) if args.category else None
    report = scan_dataset_directory(args.dataset_dir, category_filter=cat_slug, source_name=args.source_name)
    summary = report.summary()
    print(json.dumps(summary, indent=2))

    if not report.valid_records:
        print("No valid labelled WAV recordings found. Manifest was not written.", file=sys.stderr)
        return 1

    out_path = Path(args.output) if args.output else Path(args.dataset_dir) / f"manifest_{cat_slug or 'all'}.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = report.to_rows()
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Manifest saved to: {out_path} ({len(rows)} validated recordings)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
