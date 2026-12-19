"""Dataset scanner, validator, duplicate detector, and metadata extractor for MIMII, MIMII DUE, and custom datasets."""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import soundfile as sf

from src.config import CATEGORY_BY_SLUG, resolve_category_alias

_MACHINE_ID_RE = re.compile(r"(id_\d+|section_\d+)", re.IGNORECASE)
_NORMAL_TOKENS = {"normal"}
_ABNORMAL_TOKENS = {"abnormal", "anomaly", "fault", "faulty", "defect"}


@dataclass
class AudioSampleRecord:
    filepath: str
    category_slug: str
    machine_id: str
    recording_id: str
    label_name: str  # "Normal" | "Abnormal" (or explicit verified subclass)
    label: int  # 0 = Normal, 1 = Abnormal
    domain: str  # "source" | "target" | "unknown"
    split_hint: str  # "train" | "test" | "unspecified"
    source_name: str
    sample_rate: int
    channels: int
    duration_sec: float
    file_size_bytes: int
    sha256: str


@dataclass
class DatasetScanReport:
    dataset_dir: str
    category_filter: str | None
    valid_records: list[AudioSampleRecord] = field(default_factory=list)
    skipped_unknown_label: list[str] = field(default_factory=list)
    skipped_unknown_category: list[str] = field(default_factory=list)
    corrupted_or_invalid: list[dict[str, str]] = field(default_factory=list)
    duplicate_files: list[dict[str, str]] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        by_cat: dict[str, dict[str, int]] = {}
        machines: dict[str, set[str]] = {}
        total_dur = 0.0
        for r in self.valid_records:
            bucket = by_cat.setdefault(r.category_slug, {"Normal": 0, "Abnormal": 0, "total": 0})
            if r.label == 0:
                bucket["Normal"] += 1
            else:
                bucket["Abnormal"] += 1
            bucket["total"] += 1
            machines.setdefault(r.category_slug, set()).add(r.machine_id)
            total_dur += r.duration_sec

        return {
            "dataset_dir": self.dataset_dir,
            "valid_count": len(self.valid_records),
            "total_duration_sec": round(total_dur, 2),
            "by_category": by_cat,
            "distinct_machines": {k: len(v) for k, v in machines.items()},
            "skipped_unknown_label_count": len(self.skipped_unknown_label),
            "skipped_unknown_category_count": len(self.skipped_unknown_category),
            "corrupted_count": len(self.corrupted_or_invalid),
            "duplicate_count": len(self.duplicate_files),
        }

    def to_rows(self) -> list[dict[str, Any]]:
        return [asdict(r) for r in self.valid_records]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _infer_label(path: Path, rel_parts: tuple[str, ...]) -> tuple[str | None, int | None]:
    """Infer strictly verifiable label from directory or MIMII DUE filename tokens.

    Never silently defaults unknown files to Normal.
    """
    lower_parts = [p.lower() for p in rel_parts[:-1]]
    for part in reversed(lower_parts):
        if part in _NORMAL_TOKENS:
            return "Normal", 0
        if part in _ABNORMAL_TOKENS:
            return "Abnormal", 1

    stem_tokens = set(re.split(r"[_\-\s.]+", path.stem.lower()))
    has_norm = bool(stem_tokens & _NORMAL_TOKENS)
    has_abn = bool(stem_tokens & _ABNORMAL_TOKENS)
    if has_norm and not has_abn:
        return "Normal", 0
    if has_abn and not has_norm:
        return "Abnormal", 1
    return None, None


def _infer_machine_id(path: Path, rel_parts: tuple[str, ...]) -> str:
    for part in rel_parts:
        m = _MACHINE_ID_RE.search(part)
        if m:
            return m.group(1).lower()
    m = _MACHINE_ID_RE.search(path.stem)
    if m:
        return m.group(1).lower()
    return "machine_unknown"


def _infer_domain(path: Path, rel_parts: tuple[str, ...]) -> str:
    text = " ".join(p.lower() for p in rel_parts)
    if "source" in text:
        return "source"
    if "target" in text:
        return "target"
    return "unknown"


def _infer_split_hint(rel_parts: tuple[str, ...]) -> str:
    lower = " ".join(p.lower() for p in rel_parts[:-1])
    if "train" in lower:
        return "train"
    if "test" in lower or "eval" in lower:
        return "test"
    return "unspecified"


def scan_dataset_directory(
    dataset_dir: str | Path,
    *,
    category_filter: str | None = None,
    source_name: str = "local_dataset",
    deduplicate: bool = True,
) -> DatasetScanReport:
    """Scan a dataset folder recursively and validate every WAV file and label."""
    root = Path(dataset_dir).resolve()
    report = DatasetScanReport(dataset_dir=str(root), category_filter=category_filter)
    if not root.exists():
        return report

    canonical_filter: str | None = None
    if category_filter:
        canonical_filter = resolve_category_alias(category_filter) or category_filter

    seen_hashes: dict[str, str] = {}
    wav_files = sorted(root.rglob("*.wav"))

    for wav_path in wav_files:
        try:
            rel = wav_path.relative_to(root)
        except ValueError:
            continue
        parts = rel.parts
        if len(parts) < 2:
            if canonical_filter and canonical_filter in CATEGORY_BY_SLUG:
                cat_slug = canonical_filter
            else:
                report.skipped_unknown_category.append(str(rel))
                continue
        else:
            cat_slug = resolve_category_alias(parts[0])
            if cat_slug is None:
                # Try second folder level (e.g., dev_data/fan/...)
                cat_slug = resolve_category_alias(parts[1]) if len(parts) >= 3 else None
            if cat_slug is None:
                if canonical_filter and canonical_filter in CATEGORY_BY_SLUG:
                    cat_slug = canonical_filter
                else:
                    report.skipped_unknown_category.append(str(rel))
                    continue

        if canonical_filter and cat_slug != canonical_filter:
            continue

        label_name, label = _infer_label(wav_path, parts)
        if label_name is None or label is None:
            report.skipped_unknown_label.append(str(rel))
            continue

        try:
            file_size = wav_path.stat().st_size
            if file_size <= 0:
                report.corrupted_or_invalid.append({"file": str(rel), "reason": "Empty file (0 bytes)"})
                continue
            info = sf.info(str(wav_path))
            if info.frames <= 0 or info.samplerate <= 0 or info.channels <= 0:
                report.corrupted_or_invalid.append({"file": str(rel), "reason": "Zero frames or invalid header"})
                continue
            duration = float(info.frames / info.samplerate)
            if duration < 0.25:
                report.corrupted_or_invalid.append({"file": str(rel), "reason": f"Too short ({duration:.2f}s)"})
                continue
            digest = _sha256_file(wav_path)
        except Exception as exc:
            report.corrupted_or_invalid.append({"file": str(rel), "reason": str(exc)})
            continue

        if digest in seen_hashes:
            report.duplicate_files.append({"file": str(rel), "duplicate_of": seen_hashes[digest]})
            if deduplicate:
                continue
        else:
            seen_hashes[digest] = str(rel)

        machine_id = _infer_machine_id(wav_path, parts)
        recording_id = f"{cat_slug}:{machine_id}:{wav_path.stem}:{digest[:8]}"
        report.valid_records.append(
            AudioSampleRecord(
                filepath=str(wav_path),
                category_slug=cat_slug,
                machine_id=machine_id,
                recording_id=recording_id,
                label_name=label_name,
                label=label,
                domain=_infer_domain(wav_path, parts),
                split_hint=_infer_split_hint(parts),
                source_name=source_name,
                sample_rate=int(info.samplerate),
                channels=int(info.channels),
                duration_sec=round(duration, 4),
                file_size_bytes=file_size,
                sha256=digest,
            )
        )

    return report
