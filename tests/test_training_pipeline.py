"""Tests for dataset scanning, label verification, duplicate detection, and leak-free splitting."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from tests.conftest import make_sine_signal, make_wav_bytes
from training.dataset_loader import scan_dataset_directory
from training.train_model import _split_leak_free


def test_dataset_loader_skips_unknown_and_deduplicates(tmp_path: Path) -> None:
    fan_dir = tmp_path / "fan" / "test"
    fan_dir.mkdir(parents=True)

    norm_bytes = make_wav_bytes(make_sine_signal(200.0, 1.0, 16000, seed=1), 16000)
    abn_bytes = make_wav_bytes(make_sine_signal(1500.0, 1.0, 16000, seed=2), 16000)

    (fan_dir / "section_00_target_test_normal_0001.wav").write_bytes(norm_bytes)
    (fan_dir / "section_00_target_test_normal_dup.wav").write_bytes(norm_bytes)  # duplicate SHA-256
    (fan_dir / "section_00_target_test_anomaly_0001.wav").write_bytes(abn_bytes)
    (fan_dir / "section_00_unlabelled_clip_0001.wav").write_bytes(make_wav_bytes(make_sine_signal(300.0, 1.0, 16000, seed=3), 16000))
    (fan_dir / "section_00_normal_corrupt.wav").write_bytes(b"corrupt")

    report = scan_dataset_directory(tmp_path, category_filter="fans_blowers", deduplicate=True)
    summary = report.summary()
    assert summary["valid_count"] == 2
    assert summary["duplicate_count"] == 1
    assert summary["skipped_unknown_label_count"] == 1
    assert summary["corrupted_count"] == 1
    assert summary["by_category"]["fans_blowers"]["Normal"] == 1
    assert summary["by_category"]["fans_blowers"]["Abnormal"] == 1


def test_leak_free_split_keeps_recording_groups_disjoint() -> None:
    y = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
    rec_groups = np.array(["r1", "r1", "r2", "r2", "r3", "r3", "r4", "r4", "r5", "r5", "r6", "r6"])
    machine_groups = np.array(["id_00"] * 12)
    tr, te, strategy = _split_leak_free(y, rec_groups, machine_groups, test_size=0.33, seed=42)
    assert "GroupShuffleSplit" in strategy
    assert set(rec_groups[tr]).isdisjoint(set(rec_groups[te]))
    assert len(np.unique(y[tr])) == 2
    assert len(np.unique(y[te])) == 2
