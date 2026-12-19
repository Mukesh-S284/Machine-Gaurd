"""Fetch a compact, balanced, CRC32-verified subset of Hitachi MIMII DUE (Zenodo 4740355) via HTTP Range.

This avoids downloading full 1–11 GB archives while preserving 100% authentic, unmodified
industrial machine WAV recordings and original filenames/labels.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import re
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.config import resolve_category_alias  # noqa: E402

MIMII_DUE_ARCHIVES: dict[str, tuple[str, str]] = {
    "fans_blowers": ("fan", "https://zenodo.org/api/records/4740355/files/dev_data_fan.zip/content"),
    "pumps": ("pump", "https://zenodo.org/api/records/4740355/files/dev_data_pump.zip/content"),
    "valves": ("valve", "https://zenodo.org/api/records/4740355/files/dev_data_valve.zip/content"),
    "linear_systems": ("slider", "https://zenodo.org/api/records/4740355/files/dev_data_slider.zip/content"),
    "gearboxes": ("gearbox", "https://zenodo.org/api/records/4740355/files/dev_data_gearbox.zip/content"),
}

_SECTION_RE = re.compile(r"(section_\d+|id_\d+)", re.IGNORECASE)


def _fetch_range(url: str, start: int, end: int, retries: int = 6) -> bytes:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url,
                headers={
                    "Range": f"bytes={start}-{end}",
                    "User-Agent": "MachineGuardAI/1.0 (Academic/PredictiveMaintenance)",
                },
            )
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = resp.read()
            expected = end - start + 1
            if len(data) != expected:
                raise IOError(f"Short range read: expected {expected}, got {len(data)}")
            return data
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code == 429:
                retry_after = exc.headers.get("Retry-After")
                wait_s = int(retry_after) if (retry_after and retry_after.isdigit()) else min(30, 4 * (attempt + 1))
                time.sleep(wait_s)
            else:
                time.sleep(2.0 * (attempt + 1))
        except Exception as exc:
            last_err = exc
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"Failed range fetch {start}-{end}: {last_err}") from last_err


def _read_zip_directory(url: str) -> list[dict[str, Any]]:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "MachineGuardAI/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        total_size = int(resp.headers["Content-Length"])

    tail_len = min(65536, total_size)
    tail = _fetch_range(url, total_size - tail_len, total_size - 1)
    eocd = tail.rfind(b"PK\x05\x06")
    if eocd < 0:
        raise RuntimeError("ZIP End-Of-Central-Directory signature not found.")

    _disk, _cd_disk, _n_disk, _n_total, cd_size, cd_offset, _cmt = struct.unpack(
        "<HHHHIIH", tail[eocd + 4 : eocd + 22]
    )
    cd = _fetch_range(url, cd_offset, cd_offset + cd_size - 1)

    entries: list[dict[str, Any]] = []
    pos = 0
    while pos + 46 <= len(cd) and cd[pos : pos + 4] == b"PK\x01\x02":
        (
            comp_method,
            _mod_time,
            _mod_date,
            crc32,
            comp_size,
            uncomp_size,
            fn_len,
            ex_len,
            cm_len,
            _disk_start,
            _int_attr,
            _ext_attr,
            local_hdr_offset,
        ) = struct.unpack("<HHHIIIHHHHHII", cd[pos + 10 : pos + 46])
        filename = cd[pos + 46 : pos + 46 + fn_len].decode("utf-8", errors="replace")
        entries.append(
            {
                "filename": filename,
                "comp_method": comp_method,
                "crc32": crc32,
                "comp_size": comp_size,
                "uncomp_size": uncomp_size,
                "local_hdr_offset": local_hdr_offset,
            }
        )
        pos += 46 + fn_len + ex_len + cm_len
    return entries


def _download_entry(url: str, entry: dict[str, Any], out_root: Path) -> Path:
    rel_name = entry["filename"].replace("\\", "/").lstrip("/")
    target = (out_root / rel_name).resolve()
    if out_root.resolve() not in target.parents:
        raise RuntimeError(f"Unsafe archive entry path: {rel_name}")
    if target.exists() and target.stat().st_size == entry["uncomp_size"]:
        return target

    lh_off = entry["local_hdr_offset"]
    # Single combined range request (local header + filename + up to 64 bytes extra + payload)
    fn_hint = len(entry["filename"].encode("utf-8"))
    est_end = lh_off + 30 + fn_hint + 64 + entry["comp_size"] - 1
    combined = _fetch_range(url, lh_off, est_end)
    if combined[:4] != b"PK\x03\x04":
        raise RuntimeError(f"Invalid local header for {rel_name}")
    fn_len, ex_len = struct.unpack("<HH", combined[26:30])
    rel_data_start = 30 + fn_len + ex_len
    rel_data_end = rel_data_start + entry["comp_size"]
    if rel_data_end <= len(combined):
        comp_bytes = combined[rel_data_start:rel_data_end]
    else:
        data_start = lh_off + rel_data_start
        comp_bytes = _fetch_range(url, data_start, data_start + entry["comp_size"] - 1)
    time.sleep(0.25)

    if entry["comp_method"] == 0:
        raw = comp_bytes
    elif entry["comp_method"] == 8:
        raw = zlib.decompress(comp_bytes, -zlib.MAX_WBITS)
    else:
        raise RuntimeError(f"Unsupported ZIP compression method {entry['comp_method']} for {rel_name}")

    calc_crc = zlib.crc32(raw) & 0xFFFFFFFF
    if calc_crc != entry["crc32"]:
        raise RuntimeError(f"CRC32 mismatch for {rel_name}: expected {entry['crc32']:#x}, got {calc_crc:#x}")

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(raw)
    return target


def _select_balanced(entries: list[dict[str, Any]], per_class: int) -> list[dict[str, Any]]:
    by_label_sec: dict[str, dict[str, list[dict[str, Any]]]] = {"normal": collections.defaultdict(list), "anomaly": collections.defaultdict(list)}
    for e in entries:
        fn = e["filename"].lower()
        if not fn.endswith(".wav"):
            continue
        sec_m = _SECTION_RE.search(fn)
        sec = sec_m.group(1) if sec_m else "section_00"
        if "anomaly" in fn:
            by_label_sec["anomaly"][sec].append(e)
        elif "normal" in fn:
            by_label_sec["normal"][sec].append(e)

    selected: list[dict[str, Any]] = []
    for label in ("normal", "anomaly"):
        secs = sorted(by_label_sec[label].keys())
        if not secs:
            continue
        buckets = [sorted(by_label_sec[label][s], key=lambda x: x["filename"]) for s in secs]
        picked = 0
        idx = 0
        while picked < per_class:
            progressed = False
            for b in buckets:
                if idx < len(b) and picked < per_class:
                    selected.append(b[idx])
                    picked += 1
                    progressed = True
            if not progressed:
                break
            idx += 1
    return selected


def fetch_category(category_slug: str, dataset_dir: Path, per_class: int = 30, workers: int = 4) -> int:
    if category_slug not in MIMII_DUE_ARCHIVES:
        raise ValueError(f"Category '{category_slug}' has no configured MIMII DUE archive. Available: {list(MIMII_DUE_ARCHIVES)}")
    alias, url = MIMII_DUE_ARCHIVES[category_slug]
    print(f"[{category_slug}] Reading ZIP central directory from Zenodo ({alias})...")
    entries = _read_zip_directory(url)
    chosen = _select_balanced(entries, per_class=per_class)
    est_mb = sum(e["comp_size"] for e in chosen) / (1024 * 1024)
    print(f"[{category_slug}] Selected {len(chosen)} balanced WAV entries ({est_mb:.1f} MB compressed). Downloading...")

    out_root = dataset_dir / category_slug
    out_root.mkdir(parents=True, exist_ok=True)
    ok = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_download_entry, url, e, out_root) for e in chosen]
        for fut in concurrent.futures.as_completed(futs):
            path = fut.result()
            ok += 1
            if ok % 15 == 0 or ok == len(chosen):
                print(f"[{category_slug}] Downloaded {ok}/{len(chosen)} ({path.name})")
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch a compact verified MIMII DUE WAV subset from Zenodo.")
    parser.add_argument("--category", required=True, help="Category slug or alias (fans_blowers, pumps, valves, linear_systems, gearboxes).")
    parser.add_argument("--per-class", type=int, default=30, help="Recordings per class (normal / anomaly).")
    parser.add_argument("--workers", type=int, default=4, help="Parallel HTTP range downloads.")
    parser.add_argument("--dataset-dir", default=str(BASE_DIR / "dataset"))
    args = parser.parse_args()

    slug = resolve_category_alias(args.category) or args.category
    count = fetch_category(slug, Path(args.dataset_dir), per_class=args.per_class, workers=args.workers)
    print(f"Done. Total files available in subset: {count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
