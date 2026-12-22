#!/usr/bin/env python3
"""Verify SHA256 of the official UAlign release files used in this project.

Expected hashes were computed from the files downloaded from the authors'
Google Drive folder on 2026-11-09 (see reports/data_manifest.md). Any mismatch
aborts the pipeline; no result may be produced from unverified inputs.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data" / "upstream" / "ualign" / "drive"

EXPECTED = {
    "Data/USPTO-50K/raw_test.csv": (
        "072775e19aa42b9c8ab6193f7bbf330c04afe64e0ac427590c610d9419610e2f", 2055496),
    "Data/USPTO-50K/canonicalized_raw_test.csv": (
        "d228d63cfd59d4b1e89f3095b3242ae0f4c99c7d9aeeaf53700e6a1c978ae794", 2035444),
    "predicted_results/USPTO-50K/answer-1711345359.2533984.json": (
        "360090803bf7b5e062d363f8a17b5fd674d6c4f892c80f8eb549febfd9cc832f", 8265925),
    "checkpoints/USPTO-50K/class_known.pth": (
        "4e68f21fa8d81c9b57ef70c455615dd237f88af633e7343ed4fa2a2e7c202cef", 228916647),
    "checkpoints/USPTO-50K/class_known.pkl": (
        "2223a4ee7c9ada06872655ef4cc1025380b72c4a55d03e6d66791b85709995dd", 1216),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    failures = []
    for rel, (expected_hash, expected_size) in EXPECTED.items():
        path = BASE / rel
        if not path.exists():
            failures.append(f"MISSING {rel}")
            continue
        actual_hash, actual_size = sha256(path), path.stat().st_size
        ok = actual_hash == expected_hash and actual_size == expected_size
        print(f"{'OK     ' if ok else 'MISMATCH'} {rel} sha256={actual_hash} bytes={actual_size}")
        if not ok:
            failures.append(f"{rel}: expected {expected_hash}/{expected_size}, got {actual_hash}/{actual_size}")
    if failures:
        print("\nVERIFICATION FAILED:", *failures, sep="\n  ")
        return 1
    print("\nAll official upstream files verified.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
