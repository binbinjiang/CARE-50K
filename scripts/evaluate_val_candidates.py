#!/usr/bin/env python3
"""Evaluate val candidates from scripts/run_val_inference.sh.

Two purposes:
  1. Sanity-check that WSL inference reproduces the official TEST predictions'
     quality profile (class-known, same checkpoint), proving the pipeline works.
  2. Provide IN-DOMAIN (same dataset, class known) candidates for a follow-up
     reranker experiment. This is the only legitimate place where reaction
     class can be used as a reranker feature.

Does NOT read test predictions or test GT.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from smiles_canon import canonical_reactant_set  # noqa: E402

VAL_CAND = ROOT / "predictions" / "ualign_val"
VAL_CSV = ROOT / "data" / "upstream" / "ualign" / "drive" / "Data" / "USPTO-50K" / "raw_val.csv"
OUT = ROOT / "reports" / "val_inference_check.json"
TRAIN_OUT = ROOT / "data" / "rerank" / "val_labeled.jsonl"


def main() -> int:
    shards = sorted(VAL_CAND.glob("*.json"))
    if not shards:
        raise SystemExit(f"no val shards under {VAL_CAND}; run scripts/run_val_inference.sh in WSL first")
    answers = []
    for p in shards:
        answers.extend(json.loads(p.read_text(encoding="utf-8"))["answer"])
    print(f"loaded {len(answers)} val predictions from {[p.name for p in shards]}")

    with open(VAL_CSV, encoding="utf-8", newline="") as f:
        val_rows = list(csv.DictReader(f))
    if len(answers) != len(val_rows):
        raise SystemExit(f"count mismatch: {len(answers)} predictions vs {len(val_rows)} val rows")

    counts = {1: 0, 3: 0, 5: 0, 10: 0}
    TRAIN_OUT.parent.mkdir(parents=True, exist_ok=True)
    n_written = 0
    mismatches = []
    with open(TRAIN_OUT, "w", encoding="utf-8") as fout:
        for i, (a, row) in enumerate(zip(answers, val_rows)):
            if int(a.get("idx", i)) != i:
                mismatches.append(f"row {i}: idx={a.get('idx')}")
            gt_raw = row["reactants>reagents>production"].split(">>")[0]
            gt = canonical_reactant_set(gt_raw)
            cands = a["answer"]
            probs = a["prob"]
            hitted = [1 if canonical_reactant_set(c) == gt else 0 for c in cands]
            first = next((j + 1 for j, v in enumerate(hitted) if v), 0)
            for k in counts:
                if first and first <= k:
                    counts[k] += 1
            fout.write(json.dumps({
                "product": a["query"].split(">>")[1] if ">>" in a["query"] else "",
                "reaction_class": int(row["class"]),
                "candidates": cands,
                "probs": probs,
                "labels": hitted,
                "source": "USPTO-50K val, class-known independent inference",
            }, ensure_ascii=False) + "\n")
            n_written += 1

    report = {
        "n_val_samples": len(answers),
        "n_labeled_samples_written": n_written,
        "topk_correct": counts,
        "topk_accuracy": {k: v / len(answers) for k, v in counts.items()},
        "idx_mismatches": mismatches[:20],
        "labeled_output": str(TRAIN_OUT.relative_to(ROOT)),
        "note": "class-known val candidates; valid in-domain training source for reranker",
    }
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
