#!/usr/bin/env python3
"""Protocol robustness: Top-K under two independent canonicalization policies.

A genuine result must not depend on how fragments are canonicalized or ordered.
We recompute exact-match counts under:
  * whole-molecule canonicalization (UAlign `canonical_smiles`), and
  * per-fragment canonicalization + lexicographic sort (original project scorer),
each with raw rank slots and with duplicate removal.

Only the official raw-slot / whole-molecule number is used for acceptance.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from smiles_canon import canonicalize_many  # noqa: E402


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    gt = load(ROOT / "real" / "ground_truth.jsonl")
    pred = load(ROOT / "predictions" / "ualign_class_known_normalized.jsonl")
    assert len(gt) == len(pred) == 5007
    pred_by_id = {r["id"]: r for r in pred}

    pool = []
    for g in gt:
        pool.append(g["reactants"])
    for p in pred:
        pool.extend(c["reactants"] for c in p["candidates"])

    results = {}
    for mode in ("whole", "per-fragment"):
        values = canonicalize_many(pool, mode=mode)
        assert len(values) == len(pool)
        canon = dict(zip(pool, values))
        gold = [canon[g["reactants"]] for g in gt]
        candidates = [
            [canon[c["reactants"]] for c in pred_by_id[g["id"]]["candidates"][:10]]
            for g in gt
        ]
        for policy in ("raw", "unique"):
            counts = {k: 0 for k in (1, 3, 5, 10)}
            for expected, cands in zip(gold, candidates):
                seen = set()
                ranked = []
                for cand in cands:
                    if policy == "unique" and cand is not None and cand in seen:
                        continue
                    if cand is not None:
                        seen.add(cand)
                    ranked.append(cand)
                    if len(ranked) == 10:
                        break
                rank = next((i + 1 for i, c in enumerate(ranked) if c == expected), None)
                for k in counts:
                    counts[k] += int(rank is not None and rank <= k)
            results[f"{mode}|{policy}"] = {
                "topk_correct": {str(k): v for k, v in counts.items()},
                "top3_fraction": counts[3] / 5007,
            }

    out = {
        "n_samples": 5007,
        "purpose": "verify the exact-match result is invariant to canonicalization policy",
        "configurations": results,
        "top3_correct_set": sorted({v["topk_correct"]["3"] for v in results.values()}),
        "note": (
            "Whole-molecule + raw slots is the official UAlign protocol and the "
            "headline acceptance number. Other configurations are diagnostics."
        ),
    }
    (ROOT / "reports" / "protocol_robustness.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
