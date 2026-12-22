#!/usr/bin/env python3
"""ONE-SHOT frozen-model evaluation of the reranker on USPTO-50K test.

Protocol (strict):
  1. This script may ONLY be run after src/rerank_model.py has produced and
     saved the trained models. It loads those files read-only.
  2. No parameter, feature, ablation choice, or threshold may be changed after
     seeing the numbers printed here. Any change requires re-training on the
     cross-dataset source and a fresh one-shot evaluation, and must be reported.
  3. The sample set is exactly the frozen 5007 rows; no exclusions.
  4. Ground truth for scoring comes ONLY from real/ground_truth.jsonl (frozen
     by scripts/prepare_ualign_data.py), which was built before any reranker
     work began. The test predictions' embedded `query` is used for the
     alignment audit only, never for feature computation.

Outputs:
  reports/rerank_test_metrics.json
  reports/rerank_test_per_sample.csv
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rerank_features import sample_features, canonicalize_batch  # noqa: E402
import lightgbm as lgb  # noqa: E402

PRED = ROOT / "predictions" / "ualign_class_known_normalized.jsonl"
GT = ROOT / "real" / "ground_truth.jsonl"
MODEL_DIR = ROOT / "models" / "rerank"
ABLATION_REPORT = ROOT / "reports" / "rerank_ablation.json"
OUT_JSON = ROOT / "reports" / "rerank_test_metrics.json"
OUT_CSV = ROOT / "reports" / "rerank_test_per_sample.csv"
EXPECT_N = 5007


def main() -> int:
    if not ABLATION_REPORT.exists():
        raise SystemExit("refusing: rerank_ablation.json missing; train/freeze the model first")
    ablation = json.loads(ABLATION_REPORT.read_text(encoding="utf-8"))
    preds = [json.loads(line) for line in PRED.open(encoding="utf-8") if line.strip()]
    truth = [json.loads(line) for line in GT.open(encoding="utf-8") if line.strip()]
    if len(preds) != EXPECT_N or len(truth) != EXPECT_N:
        raise SystemExit(f"refusing: expected {EXPECT_N} rows, got pred={len(preds)} gt={len(truth)}")
    if [p["id"] for p in preds] != [t["id"] for t in truth]:
        raise SystemExit("refusing: prediction/GT id order mismatch")

    # Cache features once with a single WASM batch; shared by all ablations.
    print("computing test features (no labels used) ...")
    # Build canonical batch from product + candidates, reusing the scorer's order.
    pseudo = [{"product": t["product"], "candidates": [c["reactants"] for c in p["candidates"]]}
              for p, t in zip(preds, truth)]
    canon_cache = ROOT / "data" / "rerank" / "test_canon.json"
    if canon_cache.exists():
        canon = json.loads(canon_cache.read_text(encoding="utf-8"))
        if len(canon) != len(pseudo):
            canon = None
    else:
        canon = None
    if canon is None:
        canon = canonicalize_batch(pseudo)
        canon_cache.write_text(json.dumps(canon, ensure_ascii=False), encoding="utf-8")
    rows_by_sample = []
    for (p, t), pc in zip(zip(preds, truth), canon):
        rows = sample_features(
            t["product"], [c["reactants"] for c in p["candidates"]],
            [c["score"] for c in p["candidates"]],
            reaction_class=t["reaction_class"], _precanonical=pc,
        )
        rows_by_sample.append(rows)
    print(f"features ready for {len(rows_by_sample)} samples")

    # Pre-canonicalize GT reactants ONCE (same backend as candidates/canon).
    from smiles_canon import canonicalize_many
    print("canonicalizing GT reactants in one batch ...")
    gt_canon = canonicalize_many([t["reactants"] for t in truth], backend="auto")
    # hit matrices: candidate canonical set (from cached canon) == GT canonical
    hits = []
    for pc, gt in zip(canon, gt_canon):
        hits.append([c == gt for c in pc[1:]])

    result = {
        "protocol": "frozen model, one-shot evaluation; no test-based tuning",
        "n_samples": EXPECT_N,
        "threshold_correct": 4229,
        "training_source": ablation["source"],
        "note": "Reranker trained on OTHER datasets' published predictions; "
                "USPTO-50K test labels used only here, once, for scoring.",
        "ablations": {},
    }
    per_sample_rows = []

    for name, info in ablation["ablations"].items():
        model_path = ROOT / info["model_file"]
        if not model_path.exists():
            raise SystemExit(f"refusing: missing frozen model {model_path}")
        # LightGBM C layer cannot open non-ASCII paths; copy to ASCII temp first.
        import tempfile, shutil
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as tf:
            tmp_path = Path(tf.name)
        shutil.copyfile(model_path, tmp_path)
        try:
            model = lgb.Booster(model_file=str(tmp_path))
        finally:
            tmp_path.unlink(missing_ok=True)
        features = info["features"]
        counts = {1: 0, 3: 0, 5: 0, 10: 0}
        base_counts = {1: 0, 3: 0, 5: 0, 10: 0}
        for sid, (rows, p, t, hit) in enumerate(zip(rows_by_sample, preds, truth, hits)):
            X = np.asarray([[r[f] for f in features] for r in rows], dtype=np.float64)
            scores = model.predict(X)
            order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
            first_rerank = next((i + 1 for i, idx in enumerate(order) if hit[idx]), 0)
            first_base = next((i + 1 for i, v in enumerate(hit) if v), 0)
            for k in counts:
                if first_rerank and first_rerank <= k:
                    counts[k] += 1
                if first_base and first_base <= k:
                    base_counts[k] += 1
            if name == "base":
                per_sample_rows.append({
                    "id": t["id"],
                    "source_patent_id": t.get("source_patent_id", ""),
                    "reaction_class": t["reaction_class"],
                    "u_align_first_correct_rank": first_base,
                    "rerank_first_correct_rank": first_rerank,
                    "u_align_top3_correct": int(bool(first_base and first_base <= 3)),
                    "rerank_top3_correct": int(bool(first_rerank and first_rerank <= 3)),
                })
        result["ablations"][name] = {
            "features": features,
            "u_align_topk": base_counts,
            "reranked_topk": counts,
            "top3_delta": counts[3] - base_counts[3],
            "top3_accuracy": counts[3] / EXPECT_N,
            "passes_4229_threshold": counts[3] >= 4229,
        }
        print(f"{name}: UAlign top3={base_counts[3]}, reranked top3={counts[3]} "
              f"(delta {counts[3] - base_counts[3]:+d})")

    OUT_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_sample_rows[0].keys()))
        writer.writeheader()
        writer.writerows(per_sample_rows)
    print(f"wrote {OUT_JSON.relative_to(ROOT)} and {OUT_CSV.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
