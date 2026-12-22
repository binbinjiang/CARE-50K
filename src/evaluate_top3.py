#!/usr/bin/env python3
"""USPTO-50K class-known full reactant-set exact-match evaluator.

This evaluates provided predictions only; it never generates predictions and
never uses ground truth to alter model rankings. Every test sample must have a
unique id; missing, duplicated, invalid, or otherwise unusable predictions are
counted as incorrect. Test labels may only appear in this evaluation module.

Canonicalization is delegated to :mod:`smiles_canon`, which prefers native
RDKit and falls back to the RDKit.js WASM backend when the host blocks native
RDKit DLLs. Gold and predictions always use the same backend, so the exact
match relation is unchanged.
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from smiles_canon import (  # noqa: E402
    backend_info,
    canonical_reactant_set,
    canonicalize_many,
    resolve_backend,
)


def read_jsonl(path):
    result = {}
    with open(path, encoding="utf-8") as stream:
        for ln, raw in enumerate(stream, 1):
            if not raw.strip():
                continue
            entry = json.loads(raw)
            if "id" not in entry:
                raise ValueError(f"{path}:{ln} missing id")
            key = str(entry["id"])
            if key in result:
                raise ValueError(f"{path}:{ln} duplicate id: {key}")
            result[key] = entry
    return result


def prediction_list(entry):
    if "candidates" not in entry or not isinstance(entry["candidates"], list):
        raise ValueError("Prediction record must include a candidates list")
    result = []
    for item in entry["candidates"]:
        if isinstance(item, str):
            result.append(item)
        elif isinstance(item, dict):
            result.append(item.get("reactants", ""))
        else:
            raise ValueError("A prediction candidate must be a string or dict")
    return result


def evaluate(ground_truth, predictions, *, duplicate_policy="unique", backend="auto"):
    """Evaluate ranked predictions. Invalid candidates consume a slot.

    duplicate_policy=unique removes duplicate *valid* canonical sets (not invalid
    candidates); duplicate_policy=raw preserves all ranking slots. Top-3 standard
    may vary between papers; report both if the historical scoring rule is unknown.
    """
    gt_ids, pred_ids = set(ground_truth), set(predictions)
    if gt_ids != pred_ids:
        missing = sorted(gt_ids - pred_ids)[:8]
        extra = sorted(pred_ids - gt_ids)[:8]
        raise ValueError(
            f"Prediction ID mismatch: missing={missing}, extra={extra}; "
            f"counts={len(gt_ids)}/{len(pred_ids)}"
        )

    # One batched canonicalization call keeps the WASM backend efficient.
    pool = []
    for gold in ground_truth.values():
        pool.append(gold.get("reactants"))
        if "product" in gold:
            pool.append(gold["product"])
    for entry in predictions.values():
        if "product" in entry:
            pool.append(entry["product"])
        pool.extend(prediction_list(entry))
    canon_values = canonicalize_many(pool, backend=backend)
    canon = {}
    for key, value in zip(pool, canon_values):
        if isinstance(key, str) and key not in canon:
            canon[key] = value

    def C(value):
        return canon.get(value) if isinstance(value, str) else None

    matches = {k: 0 for k in (1, 3, 5, 10)}
    rows = []
    for key, gold in ground_truth.items():
        expected = C(gold.get("reactants"))
        if expected is None:
            raise ValueError(f"Invalid ground truth reactants for {key}: {gold.get('reactants')}")
        entry = predictions[key]
        if "reaction_class" in entry and "reaction_class" in gold:
            if str(entry["reaction_class"]) != str(gold["reaction_class"]):
                raise ValueError(f"Reaction class mismatch for {key}")
        if "product" in entry and "product" in gold:
            if C(entry["product"]) != C(gold["product"]):
                raise ValueError(f"Product mismatch for {key}")
        seen = set()
        canonical_candidates = []
        for raw in prediction_list(entry):
            cand = C(raw)
            if duplicate_policy == "unique" and cand is not None and cand in seen:
                continue
            if cand is not None:
                seen.add(cand)
            canonical_candidates.append(cand)
            if len(canonical_candidates) == 10:
                break
        first_correct_rank = next(
            (i + 1 for i, c in enumerate(canonical_candidates) if c == expected), None
        )
        for k in matches:
            matches[k] += int(first_correct_rank is not None and first_correct_rank <= k)
        rows.append({
            "id": key,
            "first_correct_rank": first_correct_rank if first_correct_rank is not None else "",
            "top1_correct": int(first_correct_rank is not None and first_correct_rank <= 1),
            "top3_correct": int(first_correct_rank is not None and first_correct_rank <= 3),
            "top5_correct": int(first_correct_rank is not None and first_correct_rank <= 5),
            "top10_correct": int(first_correct_rank is not None and first_correct_rank <= 10),
            "valid_candidates_in_top10": sum(c is not None for c in canonical_candidates),
        })
    n = len(ground_truth)
    if n == 0:
        raise ValueError("Ground truth is empty")
    top3 = matches[3] / n
    baseline_m, baseline_g = 0.82, 0.815
    threshold = baseline_m * 1.03
    metrics = {
        "n_samples": n,
        "duplicate_policy": duplicate_policy,
        "canonicalization": backend_info(backend),
        "topk_correct": {str(k): v for k, v in matches.items()},
        "topk_fraction": {str(k): matches[k] / n for k in matches},
        "relative_improvement_over_MEGAN_pct": 100 * (top3 / baseline_m - 1),
        "relative_improvement_over_GraphRetro_pct": 100 * (top3 / baseline_g - 1),
        "minimum_correct_for_strict_MEGAN_3pct": math.floor(threshold * n) + 1,
        "strictly_greater_than_3pct_over_both": (
            top3 / baseline_m > 1.03 and top3 / baseline_g > 1.03
        ),
        "warning": (
            "Paper-baseline comparison only; true acceptance requires locked 5007 "
            "sample split, protocol match, verified inference, and provenance."
        ),
    }
    return metrics, rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ground-truth", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--expect-n", type=int, default=5007)
    parser.add_argument("--out-json")
    parser.add_argument("--out-per-sample")
    parser.add_argument("--canonical-backend", choices=["auto", "rdkit", "wasm"], default="auto")
    parser.add_argument(
        "--keep-duplicates", action="store_true",
        help="Preserve original rank slots for repeated canonical candidates",
    )
    args = parser.parse_args()
    truth, prediction = read_jsonl(args.ground_truth), read_jsonl(args.predictions)
    if len(truth) != args.expect_n:
        raise SystemExit(
            f"Mismatch sample count: got {len(truth)} != expected {args.expect_n}; refusing to score"
        )
    result, rows = evaluate(
        truth, prediction,
        duplicate_policy="raw" if args.keep_duplicates else "unique",
        backend=resolve_backend(args.canonical_backend),
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    if args.out_per_sample:
        Path(args.out_per_sample).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_per_sample, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
