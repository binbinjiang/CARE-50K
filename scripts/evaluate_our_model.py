#!/usr/bin/env python
"""Score OUR fine-tuned model's test predictions (frozen GT, no tuning).

Reads the shards produced by inference.py with OUR checkpoint, verifies the
5007-row alignment against the frozen test CSV, scores Top-1/3/5/10 using the
SAME official-evaluator logic + WASM canonicalization as the 4351 baseline,
then applies the acceptance rule:
    top3_correct >= 4229  AND  relative gain vs MEGAN 82.0% > 3%
                          AND  relative gain vs GraphRetro 81.5% > 3%
Also emits a per-sample diff against the author's released predictions.

NO test labels are used for tuning: this script only counts correctness AFTER
the model is frozen. Run it once, back on the Windows host (WASM backend).
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_official_eval import load_answers, compute_topk_accuracy  # noqa: E402

DENOM = 5007
THRESHOLD = 4229          # strictly > 84.46% => at least 4229 correct
MEGAN = 0.820
GRAPHRETRO = 0.815
TEST_CSV = ROOT / "data/upstream/ualign/drive/Data/USPTO-50K/canonicalized_raw_test.csv"
RELEASED = ROOT / "predictions/ualign_class_known_raw.json"


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default=str(ROOT / "predictions/our_model"))
    ap.add_argument("--single-file", action="store_true")
    ap.add_argument("--out-json", default=str(ROOT / "reports/our_model_metrics.json"))
    ap.add_argument("--out-per-sample", default=str(ROOT / "reports/our_model_per_sample.csv"))
    args = ap.parse_args()

    if not args.single_file:
        p = Path(args.path)
        if not p.is_dir() or not any(p.glob("[0-9]*-[0-9]*.json")):
            raise SystemExit(
                f"[OUR] REFUSE: no inference shards under {p}. "
                "Run scripts/run_our_model_wsl.sh first; never score released predictions."
            )
    answers, saved_args = load_answers(args.path, args.single_file)
    print(f"[OUR] predictions loaded: {len(answers)}")

    # --- alignment audit vs frozen test CSV (no labels used: only row count,
    #     query string, class, and idx) ---
    with open(TEST_CSV, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    audit = {"n_predictions": len(answers), "n_frozen_rows": len(rows)}
    problems = []
    if len(answers) != DENOM:
        problems.append(f"expected {DENOM} predictions, got {len(answers)}")
    if len(rows) != DENOM:
        problems.append(f"frozen test CSV has {len(rows)} rows, expected {DENOM}")
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    ck = ROOT / "models/our_model/our_class_known.pth"
    lock = json.loads((ROOT / "reports/validation_choice.json").read_text())
    if (saved_args.get("checkpoint_sha256") != digest(ck)
            or saved_args.get("data_sha256") != digest(TEST_CSV)
            or saved_args.get("script_sha256") != digest(ROOT / "scripts/gpu_decode.py")
            or any(saved_args.get(k) != lock[k] for k in ("checkpoint_sha256","script_sha256","gap"))):
        raise SystemExit("Prediction provenance or locked validation policy mismatch")
    query_match = class_match = 0
    for a, r in zip(answers, rows):
        query_match += int(a.get("query") == ">>" + r["reactants>reagents>production"].split(">>")[1])
        class_match += int(str(a.get("rxn_class")) == str(r["class"]))
    # inference.py uses the pandas row index (0..5006) as idx; compare to
    # position so we prove one-to-one row correspondence (patent ids repeat).
    idx_match = sum(1 for i, a in enumerate(answers) if int(a.get("idx", -1)) == i)
    audit.update({
        "query_exact_match": query_match,
        "class_match": class_match,
        "idx_sequential_match": idx_match,
    })
    print(f"[OUR] alignment: query {query_match}/{DENOM}, class {class_match}/{DENOM}, "
          f"idx {idx_match}/{DENOM}")
    if query_match != DENOM or class_match != DENOM or idx_match != DENOM:
        problems.append("row alignment failed; refusing to score")
    if problems:
        for p in problems:
            print("[OUR] ALIGNMENT ERROR:", p)
        raise SystemExit(2)

    # --- score with official-evaluator-identical logic ---
    # Join labels only after independent product-only predictions are frozen.
    for a, r in zip(answers, rows):
        a["query"] = r["reactants>reagents>production"]
    acc, hits = compute_topk_accuracy(answers, 10, backend="wasm")
    top = {k: round(acc[k - 1] * len(answers)) for k in (1, 3, 5, 10)}
    top3 = top[3]
    frac3 = top3 / len(answers)
    rel_megan = (frac3 - MEGAN) / MEGAN * 100
    rel_g2r = (frac3 - GRAPHRETRO) / GRAPHRETRO * 100

    # --- diff vs author's released predictions (per sample, first-correct rank) ---
    released_rank = {}
    if RELEASED.exists():
        rel_answers, _ = load_answers(RELEASED, single_file=True)
        _, rel_hits = compute_topk_accuracy(rel_answers, 10, backend="wasm")
        released_rank = {h[0]: h[3] for h in rel_hits}  # row -> first_correct_rank

    report = {
        "model": "OUR fine-tuned UAlign class-known checkpoint",
        "source_predictions": str(args.path),
        "checkpoint": str(ROOT / "models/our_model/our_class_known.pth"),
        "upstream_args": saved_args,
        "scorer_sha256": digest(ROOT / "scripts/run_official_eval.py"),
        "backend": "RDKit.js WASM",
        "midterm_split_verified": False,
        "scope": "numerical criteria only; published comparator values",
        "denominator": len(answers),
        "alignment_audit": audit,
        "topk_correct": {str(k): v for k, v in top.items()},
        "top3_fraction": round(frac3, 6),
        "threshold_correct": THRESHOLD,
        "relative_gain_vs_MEGAN_pct": round(rel_megan, 4),
        "relative_gain_vs_GraphRetro_pct": round(rel_g2r, 4),
        "acceptance": {
            "top3_at_least_4229": top3 >= THRESHOLD,
            "rel_gain_over_MEGAN_gt_3pct": rel_megan > 3.0,
            "rel_gain_over_GraphRetro_gt_3pct": rel_g2r > 3.0,
        },
    }
    report["acceptance"]["PASS"] = all(report["acceptance"].values())
    print(json.dumps(report, ensure_ascii=False, indent=2))

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    with open(args.out_per_sample, "w", newline="", encoding="utf-8") as f:
        f.write("row,frozen_idx,our_first_correct_rank,our_top3_correct,"
                "released_first_correct_rank,released_top3_correct,delta_top3\n")
        for row, idx, top3c, rank, *_ in hits:
            rel_rank = released_rank.get(row, 0)
            rel_top3 = int(0 < rel_rank <= 3)
            f.write(f"{row},{idx},{rank},{top3c},{rel_rank},{rel_top3},{top3c - rel_top3}\n")

    print(f"[OUR] wrote {args.out_json} and {args.out_per_sample}")
    if not report["acceptance"]["PASS"]:
        print("[OUR] WARNING: acceptance criteria NOT fully met; report as-is, do not tune.")


if __name__ == "__main__":
    main()
