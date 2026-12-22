#!/usr/bin/env python3
"""Score independently inferred UAlign predictions against the FROZEN 5007 GT.

Run this on the Windows host AFTER `bash scripts/run_inference_wsl.sh` succeeded
and its shards were written to predictions/ualign_independent/. It deliberately
reuses the SAME canonicalization backend (RDKit.js WASM 2026.09.2) as the
released-prediction evaluation so that any difference is attributable to the
predictions, not to a scorer swap.

Outputs (all real, no synthetic fallbacks):
  predictions/ualign_independent_normalized.jsonl
  reports/independent_metrics.json            unified scorer, raw rank slots
  reports/independent_per_sample.csv
  reports/independent_official_eval.json      official evaluator port
  reports/independent_official_per_sample.csv
  reports/independent_vs_released.json        per-sample diff vs released preds
"""
from __future__ import annotations

import csv
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

SHARD_DIR = ROOT / "predictions" / "ualign_independent"
CANON_TEST = ROOT / "data" / "upstream" / "ualign" / "drive" / "Data" / "USPTO-50K" / "canonicalized_raw_test.csv"
GT = ROOT / "real" / "ground_truth.jsonl"
RELEASED_PER_SAMPLE = ROOT / "reports" / "per_sample_top3.csv"
SHARD_RE = re.compile(r"^\d+-\d+\.json$")


def fail(msg: str) -> None:
    raise SystemExit(f"REFUSING TO SCORE: {msg}")


def load_shards() -> list[dict]:
    if not SHARD_DIR.is_dir():
        fail(f"no inference output at {SHARD_DIR}. Run scripts/run_inference_wsl.sh in WSL first.")
    files = sorted(p for p in SHARD_DIR.iterdir() if SHARD_RE.match(p.name))
    if not files:
        fail(f"no '<start>-<end>.json' shards found under {SHARD_DIR}")
    answers, args = [], None
    for path in files:
        with open(path, encoding="utf-8") as f:
            info = json.load(f)
        answers.extend(info["answer"])
        args = args or info.get("args", {})
    print(f"loaded {len(answers)} predictions from {len(files)} shard(s): {[p.name for p in files]}")
    print(f"inference args: {json.dumps({k: args.get(k) for k in ('use_class', 'beams', 'seed', 'max_len', 'checkpoint')}, ensure_ascii=False)}")
    return answers


def main() -> int:
    answers = load_shards()
    if len(answers) != 5007:
        fail(f"expected exactly 5007 predictions, got {len(answers)}")

    if not CANON_TEST.exists():
        fail(f"missing official test CSV for alignment check: {CANON_TEST}")
    with open(CANON_TEST, encoding="utf-8", newline="") as f:
        test_rows = list(csv.DictReader(f))
    if len(test_rows) != 5007:
        fail(f"official test CSV has {len(test_rows)} rows, expected 5007")

    with open(GT, encoding="utf-8") as f:
        gt = [json.loads(line) for line in f if line.strip()]
    if len(gt) != 5007:
        fail(f"frozen GT has {len(gt)} rows, expected 5007")

    # Alignment audit: row order, product query and reaction class must all match.
    problems = []
    for i, (a, row, g) in enumerate(zip(answers, test_rows, gt)):
        if int(a.get("idx", i)) != i:
            problems.append(f"row {i}: idx={a.get('idx')} != {i}")
        if a.get("query") != row["reactants>reagents>production"]:
            problems.append(f"row {i}: query does not match canonicalized_raw_test.csv")
        if int(a.get("rxn_class", -1)) != int(g["reaction_class"]):
            problems.append(f"row {i}: rxn_class {a.get('rxn_class')} != GT {g['reaction_class']}")
        if len(a.get("answer", [])) != len(a.get("prob", [])):
            problems.append(f"row {i}: answer/prob length mismatch")
    if problems:
        fail("alignment audit failed:\n  " + "\n  ".join(problems[:20]) + f"\n  ({len(problems)} total)")
    print("alignment audit: 5007/5007 rows OK (idx, query, rxn_class, answer/prob lengths)")

    # Unified format, keeping the official (already reranked) candidate order.
    out_jsonl = ROOT / "predictions" / "ualign_independent_normalized.jsonl"
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for i, (a, g) in enumerate(zip(answers, gt)):
            rec = {
                "id": f"{i:06d}",
                "product": g["product"],
                "reaction_class": g["reaction_class"],
                "model": "UAlign-official-class_known-independent",
                "candidates": [
                    {"reactants": s, "score": p}
                    for s, p in zip(a["answer"], a["prob"])
                ],
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"wrote {out_jsonl.relative_to(ROOT)}")

    backend = ["--canonical-backend", "wasm"]
    # Unified scorer against the frozen GT, raw rank slots (official protocol).
    print("\n=== unified scorer (raw slots) ===")
    subprocess.run([
        sys.executable, str(ROOT / "src" / "evaluate_top3.py"),
        "--ground-truth", str(GT),
        "--predictions", str(out_jsonl),
        "--expect-n", "5007", "--keep-duplicates", *backend,
        "--out-json", str(ROOT / "reports" / "independent_metrics.json"),
        "--out-per-sample", str(ROOT / "reports" / "independent_per_sample.csv"),
    ], check=True, cwd=str(ROOT))

    # Official evaluator port on the same shards (independent cross-check).
    print("\n=== official evaluator port ===")
    subprocess.run([
        sys.executable, str(ROOT / "scripts" / "run_official_eval.py"),
        "--path", str(SHARD_DIR), "--top-k", "1", "3", "5", "10", *backend,
        "--out-json", str(ROOT / "reports" / "independent_official_eval.json"),
        "--out-per-sample", str(ROOT / "reports" / "independent_official_per_sample.csv"),
    ], check=True, cwd=str(ROOT))

    # Per-sample diff against the author's released predictions.
    with open(ROOT / "reports" / "independent_per_sample.csv", encoding="utf-8", newline="") as f:
        ind = {r["id"]: r for r in csv.DictReader(f)}
    with open(RELEASED_PER_SAMPLE, encoding="utf-8", newline="") as f:
        rel = {r["id"]: r for r in csv.DictReader(f)}
    if set(ind) != set(rel) or len(ind) != 5007:
        fail("per-sample id sets differ from released evidence")

    rank_diff, top3_diff, gained, lost = [], [], [], []
    for sid in sorted(ind):
        ir, rr = ind[sid]["first_correct_rank"], rel[sid]["official_first_correct_rank"]
        if ir != rr:
            rank_diff.append({"id": sid, "independent": ir, "released": rr})
        it, rt = int(ind[sid]["top3_correct"]), int(rel[sid]["official_top3_correct"])
        if it != rt:
            top3_diff.append(sid)
            (gained if it > rt else lost).append(sid)

    metrics = json.loads((ROOT / "reports" / "independent_metrics.json").read_text(encoding="utf-8"))
    official = json.loads((ROOT / "reports" / "independent_official_eval.json").read_text(encoding="utf-8"))
    ind_correct = int(metrics["topk_correct"]["3"])
    rel_correct = sum(int(r["official_top3_correct"]) for r in rel.values())
    threshold = 4229
    summary = {
        "n_samples": 5007,
        "independent_top3_correct": ind_correct,
        "independent_top3_fraction": ind_correct / 5007,
        "released_top3_correct": rel_correct,
        "official_evaluator_port_top3_correct": official.get("topk_correct", {}).get("3"),
        "threshold_correct": threshold,
        "independent_passes_numeric_criteria": ind_correct >= threshold,
        "delta_vs_released": ind_correct - rel_correct,
        "per_sample_first_correct_rank_disagreements": len(rank_diff),
        "per_sample_top3_disagreements": len(top3_diff),
        "newly_correct_ids": gained,
        "newly_wrong_ids": lost,
        "rank_disagreement_examples": rank_diff[:20],
        "alignment_audit": "5007/5007 rows: idx, query, rxn_class, answer/prob lengths all match frozen GT",
        "canonicalization_backend": "RDKit.js WASM 2026.09.2 (identical to released-prediction evaluation)",
        "note": (
            "These are truly independent checkpoint-inference predictions, NOT the author's "
            "precomputed predictions. Per blockers.md B6, the pinned 2026 refactor branch may "
            "not exactly reproduce the released 2024 checkpoint's hyperparameters; differences "
            "must be reported, not hidden or reconciled by post-hoc tuning on test data."
        ),
    }
    dest = ROOT / "reports" / "independent_vs_released.json"
    dest.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\n=== SUMMARY ===")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("rank_disagreement_examples", "note")}, ensure_ascii=False, indent=2))
    print(f"\nwrote {dest.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
