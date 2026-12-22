#!/usr/bin/env python3
"""Build the frozen 5007-sample ground truth and normalized UAlign predictions.

Sources (all official UAlign release assets, see reports/data_manifest.md):
  Data/USPTO-50K/raw_test.csv                                  (labels)
  Data/USPTO-50K/canonicalized_raw_test.csv                     (model inputs)
  predicted_results/USPTO-50K/answer-1711345359.2533984.json   (class-known predictions)

Ground truth is built from the ORIGINAL raw_test.csv, never from the reaction
string embedded in the prediction file. The embedded ``query`` is used only to
audit one-to-one correspondence. Model inputs contain only product SMILES and
reaction class; labels are confined to the evaluation module.

Patent ids are NOT unique (586 duplicated ids), so ``id`` is the zero-padded
CSV row index. Every one of the 5007 rows is kept; duplicate products are not
collapsed.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from smiles_canon import canonicalize_many, backend_info, strip_atom_maps  # noqa: E402

BASE = ROOT / "data" / "upstream" / "ualign" / "drive"
RAW_TEST = BASE / "Data" / "USPTO-50K" / "raw_test.csv"
CAN_TEST = BASE / "Data" / "USPTO-50K" / "canonicalized_raw_test.csv"
OFFICIAL = BASE / "predicted_results" / "USPTO-50K" / "answer-1711345359.2533984.json"
CKPT = BASE / "checkpoints" / "USPTO-50K" / "class_known.pth"
TOKEN = BASE / "checkpoints" / "USPTO-50K" / "class_known.pkl"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    for p in (RAW_TEST, CAN_TEST, OFFICIAL, CKPT, TOKEN):
        if not p.exists():
            raise SystemExit(f"missing official source file: {p}")

    raw_rows = list(csv.DictReader(open(RAW_TEST, encoding="utf-8", newline="")))
    can_rows = list(csv.DictReader(open(CAN_TEST, encoding="utf-8", newline="")))
    with open(OFFICIAL, encoding="utf-8") as f:
        official = json.load(f)
    answers = official["answer"]
    args = official.get("args", {})

    n = 5007
    assert len(raw_rows) == len(can_rows) == len(answers) == n, "row count mismatch, refusing"

    # ---- hard structural assertions -------------------------------------
    assert args.get("use_class") is True, "not the class-known result file"
    assert "class_known.pth" in str(args.get("checkpoint", "")), "wrong checkpoint"
    assert all(a["idx"] == i for i, a in enumerate(answers)), "prediction idx not row-aligned"
    assert all(a["query"] == c["reactants>reagents>production"]
               for a, c in zip(answers, can_rows)), "query != canonicalized test row"
    assert all(str(a["rxn_class"]) == r["class"] == c["class"]
               for a, r, c in zip(answers, raw_rows, can_rows)), "reaction class mismatch"
    assert all(r["id"] == c["id"] for r, c in zip(raw_rows, can_rows)), "patent id row mismatch"
    assert all(len(a["answer"]) == 10 and len(a["prob"]) == 10 for a in answers), "beam != 10"
    assert all(":" not in p for a in answers for p in a["answer"]), "atom map leaked into predictions"

    # ---- chemical equivalence: raw vs canonicalized (map reassignment) --
    pool = []
    for r, c in zip(raw_rows, can_rows):
        rr, rp = r["reactants>reagents>production"].split(">>")
        cr, cp = c["reactants>reagents>production"].split(">>")
        pool.extend([rr, rp, cr, cp])
    values = canonicalize_many(pool, backend="auto")
    eq_reactants = eq_products = 0
    for i in range(n):
        rr, rp, cr, cp = values[4 * i:4 * i + 4]
        eq_reactants += int(rr is not None and rr == cr)
        eq_products += int(rp is not None and rp == cp)

    # GT vs the reaction string embedded in the official prediction file
    query_reactants = [a["query"].split(">>")[0] for a in answers]
    raw_reactants = [r["reactants>reagents>production"].split(">>")[0] for r in raw_rows]
    query_canon = canonicalize_many(query_reactants, backend="auto")
    raw_canon = canonicalize_many(raw_reactants, backend="auto")
    eq_gt = sum(1 for a, b in zip(query_canon, raw_canon) if a is not None and a == b)

    # ---- duplicate-product audit ----------------------------------------
    product_strings = [c["reactants>reagents>production"].split(">>")[1] for c in can_rows]
    product_counts = Counter(product_strings)
    patent_counts = Counter(r["id"] for r in raw_rows)

    # ---- write frozen artifacts ------------------------------------------
    gt_path = ROOT / "real" / "ground_truth.jsonl"
    pred_path = ROOT / "predictions" / "ualign_class_known_normalized.jsonl"
    raw_copy = ROOT / "predictions" / "ualign_class_known_raw.json"
    gt_path.parent.mkdir(parents=True, exist_ok=True)
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    with open(gt_path, "w", encoding="utf-8") as gf, open(pred_path, "w", encoding="utf-8") as pf:
        for i, (r, c, a) in enumerate(zip(raw_rows, can_rows, answers)):
            uid = f"{i:06d}"
            product_input = strip_atom_maps(c["reactants>reagents>production"].split(">>")[1])
            reactants_gt = r["reactants>reagents>production"].split(">>")[0]
            cls = int(r["class"])
            gf.write(json.dumps({
                "id": uid,
                "product": product_input,
                "reaction_class": cls,
                "reactants": reactants_gt,
                "source_patent_id": r["id"],
                "source_row": i,
            }, ensure_ascii=False) + "\n")
            pf.write(json.dumps({
                "id": uid,
                "product": product_input,
                "reaction_class": cls,
                "model": "UAlign-official-class_known-precomputed",
                "candidates": [
                    {"reactants": smi, "score": float(prob)}
                    for smi, prob in zip(a["answer"], a["prob"])
                ],
            }, ensure_ascii=False) + "\n")
    raw_copy.write_bytes(OFFICIAL.read_bytes())

    audit = {
        "n_rows": n,
        "source_files": {
            "raw_test.csv": {"sha256": sha256(RAW_TEST), "bytes": RAW_TEST.stat().st_size},
            "canonicalized_raw_test.csv": {"sha256": sha256(CAN_TEST), "bytes": CAN_TEST.stat().st_size},
            "answer-1711345359.2533984.json": {"sha256": sha256(OFFICIAL), "bytes": OFFICIAL.stat().st_size},
            "class_known.pth": {"sha256": sha256(CKPT), "bytes": CKPT.stat().st_size},
            "class_known.pkl": {"sha256": sha256(TOKEN), "bytes": TOKEN.stat().st_size},
        },
        "upstream_args": args,
        "row_alignment": {
            "idx_sequential_0_to_5006": True,
            "query_equals_canonicalized_test_row": n,
            "reaction_class_matches_raw_and_canonicalized": n,
            "patent_id_matches_raw_and_canonicalized": n,
            "candidates_per_sample": 10,
            "probabilities_per_sample": 10,
        },
        "chemistry_equivalence": {
            "raw_vs_canonicalized_reactants_identical": eq_reactants,
            "raw_vs_canonicalized_products_identical": eq_products,
            "gt_raw_vs_prediction_embedded_query_identical": eq_gt,
            "interpretation": (
                "The canonicalization step only reassigns atom-map numbers; it does "
                "not change molecules. Ground truth from raw_test.csv and the "
                "prediction file's embedded query describe the same reactions."
            ),
        },
        "uniqueness": {
            "unique_patent_ids": len(patent_counts),
            "duplicated_patent_ids": sum(1 for v in patent_counts.values() if v > 1),
            "max_repeat_per_patent_id": max(patent_counts.values()),
            "unique_product_strings": len(product_counts),
            "rows_with_duplicate_product": sum(v for v in product_counts.values() if v > 1),
            "id_policy": "zero-padded CSV row index 000000..005006; all 5007 rows retained",
        },
        "leakage_audit": {
            "atom_maps_in_predictions": 0,
            "model_input": (
                "UAlign InferenceDataset.get_augmented_products takes only the "
                "product side of '>>', calls clear_map_number(prod), then "
                "smiles2graph(prod, with_amap=False); reaction class supplied "
                "separately. No reactant SMILES used as input."
            ),
            "labels_used_only_for_scoring": True,
        },
        "canonicalization": backend_info("auto"),
        "midterm_files": {
            "status": "NOT_PRESENT_IN_WORKSPACE",
            "detail": (
                "No midterm split file, ground truth, 5007xTopK prediction file or "
                "checkpoint was found. Split/sample-level equality with the midterm "
                "cannot be proven from local files; only the 5007 count and the "
                "USPTO-50K identity can be established."
            ),
        },
        "outputs": {
            "ground_truth": str(gt_path.relative_to(ROOT)),
            "normalized_predictions": str(pred_path.relative_to(ROOT)),
            "raw_official_predictions": str(raw_copy.relative_to(ROOT)),
        },
    }
    out = ROOT / "reports" / "data_consistency_audit.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
