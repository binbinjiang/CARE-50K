#!/usr/bin/env python3
"""Build labeled reranker training data from UAlign's PUBLISHED predictions.

Source: data/upstream/ualign/drive/predicted_results/USPTO-{MIT,FULL}/*.json
Each answer record has:
  query    = '<ground-truth reactants with atom maps>>product with atom maps>'
  answer   = 10 candidate reactant SMILES (atom maps stripped)
  prob     = 10 corresponding UAlign logits

Label: candidate is correct iff its canonical full reactant set equals the
canonical GT reactant set (taken from query.split('>>')[0], atom maps stripped).

CRITICAL ISOLATION:
  - This script NEVER reads the USPTO-50K test predictions or test GT.
  - Training data comes only from OTHER datasets (MIT, FULL) published by UAlign.
  - USPTO-50K val candidates, when produced, are a separate evaluation source.
  - Therefore no test label enters training, feature design, or model selection.

Cross-dataset caveat: MIT/FULL predictions are class-UNKNOWN (args.use_class=False),
while our target is class-KNOWN. We therefore do NOT use reaction_class as a
training feature from these shards; it is reserved for the val-based in-domain
check. This limitation is documented in reports/originality_report.md.

Output: data/rerank/train_mitfull.jsonl
  one line per sample: {product, class: -1, candidates, probs, labels}
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from smiles_canon import strip_atom_maps  # noqa: E402

SRC = ROOT / "data" / "upstream" / "ualign" / "drive" / "predicted_results"
OUT = ROOT / os.environ.get("RERANK_OUT", "data/rerank/train_mitfull.jsonl")
MAX_PER_DATASET = int(os.environ.get("RERANK_MAX_PER_DATASET", "12000"))


def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    shards = sorted(SRC.glob("USPTO-MIT/*.json")) + sorted(SRC.glob("USPTO-FULL/*.json"))
    if not shards:
        raise SystemExit(f"no prediction shards found under {SRC}")
    print(f"source shards: {[p.name for p in shards]}")

    # Cap per dataset with deterministic stride so we keep the whole range.
    # IMPORTANT: all SMILES (products, GT reactants, candidates) go into ONE
    # WASM batch. Calling canonical_reactant_set per row would spawn thousands
    # of Node processes and take hours.
    selected = []
    for shard in shards:
        ds = shard.parent.name
        info = json.loads(shard.read_text(encoding="utf-8"))
        answers = info["answer"]
        stride = max(1, len(answers) // MAX_PER_DATASET)
        chosen = answers[::stride][:MAX_PER_DATASET]
        selected.extend(chosen)
        print(f"  {ds}/{shard.name}: selected {len(chosen)} of {len(answers)} (stride {stride})", flush=True)
    print(f"total selected: {len(selected)}", flush=True)

    pool: list[str] = []
    spans = []
    for a in selected:
        query = a["query"]
        if ">>" not in query:
            continue
        gt_raw, product_raw = query.split(">>", 1)
        start = len(pool)
        pool.append(strip_atom_maps(product_raw))
        pool.append(strip_atom_maps(gt_raw))
        pool.extend(strip_atom_maps(c) for c in a["answer"])
        spans.append((start, a))
    print(f"canonicalizing {len(pool)} SMILES via WASM ...", flush=True)

    from smiles_canon import canonicalize_many
    canon = canonicalize_many(pool, backend="auto")
    print("canonicalization done", flush=True)

    out_rows = 0
    n_correct_total = 0
    with open(OUT, "w", encoding="utf-8") as fout:
        for start, a in spans:
            product = canon[start]
            gt_set = canon[start + 1]
            candidates = canon[start + 2: start + 2 + len(a["answer"])]
            if not product or not gt_set:
                continue
            labels = [1 if c == gt_set else 0 for c in candidates]
            n_correct_total += sum(labels)
            rec = {
                "product": product,
                "reaction_class": -1,
                "candidates": candidates,
                "probs": a["prob"],
                "labels": labels,
                "source": "USPTO-MIT/FULL published predictions",
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out_rows += 1

    print(f"wrote {out_rows} labeled samples to {OUT.relative_to(ROOT)}")
    print(f"correct candidates: {n_correct_total} / {out_rows * 10}")
    import collections
    pos = collections.Counter()
    with open(OUT, encoding="utf-8") as fin:
        for line in fin:
            labels = json.loads(line)["labels"]
            first = next((i + 1 for i, v in enumerate(labels) if v), 0)
            pos[first] += 1
    print("first-correct-rank distribution:", dict(sorted(pos.items())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
