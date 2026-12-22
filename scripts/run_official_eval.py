#!/usr/bin/env python3
"""Faithful metric port of UAlign's official ``evaluate_answer.py``.

Original upstream logic (newgnn @ 536f7a605590, evaluate_answer.py:65-82):

    reac, _ = query.split('>>')
    real_ans = clear_map_number(reac)          # canonical, atom maps removed
    for idx, pred in enumerate(single['answer'][:beam]):
        if canonical_smiles(pred) == real_ans:
            opt[idx:] = 1
            break

Differences from upstream (documented, not metric-changing):
  * canonicalization is delegated to :mod:`src.smiles_canon` (RDKit.js WASM on
    this host, native RDKit elsewhere) because native RDKit DLLs are blocked;
  * invalid predictions fall back to their raw string key, exactly as upstream
    ``canonical_smiles`` does when MolFromSmiles returns None;
  * a pure-Python accumulator replaces ``numpy.mean``.

No ground truth is used for anything except scoring.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from smiles_canon import canonicalize_many, backend_info  # noqa: E402

RESULT_FILE_RE = re.compile(r"^\d+-\d+\.json$")


def load_answers(path, single_file):
    path = Path(path)
    if single_file:
        with open(path, encoding="utf-8") as fin:
            info = json.load(fin)
        return info["answer"], info.get("args", {})
    answers, saved_args = [], None
    for file_name in sorted(p.name for p in path.iterdir()):
        if not RESULT_FILE_RE.match(file_name):
            continue
        with open(path / file_name, encoding="utf-8") as fin:
            info = json.load(fin)
        answers.extend(info["answer"])
        saved_args = saved_args or info.get("args", {})
    if not answers:
        raise FileNotFoundError(f"No shard result json found under {path}")
    return answers, saved_args or {}


def compute_topk_accuracy(answers, beam: int, backend: str = "auto"):
    """Return (top-k fractions list of length beam, per-sample hit tuples)."""
    pool = []
    for single in answers:
        query = single["query"]
        pool.append(query.split(">>")[0])
        pool.extend(single["answer"][:beam])
    values = canonicalize_many(pool, backend=backend)
    lookup = dict(zip(pool, values))

    def official_canon(raw):
        value = lookup.get(raw)
        return raw if value is None else value

    acc = [0.0] * beam
    hits = []
    for i, single in enumerate(answers):
        reac = single["query"].split(">>")[0]
        real_ans = official_canon(reac)  # clear_map_number + canonical_smiles
        first_correct = 0
        for idx, pred in enumerate(single["answer"][:beam]):
            if official_canon(pred) == real_ans:
                first_correct = idx + 1
                break
        for k in range(beam):
            acc[k] += float(first_correct > 0 and first_correct <= k + 1)
        hits.append((
            i,
            single.get("idx", i),
            int(first_correct > 0 and first_correct <= 3),  # [2] == top3_correct
            first_correct,
            int(first_correct > 0 and first_correct <= 1),
            int(first_correct > 0 and first_correct <= 5),
            int(first_correct > 0 and first_correct <= 10),
        ))
    n = len(answers)
    return [a / n for a in acc], hits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", required=True)
    parser.add_argument("--single-file", action="store_true")
    parser.add_argument("--top-k", nargs="+", type=int, default=[1, 3, 5, 10])
    parser.add_argument("--canonical-backend", choices=["auto", "rdkit", "wasm"], default="auto")
    parser.add_argument("--out-json")
    parser.add_argument("--out-per-sample")
    args = parser.parse_args()

    answers, saved_args = load_answers(args.path, args.single_file)
    beam = max(args.top_k)
    acc, hits = compute_topk_accuracy(answers, beam, backend=args.canonical_backend)
    report = {
        "n_samples": len(answers),
        "source": str(args.path),
        "upstream_args": saved_args,
        "canonicalization": backend_info(args.canonical_backend),
        "topk_fraction": {str(k): acc[k - 1] for k in sorted(set(args.top_k))},
        "topk_correct": {str(k): round(acc[k - 1] * len(answers)) for k in sorted(set(args.top_k))},
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.out_per_sample:
        Path(args.out_per_sample).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_per_sample, "w", newline="", encoding="utf-8") as f:
            f.write("row,idx,top3_correct,first_correct_rank,top1_correct,top5_correct,top10_correct\n")
            for h in hits:
                f.write(",".join(str(x) for x in h) + "\n")


if __name__ == "__main__":
    main()
