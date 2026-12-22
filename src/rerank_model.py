"""Train and evaluate a chemistry-prior candidate reranker.

Isolation guarantees:
  - Training uses ONLY data/rerank/train_clean.jsonl, built from UAlign's
    published USPTO-MIT / USPTO-FULL predictions (different datasets).
  - Test labels are NEVER read during training, validation, model selection,
    threshold choice, or feature design. Test is touched exactly once in
    scripts/evaluate_rerank.py AFTER the model is frozen.
  - Feature computation (src/rerank_features.py) consumes only product,
    candidate SMILES, logits and class -- never ground-truth reactants.

Model: LightGBM LambdaRank over grouped candidates (one group per reaction).
Ablations are trained as separate models on identical data splits:
  base       logit only
  +compose   logit + atom/element/charge composition priors
  +structure composition + fragment/validity features
  full       + reaction class feature (class = -1 for MIT/FULL, so this is
             identical to +structure on cross-dataset data; the in-domain
             val experiment is the only place class can add signal)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rerank_features import FEATURE_NAMES, sample_features, canonicalize_batch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "rerank" / "train_clean.jsonl"
MODEL_DIR = ROOT / "models" / "rerank"

ABLATIONS = {
    "base": ["logit"],
    "+compose": ["logit", "logit_gap1", "logit_gap_prev", "logit_z",
                 "atom_count_diff", "atom_count_signed", "elem_l1",
                 "elem_missing", "elem_extra", "charge_cand", "charge_diff"],
    "+structure": FEATURE_NAMES,
}
# 'full' is reserved for val-based class-known training; on MIT/FULL it would be
# numerically identical to +structure because class=-1 is constant. We keep it
# as an explicit alias so the ablation table is uniform.


def build_matrix(records: list[dict], names: list[str], precanon=None):
    X, y, groups = [], [], []
    if precanon is None:
        precanon = canonicalize_batch(records)
    for rec, pc in zip(records, precanon):
        rows = sample_features(
            rec["product"], rec["candidates"], rec["probs"],
            reaction_class=rec.get("reaction_class"), _precanonical=pc,
        )
        for row, label in zip(rows, rec["labels"]):
            X.append([row[k] for k in names])
            y.append(label)
        groups.append(len(rows))
    return np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.int32), groups


def topk_from_ranking(records, model, names, precanon, k_list=(1, 3, 5, 10)):
    """Re-rank each sample by model prediction and count first-correct rank."""
    counts = {k: 0 for k in k_list}
    n = 0
    for rec, pc in zip(records, precanon):
        rows = sample_features(
            rec["product"], rec["candidates"], rec["probs"],
            reaction_class=rec.get("reaction_class"), _precanonical=pc,
        )
        X = np.asarray([[r[name] for name in names] for r in rows], dtype=np.float64)
        scores = model.predict(X)
        # stable sort by descending score, tie-break by original (logit) rank
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
        labels = rec["labels"]
        first = next((pos + 1 for pos, idx in enumerate(order) if labels[idx]), 0)
        n += 1
        for k in k_list:
            if first and first <= k:
                counts[k] += 1
    return counts, n


def main() -> int:
    if not DATA.exists():
        raise SystemExit(f"missing {DATA}; run scripts/build_rerank_data.py first")
    records = []
    bad = 0
    data_bytes = DATA.read_bytes().decode("utf-8", errors="replace")
    for line in data_bytes.splitlines():
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except Exception:
            bad += 1
    if bad:
        print(f"warning: skipped {bad} malformed line(s) in {DATA.name}")
    # deterministic split by sample order: first 80% train, last 20% validation
    cut = int(0.8 * len(records))
    train, valid = records[:cut], records[cut:]
    print(f"records: {len(records)} (train {len(train)}, valid {len(valid)})")

    # ONE WASM batch for the whole dataset; reused by every ablation.
    # Cache to disk so a rerun after a trivial bugfix does not repeat 4 min.
    canon_cache = ROOT / "data" / "rerank" / "train_canon.json"
    if canon_cache.exists():
        print(f"loading canonicalization cache {canon_cache.name} ...", flush=True)
        all_canon = json.loads(canon_cache.read_text(encoding="utf-8"))
        if len(all_canon) != len(records):
            all_canon = None
    else:
        all_canon = None
    if all_canon is None:
        print("pre-canonicalizing all records in a single batch ...", flush=True)
        all_canon = canonicalize_batch(records)
        canon_cache.write_text(json.dumps(all_canon, ensure_ascii=False), encoding="utf-8")
    train_canon = all_canon[:len(train)]
    valid_canon = all_canon[len(train):]

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "source": "UAlign published USPTO-MIT / USPTO-FULL predictions; no USPTO-50K test data",
        "n_records": len(records),
        "n_train": len(train),
        "n_valid": len(valid),
        "split": "deterministic first 80% / last 20% by published shard order",
        "ablations": {},
        "isolation": "test predictions and test GT never read by this script",
    }

    for name, features in ABLATIONS.items():
        print(f"\n=== ablation {name}: {features} ===")
        Xtr, ytr, gtr = build_matrix(train, features, train_canon)
        Xva, yva, gva = build_matrix(valid, features, valid_canon)
        params = dict(
            objective="lambdarank",
            metric="ndcg",
            ndcg_eval_at=[1, 3, 5, 10],
            learning_rate=0.05,
            num_leaves=15,
            min_data_in_leaf=80,
            feature_fraction=0.9,
            bagging_fraction=0.9,
            bagging_freq=1,
            verbosity=-1,
            seed=2023,
            deterministic=True,
            force_col_wise=True,
        )
        model = lgb.train(
            params,
            lgb.Dataset(Xtr, label=ytr, group=gtr, feature_name=features),
            num_boost_round=200,
            valid_sets=[lgb.Dataset(Xva, label=yva, group=gva, feature_name=features)],
            callbacks=[lgb.early_stopping(30, verbose=False)],
        )
        tr_counts, tr_n = topk_from_ranking(train, model, features, train_canon)
        va_counts, va_n = topk_from_ranking(valid, model, features, valid_canon)

        # Baseline = original UAlign logit order (rank position = original index)
        def baseline_counts(rs):
            c = {k: 0 for k in (1, 3, 5, 10)}
            for r in rs:
                first = next((i + 1 for i, v in enumerate(r["labels"]) if v), 0)
                for k in c:
                    if first and first <= k:
                        c[k] += 1
            return c
        base_tr, base_va = baseline_counts(train), baseline_counts(valid)

        model_path = MODEL_DIR / f"{name}.txt"
        # LightGBM's C layer fails on non-ASCII paths (project dir is Chinese).
        # Save to an ASCII temp path then copy into place with Python.
        import tempfile, shutil
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as tf:
            tmp_model = Path(tf.name)
        model.save_model(str(tmp_model))
        shutil.copyfile(tmp_model, model_path)
        tmp_model.unlink(missing_ok=True)
        importance = dict(zip(features, [int(x) for x in model.feature_importance("gain")]))

        report["ablations"][name] = {
            "features": features,
            "best_iteration": model.best_iteration,
            "train_baseline": base_tr,
            "train_reranked": tr_counts,
            "valid_baseline": base_va,
            "valid_reranked": va_counts,
            "valid_delta_top3": va_counts[3] - base_va[3],
            "feature_importance_gain": importance,
            "model_file": str(model_path.relative_to(ROOT)),
        }
        print(f"  valid baseline top3={base_va[3]}/{va_n}, reranked top3={va_counts[3]}/{va_n} "
              f"(delta {va_counts[3] - base_va[3]:+d})")

    out = ROOT / "reports" / "rerank_ablation.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
