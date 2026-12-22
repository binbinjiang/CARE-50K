#!/usr/bin/env bash
# End-to-end reproducible evaluation of the official UAlign class-known
# predictions on the frozen USPTO-50K 5007-sample test set.
#
# Run after scripts/download_and_verify_upstream.sh. No training, no test-set
# tuning, no model selection on test labels. Every number comes from these
# commands and is written under reports/.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "[0/7] Environment: RDKit WASM canonicalizer"
node tools/rdkitjs/canonicalize.cjs --version

echo "[1/7] Verify official upstream inputs"
python scripts/verify_upstream.py

echo "[2/7] Build frozen ground truth + normalized predictions + data audit"
python scripts/prepare_ualign_data.py > work/prepare_log.json

echo "[3/7] UAlign official evaluator (faithful metric port, raw rank slots)"
python scripts/run_official_eval.py \
  --path predictions/ualign_class_known_raw.json \
  --single-file --top-k 1 3 5 10 \
  --out-json reports/ualign_official_evaluator.json \
  --out-per-sample reports/ualign_official_per_sample.csv \
  > work/official_eval_log.txt

echo "[4/7] Project unified scorer - raw slots (protocol-matched headline)"
python src/evaluate_top3.py \
  --ground-truth real/ground_truth.jsonl \
  --predictions predictions/ualign_class_known_normalized.jsonl \
  --expect-n 5007 --keep-duplicates \
  --out-json reports/ualign_metrics_raw.json \
  --out-per-sample reports/ualign_per_sample_raw.csv \
  > work/eval_raw_log.txt

echo "[5/7] Project unified scorer - dedup diagnostic"
python src/evaluate_top3.py \
  --ground-truth real/ground_truth.jsonl \
  --predictions predictions/ualign_class_known_normalized.jsonl \
  --expect-n 5007 \
  --out-json reports/ualign_metrics_dedup.json \
  --out-per-sample reports/ualign_per_sample_dedup.csv \
  > work/eval_dedup_log.txt

echo "[6/7] Canonicalization policy robustness check"
python scripts/robustness_check.py > work/robustness_log.json

echo "[7/7] Cross-check evaluators and emit final evidence"
python scripts/compare_evaluators.py > work/compare_log.txt
python -m pytest -q tests

echo "Top-3 (official protocol):"
python -c "import json; d=json.load(open('reports/metrics_summary.json')); a=d['acceptance']; print('  correct =', d['official_evaluator_raw_slots']['top3_correct'], '/ 5007'); print('  threshold =', a['minimum_correct_for_5007']); print('  numeric_criteria_met =', a['numeric_criteria_met'])"
