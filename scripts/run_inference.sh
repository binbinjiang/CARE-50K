#!/usr/bin/env bash
# Independent UAlign class-known inference from the official checkpoint.
#
# RE-RUN THIS ON A HOST WHERE NATIVE RDKIT IS ALLOWED.
# On the current host the OS application-control policy blocks RDKit's
# unsigned rdBase.pyd / rdchem.pyd, and WSL is on the program blacklist, so
# the official inference.py cannot build its product graphs. See
# reports/blockers.md. The preflight below fails loudly rather than silently
# producing a fake "independent" prediction file.
#
# Inputs to the model: product SMILES (atom maps removed) + reaction class.
# Test reactant labels are NEVER passed to inference.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UALIGN_REPO="${UALIGN_REPO:-$ROOT/data/upstream/ualign/repo}"
ASSETS="$ROOT/data/upstream/ualign/drive"
OUT="${UALIGN_OUT:-$ROOT/predictions/ualign_independent}"

echo "=== preflight: native RDKit + PyTorch stack ==="
# NOTE: importlib.util.find_spec only checks that a distribution is present; it
# does NOT execute __init__. The first WSL attempt passed this check while
# `import torch` actually failed on a broken CUDA .so. Import for real instead.
python - <<'PY'
import sys

missing = []
try:
    from rdkit import Chem
    Chem.MolFromSmiles("CCO")
except Exception as exc:
    missing.append(f"rdkit (native extension blocked?): {exc}")
try:
    import torch
    import torch_geometric
    import ogb
    import pandas
    import tqdm
except Exception as exc:
    missing.append(f"torch stack (real import failed): {exc}")
else:
    print(f"torch={torch.__version__} pyg={torch_geometric.__version__} "
          f"cuda_available={torch.cuda.is_available()}")
if missing:
    print("BLOCKED - independent inference prerequisites unavailable:")
    for item in missing:
        print("  -", item)
    print("See reports/blockers.md. Do not substitute author-provided predictions.")
    sys.exit(2)
print("preflight OK")
PY

echo "=== verifying official checkpoint and tokenizer ==="
python "$ROOT/scripts/verify_upstream.py"

mkdir -p "$OUT"
cd "$UALIGN_REPO"
python inference.py \
  --model_arch_path model_arch/uspto_50k.json \
  --seed 2023 \
  --data_path "$ASSETS/Data/USPTO-50K/canonicalized_raw_test.csv" \
  --device 0 \
  --checkpoint "$ASSETS/checkpoints/USPTO-50K/class_known.pth" \
  --token_ckpt "$ASSETS/checkpoints/USPTO-50K/class_known.pkl" \
  --max_len 400 \
  --beams 10 \
  --output_folder "$OUT" \
  --save_every 1000 \
  --batch_size 8 \
  --aug_time 1 \
  --start 0 \
  --len "${UALIGN_LIMIT:--1}" \
  --use_class

echo "Independent prediction shards written to $OUT"
echo "Score them with: python scripts/run_official_eval.py --path '$OUT' --top-k 1 3 5 10"

# NOTE: the released checkpoint was trained with the ORIGINAL 2024 code, while
# the pinned 2026 'newgnn' branch is a refactor. GitHub README explicitly warns
# the current launchers do not exactly reproduce the released checkpoints'
# hyperparameters. Any difference must be reported, not hidden.
