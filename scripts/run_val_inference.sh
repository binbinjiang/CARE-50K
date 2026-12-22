#!/usr/bin/env bash
# Generate class-known UAlign candidates on the 5001-row VALIDATION split.
#
# WHY: the official release only provides TEST predictions. To train any
#      reranker without touching test labels, we need candidates on a split
#      that has ground truth -- val is the only option. This produces the
#      exact same format as the official test predictions (query/idx/
#      rxn_class/answer/prob), so the training code is shared.
#
# RUN THIS INSIDE WSL2/Linux after scripts/run_inference_wsl.sh v2 works.
# Smoke test first:  UALIGN_LIMIT=8 bash scripts/run_val_inference.sh
# Full run:          bash scripts/run_val_inference.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="${UALIGN_REPO:-$ROOT/data/upstream/ualign/repo}"
ASSETS="$ROOT/data/upstream/ualign/drive"
OUT="${UALIGN_VAL_OUT:-$ROOT/predictions/ualign_val}"
COMMIT="536f7a6055908e047e6b6e0b9663f5b162bb7491"

case "$(uname -s)" in
  Linux*) ;;
  *) echo "ERROR: run this INSIDE WSL2 / Linux, not from Windows shells." >&2; exit 2 ;;
esac

echo "=== val inference preflight ==="
python - <<'PY'
import sys
try:
    from rdkit import Chem
    import torch, torch_geometric, ogb, pandas, tqdm
except Exception as exc:
    print("BLOCKED - val inference prerequisites:", exc, file=sys.stderr)
    sys.exit(2)
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
PY

if [ ! -d "$REPO/.git" ]; then
  git clone https://github.com/zengkaipeng/UAlign.git "$REPO"
fi
git -C "$REPO" checkout -q "$COMMIT"
python "$ROOT/scripts/verify_upstream.py"

mkdir -p "$OUT"
cd "$REPO"
LIMIT="${UALIGN_LIMIT:--1}"
echo "=== UAlign class-known inference on canonicalized_raw_val.csv (len=$LIMIT) ==="
python inference.py \
  --model_arch_path model_arch/uspto_50k.json \
  --seed 2023 \
  --data_path "$ASSETS/Data/USPTO-50K/canonicalized_raw_val.csv" \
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
  --len "$LIMIT" \
  --use_class

echo "val shards written to $OUT"
echo "NEXT (Windows side): python scripts/evaluate_val_candidates.py"
