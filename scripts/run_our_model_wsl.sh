#!/usr/bin/env bash
# Fresh reproduction only. Existing frozen experiments are never overwritten.
set -euo pipefail
cd "$(dirname "$0")/.."
for item in models/our_model/our_class_known.pth reports/validation_choice.json predictions/our_model/0-5007.json; do
  if [[ -e "$item" ]]; then
    echo "Existing result $item. Use a fresh project copy for another experiment." >&2
    exit 2
  fi
done
envdir="$HOME/.cache/care50-gpu"
if [[ ! -x "$envdir/bin/python" ]]; then
  uv venv --python 3.11 "$envdir"
fi
source "$envdir/bin/activate"
uv pip install --python "$envdir/bin/python" --index https://download.pytorch.org/whl/cu121 --index-strategy unsafe-best-match -r reports/gpu_environment.txt
export OMP_NUM_THREADS=3 PYTHONUNBUFFERED=1
mkdir -p work
python scripts/verify_upstream.py
test "$(git -C data/upstream/ualign/repo rev-parse HEAD)" = 536f7a6055908e047e6b6e0b9663f5b162bb7491
bash scripts/train_gpu.sh
python scripts/check_transfer.py
export PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync
python scripts/gpu_decode.py base
python scripts/gpu_decode.py ft
python scripts/lock_validation.py
python scripts/gpu_decode.py test
echo "Score on Windows using python scripts/evaluate_our_model.py"
