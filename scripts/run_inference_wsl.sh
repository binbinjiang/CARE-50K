#!/usr/bin/env bash
# WSL2 / Linux one-shot: independent UAlign class-known inference.
#
# WHY THIS EXISTS
#   On the Windows host, unsigned RDKit .pyd files are blocked by the OS
#   application-control policy (reports/blockers.md B1), so the official
#   inference.py cannot build product graphs. This script is meant to be run
#   INSIDE WSL2 / Linux, where native RDKit loads normally.
#
# IMPORTANT CAVEAT (reports/blockers.md B6)
#   The pinned 2026 'newgnn' branch is a refactor; the released 2024 checkpoint
#   was trained with different code. Independent results may differ from the
#   author's precomputed predictions. Report any difference -- never relabel
#   the precomputed predictions as "independently inferred".
#
# v2 (2026-11-09): first WSL attempt used `python3 -m venv` on a Python 3.14
#   conda base, which pulled a CUDA-13 PyTorch wheel whose libcudart.so.13 /
#   libnvrtc.so.13 failed to load ("file too short"). UAlign's GAT layer has a
#   torch_geometric 2.3 code path and the released checkpoint is a 2024 model,
#   so this version pins a period-correct Python 3.10 + torch 2.1.2/cu121 stack.
#
# Recommended: copy the whole project into WSL's native filesystem (~/) first;
# /mnt/d works but is slower. The 2.6 GB asset folder MUST live at
# <project>/data/upstream/ualign/drive because run_inference.sh reads it there.
# Override with UALIGN_REPO / UALIGN_PY_ENV if needed.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="${UALIGN_REPO:-$ROOT/data/upstream/ualign/repo}"
ASSETS="$ROOT/data/upstream/ualign/drive"
# v1 used ~/.cache/ualign-wsl-venv (Python 3.14, broken cu13 wheel). Use a NEW
# path so we never delete or overwrite anything the user already has.
PY_ENV="${UALIGN_PY_ENV:-$HOME/.cache/ualign-wsl-py310}"
COMMIT="536f7a6055908e047e6b6e0b9663f5b162bb7491"
TORCH_FLAVOR="${TORCH_FLAVOR:-cu121}"   # cu121 | cpu

case "$(uname -s)" in
  Linux*) ;;
  *) echo "ERROR: run this INSIDE WSL2 / Linux, not from Windows shells." >&2; exit 2 ;;
esac

echo "=== [1/5] checking official assets ==="
if [ ! -f "$ASSETS/checkpoints/USPTO-50K/class_known.pth" ]; then
  echo "ERROR: official assets missing at $ASSETS" >&2
  echo "Copy data/upstream/ualign/drive here, or run on a networked host:" >&2
  echo "  bash scripts/download_and_verify_upstream.sh" >&2
  exit 2
fi

echo "=== [2/5] Python 3.10 environment at $PY_ENV ==="
if [ ! -x "$PY_ENV/bin/python" ]; then
  CONDA=""
  if command -v conda >/dev/null 2>&1; then
    CONDA="$(command -v conda)"
  elif [ -x "$HOME/anaconda3/bin/conda" ]; then
    CONDA="$HOME/anaconda3/bin/conda"
  elif [ -x "$HOME/miniconda3/bin/conda" ]; then
    CONDA="$HOME/miniconda3/bin/conda"
  fi
  if [ -n "$CONDA" ]; then
    echo "using conda: $CONDA"
    "$CONDA" create -y -p "$PY_ENV" python=3.10 pip
  elif command -v python3.10 >/dev/null 2>&1; then
    python3.10 -m venv "$PY_ENV"
  elif command -v python3.11 >/dev/null 2>&1; then
    echo "python3.10 not found; falling back to 3.11"
    python3.11 -m venv "$PY_ENV"
  else
    echo "ERROR: need conda, python3.10 or python3.11." >&2
    echo "UAlign's stack (PyG 2.3 / torch 2.1) does not support Python 3.14." >&2
    echo "Install one, e.g.: conda create -y -p '$PY_ENV' python=3.10 pip" >&2
    exit 2
  fi
fi
# Put the pinned interpreter first on PATH so run_inference.sh's `python` uses it.
export PATH="$PY_ENV/bin:$PATH"
PY="$(command -v python)"
echo "python: $($PY --version 2>&1) at $PY"
$PY -m pip install --upgrade pip --quiet

echo "=== [3/5] installing period-correct inference stack ==="
# PyG 2.3.1 matches the official GAT version branch; numpy<2 avoids ogb/PyG
# binary-API breakage; rdkit 2023.9.6 has cp310 wheels.
case "$TORCH_FLAVOR" in
  cu121)
    echo "torch 2.1.2 + CUDA 12.1 (needs WSL NVIDIA driver >= 525.60)"
    $PY -m pip install --quiet ${TORCH_SPEC:-"torch==2.1.2"} \
      --index-url https://download.pytorch.org/whl/cu121
    ;;
  cpu)
    echo "CPU-only torch (5007 samples x beam 10 will be VERY slow)"
    $PY -m pip install --quiet ${TORCH_SPEC:-"torch==2.1.2"} \
      --index-url https://download.pytorch.org/whl/cpu
    ;;
  *)
    echo "ERROR: TORCH_FLAVOR must be cu121 or cpu, got '$TORCH_FLAVOR'" >&2; exit 2 ;;
esac
$PY -m pip install --quiet "numpy<2" "rdkit==2023.9.6" pandas tqdm \
  "ogb==1.3.6" "torch-geometric==2.3.1"

echo "=== [3b/5] REAL import sanity check (find_spec alone is not enough) ==="
$PY - <<'PY'
import sys
try:
    import torch, torch_geometric, rdkit, ogb, pandas, tqdm
except Exception as exc:
    print("BLOCKED - a dependency imports but fails to initialize:", exc, file=sys.stderr)
    sys.exit(2)
print("torch", torch.__version__, "| cuda_available:", torch.cuda.is_available())
print("pyg", torch_geometric.__version__, "| rdkit", rdkit.__version__)
if not torch.cuda.is_available():
    print("WARNING: CUDA unavailable -> inference falls back to CPU (very slow).")
    print("         Use TORCH_FLAVOR=cpu explicitly if you intended this.")
PY
command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi | sed -n '1,6p' || true

echo "=== [4/5] pinning upstream source at $COMMIT ==="
if [ ! -d "$REPO/.git" ]; then
  git clone https://github.com/zengkaipeng/UAlign.git "$REPO"
fi
git -C "$REPO" checkout -q "$COMMIT"
echo "pinned: $(git -C "$REPO" rev-parse HEAD)"

echo "=== [5/5] verifying hashes, then running independent inference ==="
python "$ROOT/scripts/verify_upstream.py"
export UALIGN_REPO="$REPO"
if [ -n "${UALIGN_LIMIT:-}" ]; then
  echo "SMOKE TEST: only $UALIGN_LIMIT samples -> predictions/ualign_smoke"
  echo "  (smoke shards are NOT valid for acceptance; clear them before a full run)"
  export UALIGN_OUT="$ROOT/predictions/ualign_smoke"
  export UALIGN_LIMIT
fi
bash "$ROOT/scripts/run_inference.sh"

echo ""
echo "Inference finished. Shards should be under ${UALIGN_OUT:-$ROOT/predictions/ualign_independent}/"
echo "NEXT (back on the Windows host, to keep the exact same canonicalization backend):"
echo "  python scripts/evaluate_independent.py"
echo "That scores against the FROZEN 5007-row ground truth and diffs every sample"
echo "against the author's released predictions. Do not skip the diff."
