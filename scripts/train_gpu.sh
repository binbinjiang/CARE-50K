#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
source ~/.cache/care50-gpu/bin/activate
export UALIGN_REPO="$PWD/data/upstream/ualign/repo" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=3
D="$PWD/data/upstream/ualign/drive"
C="$D/checkpoints/USPTO-50K/class_known"
M="$PWD/models/our_model"
mkdir -p "$M"
python scripts/finetune.py --model_arch_path "$UALIGN_REPO/model_arch/uspto_50k.json" --data_path "$D/Data/USPTO-50K" --checkpoint "$C.pth" --token_ckpt "$C.pkl" --out "$M/our_class_known.pth" --token_out "$M/our_tokenizer.pkl" --log_out reports/our_finetune_log.json --epoch 1 --lr 0.000001 --bs 48 --num_workers 4