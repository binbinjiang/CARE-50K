#!/usr/bin/env bash
# Download and verify the official UAlign release assets.
#
# Upstream : https://github.com/zengkaipeng/UAlign  (branch newgnn,
#            commit 536f7a6055908e047e6b6e0b9663f5b162bb7491)
# Assets   : https://drive.google.com/drive/folders/1hADgJ_Sga7xVao73ChlQy74bieS-5kYX?usp=drive_link
#
# The authors' folder contains data/checkpoints/predictions for USPTO-50K,
# USPTO-MIT and USPTO-FULL (~2.6 GB). Only the USPTO-50K class-known files are
# needed for this acceptance, but the whole folder is fetched for provenance.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="$ROOT/data/upstream/ualign/drive"
REPO="$ROOT/data/upstream/ualign/repo"
GDRIVE="https://drive.google.com/drive/folders/1hADgJ_Sga7xVao73ChlQy74bieS-5kYX?usp=drive_link"
COMMIT="536f7a6055908e047e6b6e0b9663f5b162bb7491"

echo "[1/4] Installing download helper"
python -m pip install --quiet --disable-pip-version-check "gdown>=6.5"

echo "[2/4] Pinning upstream source code"
if [ ! -d "$REPO/.git" ]; then
  git clone https://github.com/zengkaipeng/UAlign.git "$REPO"
fi
git -C "$REPO" checkout -q "$COMMIT"
echo "pinned commit: $(git -C "$REPO" rev-parse HEAD)"

echo "[3/4] Downloading official assets from the authors' Google Drive folder"
mkdir -p "$DEST"
python -m gdown --folder "$GDRIVE" -O "$DEST"

echo "[4/4] Verifying SHA256 of the five USPTO-50K class-known inputs"
python "$ROOT/scripts/verify_upstream.py"
