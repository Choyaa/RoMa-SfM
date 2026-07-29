#!/usr/bin/env bash
set -Eeuo pipefail

# Download official GIM-RoMa weights (gim_roma_100h.ckpt) into third_party/gim/weights.
# Source: https://github.com/xuelunshen/gim README (Google Drive).

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${ROOT}/third_party/gim/weights/gim_roma_100h.ckpt"
FILE_ID="1OGNbJdw9zn5zHC4WNQ0IMqdGCS0HMUfe"

if [[ -f "${OUT}" ]]; then
  echo "already present: ${OUT} ($(du -h "${OUT}" | awk '{print $1}'))"
  exit 0
fi

mkdir -p "$(dirname "${OUT}")"
python3 -m pip install -q gdown
python3 -m gdown "https://drive.google.com/uc?id=${FILE_ID}" -O "${OUT}"
ls -lh "${OUT}"
