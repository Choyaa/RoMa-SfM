#!/usr/bin/env bash
set -Eeuo pipefail

# One-time installation for a fresh Ubuntu/Linux machine with an NVIDIA driver.
# System packages required before this script:
#   sudo apt install build-essential libboost-all-dev libeigen3-dev \
#     libceres-dev libsuitesparse-dev libfreeimage-dev libmetis-dev libgoogle-glog-dev \
#     libgflags-dev libsqlite3-dev libglew-dev libgl1-mesa-dev

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_NAME="${ROMA_SFM_ENV_NAME:-roma-sfm}"
COLMAP_SRC="${ROOT}/third_party/DetectorFreeSfM/colmap"
COLMAP_BUILD="${COLMAP_SRC}/build"

command -v conda >/dev/null || {
  echo "conda is required; install Miniconda/Miniforge first" >&2
  exit 1
}

if conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
  conda env update -n "${ENV_NAME}" -f "${ROOT}/environment.yml" --prune
else
  conda env create -n "${ENV_NAME}" -f "${ROOT}/environment.yml"
fi

conda run -n "${ENV_NAME}" python -m pip install --no-deps -e "${ROOT}"

# Fixed-pose 3DGS validation uses this same Torch/CUDA environment. All three
# CUDA extension sources are vendored, so no sibling checkout or second Conda
# environment is required.
for extension in \
  "${ROOT}/third_party/gaussian-splatting/submodules/diff-gaussian-rasterization" \
  "${ROOT}/third_party/gaussian-splatting/submodules/simple-knn" \
  "${ROOT}/third_party/gaussian-splatting/submodules/fused-ssim"; do
  conda run -n "${ENV_NAME}" python -m pip install --no-build-isolation "${extension}"
done

conda run -n "${ENV_NAME}" cmake \
  -S "${COLMAP_SRC}" -B "${COLMAP_BUILD}" -GNinja \
  -DCUDA_ENABLED=OFF -DGUI_ENABLED=OFF -DOPENGL_ENABLED=OFF -DTESTS_ENABLED=OFF
conda run -n "${ENV_NAME}" cmake --build "${COLMAP_BUILD}" --target colmap_exe

COLMAP_BIN="${COLMAP_BUILD}/src/exe/colmap"
"${COLMAP_BIN}" incremental_model_refiner --help | grep -q point3D_weights_path

echo "installation complete"
echo "activate with: conda activate ${ENV_NAME}"
echo "custom COLMAP: ${COLMAP_BIN}"
echo "3DGS validation: bash scripts/run_full_pipeline.sh --help"
