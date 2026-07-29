#!/usr/bin/env bash
set -Eeuo pipefail

# Complete reproducible path:
# AirZoo input -> RoMa matching -> multi-ref SfM/BA -> fixed-pose 3DGS
# -> held-out rendering -> PSNR/SSIM/LPIPS text+JSON report.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GS_ROOT="${ROOT}/third_party/gaussian-splatting"
COLMAP_BIN="${ROOT}/third_party/DetectorFreeSfM/colmap/build/src/exe/colmap"
ORIGINAL_ARGS=("$@")

INPUT=""
WORK=""
CONFIG="${ROOT}/configs/full_dji.yaml"
ITERATIONS=30000
MAX_FRAMES=0
MAX_SFM_POINTS=0
PORT=6009
TOPK_REF=30
QUERY_NEIGHBORS=2
REF_STRIDE=1
BACKGROUND=0
COPY_INPUT=0
SKIP_MATCH=0
SKIP_SFM=0
SKIP_TRAIN=0
LOG=""
REPORT=""

usage() {
  cat <<'EOF'
Usage:
  bash scripts/run_full_pipeline.sh --input TRAIN_SEQUENCE --work WORK [options]

Core options:
  --iterations N         3DGS iterations (default: 30000)
  --max-frames N         evenly subsample query RGB for 3DGS; 0=all
  --max-sfm-points N     subsample SfM initialization points; 0=all
  --report FILE          text report (default: INPUT/roma_sfm_quality_report.txt)
  --background           nohup the complete SfM + 3DGS + metrics workflow

Pairing options:
  --topk-ref N  --query-neighbors N  --ref-stride N  --copy-input

Resume options:
  --skip-match           reuse validated RoMa H5 cache
  --skip-sfm             use an existing WORK/colmap_ba result
  --skip-train           only render/score an existing 3DGS model

Other: --config YAML  --port N  --log FILE
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --input) INPUT="$2"; shift 2 ;;
    --work) WORK="$2"; shift 2 ;;
    --config) CONFIG="$2"; shift 2 ;;
    --iterations) ITERATIONS="$2"; shift 2 ;;
    --max-frames) MAX_FRAMES="$2"; shift 2 ;;
    --max-sfm-points) MAX_SFM_POINTS="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --topk-ref) TOPK_REF="$2"; shift 2 ;;
    --query-neighbors) QUERY_NEIGHBORS="$2"; shift 2 ;;
    --ref-stride) REF_STRIDE="$2"; shift 2 ;;
    --report) REPORT="$2"; shift 2 ;;
    --log) LOG="$2"; shift 2 ;;
    --copy-input) COPY_INPUT=1; shift ;;
    --skip-match) SKIP_MATCH=1; shift ;;
    --skip-sfm) SKIP_SFM=1; shift ;;
    --skip-train) SKIP_TRAIN=1; shift ;;
    --background) BACKGROUND=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

[[ -n "${INPUT}" && -n "${WORK}" ]] || {
  echo "required: --input TRAIN_SEQUENCE --work WORK" >&2
  exit 2
}
[[ -d "${INPUT}" ]] || { echo "input not found: ${INPUT}" >&2; exit 1; }
mkdir -p "${WORK}"
REPORT="${REPORT:-${INPUT}/roma_sfm_quality_report.txt}"

if [[ "${BACKGROUND}" == "1" && "${ROMA_FULL_PIPELINE_INNER:-0}" != "1" ]]; then
  LOG="${LOG:-${WORK}/full_pipeline.log}"
  nohup env ROMA_FULL_PIPELINE_INNER=1 bash "$0" "${ORIGINAL_ARGS[@]}" \
    >"${LOG}" 2>&1 < /dev/null &
  echo "full RoMa-SfM + 3DGS pipeline started: PID=$!"
  echo "log: ${LOG}"
  echo "watch: tail -f \"${LOG}\""
  exit 0
fi

[[ -x "${COLMAP_BIN}" ]] || {
  echo "custom COLMAP is not built; run: bash scripts/bootstrap.sh" >&2
  exit 1
}

if [[ "${SKIP_SFM}" != "1" ]]; then
  SFM_CMD=(bash "${ROOT}/scripts/run_sfm.sh"
    --input "${INPUT}" --work "${WORK}" --config "${CONFIG}"
    --topk-ref "${TOPK_REF}" --query-neighbors "${QUERY_NEIGHBORS}"
    --ref-stride "${REF_STRIDE}")
  [[ "${COPY_INPUT}" == "1" ]] && SFM_CMD+=(--copy-input)
  [[ "${SKIP_MATCH}" == "1" ]] && SFM_CMD+=(--skip-match)
  "${SFM_CMD[@]}"
fi

POSES="${WORK}/colmap_ba/query_poses_wgs84_euler.txt"
INTRINSICS="${WORK}/colmap_ba/query_intrinsics.txt"
POINTS="${WORK}/colmap_ba/points3D.bin"
for path in "${POSES}" "${INTRINSICS}" "${POINTS}"; do
  [[ -s "${path}" ]] || { echo "required SfM output missing or empty: ${path}" >&2; exit 1; }
done
POSE_COORDINATE_SYSTEM="$(python -c \
  'import json,sys; print(str(json.load(open(sys.argv[1], encoding="utf-8")).get("coordinate_system", "ecef")).lower())' \
  "${INPUT}/intrinsics_meta.json")"
case "${POSE_COORDINATE_SYSTEM}" in
  ecef|normalized) ;;
  *) echo "unsupported pose coordinate system: ${POSE_COORDINATE_SYSTEM}" >&2; exit 1 ;;
esac

EVAL_ROOT="${WORK}/3dgs"
MODEL_TXT="${EVAL_ROOT}/sfm_model_txt"
SCENE="${EVAL_ROOT}/scene"
MODEL="${EVAL_ROOT}/model"
mkdir -p "${MODEL_TXT}" "${SCENE}" "${MODEL}"

"${COLMAP_BIN}" model_converter \
  --input_path "${WORK}/colmap_ba" \
  --output_path "${MODEL_TXT}" \
  --output_type TXT

python "${ROOT}/scripts/export_3dgs_scene.py" \
  --poses "${POSES}" \
  --images "${INPUT}/query" \
  --intrinsics "${INTRINSICS}" \
  --coordinate-system "${POSE_COORDINATE_SYSTEM}" \
  --out "${SCENE}" \
  --max-frames "${MAX_FRAMES}" \
  --sfm-model "${MODEL_TXT}" \
  --max-sfm-points "${MAX_SFM_POINTS}"

export PYTHONPATH="${GS_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
if [[ "${SKIP_TRAIN}" != "1" ]]; then
  python "${GS_ROOT}/train.py" \
    -s "${SCENE}" -m "${MODEL}" --eval \
    --iterations "${ITERATIONS}" \
    --test_iterations "${ITERATIONS}" \
    --save_iterations "${ITERATIONS}" \
    --port "${PORT}" --disable_viewer --quiet
fi

python "${GS_ROOT}/render.py" \
  -m "${MODEL}" --iteration "${ITERATIONS}" --skip_train --quiet
python "${GS_ROOT}/metrics.py" -m "${MODEL}"
python "${ROOT}/scripts/write_3dgs_report.py" \
  --model "${MODEL}" --scene "${SCENE}" --work "${WORK}" \
  --iterations "${ITERATIONS}" --output "${REPORT}"

echo "complete: ${WORK}"
echo "quality report: ${REPORT}"
