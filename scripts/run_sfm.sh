#!/usr/bin/env bash
set -Eeuo pipefail

# Portable single-environment launcher.
# Foreground:
#   conda activate roma-sfm
#   bash scripts/run_sfm.sh --input /data/Train/switzerland_seq1 --work runs/sw1
# Background:
#   bash scripts/run_sfm.sh --input /data/Train/switzerland_seq1 --work runs/sw1 --background

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
INPUT=""
SCENE=""
WORK=""
CONFIG="${ROOT}/configs/full_dji.yaml"
LOG=""
BACKGROUND=0
SKIP_MATCH=0
TOPK_REF=30
QUERY_NEIGHBORS=2
REF_STRIDE=1
COPY_INPUT=0

usage() {
  cat <<'EOF'
Usage:
  bash scripts/run_sfm.sh --input TRAIN_SEQUENCE --work WORK [options]
  bash scripts/run_sfm.sh --scene PREPARED_SCENE --work WORK [options]

Input preparation options:
  --topk-ref N          query-reference candidates per query (default: 30)
  --query-neighbors N   forward query-query neighbors (default: 2)
  --ref-stride N        retain every Nth numbered reference (default: 1)
  --copy-input          copy input files instead of relative symlinks

Run options:
  --config YAML  --skip-match  --background  --log FILE
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --input) INPUT="$2"; shift 2 ;;
    --scene) SCENE="$2"; shift 2 ;;
    --work) WORK="$2"; shift 2 ;;
    --config) CONFIG="$2"; shift 2 ;;
    --log) LOG="$2"; shift 2 ;;
    --background) BACKGROUND=1; shift ;;
    --skip-match) SKIP_MATCH=1; shift ;;
    --topk-ref) TOPK_REF="$2"; shift 2 ;;
    --query-neighbors) QUERY_NEIGHBORS="$2"; shift 2 ;;
    --ref-stride) REF_STRIDE="$2"; shift 2 ;;
    --copy-input) COPY_INPUT=1; shift ;;
    -h|--help)
      usage
      exit 0
      ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

[[ -n "${WORK}" ]] || {
  echo "required: --input DIR --work DIR" >&2
  exit 2
}
if [[ -n "${INPUT}" && -n "${SCENE}" ]]; then
  echo "use exactly one of --input (public AirZoo layout) or --scene (advanced internal layout)" >&2
  exit 2
fi
if [[ -z "${INPUT}" && -z "${SCENE}" ]]; then
  echo "required: --input DIR (or advanced --scene DIR)" >&2
  exit 2
fi
if [[ -n "${INPUT}" ]]; then
  [[ -d "${INPUT}" ]] || { echo "input not found: ${INPUT}" >&2; exit 1; }
  SCENE="${WORK}/prepared_scene"
  PREPARE_CMD=(python "${ROOT}/scripts/prepare_airzoo_scene.py"
    --input "${INPUT}" --output "${SCENE}" --overwrite
    --topk-ref "${TOPK_REF}" --query-neighbors "${QUERY_NEIGHBORS}"
    --ref-stride "${REF_STRIDE}")
  if [[ "${COPY_INPUT}" == "1" ]]; then
    PREPARE_CMD+=(--copy)
  fi
  "${PREPARE_CMD[@]}"
fi
[[ -d "${SCENE}" ]] || { echo "scene not found: ${SCENE}" >&2; exit 1; }
[[ -f "${CONFIG}" ]] || { echo "config not found: ${CONFIG}" >&2; exit 1; }

mkdir -p "${WORK}"
EFFECTIVE_CONFIG="${WORK}/scene_config.yaml"
python "${ROOT}/scripts/make_scene_config.py" \
  --base "${CONFIG}" --scene "${SCENE}" --output "${EFFECTIVE_CONFIG}"

COLMAP_BIN="${ROOT}/third_party/DetectorFreeSfM/colmap/build/src/exe/colmap"
[[ -x "${COLMAP_BIN}" ]] || {
  echo "custom COLMAP is not built; run: bash scripts/bootstrap.sh" >&2
  exit 1
}
export COLMAP_PATH="${COLMAP_BIN}"

CMD=(python "${ROOT}/scripts/run_roma_sfm.py"
  --scene "${SCENE}" --work "${WORK}" --config "${EFFECTIVE_CONFIG}")
if [[ "${SKIP_MATCH}" == "1" ]]; then
  CMD+=(--skip-match)
fi

if [[ "${BACKGROUND}" == "1" ]]; then
  LOG="${LOG:-${WORK}/roma_sfm.log}"
  nohup "${CMD[@]}" >"${LOG}" 2>&1 < /dev/null &
  echo "RoMa-SfM started: PID=$!"
  echo "log: ${LOG}"
  echo "watch: tail -f \"${LOG}\""
else
  exec "${CMD[@]}"
fi
