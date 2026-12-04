#!/usr/bin/env bash
set -euo pipefail

# Usage: bash scripts/generate_embeddings.sh [dataset] [gpu]
DATASET="${1:-physionet}"  # Dataset name.
GPU="${2:-0}"              # GPU id.

# These defaults can be overridden by environment variables.
VLM_TYPE="${VLM_TYPE:-qwenvl}"
QWENVL_PATH="${QWENVL_PATH:-Qwen/Qwen2-VL-2B-Instruct}"
DEEPSEEK_VL2_PATH="${DEEPSEEK_VL2_PATH:-deepseek-ai/deepseek-vl2-tiny}"
TEXT_MODE="${TEXT_MODE:-template}"

case "${DATASET}" in
  activity)
    DEFAULT_BATCH_SIZE=32
    DEFAULT_HISTORY=3000
    ;;
  mimic|ushcn)
    DEFAULT_BATCH_SIZE=4
    DEFAULT_HISTORY=24
    ;;
  fnspid)
    DEFAULT_BATCH_SIZE=4
    DEFAULT_HISTORY=31
    ;;
  clustertrace)
    DEFAULT_BATCH_SIZE=4
    DEFAULT_HISTORY=12
    ;;
  gdelt)
    DEFAULT_BATCH_SIZE=4
    DEFAULT_HISTORY=14
    ;;
  cesnet|epa_air)
    DEFAULT_BATCH_SIZE=4
    DEFAULT_HISTORY=7
    ;;
  repohealth)
    DEFAULT_BATCH_SIZE=4
    DEFAULT_HISTORY=31
    ;;
  *)
    DEFAULT_BATCH_SIZE=8
    DEFAULT_HISTORY=24
    ;;
esac

BATCH_SIZE=${BATCH_SIZE:-${DEFAULT_BATCH_SIZE}}
HISTORY=${HISTORY:-${DEFAULT_HISTORY}}

python generate_dataset_embeddings.py \
  --dataset "${DATASET}" \
  --vlm_type "${VLM_TYPE}" \
  --gpu "${GPU}" \
  --batch_size "${BATCH_SIZE}" \
  --history "${HISTORY}" \
  --vlm_layer_index -1 \
  --output_dir ./dataset_embeddings \
  --qwenvl_path "${QWENVL_PATH}" \
  --deepseek_vl2_path "${DEEPSEEK_VL2_PATH}" \
  --timeimm_text_mode "${TEXT_MODE}" \
  --use_gpu True
