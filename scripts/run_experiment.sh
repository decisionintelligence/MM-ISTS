#!/usr/bin/env bash
set -euo pipefail

# Usage: bash scripts/run_experiment.sh [dataset] [gpu] [seed]
DATASET="${1:-physionet}"  # Dataset name, e.g., physionet, activity, mimic, ushcn.
GPU="${2:-0}"              # GPU id.
SEED="${3:-1}"             # Random seed.

# These defaults can be overridden by environment variables.
VLM_TYPE="${VLM_TYPE:-qwenvl}"
QWENVL_PATH="${QWENVL_PATH:-Qwen/Qwen2-VL-2B-Instruct}"
DEEPSEEK_VL2_PATH="${DEEPSEEK_VL2_PATH:-deepseek-ai/deepseek-vl2-tiny}"
TEXT_MODE="${TEXT_MODE:-template}"

case "${DATASET}" in
  physionet)
    DEFAULT_BATCH_SIZE=8
    DEFAULT_LR=5e-5
    DEFAULT_HISTORY=24
    DEFAULT_D_MODEL=512
    DEFAULT_D_FF=1024
    DEFAULT_TEVE_LAYERS=2
    DEFAULT_QBE_LAYERS=2
    DEFAULT_DROPOUT=0.2
    ;;
  activity)
    DEFAULT_BATCH_SIZE=64
    DEFAULT_LR=1e-4
    DEFAULT_HISTORY=3000
    DEFAULT_D_MODEL=512
    DEFAULT_D_FF=1024
    DEFAULT_TEVE_LAYERS=3
    DEFAULT_QBE_LAYERS=3
    DEFAULT_DROPOUT=0.2
    ;;
  mimic|ushcn)
    DEFAULT_BATCH_SIZE=8
    DEFAULT_LR=5e-5
    DEFAULT_HISTORY=24
    DEFAULT_D_MODEL=512
    DEFAULT_D_FF=1024
    DEFAULT_TEVE_LAYERS=3
    DEFAULT_QBE_LAYERS=2
    DEFAULT_DROPOUT=0.2
    ;;
  fnspid)
    DEFAULT_BATCH_SIZE=16
    DEFAULT_LR=1e-4
    DEFAULT_HISTORY=31
    DEFAULT_D_MODEL=256
    DEFAULT_D_FF=512
    DEFAULT_TEVE_LAYERS=3
    DEFAULT_QBE_LAYERS=2
    DEFAULT_DROPOUT=0.1
    ;;
  cesnet)
    DEFAULT_BATCH_SIZE=8
    DEFAULT_LR=1e-4
    DEFAULT_HISTORY=7
    DEFAULT_D_MODEL=512
    DEFAULT_D_FF=1024
    DEFAULT_TEVE_LAYERS=3
    DEFAULT_QBE_LAYERS=2
    DEFAULT_DROPOUT=0.2
    ;;
  clustertrace)
    DEFAULT_BATCH_SIZE=8
    DEFAULT_LR=1e-5
    DEFAULT_HISTORY=12
    DEFAULT_D_MODEL=512
    DEFAULT_D_FF=1024
    DEFAULT_TEVE_LAYERS=3
    DEFAULT_QBE_LAYERS=2
    DEFAULT_DROPOUT=0.2
    ;;
  gdelt)
    DEFAULT_BATCH_SIZE=8
    DEFAULT_LR=1e-5
    DEFAULT_HISTORY=14
    DEFAULT_D_MODEL=512
    DEFAULT_D_FF=1024
    DEFAULT_TEVE_LAYERS=3
    DEFAULT_QBE_LAYERS=2
    DEFAULT_DROPOUT=0.2
    ;;
  repohealth)
    DEFAULT_BATCH_SIZE=8
    DEFAULT_LR=1e-5
    DEFAULT_HISTORY=31
    DEFAULT_D_MODEL=512
    DEFAULT_D_FF=1024
    DEFAULT_TEVE_LAYERS=3
    DEFAULT_QBE_LAYERS=2
    DEFAULT_DROPOUT=0.2
    ;;
  epa_air)
    DEFAULT_BATCH_SIZE=8
    DEFAULT_LR=5e-5
    DEFAULT_HISTORY=7
    DEFAULT_D_MODEL=512
    DEFAULT_D_FF=1024
    DEFAULT_TEVE_LAYERS=3
    DEFAULT_QBE_LAYERS=2
    DEFAULT_DROPOUT=0.2
    ;;
  *)
    echo "Unsupported dataset: ${DATASET}" >&2
    exit 1
    ;;
esac

EPOCH=${EPOCH:-100}
PATIENCE=${PATIENCE:-10}
BATCH_SIZE=${BATCH_SIZE:-${DEFAULT_BATCH_SIZE}}
LR=${LR:-${DEFAULT_LR}}
HISTORY=${HISTORY:-${DEFAULT_HISTORY}}
D_MODEL=${D_MODEL:-${DEFAULT_D_MODEL}}
D_FF=${D_FF:-${DEFAULT_D_FF}}
TEVE_LAYERS=${TEVE_LAYERS:-${DEFAULT_TEVE_LAYERS}}
QBE_LAYERS=${QBE_LAYERS:-${DEFAULT_QBE_LAYERS}}
DROPOUT=${DROPOUT:-${DEFAULT_DROPOUT}}

python main.py \
  --dataset "${DATASET}" \
  --vlm_type "${VLM_TYPE}" \
  --gpu "${GPU}" \
  --seed "${SEED}" \
  --epoch "${EPOCH}" \
  --patience "${PATIENCE}" \
  --batch_size "${BATCH_SIZE}" \
  --lr "${LR}" \
  --d_model "${D_MODEL}" \
  --n_heads 8 \
  --d_ff "${D_FF}" \
  --n_te_layer "${TEVE_LAYERS}" \
  --n_st_layer "${TEVE_LAYERS}" \
  --qbe_num_layers "${QBE_LAYERS}" \
  --qbe_num_heads 8 \
  --dropout "${DROPOUT}" \
  --history "${HISTORY}" \
  --vlm_layer_index -1 \
  --enable_embedding_preloaded True \
  --use_disk_loading True \
  --qwenvl_path "${QWENVL_PATH}" \
  --deepseek_vl2_path "${DEEPSEEK_VL2_PATH}" \
  --timeimm_text_mode "${TEXT_MODE}" \
  --use_gpu True
