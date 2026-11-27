#!/usr/bin/env bash
# Evaluation-mode VAD entry. Frozen legacy entry remains available in VAD_SIM.
set -euo pipefail
TASK_ROOT="${AETHER_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
VAD_ROOT="${AETHER_EXTERNAL:-$(dirname "${TASK_ROOT}")}/VAD_SIM"
VAD_ENTRY="${AETHER_VAD_ADAPTER_ENTRY:-${TASK_ROOT}/scripts/agents/vad_inference_adapter.py}"
VAD_PYTHON="${VAD_PYTHON:-${HOME}/miniconda3/envs/uniad/bin/python}"
cd "${VAD_ROOT}"
export PYTHONPATH="${VAD_ROOT}:${VAD_ROOT}/tools/closeloop"
export AETHER_VAD_INFERENCE_MODE="${AETHER_VAD_INFERENCE_MODE:-eval}"
CUDA_VISIBLE_DEVICES="$1" "${VAD_PYTHON}" "${VAD_ENTRY}" \
  projects/configs/VAD/VAD_base_e2e.py ckpts/VAD_base.pth \
  --launcher none --eval bbox --tmpdir tmp --output "$2"
