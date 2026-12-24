#!/usr/bin/env bash
# Vast.ai onstart / unattended GRPO training launcher.
# Environment variables you can pass in `vastai create instance --env ...`:
#   MODEL_ID          (default: Qwen/Qwen2.5-VL-7B-Instruct)
#   NUM_GENERATIONS   (default: 8)
#   NUM_HF_SAMPLES    (default: 256)
#   MAX_STEPS         (default: 200)
#   USE_VLLM          (default: 1 on >=40GB VRAM, 0 otherwise)
#   HF_TOKEN          (required if PUSH_TO_HUB_REPO is set)
#   PUSH_TO_HUB_REPO  (optional e.g. miroslavln/qwen25-vl-7b-cad-grpo-lora)
#   AUTO_DESTROY      (if 1 and VAST_API_KEY + CONTAINER_ID set, destroys instance after upload)

set -euo pipefail

cd /workspace/img2cad-rl
mkdir -p /workspace/outputs

MODEL_ID="${MODEL_ID:-Qwen/Qwen2.5-VL-7B-Instruct}"
NUM_GENERATIONS="${NUM_GENERATIONS:-8}"
NUM_HF_SAMPLES="${NUM_HF_SAMPLES:-256}"
MAX_STEPS="${MAX_STEPS:-200}"
OUT_DIR="/workspace/outputs/grpo_run"

VRAM_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -d ' ')
echo "[Vast.ai] Detected GPU VRAM: ${VRAM_MIB} MiB"

EXTRA_ARGS=()
if [ "${VRAM_MIB:-0}" -ge 40000 ]; then
    echo "[Vast.ai] >=40 GB GPU detected -> enabling full bf16 LoRA + vLLM fast rollout engine"
    EXTRA_ARGS+=(--no-4bit)
    if [ "${USE_VLLM:-1}" = "1" ]; then
        EXTRA_ARGS+=(--use-vllm)
    fi
else
    echo "[Vast.ai] <40 GB GPU detected -> using 4-bit NF4 QLoRA"
    if [ "${USE_VLLM:-0}" = "1" ]; then
        EXTRA_ARGS+=(--use-vllm)
    fi
fi

if [ -n "${PUSH_TO_HUB_REPO:-}" ]; then
    EXTRA_ARGS+=(--push-to-hub "${PUSH_TO_HUB_REPO}")
fi

python -u train_grpo.py \
    --model "${MODEL_ID}" \
    --output-dir "${OUT_DIR}" \
    --num-generations "${NUM_GENERATIONS}" \
    --num-hf-samples "${NUM_HF_SAMPLES}" \
    --max-steps "${MAX_STEPS}" \
    "${EXTRA_ARGS[@]}" 2>&1 | tee /workspace/outputs/train.log

echo "[Vast.ai] Training finished! Adapter saved at ${OUT_DIR}/final_lora_adapter"

if [ "${AUTO_DESTROY:-0}" = "1" ] && [ -n "${VAST_API_KEY:-}" ] && [ -n "${CONTAINER_ID:-}" ]; then
    echo "[Vast.ai] AUTO_DESTROY=1 -> destroying Vast instance ${CONTAINER_ID} to stop billing..."
    vastai set api-key "${VAST_API_KEY}"
    yes | vastai destroy instance "${CONTAINER_ID}" || true
fi
