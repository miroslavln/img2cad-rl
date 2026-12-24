#!/usr/bin/env bash
# Vast.ai onstart / unattended GRPO training launcher.
# Environment variables you can pass in `vastai create instance --env ...`:
#   ENV_MODE          (default: cad — set to 'blender' for Headless Blender + BlendNet GRPO training)
#   MODEL_ID          (default: Qwen/Qwen2.5-VL-7B-Instruct)
#   NUM_GENERATIONS       (default: 8)
#   NUM_HF_SAMPLES        (default: 256)
#   SFT_STEPS             (default: 0 — set to 40-60 for Blender/CAD cold-start SFT warmup before GRPO)
#   MAX_STEPS             (default: 200)
#   MAX_COMPLETION_LENGTH (default: 640)
#   USE_UNSLOTH           (default: 1 — enables Unsloth FastVisionModel + vLLM standby memory sharing)
#   USE_VLLM              (default: 1 on >=20GB VRAM with Unsloth, or >=40GB without Unsloth)
#   HF_TOKEN              (required if PUSH_TO_HUB_REPO is set)
#   PUSH_TO_HUB_REPO      (optional e.g. miroslavln/qwen25-vl-7b-cad-grpo-lora)
#   AUTO_DESTROY          (if 1 and VAST_API_KEY + CONTAINER_ID set, destroys instance after upload)

set -euo pipefail

cd /workspace/img2cad-rl
mkdir -p /workspace/outputs

# Pull latest Python code if repo has git metadata (avoids waiting for a full Docker rebuild on code edits)
if [ -d .git ]; then
    git pull --ff-only origin main || true
fi

ENV_MODE="${ENV_MODE:-cad}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen2.5-VL-7B-Instruct}"
NUM_GENERATIONS="${NUM_GENERATIONS:-8}"
NUM_HF_SAMPLES="${NUM_HF_SAMPLES:-256}"
SFT_STEPS="${SFT_STEPS:-0}"
MAX_STEPS="${MAX_STEPS:-200}"
MAX_COMPLETION_LENGTH="${MAX_COMPLETION_LENGTH:-640}"
USE_UNSLOTH="${USE_UNSLOTH:-1}"
OUT_DIR="/workspace/outputs/grpo_run"

VRAM_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -d ' ')
echo "[Vast.ai] Detected GPU VRAM: ${VRAM_MIB} MiB (USE_UNSLOTH=${USE_UNSLOTH})"

EXTRA_ARGS=()
if [ "${USE_UNSLOTH}" = "1" ]; then
    export UNSLOTH_VLLM_STANDBY=1
    EXTRA_ARGS+=(--unsloth --gpu-memory-utilization 0.60)
    if [ "${VRAM_MIB:-0}" -ge 40000 ]; then
        EXTRA_ARGS+=(--no-4bit)
    fi
    if [ "${USE_VLLM:-1}" = "0" ]; then
        EXTRA_ARGS+=(--no-vllm)
    fi
elif [ "${VRAM_MIB:-0}" -ge 40000 ]; then
    echo "[Vast.ai] >=40 GB GPU detected -> enabling full bf16 LoRA + TRL vLLM rollout engine"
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
    --env "${ENV_MODE}" \
    --model "${MODEL_ID}" \
    --output-dir "${OUT_DIR}" \
    --num-generations "${NUM_GENERATIONS}" \
    --num-hf-samples "${NUM_HF_SAMPLES}" \
    --sft-steps "${SFT_STEPS}" \
    --max-steps "${MAX_STEPS}" \
    --max-completion-length "${MAX_COMPLETION_LENGTH}" \
    "${EXTRA_ARGS[@]}" 2>&1 | tee /workspace/outputs/train.log

echo "[Vast.ai] Training finished! Adapter saved at ${OUT_DIR}/final_lora_adapter"

if [ "${AUTO_DESTROY:-0}" = "1" ] && [ -n "${VAST_API_KEY:-}" ] && [ -n "${CONTAINER_ID:-}" ]; then
    echo "[Vast.ai] AUTO_DESTROY=1 -> destroying Vast instance ${CONTAINER_ID} to stop billing..."
    vastai set api-key "${VAST_API_KEY}"
    yes | vastai destroy instance "${CONTAINER_ID}" || true
fi
