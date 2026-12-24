#!/usr/bin/env bash
# Phase 3 Vast.ai launcher: Image-only Blender GRPO with relative Z-depth reward + 3-turn refinement eval.
# Automatically scales num_generations (G=8 on >=30GB RTX 5090, G=4 on 24GB RTX 4090).
set -euo pipefail

REPO_DIR="${REPO_DIR:-/workspace/img2cad-rl}"
OUT_DIR="${OUT_DIR:-/workspace/outputs/phase3_blender_7b_depth}"
MAX_STEPS="${MAX_STEPS:-400}"
SFT_STEPS="${SFT_STEPS:-30}"
NUM_PROC_VARS="${NUM_PROC_VARS:-72}"
NUM_HF="${NUM_HF:-24}"
EVAL_TURNS="${EVAL_TURNS:-3}"

VRAM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -d ' ')
if [ "${NUM_GENERATIONS:-}" = "" ]; then
  if [ "${VRAM_MB:-0}" -ge 30000 ]; then
    NUM_GENERATIONS=8
    GPU_MEM_UTIL=0.60
  else
    NUM_GENERATIONS=4
    GPU_MEM_UTIL=0.55
  fi
else
  GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.55}"
fi

mkdir -p "$OUT_DIR"
cd "$REPO_DIR"
echo "[Phase 3] VRAM=${VRAM_MB}MiB | G=${NUM_GENERATIONS} | steps=${MAX_STEPS} | proc_vars=${NUM_PROC_VARS} | eval_turns=${EVAL_TURNS}"

python -u train_grpo.py \
  --env blender --unsloth \
  --model Qwen/Qwen2.5-VL-7B-Instruct \
  --num-procedural-variations "$NUM_PROC_VARS" --num-hf-samples "$NUM_HF" \
  --sft-steps "$SFT_STEPS" --sft-lr 1e-4 \
  --num-generations "$NUM_GENERATIONS" --max-steps "$MAX_STEPS" \
  --max-seq-length 2560 --max-completion-length 1280 \
  --gpu-memory-utilization "$GPU_MEM_UTIL" \
  --output-dir "$OUT_DIR" \
  2>&1 | tee "$OUT_DIR/phase3.log"
RC=${PIPESTATUS[0]}
echo "PHASE3_EXIT_CODE=$RC" | tee -a "$OUT_DIR/phase3.log"

if [ "$RC" -eq 0 ]; then
  python -u eval_blender_lora.py \
    --run-dir "$OUT_DIR" \
    --num-scenes 3 --turns "$EVAL_TURNS" --samples 16 --resolution 256 \
    2>&1 | tee -a "$OUT_DIR/phase3_eval.log"
  echo "PHASE3_EVAL_EXIT_CODE=${PIPESTATUS[0]}" | tee -a "$OUT_DIR/phase3.log"
fi
