#!/usr/bin/env bash
# Runs on a single 4x RTX 4090 Vast.ai host (HOST_IDX in 0..3, TOTAL_SHARDS=16).
# 1. Installs Blender 4.2.8 + s5cmd + Hunyuan3D-2 + Python deps ONCE.
# 2. Pre-warms HuggingFace snapshots ONCE into shared /root/.cache/huggingface so the 4 GPUs never race.
# 3. Launches 4 parallel GPU workers (CUDA_VISIBLE_DEVICES=0..3 -> shards HOST_IDX*4 .. HOST_IDX*4+3).

set -euo pipefail
HOST_IDX="${1:-0}"
GPUS_PER_HOST="${2:-4}"
TOTAL_SHARDS="${3:-16}"
EXTRA_ARGS="${4:-}"

exec > >(tee -a "/workspace/s3_host_${HOST_IDX}_master.log") 2>&1
source /root/.img2cad_s3_env

echo "=== [Host ${HOST_IDX}] [1/4] Installing Blender 4.2.8 + s5cmd + Hunyuan3D-2 system deps ==="
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq && apt-get install -y -qq wget curl xz-utils git build-essential cmake ninja-build \
  libx11-6 libxxf86vm1 libxfixes3 libxi6 libxrender1 libgl1 libglu1-mesa libsm6 libxkbcommon0 libegl1

if [ ! -x /usr/local/bin/blender ]; then
  for URL in \
    "https://mirrors.ocf.berkeley.edu/blender/release/Blender4.2/blender-4.2.8-linux-x64.tar.xz" \
    "https://ftp.nluug.nl/pub/graphics/blender/release/Blender4.2/blender-4.2.8-linux-x64.tar.xz" \
    "https://download.blender.org/release/Blender4.2/blender-4.2.8-linux-x64.tar.xz"; do
    if curl -fSL --connect-timeout 10 -o /tmp/blender.tar.xz "$URL"; then
      break
    fi
  done
  tar -xf /tmp/blender.tar.xz -C /opt/
  ln -sf /opt/blender-4.2.8-linux-x64/blender /usr/local/bin/blender
  rm -f /tmp/blender.tar.xz
fi

if ! command -v s5cmd >/dev/null 2>&1; then
  curl -fsSL "https://github.com/peak/s5cmd/releases/download/v2.2.2/s5cmd_2.2.2_Linux-64bit.tar.gz" -o /tmp/s5cmd.tgz \
    && tar -xzf /tmp/s5cmd.tgz -C /usr/local/bin s5cmd && rm -f /tmp/s5cmd.tgz || true
fi

PYBIN=$(which python3 || which python)
if [ -x /venv/main/bin/python ]; then
  PYBIN=/venv/main/bin/python
elif [ -x /opt/conda/bin/python ]; then
  PYBIN=/opt/conda/bin/python
fi
echo "Using Python: $PYBIN | GPUs:"
nvidia-smi --query-gpu=index,name,memory.total --format=csv

$PYBIN -m pip uninstall -y brotli brotlicffi >/dev/null 2>&1 || true
$PYBIN -m pip install -q --upgrade "brotli>=1.1.0" boto3 unsloth trl peft safetensors datasets scipy matplotlib pillow \
  transformers accelerate bitsandbytes diffusers einops omegaconf trimesh pygltflib pymeshlab \
  rembg onnxruntime-gpu opencv-python-headless imageio xatlas pybind11 scikit-image pyyaml tqdm

echo "=== [Host ${HOST_IDX}] [2/4] Installing & Patching Tencent/Hunyuan3D-2 ==="
if [ ! -d /workspace/Hunyuan3D-2 ]; then
  git clone --depth 1 https://github.com/Tencent/Hunyuan3D-2.git /workspace/Hunyuan3D-2
fi
$PYBIN -m pip install -q --no-deps -e /workspace/Hunyuan3D-2
(cd /workspace/Hunyuan3D-2/hy3dgen/texgen/custom_rasterizer && $PYBIN setup.py install >/dev/null 2>&1) || echo "[Warn] custom_rasterizer skipped"
(cd /workspace/Hunyuan3D-2/hy3dgen/texgen/differentiable_renderer && $PYBIN setup.py install >/dev/null 2>&1) || echo "[Warn] diff_renderer skipped"

$PYBIN - << 'PYEOF'
from pathlib import Path
import re

p1 = Path("/workspace/Hunyuan3D-2/hy3dgen/shapegen/pipelines.py")
t1 = p1.read_text()
helper = """
def _remap_dinov2_v5(sd):
    out = {}
    for k, v in sd.items():
        if ".attention.attention.query." in k:
            out[k.replace(".attention.attention.query.", ".attention.q_proj.")] = v
        elif ".attention.attention.key." in k:
            out[k.replace(".attention.attention.key.", ".attention.k_proj.")] = v
        elif ".attention.attention.value." in k:
            out[k.replace(".attention.attention.value.", ".attention.v_proj.")] = v
        elif ".attention.output.dense." in k:
            out[k.replace(".attention.output.dense.", ".attention.o_proj.")] = v
        elif ".mlp.weights_in." in k:
            a, b = v.chunk(2, dim=0)
            out[k.replace(".mlp.weights_in.", ".mlp.gate_proj.")] = a
            out[k.replace(".mlp.weights_in.", ".mlp.up_proj.")] = b
        elif ".mlp.weights_out." in k:
            out[k.replace(".mlp.weights_out.", ".mlp.down_proj.")] = v
        else:
            out[k] = v
    return out
"""
if "_remap_dinov2_v5" not in t1:
    t1 = t1.replace(
        "conditioner.load_state_dict(ckpt['conditioner'])",
        "conditioner.load_state_dict(_remap_dinov2_v5(ckpt['conditioner']), strict=False)",
    )
    p1.write_text(helper + "\n" + t1)

for tf in Path("/workspace/Hunyuan3D-2/hy3dgen/texgen").rglob("*.py"):
    txt = tf.read_text()
    if "from_pretrained(" in txt and "trust_remote_code" not in txt:
        new_txt = re.sub(
            r"(from_pretrained\([^)]*?)\)",
            lambda m: m.group(1) + (", trust_remote_code=True)" if not m.group(1).strip().endswith("(") else "trust_remote_code=True)"),
            txt,
        )
        if "custom_pipeline" in txt or "hunyuanpaint" in txt:
            tf.write_text(new_txt)
PYEOF

if [ -d /workspace/img2cad-rl ]; then
  cd /workspace/img2cad-rl && git pull origin main
else
  git clone https://github.com/miroslavln/img2cad-rl.git /workspace/img2cad-rl
  cd /workspace/img2cad-rl
fi

echo "=== [Host ${HOST_IDX}] [3/4] Pre-warming shared HuggingFace & rembg model caches once ==="
$PYBIN - << 'PYEOF'
from huggingface_hub import snapshot_download
for repo, patterns in [
    ("unsloth/Qwen2.5-VL-7B-Instruct-bnb-4bit", None),
    ("tencent/Hunyuan3D-2", ["hunyuan3d-dit-v2-0/*fp16*", "hunyuan3d-dit-v2-0/*.yaml", "hunyuan3d-paint-v2-0/**", "hunyuan3d-delight-v2-0/**", "*.json"]),
    ("depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf", None),
    ("depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf", None),
]:
    print("Pre-caching HF repo:", repo)
    snapshot_download(repo_id=repo, allow_patterns=patterns)
try:
    from rembg import new_session
    new_session("u2net")
except Exception:
    pass
print("PREWARM_ALL_MODELS_OK")
PYEOF

echo "=== [Host ${HOST_IDX}] [4/4] Launching ${GPUS_PER_HOST} parallel GPU shard workers (Total shards=${TOTAL_SHARDS}) ==="
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

PIDS=()
for (( g=0; g<GPUS_PER_HOST; g++ )); do
  SHARD_ID=$(( HOST_IDX * GPUS_PER_HOST + g ))
  LOG_FILE="/workspace/s3_shard_${SHARD_ID}.log"
  echo "  -> GPU ${g} assigned Shard ${SHARD_ID}/${TOTAL_SHARDS} (log: ${LOG_FILE})"
  CUDA_VISIBLE_DEVICES="${g}" $PYBIN /workspace/img2cad-rl/scripts/precache_dataset_s3.py \
    --shard-id "${SHARD_ID}" \
    --num-shards "${TOTAL_SHARDS}" \
    --pack-shard \
    ${EXTRA_ARGS} > "${LOG_FILE}" 2>&1 &
  PIDS+=($!)
done

FAILURES=0
for pid in "${PIDS[@]}"; do
  if ! wait "$pid"; then
    FAILURES=$((FAILURES + 1))
  fi
done

echo "HOST_${HOST_IDX}_ALL_DONE (failures=${FAILURES})" | tee "/workspace/HOST_${HOST_IDX}_ALL_DONE"
