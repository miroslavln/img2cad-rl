#!/usr/bin/env bash
# Phase S1 10-Scene x 3-Seed Full 5-System GPU Pilot Runner (Vast.ai >=40GB Ada/Ampere GPU).
# Requires /root/.img2cad_s3_env (AWS S3 credentials) and /root/.hf_token (HF token with facebook/sam-3d-objects access).
set -euo pipefail

export PYTHONUNBUFFERED=1
export HF_HUB_DISABLE_XET=1
source /root/.img2cad_s3_env
if [ -f /root/.hf_token ]; then
    export HF_TOKEN="$(cat /root/.hf_token | tr -d '\r\n ')"
    mkdir -p /root/.cache/huggingface /workspace/.cache/huggingface
    printf "%s" "$HF_TOKEN" > /root/.cache/huggingface/token
    printf "%s" "$HF_TOKEN" > /workspace/.cache/huggingface/token
fi

mkdir -p /workspace/s1_work /workspace/venvs
cd /workspace
if [ ! -d /workspace/img2cad-rl ]; then
    git clone https://github.com/miroslavln/img2cad-rl.git /workspace/img2cad-rl
fi
cd /workspace/img2cad-rl
if [ "${SKIP_GIT_RESET:-0}" != "1" ]; then
    git fetch origin main && git reset --hard origin/main
fi

MAIN_PY=$( [ -x /venv/main/bin/python ] && echo /venv/main/bin/python || which python3 )
echo "[S1 Cloud] Using MAIN_PY=${MAIN_PY}"
nvidia-smi

# 1. Pull pre-staged 10-scene Hypersim test-split pilot + Phase 13 7B LoRA adapter from S3
$MAIN_PY - << 'PYEOF'
import os, tarfile, boto3
from pathlib import Path

s3 = boto3.client("s3")
bucket = os.environ["IMG2CAD_S3_BUCKET"]
for key, dest_dir in [
    ("s1_pilot/s1_hypersim_pilot.tar.gz", Path("/workspace/s1_hypersim_pilot")),
    ("s1_pilot/phase13_7b_adapter.tar.gz", Path("/workspace/phase13_7b_adapter")),
]:
    if not dest_dir.exists() or not any(dest_dir.iterdir()):
        dest_dir.mkdir(parents=True, exist_ok=True)
        tar_p = Path("/tmp") / Path(key).name
        print(f"[S3 Pull] s3://{bucket}/{key} -> {dest_dir}")
        s3.download_file(bucket, key, str(tar_p))
        with tarfile.open(tar_p, "r:gz") as tf:
            tf.extractall(dest_dir)
        tar_p.unlink(missing_ok=True)
print("[S3 Pull] Pilot scenes & Phase 13 adapter ready.")
PYEOF

PILOT_DIR="/workspace/s1_hypersim_pilot"
WORK_DIR="/workspace/s1_work"
SEEDS="${S1_SEEDS:-0,1,2}"

# Helper to checkpoint lightweight JSON metadata/reports to S3 in <1s after every stage
sync_progress_s3() {
    local stage_tag="$1"
    $MAIN_PY - << PYEOF || true
import os, tarfile, boto3
from pathlib import Path
s3 = boto3.client("s3")
bucket = os.environ["IMG2CAD_S3_BUCKET"]
work = Path("${WORK_DIR}")
tar_p = Path("/tmp/s1_progress_meta.tar.gz")
with tarfile.open(tar_p, "w:gz", compresslevel=1) as tf:
    for pattern in (
        "moge_cache/*.json",
        "hy3d_shapes/hy3d_timings.json",
        "orient_anything/*.json",
        "predictions/*/*/*.json",
        "s1_pilot_cloud_report.json",
    ):
        for p in sorted(work.glob(pattern)):
            if p.is_file():
                tf.add(p, arcname=str(p.relative_to(work)))
s3.upload_file(str(tar_p), bucket, "s1_pilot/results/s1_progress_meta_latest.tar.gz")
if (work / "s1_pilot_cloud_report.json").exists():
    s3.upload_file(str(work / "s1_pilot_cloud_report.json"), bucket, "s1_pilot/results/s1_pilot_cloud_report.json")
print(f"[S3 Checkpoint] Synced metadata after ${stage_tag}")
PYEOF
}

# ---------------------------------------------------------------------------
# Stage 1 & 2 & 3 & 4: Main Env (MoGe-2, Hunyuan3D-2 Shape, Orient-Anything, System D, System A)
# ---------------------------------------------------------------------------
echo "=== [1/6] Installing MoGe-2, Hunyuan3D-2, and Orient-Anything into main env ==="
uv pip install --python "$MAIN_PY" --no-deps \
    "git+https://github.com/microsoft/MoGe.git" \
    "git+https://github.com/EasternJournalist/utils3d-moge.git"
uv pip install --python "$MAIN_PY" "brotli>=1.2.0" opencv-python-headless h5py trimesh scipy boto3 einops timm diffusers accelerate rembg pymeshlab pygltflib

if [ ! -d /workspace/Hunyuan3D-2 ]; then
    git clone --depth 1 https://github.com/Tencent-Hunyuan/Hunyuan3D-2.git /workspace/Hunyuan3D-2
    uv pip install --python "$MAIN_PY" -e /workspace/Hunyuan3D-2 --no-deps
fi
if [ ! -d /workspace/Orient-Anything ]; then
    git clone --depth 1 https://github.com/SpatialVision/Orient-Anything.git /workspace/Orient-Anything
fi
sed -i 's|"./assets/|"/workspace/Orient-Anything/assets/|g' /workspace/Orient-Anything/utils.py || true

echo "=== [2/6] Running Stage: moge (microsoft/moge-2-vitl-normal) ==="
$MAIN_PY -u /workspace/img2cad-rl/benchmarks/s1_cloud_runners.py \
    --stage moge --pilot-dir "$PILOT_DIR" --work-dir "$WORK_DIR" --seeds "$SEEDS"
sync_progress_s3 "moge"

# ---------------------------------------------------------------------------
# Isolated `transformers==4.49.0` Env for Hunyuan3D-2, Orient-Anything, & MIDI-3D
# (avoids `transformers 5.x` DINOv2 q_proj/mlp key rename breaking HY3D & Orient-Anything)
# ---------------------------------------------------------------------------
echo "=== [3/6] Setting up transformers-4.49 venv for HY3D, Orient-Anything, & MIDI-3D ==="
MIDI_VENV="/workspace/venvs/midi"
if [ ! -x "$MIDI_VENV/bin/python" ]; then
    uv venv "$MIDI_VENV" --python 3.10
    uv pip install --python "$MIDI_VENV/bin/python" \
        "torch==2.5.1+cu121" "torchvision==0.20.1+cu121" \
        --extra-index-url https://download.pytorch.org/whl/cu121
    uv pip install --python "$MIDI_VENV/bin/python" \
        torch-cluster -f https://data.pyg.org/whl/torch-2.5.1+cu121.html
    uv pip install --python "$MIDI_VENV/bin/python" \
        "brotli>=1.2.0" diffusers "transformers==4.49.0" "pydantic==2.10.6" einops "huggingface_hub<1.0" \
        opencv-python-headless trimesh omegaconf scikit-image numpy peft pytorch-lightning gradio \
        scipy timm accelerate pygltflib pymeshlab rembg onnxruntime matplotlib h5py
    uv pip install --python "$MIDI_VENV/bin/python" -e /workspace/Hunyuan3D-2 --no-deps
fi

echo "=== [3a/6] Running Stage: hy3d_orient (Hunyuan3D-2 shape-only + Orient-Anything) ==="
"$MIDI_VENV/bin/python" -u /workspace/img2cad-rl/benchmarks/s1_cloud_runners.py \
    --stage hy3d_orient --pilot-dir "$PILOT_DIR" --work-dir "$WORK_DIR" --seeds "$SEEDS" \
    --oa-repo-dir /workspace/Orient-Anything
sync_progress_s3 "hy3d_orient"

echo "=== [3b/6] Running Stage: system_d (D_5dof & D_7dof visible-surface pose solver) ==="
$MAIN_PY -u /workspace/img2cad-rl/benchmarks/s1_cloud_runners.py \
    --stage system_d --pilot-dir "$PILOT_DIR" --work-dir "$WORK_DIR" --seeds "$SEEDS"
sync_progress_s3 "system_d"

echo "=== [4/6] Running Stage: system_a (Phase 13 7B LoRA VLM w/ fixed glTF rotation) ==="
$MAIN_PY -u /workspace/img2cad-rl/benchmarks/s1_cloud_runners.py \
    --stage system_a --pilot-dir "$PILOT_DIR" --work-dir "$WORK_DIR" --seeds "$SEEDS" \
    --adapter-dir /workspace/phase13_7b_adapter
sync_progress_s3 "system_a"

# ---------------------------------------------------------------------------
# Stage 5: Run MIDI-3D (`VAST-AI/MIDI-3D`) in $MIDI_VENV
# ---------------------------------------------------------------------------
echo "=== [5/6] Running System B (MIDI-3D) ==="
if [ ! -d /workspace/MIDI-3D ]; then
    git clone --depth 1 https://github.com/VAST-AI-Research/MIDI-3D.git /workspace/MIDI-3D
fi
"$MIDI_VENV/bin/python" -u /workspace/img2cad-rl/benchmarks/s1_cloud_runners.py \
    --stage midi --pilot-dir "$PILOT_DIR" --work-dir "$WORK_DIR" --seeds "$SEEDS" \
    --midi-repo-dir /workspace/MIDI-3D
sync_progress_s3 "midi"

# ---------------------------------------------------------------------------
# Stage 6: Isolated SAM 3D Objects Env (`facebook/sam-3d-objects`)
# ---------------------------------------------------------------------------
echo "=== [6/6] Setting up isolated SAM 3D Objects env & running Systems C0 & C1 ==="
SAM3D_VENV="/workspace/venvs/sam3d"
if [ ! -d /workspace/sam-3d-objects ]; then
    git clone --depth 1 https://github.com/facebookresearch/sam-3d-objects.git /workspace/sam-3d-objects
fi
if [ ! -x "$SAM3D_VENV/bin/python" ]; then
    uv venv "$SAM3D_VENV" --python 3.11
    uv pip install --python "$SAM3D_VENV/bin/python" \
        --index-strategy unsafe-best-match \
        --extra-index-url https://download.pytorch.org/whl/cu121 \
        --find-links https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.5.1_cu121.html \
        --find-links https://data.pyg.org/whl/torch-2.5.1+cu121.html \
        "setuptools==75.8.2" wheel ninja packaging \
        "torch==2.5.1+cu121" "torchvision==0.20.1+cu121" "torchaudio==2.5.1+cu121" \
        "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3%2Bcu12torch2.5cxx11abiFALSE-cp311-cp311-linux_x86_64.whl" \
        "xformers==0.0.28.post3" "spconv-cu121==2.3.8" "kaolin==0.17.0" \
        "huggingface_hub[cli]<1.0" "hydra-core==1.3.2" hydra-submitit-launcher omegaconf loguru einops-exts roma timm \
        open3d opencv-python-headless trimesh scipy h5py fvcore iopath \
        seaborn matplotlib gradio "lightning==2.3.3" optree easydict plyfile pymeshfix xatlas pyvista \
        rootutils orjson simplejson point-cloud-utils pyrender scikit-image ftfy pycocotools Rtree OpenEXR peft av \
        astor async-timeout colorama crcmod deprecation fasteners fqdn gdown httplib2 igraph imath isoduration \
        jsonlines jsonpickle jsonpointer librosa objsize optimum panda3d-gltf pydot pymongo PySocks python-pycg \
        randomname smplx tensorboard tomli uri-template webcolors webdataset
    # Build/install PyTorch3D + gsplat + nvdiffrast + MoGe + EasternJournalist/utils3d for torch 2.5.1+cu121
    CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}" FORCE_CUDA=1 TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.6;8.9}" MAX_JOBS=8 \
    uv pip install --python "$SAM3D_VENV/bin/python" --no-build-isolation \
        "git+https://github.com/facebookresearch/pytorch3d.git@75ebeeaea0908c5527e7b1e305fbc7681382db47" \
        "git+https://github.com/nerfstudio-project/gsplat.git@2323de5905d5e90e035f792fe65bad0fedd413e7" \
        "git+https://github.com/NVlabs/nvdiffrast.git"
    uv pip install --python "$SAM3D_VENV/bin/python" --no-deps \
        "git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8" \
        "git+https://github.com/microsoft/MoGe.git@a8c37341bc0325ca99b9d57981cc3bb2bd3e255b" \
        -e /workspace/sam-3d-objects
    if [ -f /workspace/sam-3d-objects/patching/hydra ]; then
        (cd /workspace/sam-3d-objects && "$SAM3D_VENV/bin/python" ./patching/hydra) || true
    fi
fi

if [ ! -f /workspace/sam-3d-objects/checkpoints/hf/pipeline.yaml ]; then
    echo "[SAM3D] Downloading gated facebook/sam-3d-objects checkpoints ..."
    "$SAM3D_VENV/bin/python" - << 'PYEOF'
import os, shutil
from pathlib import Path
from huggingface_hub import snapshot_download
dl_dir = Path("/workspace/sam-3d-objects/checkpoints/hf-download")
snapshot_download(
    repo_id="facebook/sam-3d-objects",
    repo_type="model",
    local_dir=str(dl_dir),
    max_workers=4,
    token=os.environ.get("HF_TOKEN"),
)
target = Path("/workspace/sam-3d-objects/checkpoints/hf")
if (dl_dir / "checkpoints").exists():
    if target.exists():
        shutil.rmtree(target)
    shutil.move(str(dl_dir / "checkpoints"), str(target))
    shutil.rmtree(dl_dir, ignore_errors=True)
else:
    shutil.move(str(dl_dir), str(target))
print("[SAM3D] Checkpoints ready:", (target / "pipeline.yaml").exists())
PYEOF
fi

CONDA_PREFIX="${CUDA_HOME:-/usr/local/cuda}" \
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}" \
LIDRA_SKIP_INIT=true \
"$SAM3D_VENV/bin/python" -u /workspace/img2cad-rl/benchmarks/s1_cloud_runners.py \
    --stage sam3d --pilot-dir "$PILOT_DIR" --work-dir "$WORK_DIR" --seeds "$SEEDS" \
    --sam3d-repo-dir /workspace/sam-3d-objects \
    --sam3d-config /workspace/sam-3d-objects/checkpoints/hf/pipeline.yaml
sync_progress_s3 "sam3d"

# ---------------------------------------------------------------------------
# Stage 7: Unified Evaluation & S3 Upload
# ---------------------------------------------------------------------------
echo "=== [7/7] Running Unified S1 Evaluation & Paired Bootstrap Margins ==="
$MAIN_PY -u /workspace/img2cad-rl/benchmarks/s1_cloud_runners.py \
    --stage evaluate --pilot-dir "$PILOT_DIR" --work-dir "$WORK_DIR" --seeds "$SEEDS"
sync_progress_s3 "evaluate_complete"

echo "ALL_S1_PILOT_STAGES_COMPLETE"
