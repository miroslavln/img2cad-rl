#!/usr/bin/env bash
# Phase S1.2 Full 80-Scene (50 Hypersim + 30 3D-FRONT) GPU Bake-Off Runner (Supports Sharding: SHARD_INDEX / NUM_SHARDS).
# Requires S1_GIT_COMMIT (full hash of a PUSHED commit): the run aborts before using the GPU if the code does not match it.
# Requires /root/.img2cad_s3_env (AWS S3 credentials) and /root/.hf_token (HF token with facebook/sam-3d-objects access).
set -euo pipefail

: "${S1_GIT_COMMIT:?Set S1_GIT_COMMIT to the full hash of the pushed commit to benchmark}"

export PYTHONUNBUFFERED=1
export HF_HUB_DISABLE_XET=1
source /root/.img2cad_s3_env
if [ -f /root/.hf_token ]; then
    export HF_TOKEN="$(cat /root/.hf_token | tr -d '\r\n ')"
    mkdir -p /root/.cache/huggingface /workspace/.cache/huggingface
    printf "%s" "$HF_TOKEN" > /root/.cache/huggingface/token
    printf "%s" "$HF_TOKEN" > /workspace/.cache/huggingface/token
fi

SHARD_INDEX="${SHARD_INDEX:-0}"
NUM_SHARDS="${NUM_SHARDS:-1}"
SEEDS="${S1_SEEDS:-0,1,2}"
S3_BENCH_KEY="${S3_BENCH_KEY:-s1_full/s1_full_benchmark.tar.gz}"
S3_PREFIX="${S3_PREFIX:-s1_full/results}"

mkdir -p /workspace/s1_work /workspace/venvs
cd /workspace
if [ ! -d /workspace/img2cad-rl ]; then
    git clone https://github.com/miroslavln/img2cad-rl.git /workspace/img2cad-rl
fi
cd /workspace/img2cad-rl
if [ "${SKIP_GIT_RESET:-0}" != "1" ]; then
    git fetch origin
    git reset --hard "$S1_GIT_COMMIT" || { echo "[S1.2 Cloud] ABORT: $S1_GIT_COMMIT is not on origin. Push it first."; exit 1; }
fi
if [ "$(git rev-parse HEAD)" != "$S1_GIT_COMMIT" ]; then
    echo "[S1.2 Cloud] ABORT: code is at $(git rev-parse HEAD), expected $S1_GIT_COMMIT"
    exit 1
fi
git status --short --untracked-files=no

MAIN_PY=$( [ -x /venv/main/bin/python ] && echo /venv/main/bin/python || which python3 )
echo "[S1.2 Cloud] Shard ${SHARD_INDEX}/${NUM_SHARDS} | Using MAIN_PY=${MAIN_PY}"
nvidia-smi

# 1. Pull pre-staged 80-scene S1.2 benchmark + Phase 13 7B LoRA adapter from S3
$MAIN_PY - << PYEOF
import os, tarfile, boto3
from pathlib import Path

s3 = boto3.client("s3")
bucket = os.environ["IMG2CAD_S3_BUCKET"]
for key, dest_dir in [
    ("${S3_BENCH_KEY}", Path("/workspace/s1_full_benchmark")),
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
print("[S3 Pull] S1.2 80-scene benchmark & Phase 13 adapter ready.")
PYEOF

BENCH_DIR="/workspace/s1_full_benchmark"
WORK_DIR="/workspace/s1_work"
SHARD_TAG="shard_${SHARD_INDEX}_of_${NUM_SHARDS}"

sync_progress_s3() {
    local stage_tag="$1"
    $MAIN_PY - << PYEOF || true
import os, tarfile, boto3
from pathlib import Path
s3 = boto3.client("s3")
bucket = os.environ["IMG2CAD_S3_BUCKET"]
work = Path("${WORK_DIR}")
tar_p = Path("/tmp/s1_meta_${SHARD_TAG}.tar.gz")
with tarfile.open(tar_p, "w:gz", compresslevel=1) as tf:
    for pattern in (
        "moge_cache/*.json",
        "hy3d_shapes/hy3d_timings.json",
        "orient_anything/*.json",
        "predictions/*/*/*.json",
        "*.json",
    ):
        for p in sorted(work.glob(pattern)):
            if p.is_file():
                tf.add(p, arcname=str(p.relative_to(work)))
s3.upload_file(str(tar_p), bucket, "${S3_PREFIX}/${SHARD_TAG}_meta_latest.tar.gz")
for rpt in sorted(work.glob("*report.json")) + sorted(work.glob("shard_*_eval_records.json")):
    s3.upload_file(str(rpt), bucket, f"${S3_PREFIX}/{rpt.name}")
print(f"[S3 Checkpoint] Synced ${SHARD_TAG} after ${stage_tag}")
PYEOF
}

# Upload generated geometry so results can be re-scored without a GPU. A and D meshes are the shared Hunyuan3D-2 shapes
# placed by the boxes in the metadata, so only the shapes are uploaded for those two.
MESH_UPLOAD_FAILED=0
sync_meshes_s3() {
    $MAIN_PY - "$@" << PYEOF || { MESH_UPLOAD_FAILED=1; echo "[S3 Meshes] WARNING: upload failed for: $*"; }
import os, sys, boto3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
s3 = boto3.client("s3")
bucket = os.environ["IMG2CAD_S3_BUCKET"]
work = Path("${WORK_DIR}")
files = [p for pattern in sys.argv[1:] for p in sorted(work.glob(pattern)) if p.is_file()]
if not files:
    sys.exit(f"no files match {sys.argv[1:]}")
with ThreadPoolExecutor(8) as pool:
    list(pool.map(lambda p: s3.upload_file(str(p), bucket, f"${S3_PREFIX}/meshes/{p.relative_to(work).as_posix()}"), files))
print(f"[S3 Meshes] Uploaded {len(files)} files, {sum(p.stat().st_size for p in files) / 1e9:.2f} GB")
PYEOF
}

COMMON_ARGS=(
    --pilot-dir "$BENCH_DIR"
    --work-dir "$WORK_DIR"
    --seeds "$SEEDS"
    --shard-index "$SHARD_INDEX"
    --num-shards "$NUM_SHARDS"
    --subset-multi-seed-only
    --system-a-subset-only
    --dof-list "5"
    --enforce-pilot-exclusion
)

# ---------------------------------------------------------------------------
# Stage 1 & 2: Main Env + MoGe-2
# ---------------------------------------------------------------------------
echo "=== [1/7] Installing MoGe-2 & core deps into main env ==="
uv pip install --python "$MAIN_PY" --no-deps \
    "git+https://github.com/microsoft/MoGe.git" \
    "git+https://github.com/EasternJournalist/utils3d-moge.git"
uv pip install --python "$MAIN_PY" "brotli>=1.2.0" opencv-python-headless h5py trimesh scipy boto3 einops timm diffusers accelerate rembg pymeshlab pygltflib

if [ ! -d /workspace/Hunyuan3D-2 ]; then
    git clone --depth 1 https://github.com/Tencent-Hunyuan/Hunyuan3D-2.git /workspace/Hunyuan3D-2
fi
if [ ! -d /workspace/Orient-Anything ]; then
    git clone --depth 1 https://github.com/SpatialVision/Orient-Anything.git /workspace/Orient-Anything
fi
sed -i 's|"./assets/|"/workspace/Orient-Anything/assets/|g' /workspace/Orient-Anything/utils.py || true

echo "=== [2/7] Running Stage: moge ==="
$MAIN_PY -u /workspace/img2cad-rl/benchmarks/s1_cloud_runners.py --stage moge "${COMMON_ARGS[@]}"
sync_progress_s3 "moge"
sync_meshes_s3 "moge_cache/*.npz"

# ---------------------------------------------------------------------------
# Stage 3: Isolated transformers==4.49.0 Venv (HY3D + Orient-Anything + MIDI-3D)
# ---------------------------------------------------------------------------
echo "=== [3/7] Setting up transformers-4.49 venv & running hy3d_orient ==="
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

"$MIDI_VENV/bin/python" -u /workspace/img2cad-rl/benchmarks/s1_cloud_runners.py \
    --stage hy3d_orient "${COMMON_ARGS[@]}" --oa-repo-dir /workspace/Orient-Anything
sync_progress_s3 "hy3d_orient"
sync_meshes_s3 "hy3d_shapes/*/*.glb"

echo "=== [3b/7] Running Stage: system_d (D_5dof visible-surface pose solver) ==="
$MAIN_PY -u /workspace/img2cad-rl/benchmarks/s1_cloud_runners.py --stage system_d "${COMMON_ARGS[@]}"
sync_progress_s3 "system_d"

echo "=== [4/7] Running Stage: system_a (Phase 13 7B LoRA on 20-scene subset) ==="
$MAIN_PY -u /workspace/img2cad-rl/benchmarks/s1_cloud_runners.py \
    --stage system_a "${COMMON_ARGS[@]}" --adapter-dir /workspace/phase13_7b_adapter
sync_progress_s3 "system_a"

# ---------------------------------------------------------------------------
# Stage 5: System B (MIDI-3D)
# ---------------------------------------------------------------------------
echo "=== [5/7] Running System B (MIDI-3D) ==="
if [ ! -d /workspace/MIDI-3D ]; then
    git clone --depth 1 https://github.com/VAST-AI-Research/MIDI-3D.git /workspace/MIDI-3D
fi
"$MIDI_VENV/bin/python" -u /workspace/img2cad-rl/benchmarks/s1_cloud_runners.py \
    --stage midi "${COMMON_ARGS[@]}" --midi-repo-dir /workspace/MIDI-3D
sync_progress_s3 "midi"
sync_meshes_s3 "predictions/B_midi/*/meshes/*.ply"

# ---------------------------------------------------------------------------
# Stage 6: Isolated SAM 3D Objects Env (Systems C0 & MoGe-2-Calibrated C1)
# ---------------------------------------------------------------------------
echo "=== [6/7] Setting up SAM 3D Objects env & running Systems C0 & C1 ==="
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
    --stage sam3d "${COMMON_ARGS[@]}" \
    --sam3d-repo-dir /workspace/sam-3d-objects \
    --sam3d-config /workspace/sam-3d-objects/checkpoints/hf/pipeline.yaml
sync_progress_s3 "sam3d"
sync_meshes_s3 "predictions/C0_sam3d_raw/*/meshes/*.ply" "predictions/C1_sam3d_cleaned/*/meshes/*.ply"

# ---------------------------------------------------------------------------
# Stage 6b: System E (Mira-Scene). Runs last, and a failure here must not lose the other systems' results.
# ---------------------------------------------------------------------------
echo "=== [6b/7] Setting up & running System E (Mira-Scene) ==="
MIRA_FAILED=0
MIRA_DIR="/workspace/Mira-Scene"
MIRA_VENV="/workspace/venvs/mira_ccm"
MIRA_CKPT="/workspace/checkpoints/mira-scene"
MIRA_COMMIT="ddfe6de1d2ed1d23745b8852d70fcd515693d856"
run_mira() (
    set -e
    if [ ! -d "$MIRA_DIR/.git" ]; then
        git clone https://github.com/VAST-AI-Research/Mira-Scene.git "$MIRA_DIR"
    fi
    git -C "$MIRA_DIR" checkout -q "$MIRA_COMMIT"
    if [ ! -f "$MIRA_VENV/.ready" ]; then
        uv venv --allow-existing "$MIRA_VENV" --python 3.11
        uv pip install --python "$MIRA_VENV/bin/python" \
            --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cu121 \
            "torch==2.5.1+cu121" "torchvision==0.20.1+cu121" "xformers==0.0.28.post3" "spconv-cu121==2.3.8" "numpy<2" \
            "diffusers>=0.31,<0.36" "transformers>=4.46,<4.50" "huggingface_hub<1.0" accelerate safetensors einops omegaconf \
            hydra-core jaxtyping typeguard pytoml pytorch-lightning tensorboard tensorboardX peft webdataset pandas h5py ftfy \
            imageio imageio-ffmpeg scikit-image matplotlib opencv-python-headless open3d trimesh scipy pillow tqdm pyyaml requests \
            psutil "utils3d @ git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8"
        PYTHONPATH="$MIRA_DIR/infer_scripts:$MIRA_DIR/Mira-CCM/src:$MIRA_DIR/UniDataset/src" "$MIRA_VENV/bin/python" -c "
from miraccm.systems.shape_synthesis.data_processor.ccm_voxel import DataProcessor
from miraccm.pipelines.shape_synthesis.pipeline_ccm_voxel import CCMVoxelPipeline
from utils.solve_transform import solve_similarity_transforms_joint"
        touch "$MIRA_VENV/.ready"
    fi
    "$MIRA_VENV/bin/python" -c "
from huggingface_hub import snapshot_download
snapshot_download('Yang-Tian/Mira-Scene', allow_patterns=['pipeline/*'], local_dir='$MIRA_CKPT')"
    CONDA_PREFIX="${CUDA_HOME:-/usr/local/cuda}" CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}" \
    "$MIRA_VENV/bin/python" -u /workspace/img2cad-rl/benchmarks/s1_cloud_runners.py \
        --stage mira "${COMMON_ARGS[@]}" \
        --mira-repo-dir "$MIRA_DIR" --mira-ckpt-dir "$MIRA_CKPT/pipeline" \
        --sam3d-python "$SAM3D_VENV/bin/python" --sam3d-repo-dir /workspace/sam-3d-objects \
        --sam3d-config /workspace/sam-3d-objects/checkpoints/hf/pipeline.yaml
)
# Not `run_mira || ...`: bash ignores `set -e` inside a function called that way
set +e
run_mira
[ $? -eq 0 ] || MIRA_FAILED=1
set -e
sync_progress_s3 "mira"
sync_meshes_s3 "predictions/E_mira/*/meshes/*.ply"

# ---------------------------------------------------------------------------
# Stage 7: Shard Evaluation & S3 Upload
# ---------------------------------------------------------------------------
echo "=== [7/7] Running Unified S1.2 Evaluation on ${SHARD_TAG} ==="
$MAIN_PY -u /workspace/img2cad-rl/benchmarks/s1_cloud_runners.py --stage evaluate "${COMMON_ARGS[@]}"
sync_progress_s3 "evaluate_complete"

if [ "$MIRA_FAILED" = "1" ]; then
    echo "SYSTEM_E_INCOMPLETE: Mira-Scene failed, so its scores are missing or partial. Do not read the S1 gate until it is fixed; rerunning this script keeps finished work"
fi
if [ "$MESH_UPLOAD_FAILED" = "1" ]; then
    echo "MESH_UPLOAD_INCOMPLETE: copy ${WORK_DIR} off this machine before destroying it"
fi
echo "ALL_S1_SHARD_STAGES_COMPLETE (${SHARD_TAG})"
