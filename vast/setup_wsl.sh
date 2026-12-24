#!/usr/bin/env bash
# Setup script for running img2cad-rl + Headless Blender 4.2 + CUDA GRPO inside WSL2 (Ubuntu-22.04).
set -euo pipefail

REPO_WIN="/mnt/d/proj/RL"
TARGET_DIR="$HOME/proj/img2cad-rl"
WIN_HF_CACHE="/mnt/c/Users/miros/.cache/huggingface"

if [ "$(id -u)" -eq 0 ]; then
    echo "[WSL Root] Checking Headless Blender 4.2.8 LTS installation..."
    rm -rf /opt/blende
    if [ ! -x /opt/blender/blender ]; then
        ARCHIVE="/var/tmp/blender-4.2.8-linux-x64.tar.xz"
        if [ ! -s "$ARCHIVE" ]; then
            curl -fL --retry 3 -C - https://ftp.nluug.nl/pub/graphics/blender/release/Blender4.2/blender-4.2.8-linux-x64.tar.xz -o "$ARCHIVE" \
                || curl -fL --retry 3 -C - https://mirrors.dotsrc.org/blender/release/Blender4.2/blender-4.2.8-linux-x64.tar.xz -o "$ARCHIVE"
        fi
        mkdir -p /opt/blender
        tar -xJf "$ARCHIVE" -C /opt/blender --strip-components=1
        rm -f "$ARCHIVE"
        ln -sf /opt/blender/blender /usr/local/bin/blender
    fi
    blender --background --version | head -n 1
    exit 0
fi

export PATH="$HOME/.local/bin:$PATH"
mkdir -p "$TARGET_DIR" "$HOME/.cache"

if [ -d "$WIN_HF_CACHE" ] && [ ! -e "$HOME/.cache/huggingface" ]; then
    ln -s "$WIN_HF_CACHE" "$HOME/.cache/huggingface"
fi

echo "[WSL User] Syncing project from $REPO_WIN -> $TARGET_DIR ..."
rsync -a --delete \
    --exclude ".venv" \
    --exclude "outputs" \
    --exclude "__pycache__" \
    "$REPO_WIN/" "$TARGET_DIR/"

cd "$TARGET_DIR"

if [ ! -x .venv/bin/python ]; then
    echo "[WSL User] Creating Python 3.11 .venv with uv ..."
    uv venv --python 3.11 .venv
fi

echo "[WSL User] Installing CAD & MCP requirements ..."
uv pip install --python .venv/bin/python -r requirements.txt

echo "[WSL User] Installing Linux CUDA PyTorch (includes native Triton) ..."
uv pip install --python .venv/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cu126

echo "[WSL User] Installing Transformers, Unsloth, TRL, PEFT, bitsandbytes, Qwen-VL utils, and vastai CLI ..."
uv pip install --python .venv/bin/python transformers accelerate trl peft bitsandbytes qwen-vl-utils unsloth unsloth_zoo vastai

echo "[WSL User] Setup complete in $TARGET_DIR"
