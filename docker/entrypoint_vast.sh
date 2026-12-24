#!/usr/bin/env bash
set -euo pipefail

mkdir -p /workspace/.cache/huggingface /workspace/.cache/blender_assets /workspace/outputs

# If Vast.ai injects SSH public keys, ensure sshd is running for rsync / VS Code Remote SSH
if [ -n "${PUBLIC_KEY:-}" ] || [ -f /root/.ssh/authorized_keys ]; then
    mkdir -p /root/.ssh /run/sshd
    chmod 700 /root/.ssh
    if [ -n "${PUBLIC_KEY:-}" ]; then
        echo "${PUBLIC_KEY}" >> /root/.ssh/authorized_keys
        sort -u /root/.ssh/authorized_keys -o /root/.ssh/authorized_keys
        chmod 600 /root/.ssh/authorized_keys
    fi
    /usr/sbin/sshd || true
fi

echo "=== Vast.ai RL Container Ready ==="
echo "Python:  $(python --version)"
echo "Blender: $(blender --background --version | head -n 1)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true

exec "$@"
