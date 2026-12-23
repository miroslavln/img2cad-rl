"""Drop-in reward & multi-turn rollout adapter for TRL GRPOTrainer / verl."""

from __future__ import annotations

import re
from typing import Iterable

import trimesh

from cad_env.executor import execute_cadquery
from cad_env.reward import compute_3d_reward

CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*(.*?)```", re.DOTALL)


def extract_python_code(completion_text: str) -> str:
    """Extract CadQuery Python code from markdown fenced block or raw completion."""
    matches = CODE_BLOCK_RE.findall(completion_text)
    if matches:
        return matches[-1].strip()
    return completion_text.strip()


def trl_grpo_3d_reward_fn(
    completions: list[str | list[dict]],
    gt_meshes: Iterable[trimesh.Trimesh],
    **kwargs,
) -> list[float]:
    """TRL GRPOTrainer-compatible reward function evaluating 3D B-Rep output in parallelizable workers.

    Usage with TRL:
        trainer = GRPOTrainer(
            model="Qwen/Qwen2.5-VL-7B-Instruct",
            reward_funcs=[trl_grpo_3d_reward_fn],
            train_dataset=dataset, # columns: ['prompt', 'image', 'gt_meshes']
        )
    """
    rewards: list[float] = []
    for comp, gt_mesh in zip(completions, gt_meshes):
        if isinstance(comp, list):
            # Conversational format: grab last assistant message content
            text = comp[-1].get("content", "") if comp else ""
        else:
            text = str(comp)

        code = extract_python_code(text)
        build = execute_cadquery(code, timeout_s=6.0)
        rb = compute_3d_reward(build.mesh, gt_mesh, build_ok=build.ok)
        rewards.append(rb.total)
    return rewards
