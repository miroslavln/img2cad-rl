"""Headless Blender (`bpy`) RL environment, Cycles OptiX renderer, dataset loader, and scene evaluator."""

from .headless_blender import BlenderSceneResult, execute_headless_blender, fetch_polyhaven_hdri, find_blender_binary
from .reward import (
    BlenderRewardBreakdown,
    BlenderSceneSpec,
    compute_exposure_score,
    compute_image_similarity,
    evaluate_blender_scene_result,
    trl_blender_format_reward_fn,
    trl_grpo_blender_reward_fn,
)

try:
    from .dataset import BLENDER_SYSTEM_PROMPT, PROCEDURAL_BLENDER_SCENES, build_grpo_blender_dataset
except ModuleNotFoundError:
    # Minimal inference / Blender venvs (`midi`, `sam3d`, `bpy`) do not need HuggingFace `datasets`.
    BLENDER_SYSTEM_PROMPT = ""  # type: ignore[assignment]
    PROCEDURAL_BLENDER_SCENES = []  # type: ignore[assignment]
    build_grpo_blender_dataset = None  # type: ignore[assignment]

__all__ = [
    "BLENDER_SYSTEM_PROMPT",
    "BlenderRewardBreakdown",
    "BlenderSceneResult",
    "BlenderSceneSpec",
    "PROCEDURAL_BLENDER_SCENES",
    "build_grpo_blender_dataset",
    "compute_exposure_score",
    "compute_image_similarity",
    "evaluate_blender_scene_result",
    "execute_headless_blender",
    "fetch_polyhaven_hdri",
    "find_blender_binary",
    "trl_blender_format_reward_fn",
    "trl_grpo_blender_reward_fn",
]
