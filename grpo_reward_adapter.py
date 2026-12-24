"""Drop-in reward & dataset adapter for Hugging Face TRL GRPOTrainer / verl."""

from __future__ import annotations

import hashlib
import re
from typing import Any, Iterable, Optional

import numpy as np
import trimesh

from cad_env.executor import execute_cadquery
from cad_env.reward import compute_3d_reward

CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*(.*?)```", re.DOTALL)
UNCLOSED_BLOCK_RE = re.compile(r"```(?:python)?\s*(.*)\Z", re.DOTALL)
_GT_MESH_CACHE: dict[str, trimesh.Trimesh] = {}


def extract_python_code(completion_text: str) -> str:
    """Extract CadQuery Python code from markdown fenced block or raw completion."""
    matches = CODE_BLOCK_RE.findall(completion_text)
    if matches:
        return matches[-1].strip()
    unclosed = UNCLOSED_BLOCK_RE.search(completion_text)
    if unclosed:
        return unclosed.group(1).strip()
    return completion_text.strip()


def _completion_to_text(comp: Any) -> str:
    """Unwrap TRL conversational (`[{'role': 'assistant', 'content': ...}]`) or plain string completion."""
    if isinstance(comp, list):
        if not comp:
            return ""
        last = comp[-1]
        if isinstance(last, dict):
            content = last.get("content", "")
            if isinstance(content, list):
                parts = [item.get("text", "") for item in content if isinstance(item, dict)]
                return "\n".join(parts)
            return str(content)
        return str(last)
    return str(comp)


def _resolve_gt_meshes(
    n_items: int,
    gt_meshes: Optional[Iterable[trimesh.Trimesh]] = None,
    gt_vertices: Optional[list[Any]] = None,
    gt_faces: Optional[list[Any]] = None,
    gt_code: Optional[list[str]] = None,
) -> list[trimesh.Trimesh]:
    """Resolve ground-truth meshes from direct Trimesh objects, Arrow mesh arrays, or cached CadQuery code."""
    if gt_meshes is not None:
        return list(gt_meshes)

    if gt_vertices is not None and gt_faces is not None:
        return [
            trimesh.Trimesh(
                vertices=np.asarray(v, dtype=np.float64),
                faces=np.asarray(f, dtype=np.int64),
                process=False,
            )
            for v, f in zip(gt_vertices, gt_faces)
        ]

    if gt_code is not None:
        resolved: list[trimesh.Trimesh] = []
        for code in gt_code:
            key = hashlib.sha1(code.encode("utf-8")).hexdigest()
            mesh = _GT_MESH_CACHE.get(key)
            if mesh is None:
                build = execute_cadquery(code, timeout_s=10.0)
                if not build.ok or build.mesh is None:
                    raise ValueError(f"Ground-truth CadQuery failed to compile: {build.error}")
                mesh = build.mesh
                _GT_MESH_CACHE[key] = mesh
            resolved.append(mesh)
        return resolved

    raise ValueError(
        f"trl_grpo_3d_reward_fn expected `gt_meshes`, (`gt_vertices`, `gt_faces`), or `gt_code` "
        f"for {n_items} completions."
    )


def trl_grpo_3d_reward_fn(
    completions: list[str | list[dict]],
    gt_meshes: Optional[Iterable[trimesh.Trimesh]] = None,
    **kwargs: Any,
) -> list[float]:
    """TRL GRPOTrainer-compatible reward function evaluating 3D B-Rep output in isolated OpenCascade worker.

    Supports:
      - Direct `gt_meshes` (`Iterable[trimesh.Trimesh]`)
      - Arrow-serialized HF Dataset columns `gt_vertices` + `gt_faces`
      - Arrow-serialized HF Dataset column `gt_code` (cached in-process)
    """
    meshes = _resolve_gt_meshes(
        n_items=len(completions),
        gt_meshes=gt_meshes,
        gt_vertices=kwargs.get("gt_vertices"),
        gt_faces=kwargs.get("gt_faces"),
        gt_code=kwargs.get("gt_code"),
    )

    log_metric = kwargs.get("log_metric")
    rewards: list[float] = []
    compile_flags: list[float] = []
    ious: list[float] = []
    chamfers: list[float] = []
    coarses: list[float] = []

    for comp, gt_mesh in zip(completions, meshes):
        text = _completion_to_text(comp)
        code = extract_python_code(text)
        build = execute_cadquery(code, timeout_s=6.0)
        rb = compute_3d_reward(build.mesh, gt_mesh, build_ok=build.ok)
        rewards.append(float(rb.total))
        compile_flags.append(1.0 if build.ok else 0.0)
        ious.append(float(rb.voxel_iou_raw))
        chamfers.append(float(rb.r_chamfer))
        coarses.append(float(rb.r_coarse))

    if callable(log_metric) and rewards:
        n = float(len(rewards))
        log_metric("cad/compile_rate", sum(compile_flags) / n)
        log_metric("cad/voxel_iou", sum(ious) / n)
        log_metric("cad/r_chamfer", sum(chamfers) / n)
        log_metric("cad/r_coarse", sum(coarses) / n)

    return rewards


def trl_cad_format_reward_fn(
    completions: list[str | list[dict]],
    **kwargs: Any,
) -> list[float]:
    """Lightweight dense syntax/format reward in [0, 1] to prevent zero-variance groups early in GRPO."""
    rewards: list[float] = []
    for comp in completions:
        text = _completion_to_text(comp)
        has_fence = bool(CODE_BLOCK_RE.search(text))
        code = extract_python_code(text)
        has_import = "import cadquery" in code
        has_workplane = "Workplane" in code
        has_result = bool(re.search(r"\bresult\s*=", code))
        score = (
            (0.25 if has_fence else 0.0)
            + (0.25 if has_import else 0.0)
            + (0.25 if has_workplane else 0.0)
            + (0.25 if has_result else 0.0)
        )
        rewards.append(score)
    return rewards
