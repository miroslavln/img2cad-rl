"""Multi-turn Image-to-CAD RL Environment (compatible with GRPO / RLOO multi-turn rollouts)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any, Optional

from PIL import Image
import trimesh

from .executor import CADBuildResult, execute_cadquery
from .renderer import render_four_view_sheet
from .reward import RewardBreakdown, compute_3d_reward


@dataclass
class StepObservation:
    turn: int
    max_turns: int
    build_ok: bool
    feedback_text: str
    four_view_image: Optional[Image.Image]
    reward: float
    reward_delta: float
    reward_breakdown: Optional[RewardBreakdown]
    done: bool
    elapsed_ms: float


class ImageToCADEnv:
    """Stateful multi-turn CAD environment for a single episode."""

    def __init__(self, max_turns: int = 4, work_dir: Optional[str | Path] = None):
        self.max_turns = max_turns
        self.work_dir = Path(work_dir) if work_dir else None
        if self.work_dir:
            self.work_dir.mkdir(parents=True, exist_ok=True)

        self.target_image: Optional[Image.Image] = None
        self.gt_mesh: Optional[trimesh.Trimesh] = None
        self.turn = 0
        self.best_reward = 0.0
        self.last_reward = 0.0
        self.last_build: Optional[CADBuildResult] = None

    def reset(self, target_image: Image.Image, gt_mesh: trimesh.Trimesh) -> dict[str, Any]:
        self.target_image = target_image
        self.gt_mesh = gt_mesh
        self.turn = 0
        self.best_reward = 0.0
        self.last_reward = 0.0
        self.last_build = None
        return {
            "target_image": target_image,
            "prompt": (
                "Reconstruct the 3D mechanical part shown in the target image using Python CadQuery. "
                "Assign your final solid to `result`. After each attempt you will receive compiler/geometry "
                "diagnostics and a 4-view render (Isometric, Front, Top, Right) to refine your model."
            ),
        }

    def step(self, code: str, submit: bool = False) -> StepObservation:
        if self.gt_mesh is None:
            raise RuntimeError("Call env.reset(target_image, gt_mesh) before env.step().")

        t0 = time.perf_counter()
        self.turn += 1
        step_file = (
            self.work_dir / f"turn_{self.turn}.step" if self.work_dir is not None else None
        )

        build = execute_cadquery(code, export_step_path=step_file)
        self.last_build = build

        if not build.ok or build.mesh is None:
            rb = compute_3d_reward(None, self.gt_mesh, build_ok=False)
            delta = rb.total - self.last_reward
            self.last_reward = rb.total
            done = submit or (self.turn >= self.max_turns)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            feedback = (
                f"[Turn {self.turn}/{self.max_turns}] BUILD FAILED:\n"
                f"  Error: {build.error}\n"
                "Fix the CadQuery exception and re-run."
            )
            return StepObservation(
                turn=self.turn,
                max_turns=self.max_turns,
                build_ok=False,
                feedback_text=feedback,
                four_view_image=None,
                reward=rb.total,
                reward_delta=delta,
                reward_breakdown=rb,
                done=done,
                elapsed_ms=elapsed_ms,
            )

        four_view = render_four_view_sheet(build.mesh, panel_size=256)
        if self.work_dir is not None:
            four_view.save(self.work_dir / f"turn_{self.turn}_views.png")

        rb = compute_3d_reward(build.mesh, self.gt_mesh, build_ok=True)
        delta = rb.total - self.last_reward
        self.last_reward = rb.total
        self.best_reward = max(self.best_reward, rb.total)
        done = submit or (self.turn >= self.max_turns)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        bx, by, bz = build.bbox_extents or (0.0, 0.0, 0.0)
        aspect = sorted([bx, by, bz])
        max_dim = max(aspect[-1], 1e-9)
        norm_aspect = tuple(round(x / max_dim, 3) for x in aspect)

        feedback = (
            f"[Turn {self.turn}/{self.max_turns}] BUILD OK ({elapsed_ms:.0f} ms)\n"
            f"  Bounding Box (X, Y, Z): ({bx:.2f}, {by:.2f}, {bz:.2f}) | Normalized sorted ratios: {norm_aspect}\n"
            f"  Volume: {build.volume:.2f} | B-Rep Faces: {build.num_faces} | Edges: {build.num_edges} | Watertight: {rb.is_watertight}\n"
            "  Inspect the attached 4-view sheet (Isometric, Front XZ, Top XY, Right YZ) against the target image."
        )

        return StepObservation(
            turn=self.turn,
            max_turns=self.max_turns,
            build_ok=True,
            feedback_text=feedback,
            four_view_image=four_view,
            reward=rb.total,
            reward_delta=delta,
            reward_breakdown=rb,
            done=done,
            elapsed_ms=elapsed_ms,
        )
