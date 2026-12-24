"""Multi-turn CodingDINO-style render-inspect-fix refinement loop for Blender VLM agents.

At each turn:
  1. Generate a Blender `bpy` script from the target image (+ prior render & diagnostics on turns >= 2).
  2. Execute in Headless Blender (`execute_headless_blender`) to obtain RGB render, native Z-depth pass,
     and verifiable 3D physics/lighting diagnostics.
  3. Score with `evaluate_blender_scene_result` (physics + completeness + camera/light + CLIP/SSIM + relative depth).
  4. Feed the rendered image + targeted fix instructions back into the VLM for iterative self-correction.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import time
from typing import Any, Optional

from PIL import Image
import torch

from .dataset import BLENDER_SYSTEM_PROMPT
from .headless_blender import BlenderSceneResult, execute_headless_blender
from .reward import (
    BlenderRewardBreakdown,
    BlenderSceneSpec,
    _extract_python_code,
    evaluate_blender_scene_result,
)


@dataclass
class RefinementTurn:
    turn: int
    ok: bool
    error: Optional[str]
    gen_s: float
    code: str
    render_path: Optional[str]
    depth_render_path: Optional[str]
    reward: dict[str, float | int]


@dataclass
class MultiTurnResult:
    scene_id: str
    turns: list[RefinementTurn]
    best_turn_idx: int
    best_reward: float
    turn1_reward: float
    reward_gain: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "scene_id": self.scene_id,
            "best_turn_idx": self.best_turn_idx,
            "best_reward": round(self.best_reward, 4),
            "turn1_reward": round(self.turn1_reward, 4),
            "reward_gain": round(self.reward_gain, 4),
            "turns": [asdict(t) for t in self.turns],
        }


def build_refinement_feedback(
    scene_res: BlenderSceneResult,
    rb: BlenderRewardBreakdown,
    turn_idx: int,
) -> str:
    """Build concise, actionable visual + 3D physics feedback for the next refinement turn."""
    if not scene_res.ok:
        return (
            f"Turn {turn_idx} script CRASHED in Blender 4.2:\n"
            f"Error: {scene_res.error}\n\n"
            "Fix the error and output a complete, executable ```python ... ``` script that recreates the target image."
        )

    issues: list[str] = []
    if scene_res.light_count == 0 and not scene_res.has_world_lighting:
        issues.append("CRITICAL: Scene has NO lighting (pitch-black render). Add inline world background + SUN light.")
    elif rb.r_exposure < 0.50:
        issues.append(f"Lighting/exposure is poor (r_exposure={rb.r_exposure:.2f}, lum={rb.mean_luminance:.2f}). Adjust sun energy and world sky.")
    if rb.floating_ratio > 0.10:
        issues.append(f"Floating geometry detected (floating_ratio={rb.floating_ratio:.2f}). Rest all objects flush on Z=0 or their support surface.")
    if rb.collision_pairs > 0:
        issues.append(f"Mesh interpenetration detected ({rb.collision_pairs} colliding pairs). Separate overlapping objects.")
    if rb.camera_unoccluded_ratio < 0.80 or rb.camera_visible_ratio < 0.80:
        issues.append(
            f"Camera framing/occlusion issue (visible={rb.camera_visible_ratio:.2f}, unoccluded={rb.camera_unoccluded_ratio:.2f}). "
            "Reposition camera so all foreground objects are clearly visible."
        )
    if rb.r_depth > 0.0 and rb.r_depth < 0.80:
        issues.append(f"3D depth/layout mismatch (r_depth={rb.r_depth:.2f}). Adjust object positions, heights, and camera distance to match target.")
    if rb.r_visual < 0.82:
        issues.append(
            f"Visual mismatch vs target (r_visual={rb.r_visual:.2f}, ssim={rb.r_ssim:.2f}, edge={rb.r_edge:.2f}). "
            "Compare your rendered image above against the first target image and fix object shapes, placements, scales, and PBR colors."
        )

    issue_block = "\n".join(f"- {m}" for m in issues) if issues else "- Fine-tune object proportions, positions, and material colors to match the target image even closer."
    return (
        f"Above is the rendered output from Turn {turn_idx} "
        f"(Total R={rb.total:.3f} | physics={rb.r_physics:.2f}, cam_light={rb.r_camera_light:.2f}, "
        f"visual={rb.r_visual:.2f}, depth={rb.r_depth:.2f}).\n"
        f"Diagnostics to fix:\n{issue_block}\n\n"
        "Output an improved, complete ```python ... ``` Blender script."
    )


def run_multiturn_blender_refinement(
    model: Any,
    processor: Any,
    target_img: Image.Image,
    spec: BlenderSceneSpec,
    max_turns: int = 2,
    samples: int = 16,
    resolution: int = 256,
    out_dir: Optional[Path] = None,
    scene_id: str = "scene",
    max_new_tokens: int = 1280,
    early_stop_reward: float = 0.90,
    image_only: bool = True,
) -> MultiTurnResult:
    """Run multi-turn render-inspect-fix Blender generation with a multimodal VLM."""
    if image_only or not spec.prompt.strip():
        user_text = (
            "Reconstruct the 3D Blender scene shown in this target image using Python `bpy`. "
            "Output a single ```python ... ``` block."
        )
    else:
        user_text = (
            f"Instruction: {spec.prompt}\n\n"
            "Reconstruct the 3D Blender scene shown in the target image and instruction using Python `bpy`. "
            "Output a single ```python ... ``` block."
        )

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": [{"type": "text", "text": BLENDER_SYSTEM_PROMPT}]},
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": user_text},
            ],
        },
    ]
    images: list[Image.Image] = [target_img.convert("RGB")]
    device = next(model.parameters()).device

    turns: list[RefinementTurn] = []
    best_idx = 0
    best_r = -1.0

    for turn_idx in range(1, max(1, max_turns) + 1):
        prompt_str = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[prompt_str], images=images, return_tensors="pt")
        inputs = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inputs.items()}

        t0 = time.perf_counter()
        with torch.inference_mode():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )
        gen_s = time.perf_counter() - t0
        gen_ids = out_ids[0, inputs["input_ids"].shape[1] :]
        raw_text = processor.decode(gen_ids, skip_special_tokens=True)
        code = _extract_python_code(raw_text)

        out_png: Optional[Path] = None
        out_depth: Optional[Path] = None
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / f"{scene_id}_t{turn_idx}.py").write_text(code, encoding="utf-8")
            out_png = out_dir / f"{scene_id}_t{turn_idx}.png"
            out_depth = out_dir / f"{scene_id}_t{turn_idx}_depth.png"

        scene_res = execute_headless_blender(
            code,
            render_out_path=out_png,
            depth_render_out_path=out_depth,
            samples=samples,
            resolution=resolution,
            auto_light=False,
        )
        rb = evaluate_blender_scene_result(scene_res, spec=spec)

        turn_rec = RefinementTurn(
            turn=turn_idx,
            ok=scene_res.ok,
            error=scene_res.error,
            gen_s=round(gen_s, 2),
            code=code,
            render_path=scene_res.render_path,
            depth_render_path=scene_res.depth_render_path,
            reward=rb.to_dict(),
        )
        turns.append(turn_rec)
        if rb.total > best_r:
            best_r = rb.total
            best_idx = turn_idx - 1

        if turn_idx >= max_turns or rb.total >= early_stop_reward:
            break

        # Append assistant turn + rendered image & diagnostic feedback for next turn
        messages.append({"role": "assistant", "content": [{"type": "text", "text": f"```python\n{code}\n```"}]})
        feedback_text = build_refinement_feedback(scene_res, rb, turn_idx=turn_idx)
        if scene_res.ok and scene_res.render_path and Path(scene_res.render_path).exists():
            render_im = Image.open(scene_res.render_path).convert("RGB")
            images.append(render_im)
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": feedback_text},
                    ],
                }
            )
        else:
            messages.append({"role": "user", "content": [{"type": "text", "text": feedback_text}]})

    turn1_r = float(turns[0].reward["total"]) if turns else 0.0
    return MultiTurnResult(
        scene_id=scene_id,
        turns=turns,
        best_turn_idx=best_idx,
        best_reward=max(0.0, best_r),
        turn1_reward=turn1_r,
        reward_gain=max(0.0, best_r) - turn1_r,
    )
