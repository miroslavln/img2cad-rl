"""Multi-turn closed-loop visual self-refinement for Blender `scene_lib` generation (Phase 4 Pillar #3).

Instead of writing a Blender script blind in 1 shot, the VLM:
  Turn 1: Generates an initial `scene_lib` script from `(Target Image, Prompt)` -> renders in headless Blender.
  Turn 2..K: Receives BOTH `(Target Image, Previous Render)` + exact physics/collision/exposure diagnostics
             from Blender, critiques the visual differences, and outputs a refined script.
Tracks all turns and returns the best-scoring turn plus a `Target | Turn 1 | ... | Turn K` progression strip.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import time
from typing import Any, Callable, Optional

from PIL import Image, ImageDraw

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
    code: str
    ok: bool
    error: Optional[str]
    render_path: Optional[str]
    reward: dict[str, float | int]
    gen_s: float
    render_s: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def make_side_by_side_image(target_img: Image.Image, prev_render_img: Image.Image, tile_size: int = 256) -> Image.Image:
    """Compose a single `(TARGET | PREVIOUS RENDER)` image so 1-image vLLM/Unsloth GRPO handles multi-turn RL natively."""
    header_h = 24
    canvas = Image.new("RGB", (tile_size * 2, tile_size + header_h), (15, 23, 42))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 5), "LEFT: TARGET SCENE", fill=(248, 250, 252))
    draw.text((tile_size + 8, 5), "RIGHT: YOUR PREVIOUS RENDER", fill=(250, 204, 21))
    canvas.paste(target_img.convert("RGB").resize((tile_size, tile_size), Image.Resampling.LANCZOS), (0, header_h))
    canvas.paste(prev_render_img.convert("RGB").resize((tile_size, tile_size), Image.Resampling.LANCZOS), (tile_size, header_h))
    return canvas


def build_critique_prompt(
    instruction: str,
    prev_code: str,
    scene_res: BlenderSceneResult,
    rb: BlenderRewardBreakdown,
) -> str:
    """Build structured physics + visual self-critique feedback for Turn 2..K."""
    issues: list[str] = []
    if not scene_res.ok:
        issues.append(f"- Previous script CRASHED with error: `{scene_res.error}`. Fix the Python/`scene_lib` error first.")
    else:
        if rb.collision_pairs > 0:
            issues.append(
                f"- PHYSICS COLLISION: {rb.collision_pairs} intersecting object pair(s) detected. "
                "Use `sl.bounds(obj)` to place chairs/props cleanly outside table/furniture AABBs with zero overlap."
            )
        if rb.floating_ratio > 0.05:
            issues.append(
                f"- FLOATING OBJECTS: {rb.floating_ratio:.0%} of objects are floating. "
                "Ensure every floor prop uses `z_base=0.0` and tabletop props use `z_base=sl.bounds(table)['max_z']`."
            )
        if rb.r_exposure < 0.70 or (scene_res.light_count == 0 and not scene_res.has_world_lighting):
            issues.append(
                f"- LIGHTING / EXPOSURE: r_exposure={rb.r_exposure:.2f}, mean_lum={rb.mean_luminance:.2f}. "
                "Adjust `sl.set_hdri(...)` or `sl.add_room(..., window_light_energy=...)` so lighting matches the target."
            )
        if rb.camera_unoccluded_ratio < 0.85:
            issues.append(
                f"- CAMERA FRAMING: only {rb.camera_unoccluded_ratio:.0%} of foreground props are clearly visible/unoccluded. "
                "Reposition `sl.set_camera(location=..., target=..., lens=...)` to match Image 1's angle and framing."
            )
        if rb.r_visual < 0.80:
            issues.append(
                f"- VISUAL MATCH (r_visual={rb.r_visual:.2f}): Compare Image 1 (TARGET) vs Image 2 (YOUR RENDER). "
                "Refine camera angle, object proportions/positions, PBR wall/floor/furniture colors, and lighting mood to closely match Image 1."
            )

    diag_block = "\n".join(issues) if issues else "- Good progress! Fine-tune camera angle, colors, and proportions to match Image 1 even more closely."
    return (
        f"Instruction: {instruction}\n\n"
        f"Your previous Blender render scored Total={rb.total:.3f} "
        f"(phys={rb.r_physics:.2f}, comp={rb.r_completeness:.2f}, cam={rb.r_camera_light:.2f}, vis={rb.r_visual:.2f}).\n"
        f"Diagnostics:\n{diag_block}\n\n"
        f"Previous script:\n```python\n{prev_code.strip()}\n```\n\n"
        "The LEFT half of the image is the TARGET scene. The RIGHT half is YOUR PREVIOUS RENDER.\n"
        "Compare LEFT vs RIGHT and output ONLY the improved complete executable ```python ... ``` script using `import scene_lib as sl`."
    )


def save_progression_strip(
    scene_id: str,
    target_img: Image.Image,
    turns: list[RefinementTurn],
    out_path: Path,
) -> Path:
    """Save a horizontal `TARGET | Turn 1 | Turn 2 | ...` progression contact strip."""
    tile_w = 300
    header_h = 50
    cols = 1 + len(turns)
    canvas = Image.new("RGB", (tile_w * cols, tile_w + header_h), (241, 245, 249))
    draw = ImageDraw.Draw(canvas)

    # Column 0: Target
    draw.rectangle([(0, 0), (tile_w - 2, header_h - 2)], fill=(15, 23, 42))
    draw.text((8, 8), f"TARGET: {scene_id}"[:36], fill=(248, 250, 252))
    draw.text((8, 28), "Reference image", fill=(148, 163, 184))
    canvas.paste(target_img.convert("RGB").resize((tile_w - 8, tile_w - 8), Image.Resampling.LANCZOS), (4, header_h + 4))

    for idx, t in enumerate(turns, start=1):
        x0 = idx * tile_w
        r_tot = float(t.reward.get("total", 0.0))
        r_phys = float(t.reward.get("r_physics", 0.0))
        r_vis = float(t.reward.get("r_visual", 0.0))
        draw.rectangle([(x0, 0), (x0 + tile_w - 2, header_h - 2)], fill=(15, 23, 42))
        draw.text((x0 + 8, 8), f"Turn {t.turn} (R={r_tot:.3f})", fill=(248, 250, 252))
        draw.text((x0 + 8, 28), f"phys={r_phys:.2f} vis={r_vis:.2f} ok={t.ok}", fill=(148, 163, 184))
        if t.render_path and Path(t.render_path).exists():
            im = Image.open(t.render_path).convert("RGB").resize((tile_w - 8, tile_w - 8), Image.Resampling.LANCZOS)
            canvas.paste(im, (x0 + 4, header_h + 4))
        else:
            draw.rectangle([(x0 + 4, header_h + 4), (x0 + tile_w - 4, header_h + tile_w - 4)], fill=(254, 242, 242))
            draw.text((x0 + 16, header_h + 30), "RENDER FAILED", fill=(153, 27, 27))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path


def run_multiturn_refinement(
    scene_id: str,
    spec: BlenderSceneSpec,
    generate_fn: Callable[[list[dict[str, Any]], list[Image.Image]], str],
    out_dir: Path,
    max_turns: int = 3,
    samples: int = 24,
    resolution: int = 384,
    use_image_embed: bool = True,
    use_dinov2: bool = True,
) -> tuple[RefinementTurn, list[RefinementTurn]]:
    """Run a 1..`max_turns` closed-loop render-and-critique refinement session and return `(best_turn, all_turns)`."""
    assert spec.target_image is not None, "Multi-turn visual refinement requires `spec.target_image`."
    out_dir.mkdir(parents=True, exist_ok=True)
    target_img = spec.target_image.convert("RGB")

    turns: list[RefinementTurn] = []
    prev_code = ""
    prev_res: Optional[BlenderSceneResult] = None
    prev_rb: Optional[BlenderRewardBreakdown] = None
    prev_render_img: Optional[Image.Image] = None

    for turn_idx in range(1, max_turns + 1):
        if turn_idx == 1 or prev_res is None or prev_rb is None:
            user_text = (
                f"Instruction: {spec.prompt}\n\n"
                "Reconstruct the 3D Blender scene shown in the target image and instruction using `scene_lib` (`import scene_lib as sl`). "
                "Output a single ```python ... ``` block."
            )
            messages = [
                {"role": "system", "content": [{"type": "text", "text": BLENDER_SYSTEM_PROMPT}]},
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user_text}]},
            ]
            images = [target_img]
        else:
            critique_text = build_critique_prompt(spec.prompt, prev_code, prev_res, prev_rb)
            comp_img = make_side_by_side_image(target_img, prev_render_img) if prev_render_img is not None else target_img
            messages = [
                {"role": "system", "content": [{"type": "text", "text": BLENDER_SYSTEM_PROMPT}]},
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": critique_text}]},
            ]
            images = [comp_img]

        t0 = time.perf_counter()
        raw_out = generate_fn(messages, images)
        gen_s = time.perf_counter() - t0
        code = _extract_python_code(raw_out)
        (out_dir / f"{scene_id}_turn{turn_idx}.py").write_text(code, encoding="utf-8")

        render_png = out_dir / f"{scene_id}_turn{turn_idx}.png"
        t1 = time.perf_counter()
        scene_res = execute_headless_blender(
            code,
            render_out_path=render_png,
            samples=samples,
            resolution=resolution,
            auto_light=False,
            timeout_s=90.0,
        )
        render_s = time.perf_counter() - t1

        rb = evaluate_blender_scene_result(
            scene_res,
            spec=spec,
            use_image_embed=use_image_embed,
            use_dinov2=use_dinov2,
        )
        turn_rec = RefinementTurn(
            turn=turn_idx,
            code=code,
            ok=scene_res.ok,
            error=scene_res.error,
            render_path=str(render_png) if scene_res.ok and render_png.exists() else None,
            reward=rb.to_dict(),
            gen_s=round(gen_s, 2),
            render_s=round(render_s, 2),
        )
        turns.append(turn_rec)

        prev_code = code
        prev_res = scene_res
        prev_rb = rb
        prev_render_img = Image.open(render_png).convert("RGB") if scene_res.ok and render_png.exists() else None

        # Early stop if we already achieved near-exact photoreal match
        if rb.total >= 0.88 and rb.r_physics >= 0.95:
            break

    save_progression_strip(scene_id, target_img, turns, out_dir / f"{scene_id}_progression.png")
    best_turn = max(turns, key=lambda t: float(t.reward.get("total", 0.0)))
    return best_turn, turns
