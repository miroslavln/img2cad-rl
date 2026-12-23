"""End-to-end demo:
1. Streams real (Image, CadQuery) pairs from Hugging Face (`CADCODER/GenCAD-Code`).
2. Runs a 4-turn self-correcting Image-to-CAD RL rollout (compile error -> rough solid -> axis/feature fix -> exact match).
3. Saves exported .step solids, 4-view PNG sheets, and a summary JSON for visualization.
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
import time

from PIL import Image

from cad_env.env import ImageToCADEnv
from cad_env.executor import execute_cadquery
from cad_env.renderer import render_four_view_sheet, render_single_view
from cad_env.reward import compute_3d_reward

OUT_DIR = Path(__file__).resolve().parent / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _img_to_data_uri(img: Image.Image, max_size: int = 260) -> str:
    thumb = img.copy()
    thumb.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    thumb.save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def fetch_huggingface_samples(limit: int = 2) -> list[dict]:
    """Stream real Image -> CadQuery examples from Hugging Face CADCODER/GenCAD-Code."""
    print("Streaming real samples from Hugging Face: CADCODER/GenCAD-Code ...")
    samples = []
    try:
        from datasets import load_dataset

        ds = load_dataset("CADCODER/GenCAD-Code", split="train", streaming=True)
        for idx, row in enumerate(ds):
            if idx > 25 or len(samples) >= limit:
                break
            code = row.get("cadquery") or row.get("code") or row.get("output") or ""
            img = row.get("image")
            if not code or img is None:
                # Inspect alternate column names dynamically
                for k, v in row.items():
                    if isinstance(v, Image.Image):
                        img = v
                    elif isinstance(v, str) and "import cadquery" in v:
                        code = v
            if not code or img is None:
                continue
            # Prefer compact, clean multi-feature parts (< 1800 chars)
            if len(code) > 1800:
                continue

            step_path = OUT_DIR / f"hf_sample_{len(samples) + 1}.step"
            build = execute_cadquery(code, export_step_path=step_path)
            if not build.ok or build.mesh is None or build.bbox_extents is None:
                continue
            min_e, max_e = min(build.bbox_extents), max(build.bbox_extents)
            if build.num_faces < 7 or max_e <= 1e-6 or (min_e / max_e) < 0.18:
                continue

            idx_num = len(samples) + 1
            src_img = img.convert("RGB")
            src_path = OUT_DIR / f"hf_sample_{idx_num}_source.png"
            views_path = OUT_DIR / f"hf_sample_{idx_num}_4view.png"
            src_img.save(src_path)
            four_view = render_four_view_sheet(build.mesh, panel_size=240)
            four_view.save(views_path)

            # Verify self-consistency reward = 1.0
            rb = compute_3d_reward(build.mesh, build.mesh, build_ok=True)
            samples.append(
                {
                    "id": f"GenCAD-Code #{idx}",
                    "num_faces": build.num_faces,
                    "num_edges": build.num_edges,
                    "code_lines": len(code.strip().splitlines()),
                    "code_preview": "\n".join(code.strip().splitlines()[:16]),
                    "source_path": str(src_path),
                    "views_path": str(views_path),
                    "step_path": str(step_path),
                    "source_uri": _img_to_data_uri(src_img, 240),
                    "views_uri": _img_to_data_uri(four_view, 300),
                    "self_reward": rb.to_dict(),
                }
            )
            print(
                f"  Loaded HF sample GenCAD-Code #{idx}: "
                f"faces={build.num_faces}, edges={build.num_edges}, self_reward={rb.total:.3f}"
            )
    except Exception as exc:  # noqa: BLE001
        print(f"  Warning: Hugging Face stream fallback triggered ({exc})")
    return samples


def run_multiturn_rollout_demo() -> dict:
    """Simulate a 4-turn VLM RL episode reconstructing a slotted L-mounting bracket."""
    print("\nRunning 4-turn Image-to-CAD RL episode (Slotted Mounting Bracket)...")

    gt_code = """import cadquery as cq

# Ground-truth part: Filleted L-Bracket with 2 base mounting holes & horizontal sensor bore
base = (
    cq.Workplane("XY")
    .box(60, 44, 8, centered=(True, True, False))
    .edges("|Z")
    .fillet(6.0)
)
wall = (
    cq.Workplane("XY")
    .workplane(offset=8.0)
    .center(-25.0, 0.0)
    .box(10, 44, 34, centered=(True, True, False))
    .edges("|X and >Z")
    .fillet(8.0)
)
part = base.union(wall)
# Drill 2 vertical mounting holes through base flange + 1 horizontal bore through upright wall
base_holes = (
    cq.Workplane("XY")
    .workplane(offset=-5.0)
    .pushPoints([(10.0, -12.0), (10.0, 12.0)])
    .circle(4.5)
    .extrude(25.0)
)
wall_bore = (
    cq.Workplane("YZ")
    .workplane(offset=-40.0)
    .center(0.0, 25.0)
    .circle(7.5)
    .extrude(30.0)
)
result = part.cut(base_holes).cut(wall_bore)
"""
    gt_build = execute_cadquery(gt_code, export_step_path=OUT_DIR / "target_bracket.step")
    assert gt_build.ok and gt_build.mesh is not None, f"GT build failed: {gt_build.error}"

    # Render synthetic "source image" (what the VLM sees at test time!)
    target_img = render_single_view(
        gt_build.mesh,
        view="iso",
        size=320,
        base_color=(218, 138, 72),  # anodized bronze/orange target photo look
        bg_color=(244, 246, 250),
        label="TARGET INPUT IMAGE",
    )
    target_img.save(OUT_DIR / "target_input.png")

    env = ImageToCADEnv(max_turns=4, work_dir=OUT_DIR / "episode_turns")
    env.reset(target_img, gt_build.mesh)

    candidate_turns = [
        (
            "Turn 1: Oversized fillet crashes OpenCascade",
            """import cadquery as cq
# Attempt 1: VLM tries an invalid 28mm fillet radius on a 44mm plate
result = (
    cq.Workplane("XY")
    .box(60, 44, 8, centered=(True, True, False))
    .edges("|Z")
    .fillet(28.0)
)
""",
        ),
        (
            "Turn 2: Valid solid, wrong wall axis & no holes",
            """import cadquery as cq
# Attempt 2: Fixes fillet error, but places upright wall on +Y instead of -X
base = cq.Workplane("XY").box(60, 44, 8, centered=(True, True, False)).edges("|Z").fillet(5.0)
wall = (
    cq.Workplane("XY")
    .workplane(offset=8.0)
    .center(0.0, 17.0)
    .box(60, 10, 32, centered=(True, True, False))
)
result = base.union(wall)
""",
        ),
        (
            "Turn 3: Fixes L-bracket axis from 4-view sheet, missing holes",
            """import cadquery as cq
# Attempt 3: Inspects Front/Top views -> moves upright wall to -X (-25mm)
base = cq.Workplane("XY").box(60, 44, 8, centered=(True, True, False)).edges("|Z").fillet(6.0)
wall = (
    cq.Workplane("XY")
    .workplane(offset=8.0)
    .center(-25.0, 0.0)
    .box(10, 44, 34, centered=(True, True, False))
)
result = base.union(wall)
""",
        ),
        (
            "Turn 4: Adds top fillets, 2 base holes & sensor bore",
            """import cadquery as cq
# Attempt 4: Adds top corner fillets + cuts both base holes and upright bore
base = cq.Workplane("XY").box(60, 44, 8, centered=(True, True, False)).edges("|Z").fillet(6.0)
wall = (
    cq.Workplane("XY")
    .workplane(offset=8.0)
    .center(-25.0, 0.0)
    .box(10, 44, 34, centered=(True, True, False))
    .edges("|X and >Z")
    .fillet(8.0)
)
base_holes = cq.Workplane("XY").workplane(offset=-5.0).pushPoints([(10.0, -12.0), (10.0, 12.0)]).circle(4.5).extrude(25.0)
wall_bore = cq.Workplane("YZ").workplane(offset=-40.0).center(0.0, 25.0).circle(7.5).extrude(30.0)
result = base.union(wall).cut(base_holes).cut(wall_bore)
""",
        ),
    ]

    history = []
    for idx, (title, code) in enumerate(candidate_turns):
        obs = env.step(code, submit=(idx == len(candidate_turns) - 1))
        rb_dict = obs.reward_breakdown.to_dict() if obs.reward_breakdown else {}
        print(f"  {title}")
        print(f"    -> reward={obs.reward:.4f} (delta={obs.reward_delta:+.4f}) | {rb_dict}")
        print(f"    -> {obs.feedback_text.splitlines()[0]}")
        history.append(
            {
                "turn": obs.turn,
                "title": title,
                "code": code.strip(),
                "build_ok": obs.build_ok,
                "feedback": obs.feedback_text,
                "elapsed_ms": round(obs.elapsed_ms, 1),
                "reward": round(obs.reward, 4),
                "reward_delta": round(obs.reward_delta, 4),
                "breakdown": rb_dict,
                "views_uri": _img_to_data_uri(obs.four_view_image, 300) if obs.four_view_image else None,
            }
        )

    return {
        "target_uri": _img_to_data_uri(target_img, 240),
        "target_step": str(OUT_DIR / "target_bracket.step"),
        "gt_faces": gt_build.num_faces,
        "gt_edges": gt_build.num_edges,
        "turns": history,
    }


def main() -> None:
    t_start = time.perf_counter()
    hf_samples = fetch_huggingface_samples(limit=2)
    episode = run_multiturn_rollout_demo()
    summary = {
        "total_runtime_s": round(time.perf_counter() - t_start, 2),
        "hf_samples": hf_samples,
        "episode": episode,
    }
    summary_path = OUT_DIR / "demo_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved complete rollout summary & assets to {OUT_DIR}")


if __name__ == "__main__":
    main()
