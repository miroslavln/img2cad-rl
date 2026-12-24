"""Run a real local Vision-Language Model (Qwen2.5-VL-3B-Instruct) inside ImageToCADEnv.

Streams real CAD target images (from `CADCODER/GenCAD-Code` plus a synthetic benchmark bracket)
and executes multi-turn VLM self-correction using compiler diagnostics + 4-view visual renders.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import TYPE_CHECKING, Any

from PIL import Image, ImageDraw

from cad_env.env import ImageToCADEnv
from cad_env.executor import execute_cadquery
from cad_env.renderer import render_single_view

if TYPE_CHECKING:
    from cad_env.vlm_agent import Qwen25VLCADAgent

BASE_OUT_DIR = Path(__file__).resolve().parent / "outputs" / "vlm_rollout"


def build_benchmark_l_bracket() -> dict[str, Any]:
    """Ground-truth slotted L-bracket benchmark task."""
    gt_code = """import cadquery as cq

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
result = base.union(wall).cut(base_holes).cut(wall_bore)
"""
    build = execute_cadquery(gt_code)
    if not build.ok or build.mesh is None:
        raise RuntimeError(f"Benchmark GT build failed: {build.error}")

    target_img = render_single_view(
        build.mesh,
        view="iso",
        size=384,
        base_color=(218, 138, 72),
        bg_color=(244, 246, 250),
        label="TARGET PART",
    )
    return {
        "task_id": "benchmark_l_bracket",
        "source": "synthetic_benchmark",
        "target_image": target_img,
        "gt_mesh": build.mesh,
        "gt_faces": build.num_faces,
        "gt_edges": build.num_edges,
    }


def fetch_gencad_tasks(limit: int = 2) -> list[dict[str, Any]]:
    """Stream `limit` clean multi-feature CAD targets from Hugging Face `CADCODER/GenCAD-Code`."""
    if limit <= 0:
        return []

    print(f"Streaming {limit} target task(s) from Hugging Face: CADCODER/GenCAD-Code ...")
    tasks: list[dict[str, Any]] = []
    from datasets import load_dataset

    ds = load_dataset("CADCODER/GenCAD-Code", split="train", streaming=True)
    for idx, row in enumerate(ds):
        if idx > 40 or len(tasks) >= limit:
            break
        code = row.get("cadquery") or row.get("code") or row.get("output") or ""
        img = row.get("image")
        if not code or img is None:
            for v in row.values():
                if isinstance(v, Image.Image):
                    img = v
                elif isinstance(v, str) and "import cadquery" in v:
                    code = v
        if not code or img is None or len(code) > 1500:
            continue

        build = execute_cadquery(code)
        if not build.ok or build.mesh is None or build.bbox_extents is None:
            continue
        min_e, max_e = min(build.bbox_extents), max(build.bbox_extents)
        if build.num_faces < 6 or build.num_faces > 24 or max_e <= 1e-6 or (min_e / max_e) < 0.18:
            continue

        tasks.append(
            {
                "task_id": f"gencad_{idx}",
                "source": f"CADCODER/GenCAD-Code#{idx}",
                "target_image": img.convert("RGB"),
                "gt_mesh": build.mesh,
                "gt_faces": build.num_faces,
                "gt_edges": build.num_edges,
            }
        )
        print(
            f"  Queued {tasks[-1]['source']} "
            f"(GT faces={build.num_faces}, edges={build.num_edges})"
        )
    return tasks


def save_episode_montage(
    target_img: Image.Image,
    turn_records: list[dict[str, Any]],
    out_path: Path,
) -> None:
    """Save a horizontal progress strip: Target Image -> Turn 1..N 4-view sheets & rewards."""
    tile_w = 340
    header_h = 44
    n_cols = 1 + len(turn_records)
    canvas = Image.new("RGB", (tile_w * n_cols, tile_w + header_h), (241, 245, 249))
    draw = ImageDraw.Draw(canvas)

    def _paste_tile(col: int, title: str, img: Image.Image | None, err_text: str = "") -> None:
        x0 = col * tile_w
        draw.rectangle([(x0, 0), (x0 + tile_w - 2, header_h - 2)], fill=(15, 23, 42))
        draw.text((x0 + 10, 14), title, fill=(248, 250, 252))
        if img is not None:
            resized = img.convert("RGB").resize((tile_w - 8, tile_w - 8), Image.Resampling.LANCZOS)
            canvas.paste(resized, (x0 + 4, header_h + 4))
        else:
            draw.rectangle(
                [(x0 + 4, header_h + 4), (x0 + tile_w - 4, header_h + tile_w - 4)],
                fill=(254, 242, 242),
                outline=(239, 68, 68),
            )
            wrapped = (err_text[:220] + "...") if len(err_text) > 220 else err_text
            draw.text((x0 + 14, header_h + 24), f"BUILD FAILED\n\n{wrapped}", fill=(153, 27, 27))

    _paste_tile(0, "TARGET INPUT IMAGE", target_img)
    for idx, rec in enumerate(turn_records, start=1):
        title = f"Turn {rec['turn']} | R={rec['reward']:.3f} ({rec['reward_delta']:+.3f})"
        _paste_tile(idx, title, rec.get("_pil_views"), rec.get("feedback", ""))

    canvas.save(out_path)


def run_episode(
    agent: Qwen25VLCADAgent,
    task: dict[str, Any],
    max_turns: int,
    temperature: float,
    max_new_tokens: int,
    out_root: Path = BASE_OUT_DIR,
) -> dict[str, Any]:
    task_dir = out_root / task["task_id"]
    task_dir.mkdir(parents=True, exist_ok=True)

    target_img: Image.Image = task["target_image"]
    target_path = task_dir / "target.png"
    target_img.save(target_path)

    env = ImageToCADEnv(max_turns=max_turns, work_dir=task_dir)
    env.reset(target_img, task["gt_mesh"])

    print(f"\n=== Episode: {task['task_id']} ({task['source']}) ===")
    prior_turns: list[dict[str, Any]] = []
    best_four_view: Image.Image | None = None
    best_turn = 0
    best_reward = 0.0

    for turn_idx in range(1, max_turns + 1):
        # Escalate temperature across refinement turns so the 3B VLM explores distinct edits
        if turn_idx == 1:
            turn_temp = temperature
        elif not prior_turns[-1]["build_ok"]:
            turn_temp = min(0.8, max(temperature, 0.5) + 0.1 * (turn_idx - 2))
        else:
            turn_temp = min(0.7, max(temperature, 0.4) + 0.08 * (turn_idx - 2))
        gen = agent.generate_turn(
            target_image=target_img,
            turn_idx=turn_idx,
            max_turns=max_turns,
            prior_turns=prior_turns,
            best_four_view=best_four_view,
            max_new_tokens=max_new_tokens,
            temperature=turn_temp,
        )

        (task_dir / f"turn_{turn_idx}.py").write_text(gen.code, encoding="utf-8")
        obs = env.step(gen.code, submit=(turn_idx == max_turns))
        rb = obs.reward_breakdown.to_dict() if obs.reward_breakdown else {}

        if obs.reward >= best_reward and obs.build_ok:
            best_reward = obs.reward
            best_turn = turn_idx
            if obs.four_view_image is not None:
                best_four_view = obs.four_view_image

        status = "BUILD OK" if obs.build_ok else "BUILD FAILED"
        print(
            f"  [Turn {turn_idx}/{max_turns}] {status} | "
            f"VLM {gen.latency_s:.1f}s ({gen.output_tokens} tok, {gen.gpu_mem_allocated_gb:.2f} GiB VRAM) | "
            f"CAD {obs.elapsed_ms:.0f}ms"
        )
        print(
            f"    -> reward={obs.reward:.4f} (delta={obs.reward_delta:+.4f}, best={env.best_reward:.4f}) | "
            f"iou={rb.get('voxel_iou_raw', 0.0):.3f}, chamfer_r={rb.get('r_chamfer', 0.0):.3f}"
        )
        if not obs.build_ok:
            err_line = obs.feedback_text.splitlines()[1].strip() if len(obs.feedback_text.splitlines()) > 1 else obs.feedback_text
            print(f"    -> {err_line}")

        prior_turns.append(
            {
                "turn": turn_idx,
                "build_ok": obs.build_ok,
                "reward": round(obs.reward, 4),
                "reward_delta": round(obs.reward_delta, 4),
                "breakdown": rb,
                "vlm_latency_s": round(gen.latency_s, 2),
                "cad_elapsed_ms": round(obs.elapsed_ms, 1),
                "input_tokens": gen.input_tokens,
                "output_tokens": gen.output_tokens,
                "code": gen.code,
                "feedback": obs.feedback_text,
                "script_path": str(task_dir / f"turn_{turn_idx}.py"),
                "views_path": str(task_dir / f"turn_{turn_idx}_views.png") if obs.build_ok else None,
                "step_path": str(task_dir / f"turn_{turn_idx}.step") if obs.build_ok else None,
                "_pil_views": obs.four_view_image,
            }
        )

    montage_path = task_dir / "rollout_montage.png"
    save_episode_montage(target_img, prior_turns, montage_path)

    for rec in prior_turns:
        rec.pop("_pil_views", None)

    return {
        "task_id": task["task_id"],
        "source": task["source"],
        "gt_faces": task["gt_faces"],
        "gt_edges": task["gt_edges"],
        "initial_reward": prior_turns[0]["reward"] if prior_turns else 0.0,
        "final_reward": prior_turns[-1]["reward"] if prior_turns else 0.0,
        "best_reward": round(env.best_reward, 4),
        "best_turn": best_turn,
        "target_path": str(target_path),
        "montage_path": str(montage_path),
        "turns": prior_turns,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-turn Qwen2.5-VL Image-to-CAD rollout")
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct", help="HF VLM repo id")
    parser.add_argument(
        "--quantization",
        choices=["auto", "4bit", "bf16"],
        default="auto",
        help="Precision mode ('auto' picks 4-bit NF4 when free VRAM < 8.2 GiB)",
    )
    parser.add_argument("--max-turns", type=int, default=4, help="RL turns per CAD target")
    parser.add_argument("--num-hf-samples", type=int, default=1, help="Number of GenCAD-Code streaming tasks")
    parser.add_argument("--skip-benchmark", action="store_true", help="Skip synthetic L-bracket benchmark")
    parser.add_argument("--temperature", type=float, default=0.2, help="Sampling temperature")
    parser.add_argument("--max-new-tokens", type=int, default=640, help="Max generated tokens per turn")
    parser.add_argument("--lora-adapter", default=None, help="Local path or HF Hub ID of trained GRPO LoRA adapter")
    parser.add_argument("--out-dir", type=Path, default=BASE_OUT_DIR, help="Output directory")
    args = parser.parse_args()

    out_root = args.out_dir.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    tasks: list[dict[str, Any]] = []
    if not args.skip_benchmark:
        tasks.append(build_benchmark_l_bracket())
    if args.num_hf_samples > 0:
        try:
            tasks.extend(fetch_gencad_tasks(limit=args.num_hf_samples))
        except Exception as exc:  # noqa: BLE001
            print(f"Warning: could not stream GenCAD-Code tasks ({exc}); continuing with local tasks.")

    if not tasks:
        raise SystemExit("No CAD tasks selected to run.")

    from cad_env.vlm_agent import Qwen25VLCADAgent

    agent = Qwen25VLCADAgent(
        model_id=args.model,
        quantization=args.quantization,
        lora_adapter=args.lora_adapter,
    )

    episodes = [
        run_episode(
            agent=agent,
            task=task,
            max_turns=args.max_turns,
            temperature=args.temperature,
            max_new_tokens=args.max_new_tokens,
            out_root=out_root,
        )
        for task in tasks
    ]

    summary = {
        "model": args.model,
        "quantization": args.quantization,
        "max_turns": args.max_turns,
        "total_runtime_s": round(time.perf_counter() - t0, 2),
        "episodes": episodes,
    }
    summary_path = out_root / "vlm_rollout_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nSaved VLM rollout summary, STEP solids, scripts, and montages to {out_root}")
    for ep in episodes:
        print(
            f"  - {ep['task_id']}: turn1={ep['initial_reward']:.4f} -> "
            f"best={ep['best_reward']:.4f} (turn {ep['best_turn']}) | montage: {ep['montage_path']}"
        )


if __name__ == "__main__":
    main()
