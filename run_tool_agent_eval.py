"""Phase 9 Autonomous Tool-Calling Agent Runner (Image -> Hunyuan3D-2 + PBR + Blender 4.2).

Unlike Phases 7-8 (where Python glue ran Stage 1/2/3 externally), here the VLM ITSELF autonomously
emits `<tool_call>` blocks to:
  - `generate_3d_asset(...)`     -> real Tencent/Hunyuan3D-2 + PBR texture painting
  - `generate_pbr_texture(...)`  -> Poly Haven CC0 PBR surface mapping
  - `render_blender_scene(...)`  -> headless Blender 4.2 AgX Cycles render + physics/visual critique
  - `finish_scene(...)`          -> finalize & export 512px render

Supports both:
  1. Single-image mode: `--image path/to/photo.jpg --prompt "Cozy Scandinavian living room"`
  2. Full 12-scene Nano Banana v2 benchmark mode (default when `--image` is omitted).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any, Optional

from PIL import Image
import torch

from blender_env.reward import BlenderSceneSpec
from blender_env.tool_agent import (
    Hunyuan3DToolBackend,
    SceneToolSession,
    run_tool_agent_episode,
)
from run_nano_banana_eval import EVAL_DIR, NANO_BANANA_TASKS, save_contact_sheet


def run_tool_agent_benchmark(
    adapter_dir: str,
    out_dir: Path,
    glbs_cache_dir: Optional[Path] = None,
    single_image: Optional[Path] = None,
    single_prompt: str = "Reconstruct this photorealistic 3D scene accurately.",
    max_turns: int = 4,
    samples: int = 24,
    resolution: int = 512,
    use_mini: bool = False,
    mock_hunyuan: bool = False,
) -> dict[str, Any]:
    from unsloth import FastVisionModel

    out_dir.mkdir(parents=True, exist_ok=True)
    cache_root = glbs_cache_dir if glbs_cache_dir else (out_dir / "hy3d_cache")

    print(f"[Phase 9 Agent] Loading Tool-Calling VLM: {adapter_dir} ...")
    model, processor = FastVisionModel.from_pretrained(model_name=adapter_dir, load_in_4bit=True)
    FastVisionModel.for_inference(model)
    if hasattr(processor, "image_processor") and hasattr(processor.image_processor, "size"):
        processor.image_processor.size["shortest_edge"] = 256 * 256
        processor.image_processor.size["longest_edge"] = 384 * 384
    device = next(model.parameters()).device

    def _generate(messages: list[dict[str, Any]], images: list[Image.Image]) -> str:
        prompt_str = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[prompt_str], images=images, return_tensors="pt")
        inputs = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inputs.items()}
        with torch.inference_mode():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=1024,
                do_sample=True,
                temperature=0.35,
                top_p=0.92,
            )
        return processor.decode(out_ids[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)

    hunyuan_backend = Hunyuan3DToolBackend(cache_dir=cache_root, use_mini=use_mini, mock_mode=mock_hunyuan)

    if single_image is not None:
        tasks = [
            {
                "scene_id": single_image.stem,
                "split": "custom",
                "image": str(single_image),
                "prompt": single_prompt,
                "min_objects": 3,
                "min_materials": 3,
                "required_keywords": [],
            }
        ]
    else:
        tasks = NANO_BANANA_TASKS

    t_start = time.perf_counter()
    sheet_rows: list[tuple[str, str, Path, Optional[Path]]] = []
    report_items: list[dict[str, Any]] = []
    all_traces: dict[str, Any] = {}

    for task in tasks:
        sid = task["scene_id"]
        img_p = Path(task["image"]) if single_image is not None else (EVAL_DIR / task["image"])
        tgt_im = Image.open(img_p).convert("RGB")
        spec = BlenderSceneSpec(
            prompt=task["prompt"],
            min_objects=task["min_objects"],
            min_materials=task["min_materials"],
            required_keywords=tuple(task["required_keywords"]),
            target_image=tgt_im,
        )
        session = SceneToolSession(
            scene_id=sid,
            target_image=tgt_im,
            spec=spec,
            out_dir=out_dir,
            hunyuan_backend=hunyuan_backend,
            render_samples=max(12, samples // 2),
            render_resolution=384,
            use_image_embed=True,
            use_dinov2=True,
        )
        print(f"\n=== [Phase 9 Autonomous Agent] {sid} ===")
        ep = run_tool_agent_episode(
            generate_fn=_generate,
            session=session,
            instruction=task["prompt"],
            max_turns=max_turns,
            final_samples=samples,
            final_resolution=resolution,
        )
        tool_names = [tc["tool"] for tc in ep.tool_calls]
        rb = ep.best_reward
        ok = bool(ep.best_result and ep.best_result.ok)
        tot = rb.total if rb else 0.0
        phys = rb.r_physics if rb else 0.0
        cam = rb.r_camera_light if rb else 0.0
        vis = rb.r_visual if rb else 0.0
        print(
            f"  [Done] turns={ep.num_turns} | tools={tool_names} | glbs={len(ep.generated_glbs)} "
            f"| mats={len(ep.generated_materials)} | ok={ok} | R={tot:.4f} (phys={phys:.2f} cam={cam:.2f} vis={vis:.3f})"
        )

        sub = f"R={tot:.3f} | phys={phys:.2f} cam={cam:.2f} | glbs={len(ep.generated_glbs)}"
        sheet_rows.append((sid, sub, img_p, ep.best_render_path))
        all_traces[sid] = ep.tool_calls
        report_items.append(
            {
                "scene_id": sid,
                "split": task.get("split", "in_domain"),
                "ok": ok,
                "num_turns": ep.num_turns,
                "finished": ep.finished,
                "num_tool_calls": len(ep.tool_calls),
                "tool_sequence": tool_names,
                "num_generated_glbs": len(ep.generated_glbs),
                "num_generated_materials": len(ep.generated_materials),
                "turn1_reward": round(ep.turn1_score, 4),
                "refinement_delta": round(tot - ep.turn1_score, 4),
                "runtime_s": ep.runtime_s,
                "render_image": str(ep.best_render_path) if ep.best_render_path else None,
                "reward": rb.to_dict() if rb else {"total": 0.0},
            }
        )

    sheet_path = out_dir / "tool_agent_contact_sheet.png"
    save_contact_sheet(sheet_rows, sheet_path)
    (out_dir / "tool_traces.json").write_text(json.dumps(all_traces, indent=2), encoding="utf-8")

    in_items = [x for x in report_items if x["split"] == "in_domain"]
    ood_items = [x for x in report_items if x["split"] == "out_of_domain"]
    summary = {
        "adapter": adapter_dir,
        "total_runtime_s": round(time.perf_counter() - t_start, 2),
        "num_scenes": len(report_items),
        "mean_reward": round(sum(x["reward"]["total"] for x in report_items) / len(report_items), 4),
        "in_domain_mean_reward": round(sum(x["reward"]["total"] for x in in_items) / len(in_items), 4) if in_items else 0.0,
        "out_of_domain_mean_reward": round(sum(x["reward"]["total"] for x in ood_items) / len(ood_items), 4) if ood_items else 0.0,
        "compile_rate": round(sum(1.0 for x in report_items if x["ok"]) / len(report_items), 4),
        "avg_tool_calls_per_scene": round(sum(x["num_tool_calls"] for x in report_items) / len(report_items), 2),
        "avg_glbs_per_scene": round(sum(x["num_generated_glbs"] for x in report_items) / len(report_items), 2),
        "contact_sheet": str(sheet_path),
        "items": report_items,
    }
    (out_dir / "tool_agent_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"\n[Phase 9 Tool Agent Summary] Mean R={summary['mean_reward']:.4f} "
        f"(In-Dom: {summary['in_domain_mean_reward']:.4f} | OOD: {summary['out_of_domain_mean_reward']:.4f}) | "
        f"Compile: {summary['compile_rate']:.0%} | Avg Tools/Scene: {summary['avg_tool_calls_per_scene']}"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 9 Autonomous Tool-Calling Image->Blender VLM Agent")
    parser.add_argument("--adapter", required=True, help="Tool-calling LoRA adapter dir or HF model ID")
    parser.add_argument("--out-dir", default="outputs/phase9_tool_agent_eval")
    parser.add_argument("--glbs-cache-dir", default=None, help="Shared Hunyuan3D-2 cache directory")
    parser.add_argument("--image", default=None, help="Optional single target photo path (omit to run all 12 Nano Banana scenes)")
    parser.add_argument("--prompt", default="Reconstruct this photorealistic 3D scene accurately.")
    parser.add_argument("--max-turns", type=int, default=4)
    parser.add_argument("--samples", type=int, default=24)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--mini", action="store_true", help="Use Hunyuan3D-2mini-turbo for faster live tool calls")
    parser.add_argument("--mock-hunyuan", action="store_true", help="Mock Hunyuan3D-2 for fast offline smoke testing")
    args = parser.parse_args()

    run_tool_agent_benchmark(
        adapter_dir=args.adapter,
        out_dir=Path(args.out_dir),
        glbs_cache_dir=Path(args.glbs_cache_dir) if args.glbs_cache_dir else None,
        single_image=Path(args.image) if args.image else None,
        single_prompt=args.prompt,
        max_turns=args.max_turns,
        samples=args.samples,
        resolution=args.resolution,
        use_mini=args.mini,
        mock_hunyuan=args.mock_hunyuan,
    )


if __name__ == "__main__":
    main()
