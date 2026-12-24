"""Evaluate and visually compare SFT warmup vs GRPO-trained Blender LoRA adapters in headless Blender."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import time
from typing import Any

from PIL import Image, ImageDraw
import torch

from blender_env.dataset import BLENDER_SYSTEM_PROMPT, PROCEDURAL_BLENDER_SCENES
from blender_env.headless_blender import execute_headless_blender
from blender_env.multiturn import run_multiturn_blender_refinement
from blender_env.reward import (
    BlenderSceneSpec,
    _extract_python_code,
    evaluate_blender_scene_result,
)


def _load_model_and_adapter(base_model: str, adapter_dir: Path):
    from unsloth import FastVisionModel

    model, processor = FastVisionModel.from_pretrained(
        model_name=str(adapter_dir),
        load_in_4bit=True,
    )
    FastVisionModel.for_inference(model)
    if hasattr(processor, "image_processor") and hasattr(processor.image_processor, "size"):
        processor.image_processor.size["shortest_edge"] = 256 * 256
        processor.image_processor.size["longest_edge"] = 384 * 384
    return model, processor


def _generate_script(
    model: Any,
    processor: Any,
    instruction: str,
    target_img: Image.Image,
    max_new_tokens: int = 768,
    image_only: bool = True,
) -> str:
    if image_only:
        user_text = (
            "Reconstruct the 3D Blender scene shown in the target image using `scene_lib` (`import scene_lib as sl`). "
            "Output a single ```python ... ``` block."
        )
    else:
        user_text = (
            f"Instruction: {instruction}\n\n"
            "Reconstruct the 3D Blender scene shown in the target image and instruction using `scene_lib` (`import scene_lib as sl`). "
            "Output a single ```python ... ``` block."
        )
    messages = [
        {"role": "system", "content": [{"type": "text", "text": BLENDER_SYSTEM_PROMPT}]},
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": user_text},
            ],
        },
    ]
    prompt_str = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[prompt_str], images=[target_img.convert("RGB")], return_tensors="pt")
    device = next(model.parameters()).device
    inputs = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inputs.items()}
    with torch.inference_mode():
        out_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
    gen_ids = out_ids[0, inputs["input_ids"].shape[1] :]
    return processor.decode(gen_ids, skip_special_tokens=True)


def _save_comparison_sheet(rows_data: list[dict[str, Any]], out_path: Path) -> None:
    tile_w = 270
    header_h = 52
    cols = 3  # Target | SFT Warmup | GRPO Final
    nrows = len(rows_data)
    canvas = Image.new("RGB", (tile_w * cols, (tile_w + header_h) * nrows), (241, 245, 249))
    draw = ImageDraw.Draw(canvas)

    for r, row in enumerate(rows_data):
        tiles = [
            (f"TARGET: {row['scene_id']}", f"GT objs={row['gt_meshes']}", Path(row["target_png"])),
            (
                f"SFT Warmup (R={row['sft']['reward']['total']:.3f})",
                f"phys={row['sft']['reward']['r_physics']:.2f} cam={row['sft']['reward']['r_camera_light']:.2f} vis={row['sft']['reward']['r_visual']:.2f} exp={row['sft']['reward']['r_exposure']:.2f}",
                Path(row["sft"]["render_path"]) if row["sft"]["render_path"] else None,
            ),
            (
                f"GRPO 200 (R={row['grpo']['reward']['total']:.3f})",
                f"phys={row['grpo']['reward']['r_physics']:.2f} cam={row['grpo']['reward']['r_camera_light']:.2f} vis={row['grpo']['reward']['r_visual']:.2f} exp={row['grpo']['reward']['r_exposure']:.2f}",
                Path(row["grpo"]["render_path"]) if row["grpo"]["render_path"] else None,
            ),
        ]
        for c, (title, sub, p) in enumerate(tiles):
            x0 = c * tile_w
            y0 = r * (tile_w + header_h)
            draw.rectangle([(x0, y0), (x0 + tile_w - 2, y0 + header_h - 2)], fill=(15, 23, 42))
            draw.text((x0 + 8, y0 + 6), title[:38], fill=(248, 250, 252))
            draw.text((x0 + 8, y0 + 26), sub[:42], fill=(148, 163, 184))
            if p and p.exists():
                im = Image.open(p).convert("RGB").resize((tile_w - 8, tile_w - 8), Image.Resampling.LANCZOS)
                canvas.paste(im, (x0 + 4, y0 + header_h + 4))
            else:
                draw.rectangle(
                    [(x0 + 4, y0 + header_h + 4), (x0 + tile_w - 4, y0 + header_h + tile_w - 4)],
                    fill=(254, 242, 242),
                    outline=(239, 68, 68),
                )
                draw.text((x0 + 16, y0 + header_h + 30), "FAILED TO RENDER", fill=(153, 27, 27))
    canvas.save(out_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="unsloth/Qwen2.5-VL-7B-Instruct-bnb-4bit")
    parser.add_argument("--run-dir", default="outputs/phase1_blender_7b_200")
    parser.add_argument("--num-scenes", type=int, default=3)
    parser.add_argument("--turns", type=int, default=1, help="Number of render-inspect-fix turns (>=2 enables multi-turn refinement)")
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--include-text-prompt", action="store_true")
    args = parser.parse_args()
    image_only = not args.include_text_prompt

    run_dir = Path(args.run_dir)
    eval_dir = run_dir / "eval_renders"
    eval_dir.mkdir(parents=True, exist_ok=True)

    scenes = PROCEDURAL_BLENDER_SCENES[: args.num_scenes]
    gt_info: list[dict[str, Any]] = []
    for item in scenes:
        sid = item["scene_id"]
        gt_png = eval_dir / f"{sid}_target.png"
        gt_depth_png = eval_dir / f"{sid}_target_depth.png"
        gt_res = execute_headless_blender(
            item["script"],
            render_out_path=gt_png,
            depth_render_out_path=gt_depth_png,
            samples=args.samples,
            resolution=args.resolution,
            auto_light=False,
        )
        assert gt_res.ok and gt_png.exists(), f"GT {sid} failed: {gt_res.error}"
        gt_info.append({"item": item, "gt_png": gt_png, "gt_depth_png": gt_depth_png, "gt_res": gt_res})
        print(f"[GT] {sid}: meshes={gt_res.mesh_count} mats={gt_res.material_count} depth={gt_depth_png.exists()}")

    results_by_adapter: dict[str, dict[str, Any]] = {}
    for tag, adapter_sub in [("sft", "sft_warmup_adapter"), ("grpo", "final_lora_adapter")]:
        adapter_path = run_dir / adapter_sub
        print(f"\n=== Loading {tag} adapter: {adapter_path} ===")
        model, processor = _load_model_and_adapter(args.base_model, adapter_path)
        results_by_adapter[tag] = {}
        for g in gt_info:
            item = g["item"]
            sid = item["scene_id"]
            tgt_im = Image.open(g["gt_png"]).convert("RGB")
            tgt_depth_im = Image.open(g["gt_depth_png"]).convert("L") if g["gt_depth_png"].exists() else None
            spec = BlenderSceneSpec(
                prompt="" if image_only else item["instruction"],
                min_objects=max(1, min(g["gt_res"].mesh_count, 8)),
                min_materials=max(1, min(g["gt_res"].material_count, 5)),
                required_keywords=() if image_only else tuple(item["keywords"]),
                target_image=tgt_im,
                target_depth_image=tgt_depth_im,
            )
            mt = run_multiturn_blender_refinement(
                model=model,
                processor=processor,
                target_img=tgt_im,
                spec=spec,
                max_turns=args.turns,
                samples=args.samples,
                resolution=args.resolution,
                out_dir=eval_dir,
                scene_id=f"{sid}_{tag}",
                image_only=image_only,
            )
            best_t = mt.turns[mt.best_turn_idx]
            rb_d = best_t.reward
            print(
                f"  [{tag:4s}] {sid:<24} | turns={len(mt.turns)} (best=t{best_t.turn}, gain={mt.reward_gain:+.4f}) | "
                f"ok={best_t.ok} | R={rb_d['total']:.4f} | "
                f"phys={rb_d['r_physics']:.3f} cam={rb_d['r_camera_light']:.3f} exp={rb_d['r_exposure']:.3f} "
                f"vis={rb_d['r_visual']:.3f} depth={rb_d['r_depth']:.3f} | gen={best_t.gen_s:.1f}s"
            )
            if not best_t.ok:
                print(f"       ERROR: {best_t.error}")
            results_by_adapter[tag][sid] = {
                "ok": best_t.ok,
                "error": best_t.error,
                "gen_s": best_t.gen_s,
                "render_path": best_t.render_path,
                "depth_render_path": best_t.depth_render_path,
                "reward": rb_d,
                "multiturn": mt.to_dict(),
            }

        del model
        gc.collect()
        torch.cuda.empty_cache()

    rows_data = []
    for g in gt_info:
        sid = g["item"]["scene_id"]
        rows_data.append(
            {
                "scene_id": sid,
                "gt_meshes": g["gt_res"].mesh_count,
                "target_png": str(g["gt_png"]),
                "sft": results_by_adapter["sft"][sid],
                "grpo": results_by_adapter["grpo"][sid],
            }
        )

    sheet_path = run_dir / "sft_vs_grpo_comparison.png"
    _save_comparison_sheet(rows_data, sheet_path)
    (eval_dir / "eval_summary.json").write_text(json.dumps(rows_data, indent=2), encoding="utf-8")
    print(f"\nSaved side-by-side comparison sheet -> {sheet_path}")


if __name__ == "__main__":
    main()
