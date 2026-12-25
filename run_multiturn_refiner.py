"""CLI runner for Phase 4 Pillar #3: Multi-Turn Render-and-Critique Visual Self-Refinement on the Nano Banana Eval Set."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from PIL import Image
import torch

from blender_env.headless_blender import render_hero_pass
from blender_env.refiner import run_multiturn_refinement
from blender_env.reward import BlenderSceneSpec
from run_nano_banana_eval import EVAL_DIR, NANO_BANANA_TASKS


def _load_vlm(model_or_adapter: str):
    from unsloth import FastVisionModel

    model, processor = FastVisionModel.from_pretrained(model_name=model_or_adapter, load_in_4bit=True)
    FastVisionModel.for_inference(model)
    if hasattr(processor, "image_processor") and hasattr(processor.image_processor, "size"):
        processor.image_processor.size["shortest_edge"] = 256 * 256
        processor.image_processor.size["longest_edge"] = 384 * 384
    return model, processor


def main() -> None:
    parser = argparse.ArgumentParser(description="Run multi-turn render-and-critique refinement on Nano Banana eval scenes")
    parser.add_argument("--adapter", required=True, help="Path to trained LoRA adapter or Hugging Face VLM model ID")
    parser.add_argument("--turns", type=int, default=3, help="Max refinement turns per scene")
    parser.add_argument("--candidates", type=int, default=3, help="Best-of-K sampled refinement candidates on Turns 2..K")
    parser.add_argument("--temperature", type=float, default=0.45, help="Sampling temperature on Turns 2..K")
    parser.add_argument("--samples", type=int, default=24, help="Cycles samples per turn")
    parser.add_argument("--resolution", type=int, default=384, help="Square render resolution")
    parser.add_argument("--out-dir", default="outputs/multiturn_refiner", help="Output directory")
    parser.add_argument("--hero", action="store_true", help="Re-render the best turn at 1024px / 96 samples / 2K Poly Haven textures")
    parser.add_argument("--no-image-embed", action="store_true", help="Disable CLIP/DINOv2 (offline mode)")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model, processor = _load_vlm(args.adapter)
    device = next(model.parameters()).device

    def _gen(messages: list[dict[str, Any]], images: list[Image.Image], temperature: float = 0.0) -> str:
        prompt_str = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[prompt_str], images=images, return_tensors="pt")
        inputs = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inputs.items()}
        gen_kwargs: dict[str, Any] = {"max_new_tokens": 768}
        if temperature > 0.0:
            gen_kwargs.update({"do_sample": True, "temperature": temperature, "top_p": 0.9})
        else:
            gen_kwargs["do_sample"] = False
        with torch.inference_mode():
            out_ids = model.generate(**inputs, **gen_kwargs)
        return processor.decode(out_ids[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)

    summary_rows: list[dict[str, Any]] = []
    for task in NANO_BANANA_TASKS:
        sid = task["scene_id"]
        tgt_im = Image.open(EVAL_DIR / task["image"]).convert("RGB")
        spec = BlenderSceneSpec(
            prompt=task["prompt"],
            min_objects=task["min_objects"],
            min_materials=task["min_materials"],
            required_keywords=tuple(task["required_keywords"]),
            target_image=tgt_im,
        )
        print(f"\n=== Multi-Turn Refining: {sid} ({args.turns} turns) ===")
        best, all_turns = run_multiturn_refinement(
            scene_id=sid,
            spec=spec,
            generate_fn=_gen,
            out_dir=out_dir,
            max_turns=args.turns,
            num_candidates=args.candidates,
            refine_temperature=args.temperature,
            samples=args.samples,
            resolution=args.resolution,
            use_image_embed=not args.no_image_embed,
            use_dinov2=not args.no_image_embed,
        )
        for t in all_turns:
            print(
                f"  Turn {t.turn}: ok={t.ok} | R={t.reward['total']:.4f} "
                f"(phys={t.reward['r_physics']:.3f}, vis={t.reward['r_visual']:.3f}, cam={t.reward['r_camera_light']:.3f}) "
                f"[gen={t.gen_s:.1f}s, render={t.render_s:.1f}s]"
            )
        hero_path: str | None = None
        if args.hero and best.ok:
            hp = out_dir / f"{sid}_hero_1024.png"
            hres = render_hero_pass(best.code, render_out_path=hp, samples=96, resolution=1024, asset_res="2k")
            if hres.ok and hp.exists():
                hero_path = str(hp)
                print(f"  Hero 1024px render saved -> {hp}")
        summary_rows.append(
            {
                "scene_id": sid,
                "best_turn": best.turn,
                "turn1_reward": all_turns[0].reward["total"],
                "best_reward": best.reward["total"],
                "delta": round(float(best.reward["total"]) - float(all_turns[0].reward["total"]), 4),
                "hero_render": hero_path,
                "turns": [t.to_dict() for t in all_turns],
            }
        )

    (out_dir / "multiturn_summary.json").write_text(json.dumps(summary_rows, indent=2), encoding="utf-8")
    mean_t1 = sum(r["turn1_reward"] for r in summary_rows) / len(summary_rows)
    mean_best = sum(r["best_reward"] for r in summary_rows) / len(summary_rows)
    print(f"\nMulti-Turn Summary: Turn-1 mean R={mean_t1:.4f} -> Best-Turn mean R={mean_best:.4f} (delta={mean_best - mean_t1:+.4f})")


if __name__ == "__main__":
    main()
