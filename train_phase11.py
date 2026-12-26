"""Phase 11 Trainer (`Qwen2.5-VL-7B`):
2D Screen-Space Reprojection IoU + Fuzzy Hunyuan3D-2 GLB Binding + Unclipped (1280-token) Real-Photo GRPO.

Fixes all three bottlenecks identified in Phase 10:
  1. Unclipped `max_completion_length=1280` (vs 640 in Phase 10 Stage B where 80% of multi-object plans clipped).
  2. Real-photo hero 2D bbox detection + `Depth-Anything-V2-Metric` 3D anchors on `ellljoy/interior-design` so
     every GRPO prompt matches test-time geometry priors AND enables exact 2D Camera Reprojection IoU (`r_reproj_2d`).
  3. Strict object-completeness gate `(n_obj / target_objs)^1.5` preventing 1-object reward hacking, plus periodic
     12-scene `Nano Banana v2` evaluation at Step 0, Midpoint, and Final step (preserving the best LoRA checkpoint).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import re
import shutil
import sys
from typing import Any

if "--help" not in sys.argv and "-h" not in sys.argv:
    os.environ.setdefault("UNSLOTH_VLLM_STANDBY", "0")
    try:
        import unsloth  # noqa: F401
    except Exception:
        pass

from datasets import Dataset, load_dataset
from PIL import Image

from blender_env.headless_blender import execute_headless_blender
from blender_env.reward import BlenderSceneSpec, evaluate_blender_scene_result
from blender_env.scene_graph_tools import (
    ATOMIC_TOOL_SYSTEM_PROMPT,
    DeclarativeSceneGraph,
    compute_reprojection_alignment,
    parse_atomic_tool_calls,
)
from blender_env.vision_priors import MetricDepthPriorExtractor, format_geometry_prior_for_prompt

_JSON_ARRAY_RE = re.compile(r"\[.*\]", re.DOTALL)


def _detect_real_photo_bboxes(
    photos: list[tuple[str, Image.Image, str]],
    cache_path: Path,
    detector_model_id: str = "unsloth/Qwen2.5-VL-7B-Instruct-bnb-4bit",
) -> dict[str, list[dict[str, Any]]]:
    """Run fast 2D hero bbox detection on real training photos (cached to JSON)."""
    if cache_path.exists():
        print(f"[Phase 11 Data] Loaded cached real-photo 2D detections from {cache_path}")
        return json.loads(cache_path.read_text(encoding="utf-8"))

    from unsloth import FastVisionModel
    import torch

    print(f"[Phase 11 Data] Detecting 2D hero bounding boxes on {len(photos)} real photos with {detector_model_id} ...")
    model, processor = FastVisionModel.from_pretrained(model_name=detector_model_id, load_in_4bit=True)
    FastVisionModel.for_inference(model)
    device = next(model.parameters()).device

    det_prompt = (
        "Identify the 3 to 5 most prominent freestanding furniture, lamp, table, chair, sofa, bed, or plant objects "
        "in this room photo (do NOT include floors, walls, ceilings, or windows). "
        "Return ONLY a JSON array where each item has:\n"
        '  {"label": "short_snake_case_name", "bbox_2d": [x1, y1, x2, y2], "est_height_m": 0.85}\n'
        "with integer coordinates in [0, 1000]."
    )

    out_dets: dict[str, list[dict[str, Any]]] = {}
    for pid, im, caption in photos:
        msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": f"Photo caption: {caption}\n\n{det_prompt}"},
                ],
            }
        ]
        prompt_str = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[prompt_str], images=[im], return_tensors="pt")
        inputs = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inputs.items()}
        with torch.inference_mode():
            out_ids = model.generate(**inputs, max_new_tokens=320, do_sample=False)
        raw = processor.decode(out_ids[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)

        parsed: list[dict[str, Any]] = []
        m = _JSON_ARRAY_RE.search(raw)
        if m:
            try:
                parsed = json.loads(m.group(0))
            except Exception:
                parsed = []
        if not parsed:
            for rm in re.finditer(
                r'"label"\s*:\s*"([^"]+)"[^{}]*"bbox_2d"\s*:\s*\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)',
                raw,
            ):
                parsed.append(
                    {
                        "label": rm.group(1),
                        "bbox_2d": [int(rm.group(2)), int(rm.group(3)), int(rm.group(4)), int(rm.group(5))],
                        "est_height_m": 0.82,
                    }
                )

        clean_objs: list[dict[str, Any]] = []
        for item in parsed[:5]:
            bb = item.get("bbox_2d")
            if isinstance(bb, list) and len(bb) == 4:
                x1, y1, x2, y2 = [max(0, min(1000, int(float(v)))) for v in bb]
                if (x2 - x1) >= 40 and (y2 - y1) >= 40:
                    clean_objs.append(
                        {
                            "label": re.sub(r"[^a-zA-Z0-9_]+", "_", str(item.get("label", "furniture"))).strip("_").lower(),
                            "bbox_2d": [x1, y1, x2, y2],
                            "est_height_m": round(float(item.get("est_height_m", 0.82)), 2),
                        }
                    )
        out_dets[pid] = clean_objs

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(out_dets, indent=2), encoding="utf-8")
    del model, processor
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[Phase 11 Data] Cached 2D hero detections for {len(out_dets)} real photos -> {cache_path}")
    return out_dets


def build_phase11_real_photo_dataset(
    out_dir: Path,
    hf_dataset_id: str = "ellljoy/interior-design",
    num_photos: int = 72,
    image_size: int = 384,
) -> Dataset:
    """Build a real-photograph GRPO dataset with BOTH 2D hero `bbox_2d` targets AND Metric 3D depth anchors."""
    print(f"[Phase 11 Data] Streaming {num_photos} real photos from {hf_dataset_id} ...")
    try:
        ds = load_dataset(hf_dataset_id, split="train", streaming=True)
    except Exception:
        ds = load_dataset(hf_dataset_id, split="train")

    photos: list[tuple[str, Image.Image, str]] = []
    for idx, row in enumerate(ds):
        if len(photos) >= num_photos or idx >= num_photos * 4:
            break
        raw_im = row.get("images") or row.get("image") or row.get("img")
        if isinstance(raw_im, list) and raw_im:
            raw_im = raw_im[0]
        if raw_im is None or not hasattr(raw_im, "convert"):
            continue
        rgb = raw_im.convert("RGB")
        w, h = rgb.size
        if min(w, h) < 128:
            continue
        side = min(w, h)
        im = rgb.crop(((w - side) // 2, (h - side) // 2, (w + side) // 2, (h + side) // 2)).resize(
            (image_size, image_size), Image.Resampling.LANCZOS
        )
        caption = str(row.get("prompt") or row.get("caption") or row.get("text") or "Photorealistic interior room scene.").strip()
        photos.append((f"real_{idx:04d}", im, caption))

    dets_map = _detect_real_photo_bboxes(photos, cache_path=out_dir / "real_photo_detections.json")

    prior_ext = MetricDepthPriorExtractor(mock_mode=False)
    records: list[dict[str, Any]] = []
    for pid, im, caption in photos:
        dets = dets_map.get(pid, [])
        prior = prior_ext.analyze_photo(im, detections=dets, prompt_hint=caption)
        prior_text = format_geometry_prior_for_prompt(prior)
        user_text = (
            f"Scene description: {caption}\n\n"
            f"{prior_text}\n\n"
            "Build the complete 3D scene matching this photograph using `set_environment`, `upsert_object` "
            "(place all detected hero objects + supporting rugs/lamps/furniture with zero collisions so their "
            "2D camera projections align with `bbox_2d`), and end with `render_and_critique`."
        )
        records.append(
            {
                "scene_id": pid,
                "image": im,
                "caption": caption,
                "target_dets_json": json.dumps(prior.get("objects_3d", [])),
                "prompt": [
                    {"role": "system", "content": [{"type": "text", "text": ATOMIC_TOOL_SYSTEM_PROMPT}]},
                    {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user_text}]},
                ],
            }
        )
    prior_ext.offload()
    print(f"[Phase 11 Data] Prepared {len(records)} grounded real-photo GRPO records with 2D+3D priors.")
    return Dataset.from_list(records)


def make_phase11_grpo_reward_fn(work_dir: Path, samples: int = 10, resolution: int = 256):
    """Anti-collapse Blender Cycles + 2D Camera Reprojection IoU + Physics + DINOv2/CLIP/LPIPS reward."""
    work_dir.mkdir(parents=True, exist_ok=True)
    step_counter = {"n": 0}

    def reward_fn(prompts, completions, image=None, caption=None, target_dets_json=None, **kwargs) -> list[float]:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        step_counter["n"] += 1
        scores: list[float] = []
        reproj_scores: list[float] = []
        obj_counts: list[int] = []

        for i, comp in enumerate(completions):
            if isinstance(comp, list):
                text = " ".join(
                    (blk.get("text", "") if isinstance(blk, dict) else str(blk))
                    for msg in comp
                    for blk in (
                        msg.get("content", [])
                        if isinstance(msg, dict) and isinstance(msg.get("content"), list)
                        else [msg.get("content", "") if isinstance(msg, dict) else msg]
                    )
                )
            else:
                text = str(comp)

            calls = parse_atomic_tool_calls(text)
            if not calls:
                scores.append(0.0)
                reproj_scores.append(0.0)
                obj_counts.append(0)
                continue

            graph = DeclarativeSceneGraph()
            n_env = 0
            for c in calls[:14]:
                if c["name"] == "set_environment":
                    graph.apply_set_environment(c["arguments"])
                    n_env += 1
                elif c["name"] == "upsert_object":
                    graph.apply_upsert_object(c["arguments"])

            n_obj = len(graph.objects)
            obj_counts.append(n_obj)
            if n_obj == 0:
                scores.append(0.005 * min(1, n_env))
                reproj_scores.append(0.0)
                continue

            target_dets: list[dict[str, Any]] = []
            if target_dets_json is not None and i < len(target_dets_json):
                try:
                    target_dets = json.loads(target_dets_json[i])
                except Exception:
                    target_dets = []

            req_objs = max(3, min(5, len(target_dets) if target_dets else 4))
            # Strict completeness multiplier prevents 1-object reward hacking (`1/4 -> 0.125x`, `4/4 -> 1.00x`)
            completeness_gate = min(1.0, float(n_obj) / float(req_objs)) ** 1.5

            code = graph.compile_to_python()
            png_p = work_dir / f"p11_s{step_counter['n']}_c{i}.png"
            depth_p = work_dir / f"p11_s{step_counter['n']}_c{i}_depth.png"
            tgt_im = image[i].convert("RGB") if image is not None and i < len(image) else None
            cap_str = str(caption[i]) if caption is not None and i < len(caption) else "Interior room"

            bres = execute_headless_blender(
                code,
                render_out_path=png_p,
                depth_render_out_path=depth_p,
                samples=samples,
                resolution=resolution,
                auto_light=False,
                timeout_s=55.0,
            )
            spec = BlenderSceneSpec(
                prompt=cap_str,
                min_objects=req_objs,
                min_materials=3,
                required_keywords=(),
                target_image=tgt_im,
            )
            rb = evaluate_blender_scene_result(bres, spec=spec, use_image_embed=True, use_dinov2=True)
            proj_boxes = (bres.diagnostics or {}).get("projected_boxes_2d", []) if bres.ok else []
            r_reproj, _ = compute_reprojection_alignment(proj_boxes, target_dets)
            reproj_scores.append(r_reproj)

            has_render = any(c["name"] == "render_and_critique" for c in calls)
            closed_tags = text.count("</tool_call>") >= len(calls)
            fmt_bonus = 0.02 if (n_env >= 1 and n_obj >= req_objs and has_render and closed_tags) else 0.0

            # Gated reward: visual + physics + 2D screen-space object reprojection alignment
            raw_r = float(rb.total) + 0.22 * float(rb.r_physics) * float(r_reproj)
            final_r = completeness_gate * raw_r + fmt_bonus
            scores.append(round(final_r, 5))

            for fp in (png_p, depth_p):
                if fp.exists():
                    try:
                        fp.unlink()
                    except Exception:
                        pass

        mean_s = sum(scores) / max(len(scores), 1)
        mean_rep = sum(reproj_scores) / max(len(reproj_scores), 1)
        print(
            f"  [Phase 11 GRPO #{step_counter['n']}] objs={obj_counts} | reproj2d={mean_rep:.3f} "
            f"| scores={[round(s, 4) for s in scores]} | mean={mean_s:.4f}"
        )
        return scores

    return reward_fn


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 11 Unclipped Real-Photo GRPO + 2D Reprojection IoU Trainer")
    parser.add_argument("--init-lora", required=True, help="Phase 10 Stage A SFT LoRA adapter (`R=0.2088`)")
    parser.add_argument("--out-dir", default="outputs/phase11_7b_reproj")
    parser.add_argument("--glbs-cache-dir", default="/workspace/hy3d_cache")
    parser.add_argument("--grpo-steps", type=int, default=100)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--num-photos", type=int, default=72)
    parser.add_argument("--lr", type=float, default=8e-6)
    args = parser.parse_args()

    from unsloth import FastVisionModel
    import torch
    from transformers import TrainerCallback
    from trl import GRPOConfig, GRPOTrainer
    from run_phase10_eval import evaluate_phase10_benchmark

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    glbs_cache = Path(args.glbs_cache_dir)

    # 1. Step 0 Baseline Eval (measures pure lift from Fuzzy Hunyuan3D-2 GLB Binding + 2D Reprojection Turn-2 Critique!)
    step0_summary = evaluate_phase10_benchmark(
        adapter_dir=args.init_lora,
        out_dir=out_dir / "eval_step_0",
        glbs_cache_dir=glbs_cache,
        max_turns=3,
        turn2_candidates=2,
        samples=24,
        resolution=512,
    )
    best_eval_reward = float(step0_summary["mean_reward"])
    best_adapter_dir = out_dir / "best_phase11_lora_adapter"
    if best_adapter_dir.exists():
        shutil.rmtree(best_adapter_dir)
    shutil.copytree(args.init_lora, best_adapter_dir)
    print(f"[Phase 11] Step 0 Baseline Mean R={best_eval_reward:.4f} (saved initial best -> {best_adapter_dir})")

    if args.grpo_steps <= 0:
        return

    # 2. Build real-photo dataset with 2D hero detections + Metric 3D depth anchors
    dataset = build_phase11_real_photo_dataset(out_dir=out_dir, num_photos=args.num_photos)

    # 3. Load 7B LoRA for unclipped (`max_completion_length=1280`) Real-Photo GRPO
    print(f"[Phase 11 GRPO] Loading {args.init_lora} for {args.grpo_steps} unclipped GRPO steps (max_completion_length=1280) ...")
    model, processor = FastVisionModel.from_pretrained(
        model_name=args.init_lora,
        load_in_4bit=True,
        use_gradient_checkpointing="unsloth",
    )
    FastVisionModel.for_training(model)

    state = {"best_r": best_eval_reward}

    class PeriodicEvalCallback(TrainerCallback):
        def on_step_end(self, cb_args, cb_state, cb_control, **cb_kwargs):
            step = cb_state.global_step
            if args.eval_every > 0 and step > 0 and step < args.grpo_steps and (step % args.eval_every == 0):
                ckpt_dir = out_dir / f"step_{step}_lora"
                model.save_pretrained(str(ckpt_dir))
                processor.save_pretrained(str(ckpt_dir))
                gc.collect()
                torch.cuda.empty_cache()
                print(f"\n[Phase 11 Periodic Eval] Running 12-scene eval at Step {step} ...")
                s = evaluate_phase10_benchmark(
                    adapter_dir=str(ckpt_dir),
                    out_dir=out_dir / f"eval_step_{step}",
                    glbs_cache_dir=glbs_cache,
                    max_turns=3,
                    turn2_candidates=2,
                    samples=24,
                    resolution=512,
                )
                FastVisionModel.for_training(model)
                if float(s["mean_reward"]) > state["best_r"]:
                    state["best_r"] = float(s["mean_reward"])
                    if best_adapter_dir.exists():
                        shutil.rmtree(best_adapter_dir)
                    shutil.copytree(ckpt_dir, best_adapter_dir)
                    print(f"[Phase 11] NEW BEST Mean R={state['best_r']:.4f} at Step {step}!")

    reward_fn = make_phase11_grpo_reward_fn(out_dir / "rollout_tmp", samples=10, resolution=256)
    cfg = GRPOConfig(
        output_dir=str(out_dir / "checkpoints"),
        per_device_train_batch_size=4,
        gradient_accumulation_steps=1,
        num_generations=4,
        max_completion_length=1280,
        max_steps=args.grpo_steps,
        learning_rate=args.lr,
        warmup_steps=8,
        logging_steps=5,
        save_steps=max(25, args.eval_every),
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(),
        optim="adamw_8bit",
        lr_scheduler_type="cosine",
        temperature=0.80,
        beta=0.04,
        report_to="none",
        remove_unused_columns=False,
        seed=42,
    )
    trainer = GRPOTrainer(
        model=model,
        processing_class=processor,
        reward_funcs=[reward_fn],
        args=cfg,
        train_dataset=dataset,
        callbacks=[PeriodicEvalCallback()],
    )
    trainer.train()

    final_dir = out_dir / "final_step_lora_adapter"
    model.save_pretrained(str(final_dir))
    processor.save_pretrained(str(final_dir))
    del trainer, model, processor
    gc.collect()
    torch.cuda.empty_cache()

    # 4. Final 12-scene eval
    final_summary = evaluate_phase10_benchmark(
        adapter_dir=str(final_dir),
        out_dir=out_dir / f"eval_step_{args.grpo_steps}",
        glbs_cache_dir=glbs_cache,
        max_turns=3,
        turn2_candidates=2,
        samples=24,
        resolution=512,
    )
    if float(final_summary["mean_reward"]) > state["best_r"]:
        state["best_r"] = float(final_summary["mean_reward"])
        if best_adapter_dir.exists():
            shutil.rmtree(best_adapter_dir)
        shutil.copytree(final_dir, best_adapter_dir)
        print(f"[Phase 11] NEW BEST Mean R={state['best_r']:.4f} at Final Step {args.grpo_steps}!")

    progression = {
        "step_0_mean_reward": step0_summary["mean_reward"],
        "final_step_mean_reward": final_summary["mean_reward"],
        "best_mean_reward": state["best_r"],
        "best_adapter": str(best_adapter_dir),
    }
    (out_dir / "phase11_progression.json").write_text(json.dumps(progression, indent=2), encoding="utf-8")
    print(f"\n[Phase 11 Complete] Progression: {json.dumps(progression)}")


if __name__ == "__main__":
    main()
