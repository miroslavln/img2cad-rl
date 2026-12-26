"""Phase 10 Autonomous 12-Scene Evaluator (`Qwen2.5-VL-7B` + Metric 3D Priors + Atomic Scene-Graph Tools + Hunyuan3D-2).

Runs all 12 Nano Banana v2 photorealistic scenes end-to-end:
  1. Hero 2D bbox detection + `u2net` cutouts + PBR-painted `Hunyuan3D-2` `.glb` cache (reused across evals).
  2. `Depth-Anything-V2-Metric` 3D camera, room, window, albedo, and per-object `(x, y)` back-projection priors.
  3. Multi-turn atomic-tool execution (`set_environment`, `generate_3d_asset`, `upsert_object`, `render_and_critique`, `finish_scene`)
     with VRAM-isolated Hunyuan3D-2 CPU offload and 3-panel `[Target | Camera Render | Top-Down Blueprint]` visual refinement.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import time
from typing import Any, Optional

from PIL import Image
import torch

from blender_env.reward import BlenderSceneSpec
from blender_env.scene_graph_tools import (
    AtomicSceneSession,
    Hunyuan3DToolBackend,
    offload_hunyuan_to_cpu,
    parse_atomic_tool_calls,
    run_atomic_agent_episode,
)
from blender_env.vision_priors import MetricDepthPriorExtractor
from run_hunyuan_scene_eval import (
    _detect_hero_objects_vlm,
    _free_gpu,
    _generate_hunyuan3d_glbs,
    calibrate_glb_yaws_with_blender,
)
from run_nano_banana_eval import EVAL_DIR, NANO_BANANA_TASKS, save_contact_sheet


def evaluate_phase10_benchmark(
    adapter_dir: str,
    out_dir: Path,
    glbs_cache_dir: Optional[Path] = None,
    max_turns: int = 3,
    turn2_candidates: int = 2,
    temperature: float = 0.65,
    samples: int = 24,
    resolution: int = 512,
    mock_hunyuan: bool = False,
) -> dict[str, Any]:
    from unsloth import FastVisionModel

    out_dir.mkdir(parents=True, exist_ok=True)
    cache_root = glbs_cache_dir if glbs_cache_dir else (out_dir / "hy3d_cache")
    cache_root.mkdir(parents=True, exist_ok=True)

    # 1. Prepare or load cached hero detections + PBR-painted Hunyuan3D-2 GLBs
    if mock_hunyuan:
        all_dets: dict[str, list[dict[str, Any]]] = {t["scene_id"]: [] for t in NANO_BANANA_TASKS}
    else:
        all_dets = _detect_hero_objects_vlm(NANO_BANANA_TASKS, crops_dir=cache_root / "crops")
        all_dets = _generate_hunyuan3d_glbs(all_dets, glbs_dir=cache_root / "glbs", paint_textures=True, use_mini=False)
        all_dets = calibrate_glb_yaws_with_blender(all_dets, glbs_dir=cache_root / "glbs")

    # 2. Extract Metric 3D Priors (`Depth-Anything-V2-Metric`) for all 12 photos, then unload from VRAM
    prior_extractor = MetricDepthPriorExtractor(mock_mode=mock_hunyuan)
    priors_by_scene: dict[str, dict[str, Any]] = {}
    for task in NANO_BANANA_TASKS:
        sid = task["scene_id"]
        im = Image.open(EVAL_DIR / task["image"]).convert("RGB")
        priors_by_scene[sid] = prior_extractor.analyze_photo(
            im,
            detections=all_dets.get(sid, []),
            prompt_hint=task["prompt"],
        )
    prior_extractor.offload()
    _free_gpu()

    # 3. Load Phase 10 7B Atomic-Tool VLM
    print(f"[Phase 10 Eval] Loading 7B Atomic-Tool VLM from {adapter_dir} ...")
    model, processor = FastVisionModel.from_pretrained(model_name=adapter_dir, load_in_4bit=True)
    FastVisionModel.for_inference(model)
    if hasattr(processor, "image_processor") and hasattr(processor.image_processor, "size"):
        processor.image_processor.size["shortest_edge"] = 256 * 256
        processor.image_processor.size["longest_edge"] = 384 * 384
    device = next(model.parameters()).device

    def _gen_raw(messages: list[dict[str, Any]], images: list[Image.Image], temp: float) -> str:
        prompt_str = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[prompt_str], images=images, return_tensors="pt")
        inputs = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inputs.items()}
        kwargs: dict[str, Any] = {"max_new_tokens": 1408}
        if temp > 0.0:
            kwargs.update({"do_sample": True, "temperature": temp, "top_p": 0.92})
        else:
            kwargs["do_sample"] = False
        with torch.inference_mode():
            out_ids = model.generate(**inputs, **kwargs)
        return processor.decode(out_ids[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)

    hunyuan_backend = Hunyuan3DToolBackend(cache_dir=cache_root, mock_mode=mock_hunyuan)

    t_start = time.perf_counter()
    sheet_rows: list[tuple[str, str, Path, Optional[Path]]] = []
    report_items: list[dict[str, Any]] = []
    all_traces: dict[str, Any] = {}

    for task in NANO_BANANA_TASKS:
        sid = task["scene_id"]
        img_p = EVAL_DIR / task["image"]
        tgt_im = Image.open(img_p).convert("RGB")
        spec = BlenderSceneSpec(
            prompt=task["prompt"],
            min_objects=task["min_objects"],
            min_materials=task["min_materials"],
            required_keywords=tuple(task["required_keywords"]),
            target_image=tgt_im,
        )
        glbs = [o for o in all_dets.get(sid, []) if o.get("glb_path") and Path(o["glb_path"]).exists()]
        prior = priors_by_scene[sid]

        session = AtomicSceneSession(
            scene_id=sid,
            target_image=tgt_im,
            spec=spec,
            out_dir=out_dir,
            hunyuan_backend=hunyuan_backend,
            preloaded_glbs=glbs,
            render_samples=max(12, samples // 2),
            render_resolution=384,
            use_image_embed=True,
            use_dinov2=True,
        )

        # Best-of-K wrapper on refinement turns (Turns 2..K) so surgical edits explore K candidates safely
        def _turn_generator(messages: list[dict[str, Any]], images: list[Image.Image], turn: int) -> str:
            if turn == 1 or turn2_candidates <= 1:
                return _gen_raw(messages, images, temp=0.0 if turn == 1 else temperature)
            # Sample K refinement tool sequences and pick the one with valid atomic edits (or best preview)
            best_txt = ""
            best_probe = -1.0
            snap_env = copy.deepcopy(session.graph.env)
            snap_objs = copy.deepcopy(session.graph.objects)
            for ci in range(turn2_candidates):
                cand_txt = _gen_raw(messages, images, temp=temperature)
                calls = parse_atomic_tool_calls(cand_txt)
                if not calls:
                    continue
                if any(c["name"] == "finish_scene" for c in calls) and session.episode.best_score >= 0.28:
                    return cand_txt
                # Probe candidate edits on a cloned graph
                session.graph.env = copy.deepcopy(snap_env)
                session.graph.objects = copy.deepcopy(snap_objs)
                mutated = False
                for c in calls:
                    if c["name"] == "set_environment":
                        session.graph.apply_set_environment(c["arguments"])
                        mutated = True
                    elif c["name"] == "upsert_object":
                        session.graph.apply_upsert_object(c["arguments"])
                        mutated = True
                    elif c["name"] == "place_array":
                        session.graph.apply_place_array(c["arguments"])
                        mutated = True
                    elif c["name"] == "scatter_foliage":
                        session.graph.apply_scatter_foliage(c["arguments"])
                        mutated = True
                    elif c["name"] == "remove_object":
                        session.graph.apply_remove_object(str(c["arguments"].get("name", "")))
                        mutated = True
                if not mutated:
                    if not best_txt:
                        best_txt = cand_txt
                    continue
                offload_hunyuan_to_cpu(hunyuan_backend)
                probe_png = out_dir / f"{sid}_probe_t{turn}_c{ci}.png"
                probe_depth = out_dir / f"{sid}_probe_t{turn}_c{ci}_depth.png"
                from blender_env.headless_blender import execute_headless_blender
                from blender_env.reward import evaluate_blender_scene_result

                pres = execute_headless_blender(
                    session.graph.compile_to_python(),
                    render_out_path=probe_png,
                    depth_render_out_path=probe_depth,
                    samples=10,
                    resolution=320,
                    auto_light=False,
                    timeout_s=60.0,
                )
                prb = evaluate_blender_scene_result(pres, spec=spec, use_image_embed=True, use_dinov2=True)
                if prb.total > best_probe:
                    best_probe = prb.total
                    best_txt = cand_txt
            # Restore graph before `run_atomic_agent_episode` applies the winning candidate cleanly
            session.graph.env = snap_env
            session.graph.objects = snap_objs
            return best_txt or _gen_raw(messages, images, temp=temperature)

        print(f"\n=== [Phase 10 Atomic Agent] {sid} ({len(glbs)} GLBs + Metric 3D Prior) ===")
        ep = run_atomic_agent_episode(
            generate_fn=_turn_generator,
            session=session,
            instruction=task["prompt"],
            geometry_prior=prior,
            max_turns=max_turns,
            final_samples=samples,
            final_resolution=resolution,
        )
        rb = ep.best_reward
        ok = bool(ep.best_result and ep.best_result.ok)
        tot = rb.total if rb else 0.0
        phys = rb.r_physics if rb else 0.0
        cam = rb.r_camera_light if rb else 0.0
        vis = rb.r_visual if rb else 0.0
        delta = round(tot - ep.turn1_score, 4)
        print(
            f"  [Result] ok={ok} | T1={ep.turn1_score:.4f} -> Best(T{ep.best_turn})={tot:.4f} (Δ={delta:+.4f}) "
            f"| phys={phys:.2f} cam={cam:.2f} vis={vis:.3f} | tools={len(ep.tool_calls)}"
        )

        sub = f"R={tot:.3f} (T1:{ep.turn1_score:.2f}->T{ep.best_turn}) | phys={phys:.2f} vis={vis:.2f}"
        sheet_rows.append((sid, sub, img_p, ep.best_render_path))
        all_traces[sid] = ep.tool_calls
        report_items.append(
            {
                "scene_id": sid,
                "split": task.get("split", "in_domain"),
                "ok": ok,
                "num_hunyuan_glbs": len(glbs),
                "num_turns": ep.num_turns,
                "best_turn": ep.best_turn,
                "turn1_reward": round(ep.turn1_score, 4),
                "refinement_delta": delta,
                "num_tool_calls": len(ep.tool_calls),
                "render_image": str(ep.best_render_path) if ep.best_render_path else None,
                "reward": rb.to_dict() if rb else {"total": 0.0},
            }
        )

    offload_hunyuan_to_cpu(hunyuan_backend)
    del model, processor
    _free_gpu()

    sheet_path = out_dir / "phase10_contact_sheet.png"
    save_contact_sheet(sheet_rows, sheet_path)
    (out_dir / "phase10_tool_traces.json").write_text(json.dumps(all_traces, indent=2), encoding="utf-8")

    in_items = [x for x in report_items if x["split"] == "in_domain"]
    ood_items = [x for x in report_items if x["split"] == "out_of_domain"]
    summary = {
        "adapter": adapter_dir,
        "total_runtime_s": round(time.perf_counter() - t_start, 2),
        "num_scenes": len(report_items),
        "mean_reward": round(sum(x["reward"]["total"] for x in report_items) / len(report_items), 4),
        "mean_turn1_reward": round(sum(x["turn1_reward"] for x in report_items) / len(report_items), 4),
        "mean_refinement_delta": round(sum(x["refinement_delta"] for x in report_items) / len(report_items), 4),
        "in_domain_mean_reward": round(sum(x["reward"]["total"] for x in in_items) / len(in_items), 4),
        "out_of_domain_mean_reward": round(sum(x["reward"]["total"] for x in ood_items) / len(ood_items), 4),
        "compile_rate": round(sum(1.0 for x in report_items if x["ok"]) / len(report_items), 4),
        "zero_collision_scenes": sum(1 for x in report_items if x["ok"] and x["reward"].get("collision_pairs", 1) == 0),
        "contact_sheet": str(sheet_path),
        "items": report_items,
    }
    (out_dir / "phase10_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"\n[Phase 10 Summary] Mean R={summary['mean_reward']:.4f} "
        f"(T1={summary['mean_turn1_reward']:.4f}, Δ={summary['mean_refinement_delta']:+.4f}) | "
        f"In-Dom 4: {summary['in_domain_mean_reward']:.4f} | OOD 8: {summary['out_of_domain_mean_reward']:.4f} | "
        f"Compile: {summary['compile_rate']:.0%} | Zero-Collision: {summary['zero_collision_scenes']}/12"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 10 12-Scene Atomic-Tool + Metric 3D Prior Evaluator")
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--out-dir", default="outputs/phase10_eval")
    parser.add_argument("--glbs-cache-dir", default=None)
    parser.add_argument("--max-turns", type=int, default=3)
    parser.add_argument("--candidates", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=0.65)
    parser.add_argument("--samples", type=int, default=24)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--mock-hunyuan", action="store_true")
    args = parser.parse_args()

    evaluate_phase10_benchmark(
        adapter_dir=args.adapter,
        out_dir=Path(args.out_dir),
        glbs_cache_dir=Path(args.glbs_cache_dir) if args.glbs_cache_dir else None,
        max_turns=args.max_turns,
        turn2_candidates=args.candidates,
        temperature=args.temperature,
        samples=args.samples,
        resolution=args.resolution,
        mock_hunyuan=args.mock_hunyuan,
    )


if __name__ == "__main__":
    main()
