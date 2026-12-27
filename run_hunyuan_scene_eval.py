"""Phase 7 Proof-of-Concept: Real Hunyuan3D-2 Crop-to-3D + Sunlit Windows/Drapes + VLM Scene Assembly.

3-Stage VRAM-isolated pipeline for all 12 Nano Banana v2 evaluation photos:
  Stage 1 (Qwen2.5-VL-7B): Detect 2-4 hero furniture/prop objects (`bbox_2d` in 0..1000) + crop + `rembg` RGBA cutout.
  Stage 2 (Hunyuan3D-2):   Generate real textured `.glb` 3D meshes from every cutout (shape + PBR texture paint, cached on SSD).
  Stage 3 (Phase 6 VLM):   Assemble the complete Blender 4.2 AgX Cycles scene using the exact Hunyuan3D-2 `.glb` paths
                           (`sl.place_glb(...)`) + sunlit windows/drapes (`sl.add_room(..., curtains=True, window_style=...)`),
                           with 3-turn crash-recovery & visual-diff refinement (`temperature=0.80`), then render at 512px!
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import re
import time
from typing import Any, Optional

from PIL import Image
import torch

from blender_env.dataset import BLENDER_SYSTEM_PROMPT
from blender_env.headless_blender import execute_headless_blender
from blender_env.refiner import build_critique_prompt, make_side_by_side_image
from blender_env.reward import BlenderSceneSpec, _extract_python_code, evaluate_blender_scene_result
from run_nano_banana_eval import EVAL_DIR, NANO_BANANA_TASKS, save_contact_sheet

_JSON_ARRAY_RE = re.compile(r"\[.*\]", re.DOTALL)


def _free_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _detect_hero_objects_vlm(
    tasks: list[dict[str, Any]],
    crops_dir: Path,
    model_id: str = "unsloth/Qwen2.5-VL-7B-Instruct-bnb-4bit",
) -> dict[str, list[dict[str, Any]]]:
    """Stage 1: Use Qwen2.5-VL to detect 2-4 hero furniture/prop bounding boxes per photo and save RGBA cutouts."""
    from unsloth import FastVisionModel

    crops_dir.mkdir(parents=True, exist_ok=True)
    cache_json = crops_dir / "_detections.json"
    if cache_json.exists():
        print(f"[Stage 1] Loaded cached detections from {cache_json}")
        return json.loads(cache_json.read_text(encoding="utf-8"))

    rembg_session = None
    rembg_remove = None
    try:
        from rembg import new_session, remove as _rm

        rembg_session = new_session("u2net")
        rembg_remove = _rm
    except Exception:
        print("[Stage 1] Warning: `rembg` not installed; saving RGB crops directly.")

    print(f"[Stage 1] Loading {model_id} for hero object 2D bounding-box detection ...")
    model, processor = FastVisionModel.from_pretrained(model_name=model_id, load_in_4bit=True)
    FastVisionModel.for_inference(model)
    device = next(model.parameters()).device

    det_prompt = (
        "Identify up to 8 individual freestanding furniture, cabinet, island, stool, chair, table, bed, sculpture, "
        "plinth, lamp, or potted plant objects in this photo. "
        "IMPORTANT: Detect each chair/stool/plant individually (do NOT group multiple stools into one box), and "
        "do NOT include floors, walls, ceilings, windows, or hollow architectural arches/columns/doors. "
        "Return ONLY a JSON array where each item has:\n"
        '  {"label": "short_snake_case_name", "bbox_2d": [x1, y1, x2, y2], "est_height_m": 0.85}\n'
        "where bbox_2d coordinates are integers in [0, 1000] (x1,y1=top-left, x2,y2=bottom-right)."
    )

    all_dets: dict[str, list[dict[str, Any]]] = {}
    for task in tasks:
        sid = task["scene_id"]
        img_path = EVAL_DIR / task["image"]
        im = Image.open(img_path).convert("RGB")
        w, h = im.size

        msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": f"Scene description: {task['prompt']}\n\n{det_prompt}"},
                ],
            }
        ]
        prompt_str = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[prompt_str], images=[im], return_tensors="pt")
        inputs = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inputs.items()}
        with torch.inference_mode():
            out_ids = model.generate(**inputs, max_new_tokens=640, do_sample=False)
        raw = processor.decode(out_ids[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)

        parsed: list[dict[str, Any]] = []
        m = _JSON_ARRAY_RE.search(raw)
        if m:
            try:
                parsed = json.loads(m.group(0))
            except Exception:
                parsed = []
        if not parsed:
            # Fallback 1: extract individual JSON objects with bbox_2d even if array brackets were malformed
            for om in re.finditer(r"\{[^{}]*\"bbox_2d\"[^{}]*\}", raw):
                try:
                    parsed.append(json.loads(om.group(0)))
                except Exception:
                    pass
        if not parsed:
            # Fallback 2: tolerant regex for misplaced closing bracket e.g. "bbox_2d": [546, 437, 644, 697, "est_height_m": 0.85]
            for rm in re.finditer(
                r'"label"\s*:\s*"([^"]+)"[^{}]*"bbox_2d"\s*:\s*\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)',
                raw,
            ):
                parsed.append(
                    {
                        "label": rm.group(1),
                        "bbox_2d": [int(rm.group(2)), int(rm.group(3)), int(rm.group(4)), int(rm.group(5))],
                        "est_height_m": 0.85,
                    }
                )
        if not parsed:
            print(f"    [Detect retry] {sid} raw={raw[:160]!r}")
            with torch.inference_mode():
                out_ids = model.generate(**inputs, max_new_tokens=384, do_sample=True, temperature=0.4)
            raw2 = processor.decode(out_ids[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
            m2 = _JSON_ARRAY_RE.search(raw2)
            if m2:
                try:
                    parsed = json.loads(m2.group(0))
                except Exception:
                    parsed = []
            if not parsed:
                for rm in re.finditer(
                    r'"label"\s*:\s*"([^"]+)"[^{}]*"bbox_2d"\s*:\s*\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)',
                    raw2,
                ):
                    parsed.append(
                        {
                            "label": rm.group(1),
                            "bbox_2d": [int(rm.group(2)), int(rm.group(3)), int(rm.group(4)), int(rm.group(5))],
                            "est_height_m": 0.85,
                        }
                    )

        _HOLLOW_ARCH_TOKENS = ("arch", "lintel", "colonnade", "pillar", "column", "wall", "window", "ceiling", "floor", "shoji", "door", "pendant")
        scene_objs: list[dict[str, Any]] = []
        for idx, item in enumerate(parsed[:8]):
            raw_lbl = str(item.get("label", f"obj_{idx}")).lower()
            if any(ht in raw_lbl for ht in _HOLLOW_ARCH_TOKENS):
                continue
            bbox = item.get("bbox_2d")
            if not isinstance(bbox, list) or len(bbox) != 4:
                continue
            x1, y1, x2, y2 = [float(v) for v in bbox]
            # Convert 0..1000 -> pixel coords with 6% padding
            px1 = max(0, int((x1 / 1000.0 - 0.03) * w))
            py1 = max(0, int((y1 / 1000.0 - 0.03) * h))
            px2 = min(w, int((x2 / 1000.0 + 0.03) * w))
            py2 = min(h, int((y2 / 1000.0 + 0.03) * h))
            if (px2 - px1) < 32 or (py2 - py1) < 32:
                continue
            crop = im.crop((px1, py1, px2, py2))
            if rembg_remove is not None:
                try:
                    crop = rembg_remove(crop, session=rembg_session).convert("RGBA")
                except Exception:
                    crop = crop.convert("RGBA")
            label = re.sub(r"[^a-zA-Z0-9_]+", "_", str(item.get("label", f"obj_{idx}"))).strip("_") or f"obj_{idx}"
            crop_p = crops_dir / f"{sid}_{idx}_{label}.png"
            crop.save(crop_p)
            scene_objs.append(
                {
                    "label": label,
                    "bbox_2d": [int(x1), int(y1), int(x2), int(y2)],
                    "est_height_m": round(float(item.get("est_height_m", 0.85)), 2),
                    "crop_path": str(crop_p),
                }
            )
        print(f"  [Detect] {sid:<26} -> {len(scene_objs)} hero crops: {[o['label'] for o in scene_objs]}")
        all_dets[sid] = scene_objs

    cache_json.write_text(json.dumps(all_dets, indent=2), encoding="utf-8")
    del model, processor
    _free_gpu()
    return all_dets


def _generate_hunyuan3d_glbs(
    all_dets: dict[str, list[dict[str, Any]]],
    glbs_dir: Path,
    paint_textures: bool = True,
    use_mini: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    """Stage 2: Run real Hunyuan3D-2 shape (+ optional PBR texture paint) on every hero crop and save `.glb`s."""
    glbs_dir.mkdir(parents=True, exist_ok=True)
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

    print(f"[Stage 2] Loading Hunyuan3D-2 shape pipeline (use_mini={use_mini}) ...")
    shape_pipe = None
    candidates_order = (
        (("tencent/Hunyuan3D-2mini", "hunyuan3d-dit-v2-mini-turbo"), ("tencent/Hunyuan3D-2", "hunyuan3d-dit-v2-0"))
        if use_mini
        else (("tencent/Hunyuan3D-2", "hunyuan3d-dit-v2-0"), ("tencent/Hunyuan3D-2mini", "hunyuan3d-dit-v2-mini-turbo"))
    )
    for model_id, sub in candidates_order:
        try:
            shape_pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(model_id, subfolder=sub)
            print(f"[Stage 2] Loaded shape pipeline: {model_id} ({sub})")
            break
        except Exception as exc:
            print(f"[Stage 2] Fallback from {model_id}/{sub}: {exc}")
    if shape_pipe is None:
        shape_pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained("tencent/Hunyuan3D-2")

    paint_pipe = None
    if paint_textures:
        try:
            from hy3dgen.texgen import Hunyuan3DPaintPipeline

            paint_pipe = Hunyuan3DPaintPipeline.from_pretrained("tencent/Hunyuan3D-2")
            print("[Stage 2] Loaded Hunyuan3DPaintPipeline (PBR texture painting enabled!)")
        except Exception as exc:
            print(f"[Stage 2] Paint pipeline unavailable ({exc}); exporting untextured high-detail meshes.")

    total_ok = 0
    for sid, objs in all_dets.items():
        for idx, obj in enumerate(objs):
            glb_path = glbs_dir / f"{sid}_{idx}_{obj['label']}.glb"
            if glb_path.exists() and glb_path.stat().st_size > 1024:
                obj["glb_path"] = str(glb_path)
                total_ok += 1
                continue
            crop_p = Path(obj["crop_path"])
            if not crop_p.exists():
                continue
            t0 = time.perf_counter()
            try:
                cond_im = Image.open(crop_p).convert("RGBA")
                mesh = shape_pipe(image=cond_im, num_inference_steps=20)[0]
                # Decimate raw ~500k marching-cubes mesh to 20k faces so xatlas UV unwrap + PBR paint runs in ~15s instead of 15+ min!
                try:
                    from hy3dgen.shapegen import DegenerateFaceRemover, FaceReducer, FloaterRemover

                    mesh = FloaterRemover()(mesh)
                    mesh = DegenerateFaceRemover()(mesh)
                    mesh = FaceReducer()(mesh, max_facenum=20000)
                except Exception:
                    pass
                if paint_pipe is not None:
                    try:
                        mesh = paint_pipe(mesh, image=cond_im.convert("RGB"))
                        painted_tag = "PAINTED"
                    except Exception as pexc:
                        painted_tag = f"UNPAINTED({str(pexc)[:40]})"
                        print(f"    [Paint warn] {sid}/{obj['label']}: {pexc}")
                else:
                    painted_tag = "SHAPE_ONLY"
                # Fix trimesh default metallicFactor=1.0 / roughnessFactor=1.0 before glTF export
                try:
                    if hasattr(mesh, "visual") and hasattr(mesh.visual, "material") and mesh.visual.material is not None:
                        mat_v = mesh.visual.material
                        if hasattr(mat_v, "to_pbr"):
                            mat_v = mat_v.to_pbr()
                            mesh.visual.material = mat_v
                        is_met = any(k in obj["label"].lower() for k in ("brass", "gold", "bronze", "chrome", "silver", "steel"))
                        if hasattr(mat_v, "metallicFactor"):
                            mat_v.metallicFactor = 0.85 if is_met else 0.04
                        if hasattr(mat_v, "roughnessFactor"):
                            mat_v.roughnessFactor = 0.24 if is_met else 0.52
                except Exception:
                    pass
                mesh.export(str(glb_path))
                obj["glb_path"] = str(glb_path)
                total_ok += 1
                print(f"  [Hunyuan3D-2 {painted_tag}] {sid}/{obj['label']:<20} -> {glb_path.name} ({glb_path.stat().st_size//1024} KB, {time.perf_counter()-t0:.1f}s)")
            except Exception as exc:
                print(f"  [Hunyuan3D-2 FAIL] {sid}/{obj['label']}: {exc}")

    print(f"[Stage 2] Generated {total_ok} textured Hunyuan3D-2 `.glb` hero assets.")
    del shape_pipe, paint_pipe
    _free_gpu()
    return all_dets


def calibrate_glb_yaws_with_blender(
    all_dets: dict[str, list[dict[str, Any]]],
    glbs_dir: Path,
    use_cpu: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    """Render 4 cardinal yaws (0, 90, 180, 270 deg) for every generated `.glb` in one fast headless Blender batch
    and pick the world yaw matching the original RGBA photo cutout (`best_yaw_deg`).
    """
    import subprocess
    import tempfile
    import numpy as np
    from blender_env.headless_blender import find_blender_binary

    # `_v2`: files from before the quaternion fix stored 0 deg for every asset, so they must not be reused.
    cache_file = glbs_dir / "_yaw_calibration_v2.json"
    saved_yaws: dict[str, float] = {}
    if cache_file.exists():
        try:
            saved_yaws = json.loads(cache_file.read_text(encoding="utf-8"))
        except Exception:
            saved_yaws = {}

    pending: list[tuple[str, str, dict[str, Any]]] = []
    for sid, objs in all_dets.items():
        for obj in objs:
            gp = obj.get("glb_path")
            cp = obj.get("crop_path")
            if not gp or not cp or not Path(gp).exists() or not Path(cp).exists():
                continue
            key = Path(gp).name
            if key in saved_yaws:
                obj["best_yaw_deg"] = float(saved_yaws[key])
            else:
                pending.append((key, gp, obj))

    if not pending:
        return all_dets

    print(f"[Phase 12 Yaw Calibration] Auto-aligning 4 cardinal yaws (0/90/180/270°) for {len(pending)} Hunyuan3D-2 GLBs ...")
    repo_root = str(Path(__file__).resolve().parent)
    blender_bin = find_blender_binary()

    with tempfile.TemporaryDirectory(prefix="hy3d_yaw_") as td:
        tdp = Path(td)
        manifest_p = tdp / "jobs.json"
        jobs = [{"key": k, "glb_path": gp, "out_prefix": str(tdp / k)} for k, gp, _ in pending]
        manifest_p.write_text(json.dumps(jobs), encoding="utf-8")

        blender_env_dir = str(Path(repo_root) / "blender_env")
        b_script = tdp / "render_yaws.py"
        b_script.write_text(
            f"""import json, math, sys
from pathlib import Path
import bpy
sys.path.insert(0, {blender_env_dir!r})
import scene_lib as sl

jobs = json.loads(Path({str(manifest_p)!r}).read_text(encoding="utf-8"))
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.samples = 2
scene.cycles.use_denoising = False
if {bool(use_cpu)!r}:
    scene.cycles.device = "CPU"
else:
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for btype in ("CUDA", "OPTIX"):
            prefs.compute_device_type = btype
            prefs.get_devices()
            if any(d.type == btype for d in prefs.devices):
                for d in prefs.devices:
                    d.use = (d.type == btype)
                scene.cycles.device = "GPU"
                break
    except Exception:
        pass
scene.render.resolution_x = 128
scene.render.resolution_y = 128
scene.render.film_transparent = True
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGBA"

for o in list(bpy.data.objects):
    bpy.data.objects.remove(o, do_unlink=True)
sl.set_hdri("studio_small_09", strength=1.15, sun_energy=2.5)
sl.set_camera(location=(0.0, -2.35, 1.05), target=(0.0, 0.0, 0.48), lens=42)

for idx, job in enumerate(jobs):
    try:
        for o in list(bpy.data.objects):
            if o.type == "MESH":
                bpy.data.objects.remove(o, do_unlink=True)
        obj = sl.place_glb(job["glb_path"], name=f"Calib_{{idx}}", xy=(0.0, 0.0), z_base=0.0, target_height=1.0, rot_z_deg=0.0)
        if obj is None:
            continue
        for yaw in (0, 90, 180, 270):
            sl._set_yaw_deg(obj, yaw)
            b = sl.bounds(obj)
            obj.location = (
                obj.location.x - 0.5 * (b["min_x"] + b["max_x"]),
                obj.location.y - 0.5 * (b["min_y"] + b["max_y"]),
                obj.location.z - b["min_z"],
            )
            bpy.context.view_layer.update()
            scene.render.filepath = f"{{job['out_prefix']}}_{{yaw}}.png"
            bpy.ops.render.render(write_still=True)
    except Exception as exc:
        print(f"CALIB_ERR {{job['key']}}: {{exc}}")
""",
            encoding="utf-8",
        )
        try:
            proc_res = subprocess.run(
                [blender_bin, "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(b_script)],
                capture_output=True,
                text=True,
                timeout=600.0,
                check=False,
            )
            if proc_res.returncode != 0:
                print(f"  [Yaw Align Blender Warn] rc={proc_res.returncode}: {proc_res.stderr[-300:]}")
        except Exception as exc:
            print(f"  [Yaw Align Subprocess Warn] {exc}")

        def _norm_crop_rgba(im_rgba: Image.Image, size: int = 128) -> tuple[np.ndarray, np.ndarray]:
            arr = np.asarray(im_rgba.convert("RGBA"), dtype=np.float32) / 255.0
            alpha = arr[..., 3]
            ys, xs = np.where(alpha > 0.12)
            if len(xs) >= 16 and len(ys) >= 16:
                arr = arr[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
            pil_c = Image.fromarray((np.clip(arr, 0.0, 1.0) * 255).astype(np.uint8)).resize(
                (size, size), Image.Resampling.BILINEAR
            )
            c = np.asarray(pil_c, dtype=np.float32) / 255.0
            return c[..., :3], (c[..., 3] > 0.15).astype(np.float32)

        for key, gp, obj in pending:
            ref_rgb, ref_m = _norm_crop_rgba(Image.open(obj["crop_path"]))
            best_yaw = 0.0
            best_score = -1e9
            for yaw in (0, 90, 180, 270):
                rp = tdp / f"{key}_{yaw}.png"
                if not rp.exists():
                    continue
                cand_rgb, cand_m = _norm_crop_rgba(Image.open(rp))
                inter = float(np.sum((ref_m > 0.5) & (cand_m > 0.5)))
                union = float(np.sum((ref_m > 0.5) | (cand_m > 0.5))) + 1e-5
                sil_iou = inter / union
                overlap_m = ((ref_m > 0.5) & (cand_m > 0.5))
                if np.any(overlap_m):
                    rgb_sim = 1.0 - float(np.mean(np.abs(ref_rgb[overlap_m] - cand_rgb[overlap_m])))
                else:
                    rgb_sim = 0.0
                score = 0.55 * sil_iou + 0.45 * rgb_sim
                if score > best_score:
                    best_score = score
                    best_yaw = float(yaw)
            if best_score == -1e9:
                # Leave yaw unset and uncached so a failed render is never mistaken for a measured 0 deg.
                print(f"  [Yaw Align FAIL] {key}: no calibration renders found")
                continue
            obj["best_yaw_deg"] = best_yaw
            saved_yaws[key] = best_yaw
            print(f"  [Yaw Align] {key:<44} -> best_yaw={int(best_yaw):3d}° (match={best_score:.3f})")

    cache_file.write_text(json.dumps(saved_yaws, indent=2), encoding="utf-8")
    return all_dets


def _assemble_and_refine_scenes(
    tasks: list[dict[str, Any]],
    all_dets: dict[str, list[dict[str, Any]]],
    adapter_dir: str,
    out_dir: Path,
    turns: int = 3,
    candidates: int = 2,
    temperature: float = 0.80,
    samples: int = 24,
    resolution: int = 512,
) -> dict[str, Any]:
    """Stage 3: Use Phase 6 VLM to assemble every scene with Hunyuan3D-2 `.glb` assets + sunlit windows/drapes + refinement."""
    from unsloth import FastVisionModel

    print(f"[Stage 3] Loading VLM adapter {adapter_dir} for Hunyuan3D-2 scene assembly ...")
    model, processor = FastVisionModel.from_pretrained(model_name=adapter_dir, load_in_4bit=True)
    FastVisionModel.for_inference(model)
    if hasattr(processor, "image_processor") and hasattr(processor.image_processor, "size"):
        processor.image_processor.size["shortest_edge"] = 256 * 256
        processor.image_processor.size["longest_edge"] = 384 * 384
    device = next(model.parameters()).device

    def _gen(messages: list[dict[str, Any]], images: list[Image.Image], temp: float = 0.0) -> str:
        prompt_str = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[prompt_str], images=images, return_tensors="pt")
        inputs = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inputs.items()}
        kwargs: dict[str, Any] = {"max_new_tokens": 1024}
        if temp > 0.0:
            kwargs.update({"do_sample": True, "temperature": temp, "top_p": 0.92})
        else:
            kwargs["do_sample"] = False
        with torch.inference_mode():
            out_ids = model.generate(**inputs, **kwargs)
        return processor.decode(out_ids[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)

    sheet_rows: list[tuple[str, str, Path, Optional[Path]]] = []
    report_items: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    for task in tasks:
        sid = task["scene_id"]
        tgt_p = EVAL_DIR / task["image"]
        tgt_im = Image.open(tgt_p).convert("RGB")
        spec = BlenderSceneSpec(
            prompt=task["prompt"],
            min_objects=task["min_objects"],
            min_materials=task["min_materials"],
            required_keywords=tuple(task["required_keywords"]),
            target_image=tgt_im,
        )

        glbs = [o for o in all_dets.get(sid, []) if o.get("glb_path") and Path(o["glb_path"]).exists()]
        if glbs:
            glb_lines = "\n".join(
                f'  - {o["label"]}: `sl.place_glb("{o["glb_path"]}", name="{o["label"].title()}", xy=(x, y), z_base=0.0, target_height={o["est_height_m"]}, rot_z_deg=0)` (bbox_2d={o["bbox_2d"]})'
                for o in glbs
            )
            glb_block = (
                "\n\nPre-generated Hunyuan3D-2 hero `.glb` meshes cropped directly from the target photo "
                "(USE THESE via `sl.place_glb(...)` instead of generic Poly Haven furniture!):\n"
                + glb_lines
            )
        else:
            glb_block = (
                "\n\nNo custom `.glb` files were generated for this scene. "
                "Use `sl.place_asset(...)` with verified Poly Haven models and `scene_lib` helpers ONLY (do NOT call `sl.place_glb`)."
            )

        arch_hint = (
            "\nArchitectural tips: For indoor rooms with windows, use `sl.add_room(..., window_side='left' or 'right', "
            "curtains=True if drapes are visible, window_style='factory' for steel grid windows)` so sunlit windows and drapes match the photo."
        )

        best_score = -1.0
        best_code = ""
        best_res = None
        best_rb = None
        best_png: Optional[Path] = None
        best_render_img: Optional[Image.Image] = None
        turn1_score = 0.0
        best_turn = 1

        print(f"\n=== Assembling {sid} ({len(glbs)} Hunyuan3D-2 GLBs) ===")
        for turn_idx in range(1, turns + 1):
            if turn_idx == 1 or best_res is None or best_rb is None:
                user_text = (
                    f"Instruction: {task['prompt']}{glb_block}{arch_hint}\n\n"
                    "Reconstruct the 3D Blender scene shown in the target image using `scene_lib` (`import scene_lib as sl`). "
                    "Place the pre-generated Hunyuan3D-2 `.glb` hero assets accurately with zero collisions, matching camera, room walls/floor, sunlit windows/drapes, and lighting. "
                    "Output ONLY one executable ```python ... ``` block."
                )
                msgs = [
                    {"role": "system", "content": [{"type": "text", "text": BLENDER_SYSTEM_PROMPT}]},
                    {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user_text}]},
                ]
                imgs = [tgt_im]
                k_cands = 1
                temp = 0.0
            else:
                critique = build_critique_prompt(
                    task["prompt"] + glb_block,
                    best_code,
                    best_res,
                    best_rb,
                    target_img=tgt_im,
                    prev_render_img=best_render_img,
                )
                comp_img = make_side_by_side_image(tgt_im, best_render_img) if best_render_img is not None else tgt_im
                msgs = [
                    {"role": "system", "content": [{"type": "text", "text": BLENDER_SYSTEM_PROMPT}]},
                    {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": critique}]},
                ]
                imgs = [comp_img]
                k_cands = max(1, candidates)
                temp = temperature

            for ci in range(k_cands):
                raw = _gen(msgs, imgs, temp=temp)
                code = _extract_python_code(raw)
                cand_png = out_dir / f"{sid}_t{turn_idx}_c{ci}.png"
                cand_depth_png = out_dir / f"{sid}_t{turn_idx}_c{ci}_depth.png"
                res = execute_headless_blender(
                    code,
                    render_out_path=cand_png,
                    depth_render_out_path=cand_depth_png,
                    samples=samples if turn_idx == turns else max(12, samples // 2),
                    resolution=resolution if turn_idx == turns else 384,
                    auto_light=False,
                    timeout_s=90.0,
                )
                rb = evaluate_blender_scene_result(res, spec=spec, use_image_embed=True, use_dinov2=True)
                print(
                    f"  T{turn_idx}.c{ci}: ok={res.ok} | R={rb.total:.4f} "
                    f"(phys={rb.r_physics:.2f} cam={rb.r_camera_light:.2f} vis={rb.r_visual:.3f})"
                    + (f" ERR={res.error[:70]}" if not res.ok and res.error else "")
                )
                if turn_idx == 1 and ci == 0:
                    turn1_score = rb.total
                if rb.total > best_score or best_res is None:
                    best_score = rb.total
                    best_turn = turn_idx
                    best_code = code
                    best_res = res
                    best_rb = rb
                    best_png = cand_png if res.ok and cand_png.exists() else None
                    best_render_img = Image.open(cand_png).convert("RGB") if best_png else None

        # Final 512px render of the best turn if it was rendered at 384px
        final_png = out_dir / f"{sid}_final_512.png"
        final_depth_png = out_dir / f"{sid}_final_512_depth.png"
        (out_dir / f"{sid}_best.py").write_text(best_code, encoding="utf-8")
        if best_res is not None and best_res.ok:
            fres = execute_headless_blender(
                best_code,
                render_out_path=final_png,
                depth_render_out_path=final_depth_png,
                samples=samples,
                resolution=resolution,
                auto_light=False,
                timeout_s=90.0,
            )
            if fres.ok and final_png.exists():
                best_res = fres
                best_rb = evaluate_blender_scene_result(fres, spec=spec, use_image_embed=True, use_dinov2=True)
                best_png = final_png

        assert best_res is not None and best_rb is not None
        sub = f"R={best_rb.total:.3f} | phys={best_rb.r_physics:.2f} cam={best_rb.r_camera_light:.2f} vis={best_rb.r_visual:.2f}"
        sheet_rows.append((sid, sub, tgt_p, best_png))
        report_items.append(
            {
                "scene_id": sid,
                "split": task.get("split", "in_domain"),
                "num_hunyuan_glbs": len(glbs),
                "ok": best_res.ok,
                "error": best_res.error,
                "turn1_reward": round(turn1_score, 4),
                "best_turn": best_turn,
                "refinement_delta": round(best_rb.total - turn1_score, 4),
                "render_image": str(best_png) if best_png else None,
                "reward": best_rb.to_dict(),
            }
        )

    sheet_path = out_dir / "hunyuan3d_contact_sheet.png"
    save_contact_sheet(sheet_rows, sheet_path)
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
        "contact_sheet": str(sheet_path),
        "items": report_items,
    }
    (out_dir / "hunyuan3d_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"\n[Hunyuan3D-2 Summary] Mean R={summary['mean_reward']:.4f} "
        f"(In-Domain 4: {summary['in_domain_mean_reward']:.4f} | OOD 8: {summary['out_of_domain_mean_reward']:.4f}) | "
        f"Compile: {summary['compile_rate']:.0%}"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 12-scene Hunyuan3D-2 crop-to-3D + VLM scene assembly eval")
    parser.add_argument("--adapter", default=None, help="Trained LoRA adapter directory (omit with --prep-only to only build crops + GLBs)")
    parser.add_argument("--out-dir", default="outputs/phase7_hunyuan3d_eval", help="Output directory")
    parser.add_argument("--glbs-cache-dir", default=None, help="Shared cache dir holding pre-generated crops/_detections.json and glbs/*.glb")
    parser.add_argument("--prep-only", action="store_true", help="Only run Stage 1 (crops) + Stage 2 (PBR-painted Hunyuan3D-2 GLBs) and exit")
    parser.add_argument("--turns", type=int, default=3, help="Refinement turns per scene")
    parser.add_argument("--candidates", type=int, default=2, help="Best-of-K candidates on Turns 2..K")
    parser.add_argument("--temperature", type=float, default=0.80, help="Sampling temperature on Turns 2..K")
    parser.add_argument("--samples", type=int, default=24, help="Cycles samples for final 512px render")
    parser.add_argument("--resolution", type=int, default=512, help="Final render resolution")
    parser.add_argument("--no-paint", action="store_true", help="Skip Hunyuan3D-2 PBR texture painting (shape only)")
    parser.add_argument("--mini", action="store_true", help="Use faster Hunyuan3D-2mini-turbo instead of full Hunyuan3D-2 (2.6B)")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_root = Path(args.glbs_cache_dir) if args.glbs_cache_dir else out_dir
    all_dets = _detect_hero_objects_vlm(NANO_BANANA_TASKS, crops_dir=cache_root / "crops")
    all_dets = _generate_hunyuan3d_glbs(all_dets, glbs_dir=cache_root / "glbs", paint_textures=not args.no_paint, use_mini=args.mini)
    all_dets = calibrate_glb_yaws_with_blender(all_dets, glbs_dir=cache_root / "glbs")
    (cache_root / "crops" / "_detections.json").write_text(json.dumps(all_dets, indent=2), encoding="utf-8")
    if args.prep_only:
        print(f"[Prep-Only] Cached Stage 1 crops, Stage 2 PBR-painted Hunyuan3D-2 GLBs & 4-Yaw Calibration in {cache_root}")
        return
    assert args.adapter, "--adapter is required unless --prep-only is set"
    _assemble_and_refine_scenes(
        tasks=NANO_BANANA_TASKS,
        all_dets=all_dets,
        adapter_dir=args.adapter,
        out_dir=out_dir,
        turns=args.turns,
        candidates=args.candidates,
        temperature=args.temperature,
        samples=args.samples,
        resolution=args.resolution,
    )


if __name__ == "__main__":
    main()
