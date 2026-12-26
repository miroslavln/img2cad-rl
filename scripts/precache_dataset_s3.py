"""Sharded Offline Dataset Pre-Cacher -> AWS S3 (`s3://img2cad-hy3d-cache-211125529762/img2cad-hy3d-1500/`).

Prepares a high-diversity real indoor + outdoor 3D asset cache for the Clean-Slate `Qwen2.5-VL-32B` pipeline across
`N` parallel GPUs (e.g. `3x (4-GPU RTX 4090)` = `12` shards via `--shard-id 0..11 --num-shards 12`):
  1. Streams 100% Parquet-backed datasets (zero HuggingFace `/tree` HTTP 429 rate-limits, zero duplicate video frames):
       - `ellljoy/interior-design` (`30` ultra-clean high-res residential rooms)
       - `1aurent/ADE20K` Indoor Slice (`~320` diverse living rooms, bedrooms, dining rooms, kitchens, offices, lofts
         with human-annotated pixel-exact unoccluded `instances` masks!)
       - `1aurent/ADE20K` Outdoor & Public Architectural Slice (`~250` courtyards, patios, gardens, greenhouses,
         colonnades, arcades, cloisters, pavilions, galleries, cafes, verandas, plazas with human GT `instances` masks!)
       - Optional `--nano-banana-only` mode for the 12 `Nano Banana v2` benchmark scenes.
  2. Filters out `ADE20K` sub-parts (`headboard`, `footboard`, `leg`, `highlight`, `pillow`, `drawer`, etc.) and selects
     up to `--max-objs-per-photo` (default `3`) largest whole freestanding furniture/prop objects per scene.
  3. Decimates meshes to `10k` faces before `xatlas` UV unwrap + `Hunyuan3DPaintPipeline` so 4 GPUs sharing one host CPU
     paint PBR textures ~2.3x faster without CPU contention, applies the Phase 12 dielectric `metallicFactor=0.04` fix,
     runs 4-yaw Cycles silhouette calibration, and commits atomic checkpoints to S3 every `--commit-every` (default `8`) photos.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import re
import sys
import time
from typing import Any, Optional

import numpy as np
from PIL import Image
import trimesh

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from blender_env.s3_cache import DEFAULT_S3_BUCKET, DEFAULT_S3_PREFIX, S3AssetCache
from blender_env.vision_priors import MetricDepthPriorExtractor

_ADE20K_INDOOR_ALLOW = (
    "living_room",
    "dining_room",
    "bedroom",
    "kitchen",
    "home_office",
    "office",
    "loft",
    "study",
    "parlor",
    "lounge",
    "waiting_room",
    "hotel_room",
    "reception",
    "showroom",
    "playroom",
    "dorm_room",
)

_ADE20K_OUTDOOR_ARCH_ALLOW = (
    "courtyard",
    "patio",
    "garden",
    "greenhouse",
    "conservatory",
    "botanical",
    "arcade",
    "colonnade",
    "arch",
    "cloister",
    "pavilion",
    "atrium",
    "gallery",
    "museum",
    "coffee_shop",
    "cafe",
    "bistro",
    "veranda",
    "porch",
    "plaza",
    "terrace",
    "pergola",
    "gazebo",
    "deck",
)

# Architectural / stuff / clutter / tiny sub-part labels excluded from freestanding Hunyuan3D-2 `.glb` generation
_NON_PROP_TOKENS = (
    # Architectural portals & structural surfaces
    "arch",
    "lintel",
    "colonnade",
    "pillar",
    "column",
    "wall",
    "window",
    "ceiling",
    "floor",
    "shoji",
    "door",
    "pendant",
    "chandelier",
    "sconce",
    "spotlight",
    "sky",
    "road",
    "sidewalk",
    "path",
    "grass",
    "lawn",
    "earth",
    "ground",
    "gravel",
    "sand",
    "water",
    "sea",
    "river",
    "mountain",
    "building",
    "house",
    "roof",
    "fence",
    "railing",
    "stair",
    "step",
    "rug",
    "carpet",
    "mat",
    "curtain",
    "drape",
    "blind",
    "mirror",
    "painting",
    "picture",
    "poster",
    "sign",
    "streetlight",
    "awning",
    "canopy",
    "radiator",
    "air_conditioner",
    "switch",
    "outlet",
    # Clutter / people / vehicles
    "person",
    "people",
    "pedestrian",
    "car",
    "bus",
    "truck",
    "bicycle",
    # ADE20K furniture sub-parts & tiny tabletop clutter (we only want WHOLE freestanding furniture/props!)
    "headboard",
    "footboard",
    "highlight",
    "leg",
    "back",
    "arm",
    "seat",
    "top",
    "apron",
    "frame",
    "drawer",
    "knob",
    "handle",
    "hinge",
    "base",
    "shaft",
    "shade",
    "bulb",
    "cord",
    "pane",
    "sash",
    "sill",
    "casing",
    "molding",
    "pillow",
    "cushion",
    "sheet",
    "blanket",
    "comforter",
    "mattress",
    "bedspread",
    "towel",
    "cloth",
    "napkin",
    "book",
    "paper",
    "magazine",
    "file",
    "folder",
    "pen",
    "plate",
    "dish",
    "cup",
    "mug",
    "glass",
    "bottle",
    "utensil",
    "food",
)

_CLUTTER_TOKENS = ("person", "people", "pedestrian", "car", "truck", "bus", "motorcycle")


def _free_gpu() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _extract_ade20k_gt_objects(
    im: Image.Image,
    objects_meta: list[dict[str, Any]],
    instance_masks: list[Any],
    crops_dir: Path,
    masks_dir: Path,
    photo_id: str,
    max_objs: int = 3,
) -> Optional[list[dict[str, Any]]]:
    """Extract top `max_objs` whole freestanding objects using human GT masks (255 = unoccluded visible pixels)."""
    if not objects_meta or not instance_masks or len(objects_meta) != len(instance_masks):
        return None

    w, h = im.size
    rgb_arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
    total_px = float(max(w * h, 1))

    clutter_px = 0.0
    candidates: list[tuple[float, str, np.ndarray, tuple[int, int, int, int]]] = []

    for obj_info, mask_pil in zip(objects_meta, instance_masks):
        if not isinstance(obj_info, dict) or not isinstance(mask_pil, Image.Image):
            continue
        raw_name = str(obj_info.get("name") or obj_info.get("raw_name") or "").lower().strip()
        if not raw_name:
            continue
        m_gray = mask_pil.convert("L")
        if m_gray.size != (w, h):
            m_gray = m_gray.resize((w, h), Image.Resampling.NEAREST)
        m_arr = np.asarray(m_gray, dtype=np.uint8)
        fg = (m_arr > 200) if m_arr.max() > 1 else (m_arr > 0)
        area_frac = float(np.count_nonzero(fg)) / total_px

        if any(ct in raw_name for ct in _CLUTTER_TOKENS):
            clutter_px += area_frac
            if clutter_px > 0.025:
                return None
            continue

        primary_tok = raw_name.split(",")[0].strip().replace(" ", "_")
        if any(nt == primary_tok or nt in primary_tok for nt in _NON_PROP_TOKENS):
            continue
        if area_frac < 0.018 or area_frac > 0.62:
            continue

        ys, xs = np.where(fg)
        if len(xs) < 40 or len(ys) < 40:
            continue
        px1, py1, px2, py2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        if (px2 - px1) < 44 or (py2 - py1) < 44:
            continue

        clean_lbl = re.sub(r"[^a-zA-Z0-9_]+", "_", primary_tok).strip("_") or "prop"
        candidates.append((area_frac, clean_lbl, fg, (px1, py1, px2, py2)))

    if len(candidates) < 2:
        return None

    candidates.sort(key=lambda x: x[0], reverse=True)
    crops_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)

    extracted: list[dict[str, Any]] = []
    for idx, (_, lbl, fg, (px1, py1, px2, py2)) in enumerate(candidates[:max_objs]):
        pad_x = max(4, int(0.03 * (px2 - px1)))
        pad_y = max(4, int(0.03 * (py2 - py1)))
        cx1, cy1 = max(0, px1 - pad_x), max(0, py1 - pad_y)
        cx2, cy2 = min(w, px2 + pad_x), min(h, py2 + pad_y)

        rgba = np.zeros((cy2 - cy1, cx2 - cx1, 4), dtype=np.uint8)
        rgba[..., :3] = rgb_arr[cy1:cy2, cx1:cx2]
        rgba[..., 3] = (fg[cy1:cy2, cx1:cx2].astype(np.uint8)) * 255

        crop_p = crops_dir / f"{photo_id}_{idx}_{lbl}.png"
        Image.fromarray(rgba, mode="RGBA").save(crop_p)

        mask_p = masks_dir / f"{photo_id}_{idx}_{lbl}_mask.png"
        Image.fromarray((fg.astype(np.uint8)) * 255, mode="L").save(mask_p)

        extracted.append(
            {
                "label": lbl,
                "bbox_2d": [
                    int(round(px1 / w * 1000.0)),
                    int(round(py1 / h * 1000.0)),
                    int(round(px2 / w * 1000.0)),
                    int(round(py2 / h * 1000.0)),
                ],
                "est_height_m": 0.85,
                "crop_path": str(crop_p),
                "mask_path": str(mask_p),
                "gt_mask": True,
            }
        )
    return extracted


def _generate_fast_painted_glbs(
    all_dets: dict[str, list[dict[str, Any]]],
    glbs_dir: Path,
    max_faces: int = 10000,
    shape_steps: int = 16,
    paint_textures: bool = True,
) -> tuple[Any, Any]:
    """Load Hunyuan3D-2 once and return reusable `(shape_pipe, paint_pipe)` handles."""
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

    glbs_dir.mkdir(parents=True, exist_ok=True)
    shape_pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        "tencent/Hunyuan3D-2", subfolder="hunyuan3d-dit-v2-0"
    )
    paint_pipe = None
    if paint_textures:
        from hy3dgen.texgen import Hunyuan3DPaintPipeline

        paint_pipe = Hunyuan3DPaintPipeline.from_pretrained("tencent/Hunyuan3D-2")
    return shape_pipe, paint_pipe


def _run_hy3d_on_chunk(
    chunk_dets: dict[str, list[dict[str, Any]]],
    glbs_dir: Path,
    shape_pipe: Any,
    paint_pipe: Any,
    max_faces: int = 10000,
    shape_steps: int = 16,
) -> dict[str, list[dict[str, Any]]]:
    """Generate decimated PBR-painted `.glb`s for one chunk using already-loaded pipelines (zero reload overhead)."""
    from hy3dgen.shapegen import DegenerateFaceRemover, FaceReducer, FloaterRemover

    floater_rm = FloaterRemover()
    degen_rm = DegenerateFaceRemover()
    reducer = FaceReducer()

    for sid, objs in chunk_dets.items():
        for idx, obj in enumerate(objs):
            glb_path = glbs_dir / f"{sid}_{idx}_{obj['label']}.glb"
            if glb_path.exists() and glb_path.stat().st_size > 2048:
                obj["glb_path"] = str(glb_path)
                continue
            crop_p = Path(obj["crop_path"])
            if not crop_p.exists():
                continue
            t0 = time.perf_counter()
            try:
                cond_im = Image.open(crop_p).convert("RGBA")
                mesh = shape_pipe(image=cond_im, num_inference_steps=shape_steps)[0]
                try:
                    mesh = floater_rm(mesh)
                    mesh = degen_rm(mesh)
                    mesh = reducer(mesh, max_facenum=max_faces)
                except Exception:
                    pass
                painted_tag = "SHAPE_ONLY"
                if paint_pipe is not None:
                    try:
                        mesh = paint_pipe(mesh, image=cond_im.convert("RGB"))
                        painted_tag = "PAINTED"
                    except Exception as pexc:
                        painted_tag = f"UNPAINTED({str(pexc)[:32]})"

                # Bake Phase 12 dielectric glTF PBR fix directly into exported `.glb`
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
                print(
                    f"  [Hunyuan3D-2 {painted_tag}] {sid}/{obj['label']:<18} -> "
                    f"{glb_path.name} ({glb_path.stat().st_size//1024} KB, {time.perf_counter()-t0:.1f}s)"
                )
            except Exception as exc:
                print(f"  [Hunyuan3D-2 FAIL] {sid}/{obj['label']}: {exc}")
    return chunk_dets


def _collect_shard_items(
    args: argparse.Namespace,
    staging_crops: Path,
    staging_masks: Path,
) -> tuple[list[dict[str, Any]], int]:
    """Stream Parquet datasets deterministically, keeping ONLY `global_idx % num_shards == shard_id` in RAM."""
    my_items: list[dict[str, Any]] = []
    global_idx = 0

    if args.nano_banana_only:
        from run_nano_banana_eval import EVAL_DIR, NANO_BANANA_TASKS

        for t in NANO_BANANA_TASKS:
            sid = t["scene_id"]
            if (global_idx % args.num_shards) == args.shard_id:
                my_items.append(
                    {
                        "photo_id": f"nb2_{sid}",
                        "source": "nano_banana_v2",
                        "prompt_hint": t["prompt"],
                        "local_image_path": str(EVAL_DIR / t["image"]),
                    }
                )
            global_idx += 1
        return my_items, global_idx

    from datasets import load_dataset

    # 1. Clean High-Res Interiors (`ellljoy/interior-design`, all 30 Parquet rows)
    if args.interior_count > 0:
        print(f"[Dataset 1/2] Streaming ellljoy/interior-design (up to {args.interior_count}) ...")
        ds_int = load_dataset("ellljoy/interior-design", split="train", streaming=True)
        got_int = 0
        for row_idx, row in enumerate(ds_int):
            if got_int >= args.interior_count:
                break
            im = row.get("images") or row.get("image")
            if isinstance(im, list):
                im = im[0] if im else None
            if not isinstance(im, Image.Image) or min(im.size) < 512:
                continue
            if (global_idx % args.num_shards) == args.shard_id:
                desc = str(row.get("prompt") or row.get("text") or "interior design photograph")
                my_items.append(
                    {
                        "photo_id": f"int_{row_idx:04d}",
                        "source": "ellljoy_interior_design",
                        "prompt_hint": desc[:240],
                        "pil_image": im.convert("RGB"),
                    }
                )
            global_idx += 1
            got_int += 1

    # 2. Fast `pyarrow.parquet` metadata-projection scan across all 10 `1aurent/ADE20K` Parquet shards (~0.3s total!):
    #    Scans `folder`, `scene`, and `objects` WITHOUT decoding 500,000 PNG masks, evenly strides across A..Z
    #    so every category (`arcade`..`veranda`, `bedroom`..`office`) is balanced, and decodes images/masks ONLY
    #    for this GPU shard's ~48 assigned rows!
    want_in = int(args.ade20k_indoor_count)
    want_out = int(args.ade20k_outdoor_count)
    if (want_in + want_out) > 0:
        import io
        from huggingface_hub import hf_hub_download
        import pyarrow.parquet as pq

        print(
            f"[Dataset 2/2] Fast pyarrow metadata scan across 1aurent/ADE20K (10 Parquet files) "
            f"for {want_in} indoor + {want_out} outdoor/arch scenes ..."
        )
        parquet_files = [
            hf_hub_download("1aurent/ADE20K", f"data/train-{i:05d}-of-00010.parquet", repo_type="dataset")
            for i in range(10)
        ]

        in_candidates: list[tuple[int, int, int, str]] = []   # (file_idx, local_row, abs_row, hint)
        out_candidates: list[tuple[int, int, int, str]] = []
        abs_row = 0
        for f_idx, p_path in enumerate(parquet_files):
            tbl = pq.ParquetFile(p_path).read(columns=["folder", "scene", "objects"])
            folders = tbl["folder"].to_pylist()
            scenes = tbl["scene"].to_pylist()
            objs_col = tbl["objects"].to_pylist()
            for r_idx, (fld, scn, objs_meta) in enumerate(zip(folders, scenes, objs_col)):
                cur_abs = abs_row + r_idx
                scene_str = (" ".join(str(x) for x in (scn or [])) + " " + str(fld or "")).lower()
                is_out = any(tok in scene_str for tok in _ADE20K_OUTDOOR_ARCH_ALLOW)
                is_in = (not is_out) and any(tok in scene_str for tok in _ADE20K_INDOOR_ALLOW)
                if not is_out and not is_in:
                    continue

                whole_cnt = 0
                cluttered = False
                for o in objs_meta or []:
                    if not isinstance(o, dict):
                        continue
                    nm = str(o.get("name") or "").lower().split(",")[0].strip().replace(" ", "_")
                    if not nm:
                        continue
                    if any(ct in nm for ct in _CLUTTER_TOKENS):
                        cluttered = True
                        break
                    if not any(nt == nm or nt in nm for nt in _NON_PROP_TOKENS):
                        whole_cnt += 1
                if cluttered or whole_cnt < 2:
                    continue

                hint_clean = " ".join(str(x) for x in (scn or [])).replace("_", " ").strip()
                if is_out and "outdoor" not in hint_clean.lower():
                    hint_clean = f"outdoor courtyard architectural {hint_clean}"
                rec = (f_idx, r_idx, cur_abs, (hint_clean or "architectural scene")[:240])
                if is_out:
                    out_candidates.append(rec)
                else:
                    in_candidates.append(rec)
            abs_row += tbl.num_rows

        def _even_stride(pool: list[Any], k: int) -> list[Any]:
            if k <= 0 or not pool:
                return []
            if len(pool) <= k:
                return pool
            idxs = np.linspace(0, len(pool) - 1, num=k, dtype=int)
            return [pool[int(i)] for i in idxs]

        chosen_in = [("ade20k_indoor", "ade_in", x) for x in _even_stride(in_candidates, want_in)]
        chosen_out = [("ade20k_outdoor_arch", "ade_out", x) for x in _even_stride(out_candidates, want_out)]
        combined = chosen_in + chosen_out

        # Assign deterministic global indices and group ONLY this shard's rows by Parquet file for 1-shot `.take()`
        my_by_file: dict[int, list[tuple[int, str, str, str]]] = {}
        for src_tag, pfx, (f_idx, r_idx, cur_abs, hint_clean) in combined:
            pid = f"{pfx}_{cur_abs:06d}"
            if (global_idx % args.num_shards) == args.shard_id:
                my_by_file.setdefault(f_idx, []).append((r_idx, pid, src_tag, hint_clean))
            global_idx += 1

        for f_idx in sorted(my_by_file.keys()):
            reqs = my_by_file[f_idx]
            row_indices = [r[0] for r in reqs]
            sub_tbl = pq.ParquetFile(parquet_files[f_idx]).read(
                columns=["image", "instances", "objects"]
            ).take(row_indices)
            imgs_py = sub_tbl["image"].to_pylist()
            insts_py = sub_tbl["instances"].to_pylist()
            objs_py = sub_tbl["objects"].to_pylist()

            for (_, pid, src_tag, hint_clean), im_dict, inst_list, objs_meta in zip(
                reqs, imgs_py, insts_py, objs_py
            ):
                rgb_im = Image.open(io.BytesIO(im_dict["bytes"])).convert("RGB")
                # Upscale small 400-480px classic ADE20K outdoor scenes mildly to 512px short-edge so crops stay crisp
                if min(rgb_im.size) < 512:
                    scale = 512.0 / float(min(rgb_im.size))
                    nw, nh = int(round(rgb_im.size[0] * scale)), int(round(rgb_im.size[1] * scale))
                    rgb_im = rgb_im.resize((nw, nh), Image.Resampling.LANCZOS)
                mask_pils = [
                    Image.open(io.BytesIO(m["bytes"]))
                    for m in (inst_list or [])
                    if isinstance(m, dict) and m.get("bytes")
                ]
                gt_dets = _extract_ade20k_gt_objects(
                    rgb_im,
                    objs_meta or [],
                    mask_pils,
                    crops_dir=staging_crops,
                    masks_dir=staging_masks,
                    photo_id=pid,
                    max_objs=args.max_objs_per_photo,
                )
                my_items.append(
                    {
                        "photo_id": pid,
                        "source": src_tag,
                        "prompt_hint": hint_clean,
                        "pil_image": rgb_im,
                        "precomputed_dets": gt_dets,
                    }
                )

    return my_items, global_idx


def _save_depth_mm_png(depth_m: np.ndarray, out_path: Path) -> None:
    mm = np.clip(depth_m * 1000.0, 0.0, 65535.0).astype(np.uint16)
    Image.fromarray(mm).save(out_path)


def _validate_glb_quality(glb_path: Path) -> Optional[list[float]]:
    if not glb_path.exists() or glb_path.stat().st_size < 2048:
        return None
    try:
        loaded = trimesh.load(str(glb_path), force="mesh")
        if not hasattr(loaded, "vertices") or len(loaded.vertices) < 32 or len(loaded.faces) < 32:
            return None
        verts = np.asarray(loaded.vertices, dtype=np.float32)
        if not np.all(np.isfinite(verts)):
            return None
        ext = (verts.max(axis=0) - verts.min(axis=0)).tolist()
        if min(ext) < 1e-4 or (max(ext) / max(min(ext), 1e-5)) > 40.0:
            return None
        return [round(float(x), 4) for x in ext]
    except Exception:
        return None


def run_shard(args: argparse.Namespace) -> None:
    t_shard0 = time.perf_counter()
    cache = S3AssetCache(
        bucket=args.bucket,
        prefix=args.prefix,
        profile_name=args.aws_profile,
    )
    work_root = Path(args.work_dir) / f"shard_{args.shard_id:02d}"
    items_dir = work_root / "items"
    staging_imgs = work_root / "_staging_imgs"
    staging_crops = work_root / "_staging_crops"
    staging_masks = work_root / "_staging_masks"
    staging_glbs = work_root / "_staging_glbs"
    items_dir.mkdir(parents=True, exist_ok=True)
    staging_imgs.mkdir(parents=True, exist_ok=True)

    my_items, total_global = _collect_shard_items(args, staging_crops=staging_crops, staging_masks=staging_masks)
    print(
        f"[S3 Precache] Shard {args.shard_id}/{args.num_shards}: {len(my_items)} assigned photos "
        f"(out of {total_global} global unique scenes) -> s3://{cache.bucket}/{cache.prefix}/"
    )

    already_in_s3 = set() if args.force else cache.list_completed_photo_ids()
    pending_items: list[dict[str, Any]] = []
    shard_manifest: list[dict[str, Any]] = []
    for it in my_items:
        pid = it["photo_id"]
        if pid in already_in_s3:
            print(f"  [Skip S3 Hit] {pid} already committed in S3.")
            if args.pack_shard:
                meta = cache.download_photo_item(pid, work_root)
                shard_manifest.append(meta)
            continue
        pending_items.append(it)

    if not pending_items:
        print(f"[S3 Precache] Shard {args.shard_id} has 0 pending items!")
        if args.pack_shard and shard_manifest:
            res = cache.pack_and_upload_shard(args.shard_id, items_dir, shard_manifest)
            print(f"[S3 Precache] Packed shard uploaded: {res}")
        return

    from run_hunyuan_scene_eval import _detect_hero_objects_vlm, calibrate_glb_yaws_with_blender
    import run_hunyuan_scene_eval as rhe

    all_dets: dict[str, list[dict[str, Any]]] = {}
    vlm_tasks: list[dict[str, Any]] = []
    for it in pending_items:
        pid = it["photo_id"]
        img_name = f"{pid}.jpg"
        dst_img = staging_imgs / img_name
        if "local_image_path" in it:
            im = Image.open(it["local_image_path"]).convert("RGB")
        else:
            im = it.pop("pil_image").convert("RGB")
        im.save(dst_img, quality=94)
        it["staged_image_path"] = str(dst_img)

        gt_dets = it.get("precomputed_dets")
        if gt_dets:
            all_dets[pid] = gt_dets[: args.max_objs_per_photo]
            print(
                f"  [ADE20K GT Masks] {pid:<22} -> {len(all_dets[pid])} whole-object cutouts: "
                f"{[o['label'] for o in all_dets[pid]]}"
            )
        else:
            vlm_tasks.append({"scene_id": pid, "image": img_name, "prompt": it["prompt_hint"]})

    if vlm_tasks:
        orig_eval_dir = rhe.EVAL_DIR
        try:
            rhe.EVAL_DIR = staging_imgs
            vlm_dets = _detect_hero_objects_vlm(vlm_tasks, crops_dir=staging_crops)
            for k, v in vlm_dets.items():
                all_dets[k] = v[: args.max_objs_per_photo]
        finally:
            rhe.EVAL_DIR = orig_eval_dir

    # Load Hunyuan3D-2 ONCE per shard process (no repeated 15s reloads between chunks!)
    print(
        f"[S3 Precache] Loading Hunyuan3D-2 once for {len(pending_items)} photos "
        f"(max_faces={args.max_faces}, steps={args.shape_steps}, commit_every={args.commit_every}) ..."
    )
    shape_pipe, paint_pipe = _generate_fast_painted_glbs(
        all_dets,
        glbs_dir=staging_glbs,
        max_faces=args.max_faces,
        shape_steps=args.shape_steps,
        paint_textures=not args.no_paint,
    )
    depth_extractor = MetricDepthPriorExtractor(mock_mode=False)

    chunk_size = max(1, int(args.commit_every))
    uploaded_count = 0
    for c_start in range(0, len(pending_items), chunk_size):
        chunk = pending_items[c_start : c_start + chunk_size]
        chunk_dets = {it["photo_id"]: all_dets.get(it["photo_id"], []) for it in chunk}

        chunk_dets = _run_hy3d_on_chunk(
            chunk_dets,
            glbs_dir=staging_glbs,
            shape_pipe=shape_pipe,
            paint_pipe=paint_pipe,
            max_faces=args.max_faces,
            shape_steps=args.shape_steps,
        )
        _free_gpu()
        chunk_dets = calibrate_glb_yaws_with_blender(chunk_dets, glbs_dir=staging_glbs, use_cpu=True)

        for it in chunk:
            pid = it["photo_id"]
            pdir = items_dir / pid
            (pdir / "crops").mkdir(parents=True, exist_ok=True)
            (pdir / "masks").mkdir(parents=True, exist_ok=True)
            (pdir / "glbs").mkdir(parents=True, exist_ok=True)

            im = Image.open(it["staged_image_path"]).convert("RGB")
            src_rel = "source.jpg"
            src_local = pdir / src_rel
            im.save(src_local, quality=94)

            raw_objs = chunk_dets.get(pid, [])
            priors = depth_extractor.analyze_photo(im, detections=raw_objs, prompt_hint=it["prompt_hint"])
            is_outdoor = priors.get("env_kind") in ("outdoor", "colonnade", "zen_patio")
            depth_arr = depth_extractor._predict_depth_m(im, is_outdoor=is_outdoor)
            depth_rel = "depth_mm.png"
            depth_local = pdir / depth_rel
            _save_depth_mm_png(depth_arr, depth_local)

            files_to_upload: dict[str, Path] = {
                src_rel: src_local,
                depth_rel: depth_local,
            }
            valid_objs: list[dict[str, Any]] = []
            for idx, obj in enumerate(priors.get("objects_3d") or priors.get("objects") or []):
                gp_str = obj.get("glb_path")
                cp_str = obj.get("crop_path")
                if not gp_str or not cp_str:
                    continue
                gp = Path(gp_str)
                cp = Path(cp_str)
                ext_m = _validate_glb_quality(gp)
                if ext_m is None or not cp.exists():
                    continue

                lbl = re.sub(r"[^a-zA-Z0-9_]+", "_", str(obj.get("label", f"obj_{idx}"))).strip("_") or f"obj_{idx}"
                glb_rel = f"glbs/{idx}_{lbl}.glb"
                crop_rel = f"crops/{idx}_{lbl}.png"
                dst_glb = pdir / glb_rel
                dst_crop = pdir / crop_rel
                dst_glb.write_bytes(gp.read_bytes())
                dst_crop.write_bytes(cp.read_bytes())
                files_to_upload[glb_rel] = dst_glb
                files_to_upload[crop_rel] = dst_crop

                mask_rel = None
                mp_str = obj.get("mask_path")
                if mp_str and Path(mp_str).exists():
                    mask_rel = f"masks/{idx}_{lbl}_mask.png"
                    dst_mask = pdir / mask_rel
                    dst_mask.write_bytes(Path(mp_str).read_bytes())
                    files_to_upload[mask_rel] = dst_mask

                valid_objs.append(
                    {
                        "obj_idx": idx,
                        "label": lbl,
                        "bbox_2d": obj["bbox_2d"],
                        "est_xy_m": obj.get("est_xy_m"),
                        "est_depth_m": obj.get("est_depth_m"),
                        "est_height_m": obj.get("est_height_m"),
                        "dominant_rgb": obj.get("dominant_rgb"),
                        "canonical_yaw_deg": float(obj.get("best_yaw_deg", 0.0)),
                        "raw_extents": ext_m,
                        "gt_mask": bool(obj.get("gt_mask", False)),
                        "glb_rel": glb_rel,
                        "crop_rel": crop_rel,
                        "mask_rel": mask_rel,
                    }
                )

            meta: dict[str, Any] = {
                "photo_id": pid,
                "source": it["source"],
                "prompt_hint": it["prompt_hint"],
                "width_px": im.size[0],
                "height_px": im.size[1],
                "image_rel": src_rel,
                "depth_rel": depth_rel,
                "scene_priors": {k: v for k, v in priors.items() if k not in ("objects", "objects_3d")},
                "objects": valid_objs,
                "cached_at_unix": round(time.time(), 2),
            }
            (pdir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            s3_uri = cache.upload_photo_item(pid, meta=meta, files=files_to_upload)
            shard_manifest.append(meta)
            uploaded_count += 1
            print(
                f"  [S3 Committed {uploaded_count}/{len(pending_items)}] {pid:<22} "
                f"({len(valid_objs)} GLBs) -> {s3_uri}"
            )
        _free_gpu()

    del shape_pipe, paint_pipe
    depth_extractor.offload()
    _free_gpu()
    print(
        f"[S3 Precache] Shard {args.shard_id} finished {uploaded_count} new photos in "
        f"{(time.perf_counter() - t_shard0)/60.0:.1f} min!"
    )

    if args.pack_shard and shard_manifest:
        packed = cache.pack_and_upload_shard(args.shard_id, items_dir, shard_manifest)
        print(f"[S3 Precache] Packed shard_{args.shard_id:02d} uploaded: {packed}")


def main() -> None:
    p = argparse.ArgumentParser(description="Sharded offline Hunyuan3D-2 + Metric Depth S3 dataset pre-cacher")
    p.add_argument("--bucket", default=DEFAULT_S3_BUCKET)
    p.add_argument("--prefix", default=DEFAULT_S3_PREFIX)
    p.add_argument("--aws-profile", default=None)
    p.add_argument("--work-dir", default="/workspace/s3_precache_work")
    p.add_argument("--shard-id", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=12)
    p.add_argument("--commit-every", type=int, default=8, help="Photos per S3 checkpoint batch (~3-4 min)")
    p.add_argument("--max-objs-per-photo", type=int, default=3, help="Max whole hero props per training photo")
    p.add_argument("--max-faces", type=int, default=10000, help="Mesh decimation target before xatlas UV paint")
    p.add_argument("--shape-steps", type=int, default=16, help="Hunyuan3D-2 DiT flow-matching steps")
    p.add_argument("--nano-banana-only", action="store_true")
    p.add_argument("--interior-count", type=int, default=30, help="Photos from ellljoy/interior-design")
    p.add_argument("--ade20k-indoor-count", type=int, default=330, help="Indoor rooms from 1aurent/ADE20K")
    p.add_argument("--ade20k-outdoor-count", type=int, default=240, help="Outdoor/arch spaces from 1aurent/ADE20K")
    p.add_argument("--no-paint", action="store_true")
    p.add_argument("--pack-shard", action="store_true")
    p.add_argument("--force", action="store_true")
    run_shard(p.parse_args())


if __name__ == "__main__":
    main()
