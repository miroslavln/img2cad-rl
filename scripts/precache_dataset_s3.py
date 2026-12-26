"""Sharded Offline Dataset Pre-Cacher -> AWS S3 (`s3://img2cad-hy3d-cache-211125529762/img2cad-hy3d-1500/`).

Prepares the ~1,500-photo real indoor + outdoor dataset for the Clean-Slate `Qwen2.5-VL-32B` pipeline across
`N` parallel GPUs (e.g. `4x (4-GPU RTX 4090)` = `16` shards via `--shard-id 0..15 --num-shards 16`):
  1. Streams & filters real photos across 3 verified HuggingFace Parquet datasets (keeping only `idx % num_shards == shard_id`
     in RAM so 4 workers on one host use <1 GB RAM):
       - `omrastogi/Hypersim-Processed` (~525 indoor 3D-grounded Apple Hypersim scenes, `1024x768`)
       - `ellljoy/interior-design` (~525 high-res residential interior photos + captions)
       - `1aurent/ADE20K` (with `limingcv/Captioned_ADE20K` fallback, ~450 outdoor/architectural courtyards, patios,
         colonnades, greenhouses, galleries, cafes, kitchens, offices — directly extracting human GT `instances`
         pixel masks into clean RGBA cutouts & `masks/*.png` for 2D Mask Reprojection IoU!)
       - Or `--nano-banana-only` to cache our 12 `Nano Banana v2` benchmark photos to S3.
  2. Crash-safe S3 resume: checks `s3_cache.has_photo_item(photo_id)` before doing GPU work on each photo.
  3. Computes Metric Depth (`Depth-Anything-V2-Metric-{Indoor,Outdoor}`), RGBA cutouts (ADE20K GT masks or VLM+`rembg`),
     hollow-portal exclusion, PBR-painted `20k`-face `Hunyuan3D-2` `.glb`s (with dielectric `metallicFactor=0.04` fix),
     4-yaw Blender Cycles silhouette calibration, and mesh quality gating.
  4. Atomically uploads each completed photo to `items/<photo_id>/` and packs `packed/shard_XX.tar.gz` at shard end.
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

# ADE20K architectural & outdoor scene category substrings
_ADE20K_SCENE_ALLOW = (
    "courtyard",
    "patio",
    "garden",
    "greenhouse",
    "conservatory",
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
    "restaurant_patio",
    "kitchen",
    "dining_room",
    "living_room",
    "bedroom",
    "home_office",
    "office",
    "loft",
    "veranda",
    "porch",
    "plaza",
    "terrace",
)

# Architectural / stuff / clutter labels that must NOT be turned into freestanding Hunyuan3D-2 `.glb` props
_NON_PROP_TOKENS = (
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
    "person",
    "people",
    "pedestrian",
    "car",
    "bus",
    "truck",
    "bicycle",
    "streetlight",
    "awning",
    "canopy",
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
) -> Optional[list[dict[str, Any]]]:
    """Filter an ADE20K image using human GT masks; returns None if too cluttered (<2 props or >2.5% person/car)."""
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
        # In 1aurent/ADE20K instance masks, 255 = visible instance pixels, 128 = occluded region, 0 = background
        fg = (m_arr > 200) if m_arr.max() > 1 else (m_arr > 0)
        area_frac = float(np.count_nonzero(fg)) / total_px

        if any(ct in raw_name for ct in _CLUTTER_TOKENS):
            clutter_px += area_frac
            if clutter_px > 0.025:
                return None
            continue

        if any(nt in raw_name for nt in _NON_PROP_TOKENS):
            continue
        if area_frac < 0.012 or area_frac > 0.65:
            continue

        ys, xs = np.where(fg)
        if len(xs) < 32 or len(ys) < 32:
            continue
        px1, py1, px2, py2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        if (px2 - px1) < 36 or (py2 - py1) < 36:
            continue

        clean_lbl = re.sub(r"[^a-zA-Z0-9_]+", "_", raw_name.split(",")[0]).strip("_") or "prop"
        candidates.append((area_frac, clean_lbl, fg, (px1, py1, px2, py2)))

    if len(candidates) < 2:
        return None

    # Sort largest hero freestanding objects first, cap at 8 per scene
    candidates.sort(key=lambda x: x[0], reverse=True)
    crops_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)

    extracted: list[dict[str, Any]] = []
    for idx, (_, lbl, fg, (px1, py1, px2, py2)) in enumerate(candidates[:8]):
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

        bx1 = int(round(px1 / w * 1000.0))
        by1 = int(round(py1 / h * 1000.0))
        bx2 = int(round(px2 / w * 1000.0))
        by2 = int(round(py2 / h * 1000.0))
        extracted.append(
            {
                "label": lbl,
                "bbox_2d": [bx1, by1, bx2, by2],
                "est_height_m": 0.85,
                "crop_path": str(crop_p),
                "mask_path": str(mask_p),
                "gt_mask": True,
            }
        )
    return extracted


def _collect_shard_items(args: argparse.Namespace, staging_crops: Path, staging_masks: Path) -> tuple[list[dict[str, Any]], int]:
    """Stream all 3 dataset slices deterministically, keeping ONLY `global_idx % num_shards == shard_id` in RAM."""
    my_items: list[dict[str, Any]] = []
    global_idx = 0

    def _accept(record_builder) -> None:
        nonlocal global_idx
        if (global_idx % args.num_shards) == args.shard_id:
            my_items.append(record_builder())
        global_idx += 1

    if args.nano_banana_only:
        from run_nano_banana_eval import EVAL_DIR, NANO_BANANA_TASKS

        for t in NANO_BANANA_TASKS:
            sid = t["scene_id"]
            _accept(
                lambda t=t, sid=sid: {
                    "photo_id": f"nb2_{sid}",
                    "source": "nano_banana_v2",
                    "prompt_hint": t["prompt"],
                    "local_image_path": str(EVAL_DIR / t["image"]),
                }
            )
        return my_items, global_idx

    from datasets import load_dataset

    # Slice 1: 3D-Grounded Indoor (`omrastogi/Hypersim-Processed` or `--local-images-dir`, default 525)
    if args.local_images_dir:
        ldir = Path(args.local_images_dir)
        for idx, p in enumerate(sorted(ldir.glob("*.*"))):
            if p.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
                continue
            if idx >= args.hypersim_count:
                break
            _accept(
                lambda p=p: {
                    "photo_id": f"hyp_{p.stem}",
                    "source": "local_hypersim",
                    "prompt_hint": p.stem.replace("_", " "),
                    "local_image_path": str(p),
                }
            )
    elif args.hypersim_count > 0:
        print(f"[Dataset 1/3] Streaming {args.hypersim_count} photos from omrastogi/Hypersim-Processed ...")
        try:
            ds_hyp = load_dataset("omrastogi/Hypersim-Processed", split="train", streaming=True)
            got = 0
            for row_idx, row in enumerate(ds_hyp):
                if got >= args.hypersim_count:
                    break
                im = row.get("image")
                if not isinstance(im, Image.Image) or min(im.size) < 512:
                    continue
                if (global_idx % args.num_shards) == args.shard_id:
                    my_items.append(
                        {
                            "photo_id": f"hyp_{row_idx:05d}",
                            "source": "hypersim_processed",
                            "prompt_hint": "realistic indoor architectural room scene",
                            "pil_image": im.convert("RGB"),
                        }
                    )
                global_idx += 1
                got += 1
        except Exception as exc:
            print(f"[Dataset 1/3] Warn: omrastogi/Hypersim-Processed unavailable ({exc})")

    # Slice 2: High-Res Clean Interiors (`ellljoy/interior-design`, default 525)
    if args.interior_count > 0:
        print(f"[Dataset 2/3] Streaming {args.interior_count} photos from ellljoy/interior-design ...")
        ds_int = load_dataset("ellljoy/interior-design", split="train", streaming=True)
        got = 0
        for row_idx, row in enumerate(ds_int):
            if got >= args.interior_count:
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
                        "photo_id": f"int_{row_idx:05d}",
                        "source": "ellljoy_interior_design",
                        "prompt_hint": desc[:240],
                        "pil_image": im.convert("RGB"),
                    }
                )
            global_idx += 1
            got += 1

    # Slice 3: Outdoor & Architectural Scenes with GT Masks (`1aurent/ADE20K`, fallback `limingcv/Captioned_ADE20K`, default 450)
    if args.ade20k_count > 0:
        print(f"[Dataset 3/3] Filtering {args.ade20k_count} outdoor/architectural photos from 1aurent/ADE20K ...")
        got = 0
        try:
            ds_ade = load_dataset("1aurent/ADE20K", split="train", streaming=True)
            for row_idx, row in enumerate(ds_ade):
                if got >= args.ade20k_count:
                    break
                im = row.get("image")
                if not isinstance(im, Image.Image) or min(im.size) < 440:
                    continue
                scene_tokens = " ".join(str(x) for x in (row.get("scene") or [])) + " " + str(row.get("folder") or "")
                scene_low = scene_tokens.lower()
                if not any(tok in scene_low for tok in _ADE20K_SCENE_ALLOW):
                    continue
                objs_meta = row.get("objects") or []
                # Lightweight pre-filter before expensive pixel mask decode so all 16 shards agree deterministically!
                prop_names = [
                    str(o.get("name") or "").lower()
                    for o in objs_meta
                    if isinstance(o, dict)
                    and str(o.get("name") or "").strip()
                    and not any(nt in str(o.get("name") or "").lower() for nt in _NON_PROP_TOKENS)
                ]
                if len(prop_names) < 2:
                    continue

                pid = f"ade20k_{row_idx:06d}"
                if (global_idx % args.num_shards) == args.shard_id:
                    rgb_im = im.convert("RGB")
                    gt_dets = _extract_ade20k_gt_objects(
                        rgb_im,
                        objs_meta,
                        row.get("instances") or [],
                        crops_dir=staging_crops,
                        masks_dir=staging_masks,
                        photo_id=pid,
                    )
                    hint_clean = " ".join(str(x) for x in (row.get("scene") or [])).replace("_", " ").strip() or "architectural scene"
                    my_items.append(
                        {
                            "photo_id": pid,
                            "source": "1aurent_ade20k",
                            "prompt_hint": hint_clean[:240],
                            "pil_image": rgb_im,
                            "precomputed_dets": gt_dets,  # Uses VLM fallback if None
                        }
                    )
                global_idx += 1
                got += 1
        except Exception as exc:
            print(f"[Dataset 3/3] 1aurent/ADE20K stream stopped at {got} ({exc}); topping up from limingcv/Captioned_ADE20K ...")

        if got < args.ade20k_count:
            rem = args.ade20k_count - got
            ds_cap = load_dataset("limingcv/Captioned_ADE20K", split="train", streaming=True)
            for row_idx, row in enumerate(ds_cap):
                if rem <= 0:
                    break
                im = row.get("image")
                if not isinstance(im, Image.Image) or min(im.size) < 480:
                    continue
                prompt = str(row.get("detailed_prompt") or row.get("prompt") or "")
                if not any(tok.replace("_", " ") in prompt.lower() for tok in _ADE20K_SCENE_ALLOW):
                    continue
                if (global_idx % args.num_shards) == args.shard_id:
                    my_items.append(
                        {
                            "photo_id": f"adecap_{row_idx:06d}",
                            "source": "captioned_ade20k",
                            "prompt_hint": prompt[:240],
                            "pil_image": im.convert("RGB"),
                        }
                    )
                global_idx += 1
                rem -= 1

    return my_items, global_idx


def _save_depth_mm_png(depth_m: np.ndarray, out_path: Path) -> None:
    """Save metric depth (meters) as 16-bit integer millimeters PNG (~150 KB lossless)."""
    mm = np.clip(depth_m * 1000.0, 0.0, 65535.0).astype(np.uint16)
    Image.fromarray(mm, mode="I;16").save(out_path)


def _validate_glb_quality(glb_path: Path) -> Optional[list[float]]:
    """Return metric bounding box `[dx, dy, dz]` if `.glb` is valid & non-degenerate, else None."""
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
        f"(out of {total_global} global dataset items) -> s3://{cache.bucket}/{cache.prefix}/"
    )

    # Single bulk S3 listing check (~0.2s) instead of N sequential HEAD calls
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

    # Stage A: Stage source images & run Qwen2.5-VL + rembg ONLY for photos without ADE20K GT masks
    from run_hunyuan_scene_eval import (
        _detect_hero_objects_vlm,
        _generate_hunyuan3d_glbs,
        calibrate_glb_yaws_with_blender,
    )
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
            all_dets[pid] = gt_dets
            print(f"  [ADE20K GT Masks] {pid:<22} -> {len(gt_dets)} pixel-exact cutouts: {[o['label'] for o in gt_dets]}")
        else:
            vlm_tasks.append({"scene_id": pid, "image": img_name, "prompt": it["prompt_hint"]})

    if vlm_tasks:
        orig_eval_dir = rhe.EVAL_DIR
        try:
            rhe.EVAL_DIR = staging_imgs
            vlm_dets = _detect_hero_objects_vlm(vlm_tasks, crops_dir=staging_crops)
            all_dets.update(vlm_dets)
        finally:
            rhe.EVAL_DIR = orig_eval_dir

    # Stage B + C in Streaming Chunks of `--commit-every` photos (default 12) so S3 gets live progress & crash safety!
    # Wait: loading Hunyuan3D-2 once and streaming photo-by-photo to S3 right after each chunk of 12 photos gives BOTH:
    #   (1) Single model load (zero reload overhead) AND
    #   (2) Continuous atomic S3 checkpoints every ~6-8 minutes!
    chunk_size = max(1, int(args.commit_every))
    print(f"[S3 Precache] Processing {len(pending_items)} photos in S3-checkpoint chunks of {chunk_size} ...")

    depth_extractor = MetricDepthPriorExtractor(mock_mode=False)
    uploaded_count = 0

    for c_start in range(0, len(pending_items), chunk_size):
        chunk = pending_items[c_start : c_start + chunk_size]
        chunk_dets = {it["photo_id"]: all_dets.get(it["photo_id"], []) for it in chunk}

        chunk_dets = _generate_hunyuan3d_glbs(
            chunk_dets,
            glbs_dir=staging_glbs,
            paint_textures=not args.no_paint,
            use_mini=args.mini,
        )
        chunk_dets = calibrate_glb_yaws_with_blender(chunk_dets, glbs_dir=staging_glbs)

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
            for idx, obj in enumerate(priors.get("objects", [])):
                gp_str = obj.get("glb_path")
                cp_str = obj.get("crop_path")
                if not gp_str or not cp_str:
                    continue
                gp = Path(gp_str)
                cp = Path(cp_str)
                ext_m = _validate_glb_quality(gp)
                if ext_m is None or not cp.exists():
                    print(f"    [Quality Gate Drop] {pid}/{obj.get('label')}: degenerate or missing GLB")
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
                "scene_priors": {k: v for k, v in priors.items() if k != "objects"},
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
    p.add_argument("--bucket", default=DEFAULT_S3_BUCKET, help="Target S3 bucket")
    p.add_argument("--prefix", default=DEFAULT_S3_PREFIX, help="Target S3 key prefix")
    p.add_argument("--aws-profile", default=None, help="Optional local AWS CLI profile (e.g. img2cad-vast)")
    p.add_argument("--work-dir", default="/workspace/s3_precache_work", help="Local scratch directory")
    p.add_argument("--shard-id", type=int, default=0, help="0-indexed worker shard ID (0..num_shards-1)")
    p.add_argument("--num-shards", type=int, default=16, help="Total parallel GPU shards (default 16 for 4x4 GPUs)")
    p.add_argument("--commit-every", type=int, default=15, help="Photos per Hunyuan3D-2->S3 checkpoint batch")
    p.add_argument("--nano-banana-only", action="store_true", help="Only cache the 12 Nano Banana v2 benchmark photos")
    p.add_argument("--local-images-dir", default=None, help="Optional local Hypersim/photo folder override")
    p.add_argument("--hypersim-count", type=int, default=525, help="Photos from omrastogi/Hypersim-Processed")
    p.add_argument("--interior-count", type=int, default=525, help="Photos from ellljoy/interior-design")
    p.add_argument("--ade20k-count", type=int, default=450, help="Architectural/outdoor photos from 1aurent/ADE20K")
    p.add_argument("--no-paint", action="store_true", help="Disable Hunyuan3D-2 PBR texture painting")
    p.add_argument("--mini", action="store_true", help="Use Hunyuan3D-2mini-turbo")
    p.add_argument("--pack-shard", action="store_true", help="Also pack & upload packed/shard_XX.tar.gz at end")
    p.add_argument("--force", action="store_true", help="Re-compute even if photo_id already exists in S3")
    run_shard(p.parse_args())


if __name__ == "__main__":
    main()
