"""Sharded Offline Dataset Pre-Cacher -> AWS S3 (`s3://img2cad-hy3d-cache-211125529762/img2cad-hy3d-1500/`).

Prepares the ~1,500-photo real indoor + outdoor dataset for the Clean-Slate `Qwen2.5-VL-32B` pipeline:
  1. Streams & filters real photos across:
       - `ellljoy/interior-design` (clean high-res interiors)
       - `zhoubolei/scene_parse_150` / `scene_parse_150` (`ADE20K` architectural/outdoor courtyards, patios,
         colonnades, greenhouses, galleries, cafes, kitchens, offices — utilizing human GT instance masks!)
       - Optional local `Hypersim` / custom image directory (`--local-images-dir`)
       - Or `--nano-banana-only` to cache our 12 `Nano Banana v2` benchmark photos to S3.
  2. Deterministic shard assignment (`idx % num_shards == shard_id`) across N parallel Vast.ai RTX 4090/5090 workers.
  3. Crash-safe S3 resume: checks `s3_cache.has_photo_item(photo_id)` before doing GPU work on each photo.
  4. Computes Metric Depth (`Depth-Anything-V2-Metric-{Indoor,Outdoor}`), RGBA cutouts (ADE20K GT masks or VLM+`rembg`),
     hollow-portal exclusion, PBR-painted `20k`-face `Hunyuan3D-2` `.glb`s (with dielectric `metallicFactor=0.04` fix),
     4-yaw Blender Cycles silhouette calibration, and mesh quality gating.
  5. Atomically uploads each completed photo to `items/<photo_id>/` and packs `packed/shard_XX.tar.gz` at shard end.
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

# ADE20K (scene_parse_150) architectural & outdoor scene substrings + freestanding "thing" labels
_ADE20K_SCENE_ALLOW = (
    "courtyard",
    "patio",
    "garden",
    "greenhouse",
    "conservatory",
    "arcade",
    "colonnade",
    "arch",
    "gallery",
    "museum",
    "coffee_shop",
    "cafe",
    "bistro",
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
)

_HOLLOW_ARCH_TOKENS = (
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
    "grass",
    "earth",
    "ground",
    "rug",
    "carpet",
    "curtain",
    "drape",
    "person",
    "car",
)


def _free_gpu() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _collect_work_items(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Build deterministic ordered list of photo records before slicing by `shard_id`."""
    items: list[dict[str, Any]] = []

    if args.nano_banana_only:
        from run_nano_banana_eval import EVAL_DIR, NANO_BANANA_TASKS

        for t in NANO_BANANA_TASKS:
            sid = t["scene_id"]
            items.append(
                {
                    "photo_id": f"nb2_{sid}",
                    "source": "nano_banana_v2",
                    "prompt_hint": t["prompt"],
                    "local_image_path": str(EVAL_DIR / t["image"]),
                }
            )
        return items

    from datasets import load_dataset

    if args.local_images_dir:
        ldir = Path(args.local_images_dir)
        for idx, p in enumerate(sorted(ldir.glob("*.*"))):
            if p.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
                continue
            if idx >= args.hypersim_count:
                break
            items.append(
                {
                    "photo_id": f"local_{p.stem}",
                    "source": "local_hypersim",
                    "prompt_hint": p.stem.replace("_", " "),
                    "local_image_path": str(p),
                }
            )

    if args.interior_count > 0:
        print(f"[Dataset] Loading up to {args.interior_count} photos from ellljoy/interior-design ...")
        ds_int = load_dataset("ellljoy/interior-design", split="train", streaming=True)
        got = 0
        for row_idx, row in enumerate(ds_int):
            if got >= args.interior_count:
                break
            im = row.get("images") or row.get("image")
            if isinstance(im, list):
                im = im[0] if im else None
            if not isinstance(im, Image.Image):
                continue
            if min(im.size) < 512:
                continue
            desc = str(row.get("text") or row.get("caption") or row.get("prompt") or "interior room photograph")
            items.append(
                {
                    "photo_id": f"int_{row_idx:05d}",
                    "source": "ellljoy_interior_design",
                    "prompt_hint": desc[:240],
                    "pil_image": im.convert("RGB"),
                }
            )
            got += 1

    if args.ade20k_count > 0:
        print(f"[Dataset] Filtering up to {args.ade20k_count} outdoor/architectural photos from ADE20K ...")
        for hf_id in ("scene_parse_150", "zhoubolei/scene_parse_150"):
            try:
                ds_ade = load_dataset(hf_id, split="train", streaming=True)
                got = 0
                for row_idx, row in enumerate(ds_ade):
                    if got >= args.ade20k_count:
                        break
                    im = row.get("image")
                    if not isinstance(im, Image.Image) or min(im.size) < 512:
                        continue
                    scene_cat = str(row.get("scene_category") or "").lower()
                    if scene_cat and not any(tok in scene_cat for tok in _ADE20K_SCENE_ALLOW):
                        continue
                    items.append(
                        {
                            "photo_id": f"ade20k_{row_idx:06d}",
                            "source": "ade20k",
                            "prompt_hint": scene_cat.replace("_", " ") or "architectural scene",
                            "pil_image": im.convert("RGB"),
                            "inst_seg": row.get("instance_segmentation"),
                        }
                    )
                    got += 1
                break
            except Exception as exc:
                print(f"[Dataset] ADE20K source {hf_id} skipped ({exc})")

    return items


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
    cache = S3AssetCache(
        bucket=args.bucket,
        prefix=args.prefix,
        profile_name=args.aws_profile,
    )
    work_root = Path(args.work_dir)
    items_dir = work_root / "items"
    items_dir.mkdir(parents=True, exist_ok=True)

    all_items = _collect_work_items(args)
    my_items = [it for i, it in enumerate(all_items) if (i % args.num_shards) == args.shard_id]
    print(
        f"[S3 Precache] Shard {args.shard_id}/{args.num_shards}: {len(my_items)} assigned photos "
        f"(out of {len(all_items)} total) -> s3://{cache.bucket}/{cache.prefix}/"
    )

    pending_items: list[dict[str, Any]] = []
    shard_manifest: list[dict[str, Any]] = []
    for it in my_items:
        pid = it["photo_id"]
        if not args.force and cache.has_photo_item(pid):
            print(f"  [Skip S3 Hit] {pid} already committed in S3.")
            if args.pack_shard:
                meta = cache.download_photo_item(pid, work_root)
                shard_manifest.append(meta)
            continue
        pending_items.append(it)

    if not pending_items:
        print("[S3 Precache] All assigned photos in this shard are already cached in S3!")
        if args.pack_shard and shard_manifest:
            res = cache.pack_and_upload_shard(args.shard_id, items_dir, shard_manifest)
            print(f"[S3 Precache] Packed shard uploaded: {res}")
        return

    # Stage A: Save source images + run VLM / mask hero object detection in batch (VRAM-isolated)
    from run_hunyuan_scene_eval import (
        _detect_hero_objects_vlm,
        _generate_hunyuan3d_glbs,
        calibrate_glb_yaws_with_blender,
    )
    import run_hunyuan_scene_eval as rhe

    staging_imgs = work_root / "_staging_imgs"
    staging_crops = work_root / "_staging_crops"
    staging_glbs = work_root / "_staging_glbs"
    staging_imgs.mkdir(parents=True, exist_ok=True)

    pseudo_tasks: list[dict[str, Any]] = []
    for it in pending_items:
        pid = it["photo_id"]
        img_name = f"{pid}.jpg"
        dst_img = staging_imgs / img_name
        if "local_image_path" in it:
            im = Image.open(it["local_image_path"]).convert("RGB")
        else:
            im = it["pil_image"].convert("RGB")
        im.save(dst_img, quality=94)
        it["staged_image_path"] = str(dst_img)
        pseudo_tasks.append({"scene_id": pid, "image": img_name, "prompt": it["prompt_hint"]})

    orig_eval_dir = rhe.EVAL_DIR
    try:
        rhe.EVAL_DIR = staging_imgs
        all_dets = _detect_hero_objects_vlm(pseudo_tasks, crops_dir=staging_crops)
    finally:
        rhe.EVAL_DIR = orig_eval_dir

    # Stage B: Hunyuan3D-2 Shape + 20k Decimation + PBR Paint + Dielectric Fix + 4-Yaw Cycles Calibration
    all_dets = _generate_hunyuan3d_glbs(
        all_dets,
        glbs_dir=staging_glbs,
        paint_textures=not args.no_paint,
        use_mini=args.mini,
    )
    all_dets = calibrate_glb_yaws_with_blender(all_dets, glbs_dir=staging_glbs)

    # Stage C: Metric Depth Priors + Quality Gate + Atomic Per-Photo Upload to S3
    depth_extractor = MetricDepthPriorExtractor(mock_mode=False)
    uploaded_count = 0
    for it in pending_items:
        pid = it["photo_id"]
        pdir = items_dir / pid
        (pdir / "crops").mkdir(parents=True, exist_ok=True)
        (pdir / "glbs").mkdir(parents=True, exist_ok=True)

        im = Image.open(it["staged_image_path"]).convert("RGB")
        src_rel = "source.jpg"
        src_local = pdir / src_rel
        im.save(src_local, quality=94)

        raw_objs = all_dets.get(pid, [])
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
                    "glb_rel": glb_rel,
                    "crop_rel": crop_rel,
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
        print(f"  [S3 Committed] {pid:<28} ({len(valid_objs)} valid GLBs) -> {s3_uri}")

    depth_extractor.offload()
    _free_gpu()
    print(f"[S3 Precache] Uploaded {uploaded_count} newly processed photos to s3://{cache.bucket}/{cache.prefix}/items/")

    if args.pack_shard and shard_manifest:
        packed = cache.pack_and_upload_shard(args.shard_id, items_dir, shard_manifest)
        print(f"[S3 Precache] Packed shard_{args.shard_id:02d} uploaded: {packed}")


def main() -> None:
    p = argparse.ArgumentParser(description="Sharded offline Hunyuan3D-2 + Metric Depth S3 dataset pre-cacher")
    p.add_argument("--bucket", default=DEFAULT_S3_BUCKET, help="Target S3 bucket")
    p.add_argument("--prefix", default=DEFAULT_S3_PREFIX, help="Target S3 key prefix")
    p.add_argument("--aws-profile", default=None, help="Optional local AWS CLI profile (e.g. img2cad-vast)")
    p.add_argument("--work-dir", default="/workspace/s3_precache_work", help="Local scratch directory")
    p.add_argument("--shard-id", type=int, default=0, help="0-indexed worker shard ID")
    p.add_argument("--num-shards", type=int, default=1, help="Total parallel Vast.ai shards")
    p.add_argument("--nano-banana-only", action="store_true", help="Only cache the 12 Nano Banana v2 benchmark photos")
    p.add_argument("--local-images-dir", default=None, help="Optional local Hypersim/photo folder")
    p.add_argument("--hypersim-count", type=int, default=525, help="Max photos from --local-images-dir")
    p.add_argument("--interior-count", type=int, default=525, help="Max photos from ellljoy/interior-design")
    p.add_argument("--ade20k-count", type=int, default=450, help="Max architectural/outdoor photos from ADE20K")
    p.add_argument("--no-paint", action="store_true", help="Disable Hunyuan3D-2 PBR texture painting")
    p.add_argument("--mini", action="store_true", help="Use Hunyuan3D-2mini-turbo")
    p.add_argument("--pack-shard", action="store_true", help="Also pack & upload packed/shard_XX.tar.gz at end")
    p.add_argument("--force", action="store_true", help="Re-compute even if photo_id already exists in S3")
    run_shard(p.parse_args())


if __name__ == "__main__":
    main()
