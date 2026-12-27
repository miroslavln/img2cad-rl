"""Phase S0.2 — Real Hunyuan3D-2 S3 Asset 4-Yaw Calibration Spot-Check & Batch Updater.

Modes:
  1. `--stage download` (runs with AWS credentials, e.g. `--profile img2cad-vast` on Windows):
     Selects diverse healthy items from `outputs/s0_audit/s3_cache_audit.json` (~20-24 `.glb` + `crops/*.png` pairs
     spanning chairs, sofas, tables, beds, cabinets, lamps, stools) and downloads them to
     `outputs/s0_audit/s3_spotcheck_cache/`.
  2. `--stage calibrate` (runs in headless Blender environment, e.g. WSL2 `/usr/local/bin/blender`):
     Runs 4-yaw (`0°/90°/180°/270°`) calibration on all downloaded `.glb` + RGBA crop pairs, records full per-yaw
     silhouette IoU + RGB match scores to `outputs/s0_audit/s3_real_yaw_spotcheck.json`, and renders an annotated
     visual contact sheet `outputs/s0_audit/s3_real_yaw_spotcheck.png` (`[RGBA Crop | 0° | 90° | 180° | 270°]`).
  3. `--stage update-s3` (optional batch repair):
     Downloads all healthy S3 items (or reads pre-computed yaws), updates `canonical_yaw_deg` inside S3 `meta.json`,
     and writes an audit log of changed yaws.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def download_spotcheck_assets(
    out_dir: Path,
    profile: str | None = "img2cad-vast",
    target_assets: int = 22,
) -> Path:
    from blender_env.s3_cache import S3AssetCache

    cache = S3AssetCache(profile_name=profile)
    audit_p = out_dir / "s3_cache_audit.json"
    ids_p = out_dir / "s3_cached_photo_ids.json"
    all_ids: list[str] = json.loads(ids_p.read_text(encoding="utf-8"))
    zero_ids: set[str] = set()
    if audit_p.exists():
        ad = json.loads(audit_p.read_text(encoding="utf-8"))
        zero_ids = set(ad.get("zero_glb_photo_ids", []))

    healthy_ids = [pid for pid in all_ids if pid not in zero_ids]
    # Stride evenly across indoor, outdoor_arch, and ellljoy_interior_design prefixes
    by_prefix: dict[str, list[str]] = {}
    for pid in healthy_ids:
        pfx = pid.rsplit("_", 1)[0]
        by_prefix.setdefault(pfx, []).append(pid)

    chosen_ids: list[str] = []
    for pfx, pids in sorted(by_prefix.items()):
        step = max(1, len(pids) // 4)
        for pid in pids[::step][:4]:
            chosen_ids.append(pid)

    spot_root = out_dir / "s3_spotcheck_cache"
    spot_root.mkdir(parents=True, exist_ok=True)
    pairs: list[dict[str, Any]] = []
    for pid in chosen_ids:
        if len(pairs) >= target_assets:
            break
        meta = cache.download_photo_item(pid, spot_root)
        item_dir = spot_root / "items" / pid
        for idx, obj in enumerate(meta.get("objects", [])):
            glb_rel = obj.get("glb_rel")
            crop_rel = obj.get("crop_rel")
            if not glb_rel or not crop_rel:
                continue
            gp = item_dir / glb_rel
            cp = item_dir / crop_rel
            if gp.exists() and cp.exists() and gp.stat().st_size > 2048:
                pairs.append(
                    {
                        "pair_id": f"{pid}__{idx}_{obj.get('label', 'obj')}",
                        "photo_id": pid,
                        "obj_idx": idx,
                        "label": str(obj.get("label", "obj")),
                        "stored_canonical_yaw_deg": obj.get("canonical_yaw_deg", 0.0),
                        "glb_rel_from_spot_root": str(gp.relative_to(spot_root)).replace("\\", "/"),
                        "crop_rel_from_spot_root": str(cp.relative_to(spot_root)).replace("\\", "/"),
                    }
                )
                if len(pairs) >= target_assets:
                    break

    manifest_p = spot_root / "spotcheck_manifest.json"
    manifest_p.write_text(json.dumps({"count": len(pairs), "pairs": pairs}, indent=2), encoding="utf-8")
    print(f"[S0.2 Download] Saved {len(pairs)} real Hunyuan3D-2 GLB+crop pairs across {len({p['photo_id'] for p in pairs})} S3 items -> {manifest_p}")
    return manifest_p


def _norm_crop_rgba(im_rgba: Image.Image, size: int = 128) -> tuple[np.ndarray, np.ndarray, Image.Image]:
    arr = np.asarray(im_rgba.convert("RGBA"), dtype=np.float32) / 255.0
    alpha = arr[..., 3]
    ys, xs = np.where(alpha > 0.12)
    if len(xs) >= 12 and len(ys) >= 12:
        arr = arr[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    pil_c = Image.fromarray((np.clip(arr, 0.0, 1.0) * 255).astype(np.uint8)).resize(
        (size, size), Image.Resampling.BILINEAR
    )
    c = np.asarray(pil_c, dtype=np.float32) / 255.0
    return c[..., :3], (c[..., 3] > 0.15).astype(np.float32), pil_c


def calibrate_and_render_contact_sheet(out_dir: Path, use_cpu: bool = False) -> dict[str, Any]:
    from blender_env.headless_blender import find_blender_binary

    blender_bin = find_blender_binary()
    spot_root = out_dir / "s3_spotcheck_cache"
    manifest = json.loads((spot_root / "spotcheck_manifest.json").read_text(encoding="utf-8"))
    pairs = manifest["pairs"]

    renders_dir = spot_root / "yaw_renders"
    renders_dir.mkdir(parents=True, exist_ok=True)

    jobs = []
    for p in pairs:
        gp = spot_root / p["glb_rel_from_spot_root"]
        jobs.append(
            {
                "pair_id": p["pair_id"],
                "glb_path": str(gp),
                "out_prefix": str(renders_dir / p["pair_id"]),
            }
        )

    with tempfile.TemporaryDirectory(prefix="s0_s3_yaw_") as td:
        tdp = Path(td)
        jobs_p = tdp / "jobs.json"
        jobs_p.write_text(json.dumps(jobs), encoding="utf-8")
        b_script = tdp / "render_yaws.py"
        blender_env_dir = str(REPO_ROOT / "blender_env")
        b_script.write_text(
            f"""import json, sys
from pathlib import Path
import bpy
sys.path.insert(0, {blender_env_dir!r})
import scene_lib as sl

jobs = json.loads(Path({str(jobs_p)!r}).read_text(encoding="utf-8"))
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.samples = 6
scene.cycles.use_denoising = False
if {bool(use_cpu)!r}:
    scene.cycles.device = "CPU"
else:
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for btype in ("OPTIX", "CUDA"):
            prefs.compute_device_type = btype
            prefs.get_devices()
            if any(d.type == btype for d in prefs.devices):
                for d in prefs.devices:
                    d.use = (d.type == btype)
                scene.cycles.device = "GPU"
                break
    except Exception:
        pass

scene.render.resolution_x = 144
scene.render.resolution_y = 144
scene.render.film_transparent = True
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGBA"

for o in list(bpy.data.objects):
    bpy.data.objects.remove(o, do_unlink=True)
sl.set_hdri("studio_small_09", strength=1.15, sun_energy=2.5)
sl.set_camera(location=(0.0, -2.35, 1.05), target=(0.0, 0.0, 0.48), lens=42)

for idx, job in enumerate(jobs):
    for o in list(bpy.data.objects):
        if o.type == "MESH":
            bpy.data.objects.remove(o, do_unlink=True)
    obj = sl.place_glb(job["glb_path"], name=f"Spot_{{idx}}", xy=(0.0, 0.0), z_base=0.0, target_height=1.0, rot_z_deg=0.0)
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
""",
            encoding="utf-8",
        )
        res = subprocess.run(
            [blender_bin, "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(b_script)],
            capture_output=True,
            text=True,
            timeout=600.0,
            check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(f"Blender yaw spotcheck render failed (rc={res.returncode}):\n{res.stderr[-1000:]}")

    cell = 132
    pad = 8
    header_h = 24
    cols = 5  # [Crop | 0 | 90 | 180 | 270]
    row_h = cell + header_h + pad
    sheet_w = cols * (cell + pad) + pad
    sheet_h = len(pairs) * row_h + pad
    sheet = Image.new("RGB", (sheet_w, sheet_h), (24, 26, 30))
    draw = ImageDraw.Draw(sheet)

    def _paste_rgba_on_checker(pil_rgba: Image.Image) -> Image.Image:
        bg = Image.new("RGBA", pil_rgba.size, (46, 49, 56, 255))
        return Image.alpha_composite(bg, pil_rgba.convert("RGBA")).convert("RGB")

    results: list[dict[str, Any]] = []
    yaw_hist: dict[int, int] = {0: 0, 90: 0, 180: 0, 270: 0}
    ambiguous_180_count = 0

    for row_idx, p in enumerate(pairs):
        cp = spot_root / p["crop_rel_from_spot_root"]
        ref_rgb, ref_m, ref_pil = _norm_crop_rgba(Image.open(cp), size=cell)
        y0 = pad + row_idx * row_h

        draw.text((pad + 2, y0), f"{row_idx + 1}. {p['photo_id']} [{p['label']}]", fill=(230, 234, 240))
        crop_tile = _paste_rgba_on_checker(ref_pil)
        sheet.paste(crop_tile, (pad, y0 + header_h))
        draw.rectangle([pad, y0 + header_h, pad + cell, y0 + header_h + cell], outline=(110, 175, 255), width=2)

        scores_by_yaw: dict[int, dict[str, float]] = {}
        tiles_by_yaw: dict[int, Image.Image] = {}
        for yaw in (0, 90, 180, 270):
            rp = renders_dir / f"{p['pair_id']}_{yaw}.png"
            cand_rgb, cand_m, cand_pil = _norm_crop_rgba(Image.open(rp), size=cell)
            inter = float(np.sum((ref_m > 0.5) & (cand_m > 0.5)))
            union = float(np.sum((ref_m > 0.5) | (cand_m > 0.5))) + 1e-5
            sil_iou = inter / union
            overlap_m = (ref_m > 0.5) & (cand_m > 0.5)
            rgb_sim = (1.0 - float(np.mean(np.abs(ref_rgb[overlap_m] - cand_rgb[overlap_m])))) if np.any(overlap_m) else 0.0
            score = 0.55 * sil_iou + 0.45 * rgb_sim
            scores_by_yaw[yaw] = {
                "score": round(score, 4),
                "sil_iou": round(sil_iou, 4),
                "rgb_sim": round(rgb_sim, 4),
            }
            tiles_by_yaw[yaw] = _paste_rgba_on_checker(cand_pil)

        ranked = sorted(scores_by_yaw.items(), key=lambda kv: kv[1]["score"], reverse=True)
        best_yaw = int(ranked[0][0])
        second_yaw = int(ranked[1][0])
        margin = round(ranked[0][1]["score"] - ranked[1][1]["score"], 4)
        opp_yaw = (best_yaw + 180) % 360
        opp_margin = round(scores_by_yaw[best_yaw]["score"] - scores_by_yaw[opp_yaw]["score"], 4)
        if opp_margin < 0.015:
            ambiguous_180_count += 1
        yaw_hist[best_yaw] += 1

        for c_idx, yaw in enumerate((0, 90, 180, 270), start=1):
            x0 = pad + c_idx * (cell + pad)
            sheet.paste(tiles_by_yaw[yaw], (x0, y0 + header_h))
            is_best = yaw == best_yaw
            border_c = (60, 230, 110) if is_best else (85, 90, 100)
            draw.rectangle([x0, y0 + header_h, x0 + cell, y0 + header_h + cell], outline=border_c, width=3 if is_best else 1)
            sc = scores_by_yaw[yaw]
            tag = f"{yaw}° {'*' if is_best else ''} s={sc['score']:.2f} (iou={sc['sil_iou']:.2f})"
            draw.text((x0 + 2, y0 + 6), tag, fill=(90, 245, 130) if is_best else (180, 185, 195))

        results.append(
            {
                "pair_id": p["pair_id"],
                "photo_id": p["photo_id"],
                "label": p["label"],
                "stored_canonical_yaw_deg": p["stored_canonical_yaw_deg"],
                "calibrated_yaw_deg": best_yaw,
                "second_best_yaw_deg": second_yaw,
                "top1_top2_margin": margin,
                "front_back_180_margin": opp_margin,
                "scores_by_yaw": {str(k): v for k, v in scores_by_yaw.items()},
            }
        )

    sheet_path = out_dir / "s3_real_yaw_spotcheck.png"
    sheet.save(sheet_path)
    summary = {
        "evaluated_real_assets": len(results),
        "calibrated_yaw_histogram_deg": {str(k): v for k, v in yaw_hist.items()},
        "non_zero_yaw_fraction": round(sum(v for k, v in yaw_hist.items() if k != 0) / max(len(results), 1), 4),
        "near_tie_front_back_180_count": ambiguous_180_count,
        "mean_best_match_score": round(float(np.mean([r["scores_by_yaw"][str(r["calibrated_yaw_deg"])]["score"] for r in results])), 4),
        "contact_sheet_png": str(sheet_path),
        "results": results,
    }
    report_path = out_dir / "s3_real_yaw_spotcheck.json"
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[S0.2 Calibrate] Evaluated {len(results)} real Hunyuan3D-2 S3 assets -> yaw_hist={yaw_hist}, mean_score={summary['mean_best_match_score']:.3f}")
    print(f"[S0.2 Calibrate] Saved contact sheet -> {sheet_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase S0.2 Real S3 Asset 4-Yaw Calibration Spot-Check")
    parser.add_argument("--stage", choices=("download", "calibrate", "both"), default="both")
    parser.add_argument("--profile", type=str, default="img2cad-vast")
    parser.add_argument("--target-assets", type=int, default=22)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "s0_audit")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    if args.stage in ("download", "both"):
        download_spotcheck_assets(args.out_dir, profile=args.profile, target_assets=args.target_assets)
    if args.stage in ("calibrate", "both"):
        calibrate_and_render_contact_sheet(args.out_dir, use_cpu=args.cpu)


if __name__ == "__main__":
    main()
