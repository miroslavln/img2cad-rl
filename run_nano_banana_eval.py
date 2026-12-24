"""Evaluate `scene_lib` + Poly Haven PBR/HDRI/model baselines (or a trained LoRA adapter)
against the photorealistic Nano Banana reference eval set (`eval_sets/nano_banana/`).

Scores every generated Blender scene with the full Phase 3 reward (Physics + Completeness +
Camera/Exposure + Foreground-Weighted SSIM/Sobel + CLIP Image-to-Image + Visual Guard)
and saves a side-by-side contact sheet (`Target | Render`) + JSON report.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any, Optional

from PIL import Image, ImageDraw

from blender_env.headless_blender import execute_headless_blender, find_blender_binary
from blender_env.reward import BlenderSceneSpec, evaluate_blender_scene_result

EVAL_DIR = Path(__file__).resolve().parent / "eval_sets" / "nano_banana"
OUT_DIR = Path(__file__).resolve().parent / "outputs" / "nano_banana_eval"

NANO_BANANA_TASKS: list[dict[str, Any]] = [
    {
        "scene_id": "modern_dining_room",
        "image": "modern_dining_room.png",
        "prompt": (
            "Modern minimalist dining room with dark slate tile floor, warm plaster back wall, "
            "central oak dining table, two flanking teal upholstered chairs, and a polished brass vase."
        ),
        "min_objects": 6,
        "min_materials": 4,
        "required_keywords": ["floor", "wall", "table", "chair", "vase"],
        "baseline_script": """import scene_lib as sl

sl.set_hdri("brown_photostudio_02", strength=1.1, sun_energy=3.2)
sl.set_camera(location=(3.8, -4.1, 2.3), target=(0.0, 0.1, 0.85), lens=40)

m_floor = sl.pbr_mat("SlateFloorMat", color=(0.18, 0.20, 0.23), roughness=0.55, polyhaven_tex="concrete_floor_02", uv_scale=1.5)
m_wall = sl.pbr_mat("PlasterWallMat", color=(0.82, 0.79, 0.74), roughness=0.78, polyhaven_tex="plastered_wall", uv_scale=1.2)
m_oak = sl.pbr_mat("OakTableMat", color=(0.56, 0.36, 0.19), roughness=0.38, polyhaven_tex="wood_floor_deck", uv_scale=2.0)
m_teal = sl.pbr_mat("TealChairMat", color=(0.12, 0.40, 0.46), roughness=0.72, polyhaven_tex="fabric_pattern_07", uv_scale=3.0)
m_leg = sl.pbr_mat("DarkLegMat", color=(0.18, 0.14, 0.10), roughness=0.42)
m_brass = sl.pbr_mat("BrassVaseMat", color=(0.90, 0.68, 0.22), metallic=0.94, roughness=0.14)

sl.add_floor("SlateFloor", size=(8.0, 8.0), mat=m_floor)
sl.add_wall("PlasterWall", xy=(0.0, 2.2), width=8.0, height=3.2, mat=m_wall)
z_top = sl.add_table("OakDiningTable", xy=(0.0, 0.0), size=(1.65, 0.95, 0.78), top_mat=m_oak, leg_mat=m_oak)
sl.add_chair("TealChairLeft", xy=(-1.18, 0.0), rot_z_deg=-90, seat_mat=m_teal, leg_mat=m_leg)
sl.add_chair("TealChairRight", xy=(1.18, 0.0), rot_z_deg=90, seat_mat=m_teal, leg_mat=m_leg)
sl.place_polyhaven_model(
    "brass_vase_01",
    name="BrassCenterpieceVase",
    xy=(0.0, 0.0),
    z_base=z_top,
    target_height=0.36,
    fallback_fn=lambda: sl.add_sphere("BrassCenterpieceVase", xy=(0.0, 0.0), radius=0.18, z_base=z_top, mat=m_brass),
)
""",
    },
    {
        "scene_id": "stone_courtyard_arch",
        "image": "stone_courtyard_arch.png",
        "prompt": (
            "Sunlit limestone courtyard monument with stone plaza floor, two tall cylindrical limestone pillars "
            "supporting a rectangular stone lintel arch, and a dark granite cylindrical plinth holding a polished bronze sphere."
        ),
        "min_objects": 6,
        "min_materials": 4,
        "required_keywords": ["floor", "pillar", "lintel", "plinth", "bronze"],
        "baseline_script": """import scene_lib as sl

sl.set_hdri("kloofendal_48d_partly_cloudy_puresky", strength=1.0, sun_energy=4.5, sun_rot_deg=(46, 12, 36))
sl.set_camera(location=(4.4, -4.6, 2.5), target=(0.0, 0.1, 1.15), lens=42)

m_plaza = sl.pbr_mat("CourtyardFloorMat", color=(0.54, 0.52, 0.47), roughness=0.78, polyhaven_tex="concrete_floor_02", uv_scale=1.2)
m_stone = sl.pbr_mat("LimestoneArchMat", color=(0.78, 0.74, 0.66), roughness=0.72, polyhaven_tex="limestone_wall", uv_scale=1.5)
m_granite = sl.pbr_mat("GranitePlinthMat", color=(0.26, 0.28, 0.31), roughness=0.42)
m_bronze = sl.pbr_mat("BronzeOrbMat", color=(0.82, 0.52, 0.22), metallic=0.92, roughness=0.16)

sl.add_floor("CourtyardFloor", size=(10.0, 10.0), mat=m_plaza)
sl.add_arch("LimestoneArch", xy=(0.0, 0.55), span=2.2, pillar_h=2.3, pillar_r=0.25, lintel_h=0.38, mat=m_stone)
sl.add_cyl("GranitePlinth", xy=(0.0, -0.55), radius=0.44, height=0.72, z_base=0.0, mat=m_granite)
sl.add_sphere("BronzeSphere", xy=(0.0, -0.55), radius=0.34, z_base=0.72, mat=m_bronze)
""",
    },
    {
        "scene_id": "gallery_sculpture_hall",
        "image": "gallery_sculpture_hall.png",
        "prompt": (
            "Contemporary art museum gallery with dark gray concrete floor and three stepped white cylindrical pedestals "
            "holding glossy cobalt blue, polished gold, and matte terracotta spherical sculptures."
        ),
        "min_objects": 7,
        "min_materials": 5,
        "required_keywords": ["floor", "pedestal", "cobalt", "gold", "terracotta"],
        "baseline_script": """import scene_lib as sl

sl.set_hdri("studio_small_09", strength=0.95, sun_energy=2.8)
sl.set_camera(location=(3.7, -4.2, 2.2), target=(0.0, 0.0, 0.95), lens=44)

m_floor = sl.pbr_mat("GalleryConcreteFloorMat", color=(0.20, 0.21, 0.24), roughness=0.52, polyhaven_tex="concrete_floor_02", uv_scale=1.4)
m_wall = sl.pbr_mat("GalleryWallMat", color=(0.86, 0.86, 0.84), roughness=0.75)
m_ped = sl.pbr_mat("WhitePedestalMat", color=(0.90, 0.90, 0.88), roughness=0.28)
m_cobalt = sl.pbr_mat("CobaltMat", color=(0.14, 0.38, 0.88), metallic=0.35, roughness=0.14)
m_gold = sl.pbr_mat("GoldMat", color=(0.95, 0.74, 0.22), metallic=0.96, roughness=0.10)
m_clay = sl.pbr_mat("TerracottaMat", color=(0.76, 0.34, 0.22), roughness=0.62)

sl.add_floor("GalleryFloor", size=(9.0, 9.0), mat=m_floor)
sl.add_wall("GalleryWall", xy=(0.0, 2.4), width=9.0, height=3.4, mat=m_wall)
sl.add_cyl("PedestalLeft", xy=(-1.2, 0.15), radius=0.40, height=0.72, z_base=0.0, mat=m_ped)
sl.add_cyl("PedestalCenter", xy=(0.0, 0.0), radius=0.46, height=1.12, z_base=0.0, mat=m_ped)
sl.add_cyl("PedestalRight", xy=(1.2, 0.15), radius=0.40, height=0.52, z_base=0.0, mat=m_ped)
sl.add_sphere("CobaltSculpt", xy=(-1.2, 0.15), radius=0.28, z_base=0.72, mat=m_cobalt)
sl.add_sphere("GoldSculpt", xy=(0.0, 0.0), radius=0.34, z_base=1.12, mat=m_gold)
sl.add_sphere("TerracottaSculpt", xy=(1.2, 0.15), radius=0.26, z_base=0.52, mat=m_clay)
""",
    },
    {
        "scene_id": "cozy_living_lounge",
        "image": "cozy_living_lounge.png",
        "prompt": (
            "Cozy modern living room with warm hardwood oak floor, navy blue fabric sofa against the back wall, "
            "low walnut wood coffee table in front, and a tall brushed brass standing floor lamp with cream fabric shade."
        ),
        "min_objects": 6,
        "min_materials": 4,
        "required_keywords": ["floor", "sofa", "table", "lamp"],
        "baseline_script": """import scene_lib as sl

sl.set_hdri("photo_studio_loft_hall", strength=1.0, sun_energy=3.0)
sl.set_camera(location=(4.0, -4.1, 2.3), target=(0.15, 0.45, 0.75), lens=40)

m_floor = sl.pbr_mat("OakHardwoodFloorMat", color=(0.50, 0.34, 0.20), roughness=0.45, polyhaven_tex="wood_floor_deck", uv_scale=1.8)
m_wall = sl.pbr_mat("WarmWallMat", color=(0.84, 0.81, 0.76), roughness=0.76, polyhaven_tex="plastered_wall", uv_scale=1.2)
m_sofa = sl.pbr_mat("NavySofaMat", color=(0.14, 0.22, 0.42), roughness=0.76, polyhaven_tex="fabric_pattern_07", uv_scale=3.0)
m_walnut = sl.pbr_mat("WalnutTableMat", color=(0.34, 0.20, 0.11), roughness=0.34, polyhaven_tex="dark_wood", uv_scale=2.0)
m_brass = sl.pbr_mat("BrassLampMat", color=(0.88, 0.68, 0.24), metallic=0.92, roughness=0.18)
m_shade = sl.pbr_mat("CreamShadeMat", color=(0.95, 0.91, 0.80), roughness=0.65)

sl.add_floor("HardwoodFloor", size=(8.5, 8.5), mat=m_floor)
sl.add_wall("LoungeWall", xy=(0.0, 2.1), width=8.5, height=3.2, mat=m_wall)
sl.add_sofa("NavySofa", xy=(0.0, 1.15), width=2.2, depth=0.88, seat_h=0.44, back_h=0.46, mat=m_sofa)
sl.add_table("WalnutCoffeeTable", xy=(0.0, -0.25), size=(1.35, 0.68, 0.42), top_thick=0.05, leg_w=0.05, top_mat=m_walnut, leg_mat=m_walnut)
sl.add_floor_lamp("BrassFloorLamp", xy=(1.55, 1.15), height=1.85, metal_mat=m_brass, shade_mat=m_shade)
""",
    },
]


def write_manifest() -> Path:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = EVAL_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(NANO_BANANA_TASKS, indent=2), encoding="utf-8")
    return manifest_path


def save_contact_sheet(rows: list[tuple[str, str, Path, Optional[Path]]], out_path: Path) -> None:
    tile_w = 320
    header_h = 50
    cols = 2
    canvas = Image.new("RGB", (tile_w * cols, (tile_w + header_h) * len(rows)), (241, 245, 249))
    draw = ImageDraw.Draw(canvas)
    for r, (title, subtitle, tgt_p, ren_p) in enumerate(rows):
        y0 = r * (tile_w + header_h)
        # Left: Nano Banana Photoreal Target
        draw.rectangle([(0, y0), (tile_w - 2, y0 + header_h - 2)], fill=(15, 23, 42))
        draw.text((8, y0 + 8), f"NANO BANANA TARGET: {title}", fill=(248, 250, 252))
        draw.text((8, y0 + 28), "Photorealistic reference image", fill=(148, 163, 184))
        im_t = Image.open(tgt_p).convert("RGB").resize((tile_w - 8, tile_w - 8), Image.Resampling.LANCZOS)
        canvas.paste(im_t, (4, y0 + header_h + 4))

        # Right: Headless Blender + Poly Haven render
        x0 = tile_w
        draw.rectangle([(x0, y0), (x0 + tile_w - 2, y0 + header_h - 2)], fill=(15, 23, 42))
        draw.text((x0 + 8, y0 + 8), f"BLENDER scene_lib + Poly Haven", fill=(248, 250, 252))
        draw.text((x0 + 8, y0 + 28), subtitle[:46], fill=(148, 163, 184))
        if ren_p and ren_p.exists():
            im_r = Image.open(ren_p).convert("RGB").resize((tile_w - 8, tile_w - 8), Image.Resampling.LANCZOS)
            canvas.paste(im_r, (x0 + 4, y0 + header_h + 4))
        else:
            draw.rectangle([(x0 + 4, y0 + header_h + 4), (x0 + tile_w - 4, y0 + header_h + tile_w - 4)], fill=(254, 242, 242))
            draw.text((x0 + 16, y0 + header_h + 30), "RENDER FAILED", fill=(153, 27, 27))
    canvas.save(out_path)


def _generate_from_adapter(adapter_dir: Path, tasks: list[dict[str, Any]], max_new_tokens: int = 768) -> dict[str, str]:
    import gc
    import torch
    from unsloth import FastVisionModel
    from blender_env.dataset import BLENDER_SYSTEM_PROMPT
    from blender_env.reward import _extract_python_code

    model, processor = FastVisionModel.from_pretrained(model_name=str(adapter_dir), load_in_4bit=True)
    FastVisionModel.for_inference(model)
    if hasattr(processor, "image_processor") and hasattr(processor.image_processor, "size"):
        processor.image_processor.size["shortest_edge"] = 256 * 256
        processor.image_processor.size["longest_edge"] = 384 * 384

    device = next(model.parameters()).device
    scripts: dict[str, str] = {}
    for task in tasks:
        tgt_im = Image.open(EVAL_DIR / task["image"]).convert("RGB")
        user_text = (
            f"Instruction: {task['prompt']}\n\n"
            "Reconstruct the 3D Blender scene shown in the target image and instruction using `scene_lib` (`import scene_lib as sl`). "
            "Output a single ```python ... ``` block."
        )
        msgs = [
            {"role": "system", "content": [{"type": "text", "text": BLENDER_SYSTEM_PROMPT}]},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user_text}]},
        ]
        prompt_str = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[prompt_str], images=[tgt_im], return_tensors="pt")
        inputs = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inputs.items()}
        with torch.inference_mode():
            out_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        gen = processor.decode(out_ids[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        scripts[task["scene_id"]] = _extract_python_code(gen)

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return scripts


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate scene_lib + Poly Haven or a trained LoRA adapter against the Nano Banana eval set")
    parser.add_argument("--samples", type=int, default=24, help="Cycles samples per render")
    parser.add_argument("--resolution", type=int, default=320, help="Square render resolution")
    parser.add_argument("--adapter", type=str, default=None, help="Optional trained LoRA adapter directory to evaluate instead of baseline scripts")
    parser.add_argument("--out-dir", type=str, default=str(OUT_DIR), help="Directory for rendered PNGs, contact sheet, and JSON report")
    parser.add_argument("--no-image-embed", action="store_true", help="Disable CLIP image-to-image scoring (offline mode)")
    args = parser.parse_args()

    write_manifest()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Using Headless Blender binary: {find_blender_binary()}")

    adapter_scripts: Optional[dict[str, str]] = None
    if args.adapter:
        print(f"Generating scripts from LoRA adapter: {args.adapter} ...")
        adapter_scripts = _generate_from_adapter(Path(args.adapter), NANO_BANANA_TASKS)

    sheet_rows: list[tuple[str, str, Path, Optional[Path]]] = []
    report_items: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    for task in NANO_BANANA_TASKS:
        sid = task["scene_id"]
        tgt_p = EVAL_DIR / task["image"]
        assert tgt_p.exists(), f"Missing Nano Banana target image: {tgt_p}"
        tgt_im = Image.open(tgt_p).convert("RGB")

        code = adapter_scripts[sid] if adapter_scripts is not None else task["baseline_script"]
        (out_dir / f"{sid}_script.py").write_text(code, encoding="utf-8")

        out_png = out_dir / f"{sid}_render.png"
        t_s = time.perf_counter()
        res = execute_headless_blender(
            code,
            render_out_path=out_png,
            samples=args.samples,
            resolution=args.resolution,
            auto_light=False,
            timeout_s=90.0,
        )
        dt = time.perf_counter() - t_s
        spec = BlenderSceneSpec(
            prompt=task["prompt"],
            min_objects=task["min_objects"],
            min_materials=task["min_materials"],
            required_keywords=tuple(task["required_keywords"]),
            target_image=tgt_im,
        )
        rb = evaluate_blender_scene_result(res, spec=spec, use_image_embed=not args.no_image_embed)
        print(
            f"  {sid:<24} | ok={res.ok} | R={rb.total:.4f} | "
            f"phys={rb.r_physics:.3f} comp={rb.r_completeness:.3f} cam={rb.r_camera_light:.3f} "
            f"vis={rb.r_visual:.3f} exp={rb.r_exposure:.3f} | meshes={res.mesh_count} mats={res.material_count} [{dt:.1f}s]"
        )
        if not res.ok:
            print(f"    ERROR: {res.error}")

        sub = f"R={rb.total:.3f} | phys={rb.r_physics:.2f} cam={rb.r_camera_light:.2f} vis={rb.r_visual:.2f}"
        sheet_rows.append((sid, sub, tgt_p, out_png if res.ok else None))
        report_items.append(
            {
                "scene_id": sid,
                "target_image": str(tgt_p),
                "render_image": str(out_png) if res.ok else None,
                "ok": res.ok,
                "error": res.error,
                "elapsed_s": round(dt, 2),
                "reward": rb.to_dict(),
            }
        )

    sheet_path = out_dir / "nano_banana_contact_sheet.png"
    save_contact_sheet(sheet_rows, sheet_path)
    summary = {
        "adapter": args.adapter,
        "total_runtime_s": round(time.perf_counter() - t0, 2),
        "mean_reward": round(sum(x["reward"]["total"] for x in report_items) / len(report_items), 4),
        "compile_rate": round(sum(1.0 for x in report_items if x["ok"]) / len(report_items), 4),
        "contact_sheet": str(sheet_path),
        "items": report_items,
    }
    (out_dir / "nano_banana_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nMean Reward: {summary['mean_reward']:.4f} | Compile Rate: {summary['compile_rate']:.0%}")
    print(f"Saved Nano Banana contact sheet -> {sheet_path}")


if __name__ == "__main__":
    main()
