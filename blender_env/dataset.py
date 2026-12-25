"""Blender (`bpy` / `scene_lib`) GRPO RL dataset builder:
  1. Compact photorealistic `scene_lib` + CC0 Poly Haven HDRI / PBR texture / GLTF 3D model environments
     (guaranteed grounded at `z_base`, zero-collision, lit & framed, ~300-450 tokens per script).
  2. Optional Hugging Face loading from `FreedomIntelligence/BlendNet` with non-streaming fallback.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import io
import os
import random
import re
import tempfile
from pathlib import Path
from typing import Any

from datasets import Dataset
from PIL import Image

from .headless_blender import execute_headless_blender

BLENDER_SYSTEM_PROMPT = """You are an expert 3D technical artist writing compact Blender 4.2 Python scripts using `scene_lib` (`import scene_lib as sl`) to reconstruct photorealistic 3D environments from target images and instructions.

Available `scene_lib` (`sl`) API:
- Lighting & Camera (always call first):
  - `sl.set_hdri(asset_id, strength=1.0, sun_energy=3.0)` (HDRIs: "studio_small_09", "brown_photostudio_02", "kloofendal_48d_partly_cloudy_puresky", "photo_studio_loft_hall")
  - `sl.set_camera(location=(x, y, z), target=(tx, ty, tz), lens=40, dof_fstop=5.6)`
- PBR Materials:
  - `sl.pbr_mat(name, color=(r, g, b), metallic=0.0, roughness=0.45, polyhaven_tex=None, uv_scale=1.0, tint_strength=0.35)`
  - Textures: "patterned_slate_tiles", "monastery_stone_floor", "plastered_wall", "grey_plaster", "clay_plaster", "wood_floor", "wood_floor_deck", "concrete_floor_02", "granite_tile", "marble_01", "terracotta_floor_tiles", "brick_4", "fabric_pattern_07", "fabric_leather_01"
- Enclosed Rooms, Sunlit Windows/Drapes, Sculpted 3D Assets & Grounded Geometry:
  - `sl.add_room(width=6.2, depth=5.6, height=3.1, floor_mat=..., wall_mat=..., window_side="right", window_light_energy=280.0, window_style="modern", curtains=False, ceiling_spots=0)`
    (`window_side` is a single string: `"right"`, `"left"`, or `"none"`; `window_style` is `"modern"`, `"factory"`, or `"arched"`; set `curtains=True` for sheer drapes!)
  - `sl.add_glass_conservatory(name="Conservatory", width=6.8, depth=7.2, height=3.6, floor_mat=...)` (airy wrought-iron & glass botanical greenhouse)
  - `sl.add_shoji_wall(name="ShojiWall", xy=(0.0, 2.35), width=5.4, height=2.55)` (Japanese cedar lattice & rice-paper sliding doors)
  - `obj = sl.place_glb(glb_path, name=..., xy=(x, y), z_base=0.0, target_height=..., rot_z_deg=0.0)` (place a custom Hunyuan3D-2 generated `.glb` hero mesh!)
  - `obj = sl.place_asset(asset_id, name=..., xy=(x, y), z_base=0.0, target_height=..., rot_z_deg=0.0, tint_color=None, tint_strength=0.75)`
    (Models: "WoodenTable_01", "round_wooden_table_01", "CoffeeTable_01", "industrial_coffee_table", "metal_office_desk", "ClassicNightstand_01", "GreenChair_01", "dining_chair_02", "ArmChair_01", "bar_chair_round_01", "painted_wooden_bench", "sofa_02", "sofa_03", "Shelf_01", "modern_wooden_cabinet", "desk_lamp_arm_01", "brass_vase_03", "ceramic_vase_01", "potted_plant_01", "potted_plant_02", "calathea_orbifolia_01", "fern_02", "planter_box_01", "Lantern_01")
  - `obj = sl.generate_asset(prompt, name=..., xy=(x, y), z_base=0.0, target_height=..., fallback_asset=...)` (Mode B: Hunyuan3D-2 bespoke hero mesh with Poly Haven fallback)
  - `b = sl.bounds(obj)` -> exact world AABB (`b["min_x"]`, `b["max_x"]`, `b["max_z"]`) for collision-free chair & tabletop placement!
  - `sl.add_rug(name, xy=(x, y), size=(w, d))` · `sl.add_wall_art(name, xy=(x, y), width=1.1, height=0.85, z_center=1.65)` · `sl.add_floor(...)` · `sl.add_box(...)` · `sl.add_cyl(..., bevel=0.01)` · `sl.add_sphere(...)`
  - `sl.add_floor_lamp(...)` · `sl.add_pendant_lamp(name, xy=(x, y), ceiling_z=3.1, drop=0.95)`
  - `sl.add_arch(...)` · `sl.add_colonnade(name, xy=(x, y), count=3, span=1.9, pillar_h=2.55, mat=...)`
  - `sl.add_bed(name, xy=(x, y), size=(1.75, 2.05, 0.50))` · `sl.add_kitchen_island(name, xy=(x, y), size=(2.25, 0.95, 0.92))`

Rules:
1. Output ONLY one executable Python block fenced with ```python ... ``` starting with `import scene_lib as sl`.
2. Always include `sl.set_hdri(...)` and `sl.set_camera(...)` at the top so the scene is well-lit and framed to match the target image.
3. Match the target image's layout, proportions, camera framing, and PBR colors/materials accurately with zero floating or colliding meshes.
4. Never call `bpy.ops.render.render()` or `bpy.ops.wm.quit_blender()`.
"""

PROCEDURAL_BLENDER_SCENES: list[dict[str, Any]] = [
    {
        "scene_id": "seed_dining_nook",
        "instruction": "Create a modern enclosed dining room with slate tile floor, warm plaster walls with window daylight, sculpted oak dining table, two teal upholstered chairs flanking the table, and a polished brass vase on top.",
        "keywords": ["floor", "wall", "table", "chair", "vase"],
        "script": """import scene_lib as sl

sl.set_hdri("brown_photostudio_02", strength=0.35, sun_energy=0.0)
sl.set_camera(location=(2.2, -3.1, 1.55), target=(0.0, 0.25, 0.72), lens=38, dof_fstop=5.6)

m_floor = sl.pbr_mat("SlateFloorMat", color=(0.24, 0.26, 0.29), roughness=0.45, polyhaven_tex="patterned_slate_tiles", uv_scale=0.9, tint_strength=0.55)
m_wall = sl.pbr_mat("PlasterWallMat", color=(0.91, 0.88, 0.82), roughness=0.80, polyhaven_tex="plastered_wall", uv_scale=0.8, tint_strength=0.35)
m_oak = sl.pbr_mat("OakTableMat", color=(0.64, 0.44, 0.25), roughness=0.38, polyhaven_tex="wood_floor", uv_scale=1.6, tint_strength=0.35)
m_brass = sl.pbr_mat("BrassVaseMat", color=(0.92, 0.72, 0.24), metallic=0.95, roughness=0.14)

sl.add_room(width=6.4, depth=5.6, height=3.1, floor_mat=m_floor, wall_mat=m_wall, window_side="right", window_light_energy=300.0)
tbl = sl.place_asset("WoodenTable_01", name="OakTable", xy=(0.0, 0.25), z_base=0.0, target_height=0.76, fallback_fn=lambda: sl.add_table("OakTable", xy=(0.0, 0.25), size=(1.65, 0.95, 0.76), top_mat=m_oak))
tb = sl.bounds(tbl)
sl.place_asset("GreenChair_01", name="ChairLeft", xy=(tb["min_x"] - 0.38, 0.25), z_base=0.0, target_height=0.82, rot_z_deg=90, tint_color=(0.10, 0.38, 0.46), tint_strength=0.82)
sl.place_asset("GreenChair_01", name="ChairRight", xy=(tb["max_x"] + 0.38, 0.25), z_base=0.0, target_height=0.82, rot_z_deg=-90, tint_color=(0.10, 0.38, 0.46), tint_strength=0.82)
sl.place_asset("brass_vase_03", name="BrassVase", xy=(0.0, 0.25), z_base=tb["max_z"], target_height=0.32, fallback_fn=lambda: sl.add_sphere("BrassVase", xy=(0.0, 0.25), radius=0.16, z_base=tb["max_z"], mat=m_brass))
""",
    },
    {
        "scene_id": "seed_courtyard_arch",
        "instruction": "Build a sunlit stone courtyard monument with stone plaza floor, classical limestone arch with stepped bases and capitals, and a dark granite plinth holding a polished bronze orb.",
        "keywords": ["floor", "pillar", "lintel", "plinth", "orb"],
        "script": """import scene_lib as sl

sl.set_hdri("kloofendal_48d_partly_cloudy_puresky", strength=1.1, rotation_z_deg=35, sun_energy=5.0, sun_rot_deg=(48, 10, 42))
sl.set_camera(location=(2.8, -4.3, 1.55), target=(0.0, 0.15, 1.30), lens=42, dof_fstop=5.6)

m_plaza = sl.pbr_mat("PlazaFloorMat", color=(0.76, 0.73, 0.67), roughness=0.72, polyhaven_tex="monastery_stone_floor", uv_scale=0.65, tint_strength=0.30)
m_stone = sl.pbr_mat("LimestoneMat", color=(0.82, 0.77, 0.69), roughness=0.76, polyhaven_tex="clay_plaster", uv_scale=0.9, tint_strength=0.35)
m_granite = sl.pbr_mat("GranitePlinthMat", color=(0.16, 0.18, 0.20), roughness=0.34, polyhaven_tex="granite_tile", uv_scale=1.5, tint_strength=0.65)
m_bronze = sl.pbr_mat("BronzeOrbMat", color=(0.80, 0.52, 0.22), metallic=0.94, roughness=0.14)

sl.add_floor("CourtyardFloor", size=(14.0, 14.0), mat=m_plaza)
sl.add_box("CourtyardWall", xy=(0.0, 3.6), size=(14.0, 0.35, 1.15), z_base=0.0, mat=m_stone, bevel=0.02)
sl.add_arch("LimestoneArch", xy=(0.0, 0.75), span=2.0, pillar_h=2.55, pillar_r=0.25, lintel_h=0.46, mat=m_stone)
sl.add_cyl("GranitePlinth", xy=(0.0, -0.55), radius=0.42, height=1.02, z_base=0.0, mat=m_granite, bevel=0.012)
sl.add_sphere("BronzeOrb", xy=(0.0, -0.55), radius=0.36, z_base=1.02, mat=m_bronze)
""",
    },
    {
        "scene_id": "seed_gallery_pedestals",
        "instruction": "Create an enclosed museum gallery with dark concrete floor, white walls, ceiling spotlights, and three stepped beveled white pedestals supporting cobalt, gold, and terracotta spherical sculptures.",
        "keywords": ["floor", "pedestal", "gold", "cobalt", "terracotta"],
        "script": """import scene_lib as sl

sl.set_hdri("studio_small_09", strength=0.30, sun_energy=0.0)
sl.set_camera(location=(2.1, -3.5, 1.45), target=(0.0, 0.15, 0.95), lens=40, dof_fstop=5.6)

m_floor = sl.pbr_mat("GalleryFloorMat", color=(0.24, 0.25, 0.27), roughness=0.38, polyhaven_tex="concrete_floor_02", uv_scale=0.85, tint_strength=0.45)
m_wall = sl.pbr_mat("GalleryWallMat", color=(0.91, 0.91, 0.89), roughness=0.78)
m_ped = sl.pbr_mat("WhitePedestalMat", color=(0.93, 0.93, 0.91), roughness=0.30)
m_cobalt = sl.pbr_mat("CobaltMat", color=(0.08, 0.24, 0.76), metallic=0.18, roughness=0.08)
m_gold = sl.pbr_mat("GoldMat", color=(0.96, 0.76, 0.22), metallic=0.98, roughness=0.07)
m_clay = sl.pbr_mat("TerracottaMat", color=(0.74, 0.34, 0.20), roughness=0.68)

sl.add_room(width=6.6, depth=6.0, height=3.4, floor_mat=m_floor, wall_mat=m_wall, window_side="right", window_light_energy=190.0, ceiling_spots=3)
sl.add_cyl("PedestalLeft", xy=(-1.18, 0.20), radius=0.36, height=0.82, z_base=0.0, mat=m_ped, bevel=0.008)
sl.add_cyl("PedestalCenter", xy=(0.0, 0.10), radius=0.40, height=1.18, z_base=0.0, mat=m_ped, bevel=0.008)
sl.add_cyl("PedestalRight", xy=(1.18, 0.20), radius=0.36, height=0.56, z_base=0.0, mat=m_ped, bevel=0.008)
sl.add_sphere("CobaltSculpt", xy=(-1.18, 0.20), radius=0.28, z_base=0.82, mat=m_cobalt)
sl.add_sphere("GoldSculpt", xy=(0.0, 0.10), radius=0.33, z_base=1.18, mat=m_gold)
sl.add_sphere("TerracottaSculpt", xy=(1.18, 0.20), radius=0.26, z_base=0.56, mat=m_clay)
""",
    },
    {
        "scene_id": "seed_living_lounge",
        "instruction": "Design a cozy enclosed living room lounge with warm oak hardwood floor, plaster walls with window daylight, sculpted navy sofa, wooden coffee table, and standing brass floor lamp.",
        "keywords": ["floor", "sofa", "table", "lamp"],
        "script": """import scene_lib as sl

sl.set_hdri("photo_studio_loft_hall", strength=0.30, sun_energy=0.0)
sl.set_camera(location=(1.9, -3.1, 1.35), target=(0.05, 0.55, 0.72), lens=38, dof_fstop=4.5)

m_floor = sl.pbr_mat("OakFloorMat", color=(0.56, 0.38, 0.22), roughness=0.40, polyhaven_tex="wood_floor", uv_scale=0.95, tint_strength=0.25)
m_wall = sl.pbr_mat("PlasterWallMat", color=(0.91, 0.88, 0.82), roughness=0.80, polyhaven_tex="plastered_wall", uv_scale=0.8, tint_strength=0.35)
m_brass = sl.pbr_mat("BrassLampMat", color=(0.88, 0.68, 0.26), metallic=0.94, roughness=0.18)
m_shade = sl.pbr_mat("CreamShadeMat", color=(0.97, 0.92, 0.80), roughness=0.68, emission_strength=0.45)

sl.add_room(width=5.8, depth=5.4, height=3.1, floor_mat=m_floor, wall_mat=m_wall, window_side="right", window_light_energy=260.0)
sl.place_asset("sofa_02", name="NavySofa", xy=(-0.10, 1.25), z_base=0.0, target_height=0.86, tint_color=(0.12, 0.20, 0.36), tint_strength=0.82)
sl.place_asset("CoffeeTable_01", name="CoffeeTable", xy=(-0.15, -0.15), z_base=0.0, target_height=0.42)
sl.add_floor_lamp("BrassFloorLamp", xy=(1.55, 1.25), height=1.78, metal_mat=m_brass, shade_mat=m_shade, bulb_energy=55.0)
""",
    },
    {
        "scene_id": "seed_zen_garden",
        "instruction": "Create an outdoor sunlit zen garden with mossy stone ground, circular stepping stone, wooden bench, stacked stone lantern, and decorative boulder.",
        "keywords": ["ground", "stone", "bench", "lantern"],
        "script": """import scene_lib as sl

sl.set_hdri("kloofendal_48d_partly_cloudy_puresky", strength=1.0, sun_energy=4.0)
sl.set_camera(location=(4.2, -4.4, 2.7), target=(0.1, 0.0, 0.55), lens=42)

m_moss = sl.pbr_mat("MossGroundMat", color=(0.24, 0.34, 0.19), roughness=0.86)
m_stone = sl.pbr_mat("GraniteStoneMat", color=(0.52, 0.53, 0.50), roughness=0.76, polyhaven_tex="limestone_wall", uv_scale=1.5)
m_wood = sl.pbr_mat("CedarBenchMat", color=(0.52, 0.30, 0.16), roughness=0.52, polyhaven_tex="wood_floor_deck", uv_scale=2.0)
m_warm = sl.pbr_mat("WarmLanternMat", color=(0.90, 0.80, 0.56), roughness=0.38)

sl.add_floor("MossGround", size=(9.0, 9.0), mat=m_moss)
sl.add_cyl("SteppingStone", xy=(-0.3, -0.7), radius=0.54, height=0.08, z_base=0.0, mat=m_stone)
sl.add_table("WoodenBench", xy=(-0.9, 0.65), size=(1.5, 0.48, 0.48), top_thick=0.06, leg_w=0.06, top_mat=m_wood, leg_mat=m_wood)
sl.add_cyl("LanternBase", xy=(1.1, 0.55), radius=0.26, height=0.70, z_base=0.0, mat=m_stone)
sl.add_box("LanternBox", xy=(1.1, 0.55), size=(0.38, 0.38, 0.40), z_base=0.70, mat=m_warm)
sl.add_sphere("GardenBoulder", xy=(0.95, -0.75), radius=0.32, z_base=0.0, mat=m_stone)
""",
    },
    {
        "scene_id": "seed_workshop_bench",
        "instruction": "Build a garage workshop corner with concrete floor, plaster back wall, sturdy wooden workbench table, red metal toolbox on the bench, and steel anvil block.",
        "keywords": ["floor", "wall", "workbench", "toolbox"],
        "script": """import scene_lib as sl

sl.set_hdri("studio_small_09", strength=1.0, sun_energy=3.0)
sl.set_camera(location=(3.8, -3.9, 2.4), target=(0.0, 0.75, 0.85), lens=42)

m_floor = sl.pbr_mat("ConcreteFloorMat", color=(0.30, 0.31, 0.33), roughness=0.74, polyhaven_tex="concrete_floor_02", uv_scale=1.5)
m_wall = sl.pbr_mat("WorkshopWallMat", color=(0.56, 0.54, 0.50), roughness=0.80, polyhaven_tex="plastered_wall", uv_scale=1.2)
m_wood = sl.pbr_mat("MapleBenchMat", color=(0.62, 0.44, 0.24), roughness=0.44, polyhaven_tex="wood_floor_deck", uv_scale=2.0)
m_red = sl.pbr_mat("RedToolboxMat", color=(0.78, 0.14, 0.14), metallic=0.45, roughness=0.24)
m_steel = sl.pbr_mat("SteelAnvilMat", color=(0.38, 0.40, 0.44), metallic=0.90, roughness=0.26)

sl.add_floor("ConcreteFloor", size=(8.0, 8.0), mat=m_floor)
sl.add_wall("WorkshopWall", xy=(0.0, 1.8), width=8.0, height=3.0, mat=m_wall)
z_top = sl.add_table("Workbench", xy=(0.0, 0.95), size=(2.2, 0.85, 0.84), top_thick=0.07, leg_w=0.08, top_mat=m_wood, leg_mat=m_steel)
sl.add_box("RedToolbox", xy=(-0.55, 0.95), size=(0.62, 0.34, 0.32), z_base=z_top, mat=m_red)
sl.add_box("SteelAnvil", xy=(0.55, 0.95), size=(0.44, 0.28, 0.24), z_base=z_top, mat=m_steel)
""",
    },
]

_FORBIDDEN_TAIL_RE = re.compile(r"^\s*bpy\.ops\.(?:render\.render|wm\.save|wm\.quit_blender)\b")


def _sanitize_blendnet_script(script: str) -> str:
    """Strip file-saving, quit, or explicit render calls from raw `BlendNet` scripts before harness execution."""
    cleaned = [ln for ln in script.splitlines() if not _FORBIDDEN_TAIL_RE.match(ln)]
    code = "\n".join(cleaned)
    if "import math" not in code and "math." in code:
        code = "import math\n" + code
    return code


def _compile_blender_record(
    scene_id: str,
    instruction: str,
    bpy_code: str,
    keywords: list[str],
    image_size: int = 256,
    samples: int = 12,
    auto_light: bool = True,
    image_only: bool = False,
) -> dict[str, Any] | None:
    with tempfile.TemporaryDirectory(prefix="bld_ds_") as tmp:
        out_png = Path(tmp) / "target.png"
        res = execute_headless_blender(
            bpy_code,
            render_out_path=out_png,
            samples=samples,
            resolution=image_size,
            auto_light=auto_light,
            timeout_s=60.0,
        )
        if not res.ok or res.mesh_count < 1 or not out_png.exists():
            return None
        png_bytes = out_png.read_bytes()
        img = Image.open(io.BytesIO(png_bytes)).convert("RGB")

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
    return {
        "part_id": scene_id,
        "image": img,
        "prompt": [
            {"role": "system", "content": [{"type": "text", "text": BLENDER_SYSTEM_PROMPT}]},
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": user_text},
                ],
            },
        ],
        "scene_prompt": instruction,
        "target_png_bytes": png_bytes,
        "min_objects": max(1, min(res.mesh_count, 8)),
        "min_materials": max(1, min(res.material_count, 5)),
        "required_keywords": keywords,
        "auto_light": auto_light,
        "gt_code": bpy_code.strip(),
    }


_MATERIAL_PALETTES: list[tuple[str, tuple[float, float, float], float, float, str | None]] = [
    ("oak wood", (0.58, 0.34, 0.16), 0.0, 0.38, "wood_floor_deck"),
    ("walnut wood", (0.34, 0.20, 0.11), 0.0, 0.34, "dark_wood"),
    ("maple wood", (0.68, 0.50, 0.28), 0.0, 0.42, "wood_floor_deck"),
    ("teal fabric", (0.14, 0.44, 0.52), 0.0, 0.68, "fabric_pattern_07"),
    ("emerald velvet", (0.12, 0.42, 0.28), 0.0, 0.72, "fabric_pattern_07"),
    ("terracotta clay", (0.76, 0.34, 0.22), 0.0, 0.56, None),
    ("navy linen", (0.15, 0.24, 0.44), 0.0, 0.74, "fabric_pattern_07"),
    ("ochre fabric", (0.78, 0.54, 0.18), 0.0, 0.65, "fabric_pattern_07"),
    ("crimson enamel", (0.76, 0.14, 0.16), 0.45, 0.24, None),
    ("cobalt ceramic", (0.16, 0.40, 0.84), 0.25, 0.20, None),
    ("brushed brass", (0.90, 0.68, 0.22), 0.92, 0.16, None),
    ("polished gold", (0.95, 0.76, 0.24), 0.95, 0.12, None),
    ("aged bronze", (0.78, 0.48, 0.20), 0.88, 0.20, None),
    ("brushed steel", (0.42, 0.45, 0.50), 0.90, 0.24, None),
    ("warm limestone", (0.74, 0.70, 0.63), 0.0, 0.72, "limestone_wall"),
    ("dark granite", (0.28, 0.30, 0.34), 0.0, 0.48, "concrete_floor_02"),
    ("white marble", (0.86, 0.85, 0.83), 0.0, 0.26, None),
]

_FLOOR_PALETTES: list[tuple[str, tuple[float, float, float], float, str | None]] = [
    ("concrete", (0.24, 0.25, 0.28), 0.60, "concrete_floor_02"),
    ("hardwood", (0.48, 0.34, 0.20), 0.46, "wood_floor_deck"),
    ("dark wood", (0.30, 0.19, 0.12), 0.42, "dark_wood"),
    ("limestone", (0.64, 0.60, 0.52), 0.65, "limestone_wall"),
]

_HDRI_PALETTES: list[tuple[str, str, float]] = [
    ("studio daylight", "studio_small_09", 3.0),
    ("warm photostudio", "brown_photostudio_02", 3.2),
    ("outdoor sunny sky", "kloofendal_48d_partly_cloudy_puresky", 4.2),
    ("loft daylight", "photo_studio_loft_hall", 3.0),
]


def _mat_expr(name: str, rgb: tuple[float, float, float], met: float, rough: float, tex: str | None) -> str:
    if tex:
        return f'sl.pbr_mat("{name}", color={rgb}, metallic={met}, roughness={rough}, polyhaven_tex="{tex}", uv_scale=1.6)'
    return f'sl.pbr_mat("{name}", color={rgb}, metallic={met}, roughness={rough})'


def _find_bank_glb(glb_bank_dir: Path | None, *keywords: str) -> str | None:
    """Find a cached PBR-painted Hunyuan3D-2 `.glb` file matching any keyword in its filename."""
    if glb_bank_dir is None or not glb_bank_dir.exists():
        return None
    glbs = sorted(glb_bank_dir.glob("*.glb"))
    for kw in keywords:
        kl = kw.lower()
        for g in glbs:
            if kl in g.name.lower() and g.stat().st_size > 1024:
                return str(g)
    return None


def generate_procedural_blender_scenes(
    num_variations: int = 24,
    seed: int = 42,
    glb_bank_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Generate 100%-photorealistic enclosed-room, sunlit-window/drape, outdoor, and Hunyuan3D-2 `.glb` scenes."""
    if num_variations <= 0:
        return []
    rng = random.Random(seed)
    bank = Path(glb_bank_dir) if glb_bank_dir else None
    generated: list[dict[str, Any]] = []
    metals = [m for m in _MATERIAL_PALETTES if m[2] >= 0.4]
    fabrics = [m for m in _MATERIAL_PALETTES if any(t in m[0] for t in ("fabric", "velvet", "linen", "clay"))]
    stones = [m for m in _MATERIAL_PALETTES if any(t in m[0] for t in ("limestone", "granite", "marble"))]
    wall_tints = [
        ("warm cream plaster", (0.91, 0.88, 0.82), "plastered_wall"),
        ("soft alabaster plaster", (0.93, 0.92, 0.89), "plastered_wall"),
        ("sandstone plaster", (0.86, 0.81, 0.74), "plastered_wall"),
    ]
    indoor_floors = [
        ("dark slate tile", (0.24, 0.26, 0.29), 0.45, "patterned_slate_tiles", 0.55),
        ("oak hardwood", (0.56, 0.38, 0.22), 0.40, "wood_floor", 0.25),
        ("polished concrete", (0.24, 0.25, 0.27), 0.38, "concrete_floor_02", 0.45),
    ]

    for idx in range(num_variations):
        template = idx % 10
        fl_name, fl_rgb, fl_rough, fl_tex, fl_tint = rng.choice(indoor_floors)
        wl_name, wl_rgb, wl_tex = rng.choice(wall_tints)
        win_e = round(rng.uniform(220.0, 320.0), 1)
        win_side = "left" if (idx % 3 == 1) else "right"
        use_curtains = (idx % 2 == 0)
        cam_x = round(rng.uniform(1.7, 2.5), 2)
        cam_y = round(rng.uniform(-3.6, -2.9), 2)
        cam_z = round(rng.uniform(1.30, 1.68), 2)

        if template == 0:
            # Enclosed photorealistic dining room with sculpted Poly Haven table, tinted chairs, and vase
            c_name, c_rgb, _, _, _ = rng.choice(fabrics)
            vase_id = rng.choice(("brass_vase_03", "brass_vase_01", "ceramic_vase_01"))
            chair_id = rng.choice(("GreenChair_01", "WoodenChair_01", "ArmChair_01"))
            add_rug_line = 'sl.add_rug("DiningRug", xy=(0.0, 0.25), size=(3.1, 2.2))' if (idx % 3 == 0) else ""
            script = f"""import scene_lib as sl

sl.set_hdri("brown_photostudio_02", strength=0.35, sun_energy=0.0)
sl.set_camera(location=({cam_x}, {cam_y}, {cam_z}), target=(0.0, 0.25, 0.74), lens=38, dof_fstop=5.6)

m_floor = sl.pbr_mat("FloorMat", color={fl_rgb}, roughness={fl_rough}, polyhaven_tex="{fl_tex}", uv_scale=0.9, tint_strength={fl_tint})
m_wall = sl.pbr_mat("WallMat", color={wl_rgb}, roughness=0.80, polyhaven_tex="{wl_tex}", uv_scale=0.8, tint_strength=0.35)

sl.add_room(width=6.4, depth=5.6, height=3.1, floor_mat=m_floor, wall_mat=m_wall, window_side="right", window_light_energy={win_e})
{add_rug_line}
tbl = sl.place_asset("WoodenTable_01", name="DiningTable", xy=(0.0, 0.25), z_base=0.0, target_height=0.76)
tb = sl.bounds(tbl)
sl.place_asset("{chair_id}", name="ChairLeft", xy=(tb["min_x"] - 0.38, 0.25), z_base=0.0, target_height=0.82, rot_z_deg=90, tint_color={c_rgb}, tint_strength=0.80)
sl.place_asset("{chair_id}", name="ChairRight", xy=(tb["max_x"] + 0.38, 0.25), z_base=0.0, target_height=0.82, rot_z_deg=-90, tint_color={c_rgb}, tint_strength=0.80)
sl.place_asset("{vase_id}", name="CenterVase", xy=(0.0, 0.25), z_base=tb["max_z"], target_height=0.32)
"""
            instruction = (
                f"Create an enclosed dining room with {fl_name} floor, {wl_name} walls with window daylight, "
                f"sculpted wooden dining table, two {c_name} chairs flanking the table, and a centerpiece vase."
            )
            keywords = ["floor", "wall", "table", "chair", "vase"]
        elif template == 1:
            # Enclosed photorealistic museum gallery with ceiling spotlights & beveled pedestals
            h1 = round(rng.uniform(0.60, 0.90), 2)
            h2 = round(rng.uniform(1.05, 1.30), 2)
            h3 = round(rng.uniform(0.45, 0.72), 2)
            r1 = round(rng.uniform(0.24, 0.30), 2)
            r2 = round(rng.uniform(0.30, 0.35), 2)
            r3 = round(rng.uniform(0.23, 0.28), 2)
            s1_name, s1_rgb, s1_met, s1_rough, _ = rng.choice(metals + fabrics)
            s2_name, s2_rgb, s2_met, s2_rough, _ = rng.choice(metals)
            s3_name, s3_rgb, s3_met, s3_rough, _ = rng.choice(fabrics + metals)
            script = f"""import scene_lib as sl

sl.set_hdri("studio_small_09", strength=0.30, sun_energy=0.0)
sl.set_camera(location=({cam_x}, {cam_y - 0.3:.2f}, {cam_z}), target=(0.0, 0.15, 0.95), lens=40, dof_fstop=5.6)

m_floor = sl.pbr_mat("GalleryFloorMat", color={fl_rgb}, roughness={fl_rough}, polyhaven_tex="{fl_tex}", uv_scale=0.85, tint_strength={fl_tint})
m_wall = sl.pbr_mat("GalleryWallMat", color={wl_rgb}, roughness=0.78)
m_ped = sl.pbr_mat("WhitePedestalMat", color=(0.93, 0.93, 0.91), roughness=0.30)
m_s1 = sl.pbr_mat("LeftMat", color={s1_rgb}, metallic={s1_met}, roughness={s1_rough})
m_s2 = sl.pbr_mat("CenterMat", color={s2_rgb}, metallic={s2_met}, roughness={s2_rough})
m_s3 = sl.pbr_mat("RightMat", color={s3_rgb}, metallic={s3_met}, roughness={s3_rough})

sl.add_room(width=6.6, depth=6.0, height=3.4, floor_mat=m_floor, wall_mat=m_wall, window_side="right", window_light_energy=190.0, ceiling_spots=3)
sl.add_cyl("PedestalLeft", xy=(-1.18, 0.20), radius=0.36, height={h1}, z_base=0.0, mat=m_ped, bevel=0.008)
sl.add_cyl("PedestalCenter", xy=(0.0, 0.10), radius=0.40, height={h2}, z_base=0.0, mat=m_ped, bevel=0.008)
sl.add_cyl("PedestalRight", xy=(1.18, 0.20), radius=0.36, height={h3}, z_base=0.0, mat=m_ped, bevel=0.008)
sl.add_sphere("SculptLeft", xy=(-1.18, 0.20), radius={r1}, z_base={h1}, mat=m_s1)
sl.add_sphere("SculptCenter", xy=(0.0, 0.10), radius={r2}, z_base={h2}, mat=m_s2)
sl.add_sphere("SculptRight", xy=(1.18, 0.20), radius={r3}, z_base={h3}, mat=m_s3)
"""
            instruction = (
                f"Create an enclosed museum gallery with {fl_name} floor, ceiling spotlights, and three stepped "
                f"beveled white pedestals holding {s1_name}, {s2_name}, and {s3_name} spherical sculptures."
            )
            keywords = ["floor", "pedestal", "sculpt"]
        elif template == 2:
            # Sunlit classical courtyard monument with stepped bases, capitals, and beveled lintel
            ph = round(rng.uniform(2.2, 2.7), 2)
            span = round(rng.uniform(1.9, 2.3), 2)
            plinth_h = round(rng.uniform(0.80, 1.10), 2)
            orb_r = round(rng.uniform(0.30, 0.38), 2)
            ob_name, ob_rgb, ob_met, ob_rough, _ = rng.choice(metals)
            st_name, st_rgb, _, _, _ = rng.choice(stones)
            script = f"""import scene_lib as sl

sl.set_hdri("kloofendal_48d_partly_cloudy_puresky", strength=1.1, rotation_z_deg={rng.randint(10, 80)}, sun_energy=5.0, sun_rot_deg=(48, 10, 42))
sl.set_camera(location=({cam_x + 0.5:.2f}, {cam_y - 0.9:.2f}, {cam_z + 0.1:.2f}), target=(0.0, 0.15, 1.25), lens=42, dof_fstop=5.6)

m_plaza = sl.pbr_mat("PlazaFloorMat", color=(0.76, 0.73, 0.67), roughness=0.72, polyhaven_tex="monastery_stone_floor", uv_scale=0.65, tint_strength=0.30)
m_stone = sl.pbr_mat("StoneMat", color={st_rgb}, roughness=0.76, polyhaven_tex="clay_plaster", uv_scale=0.9, tint_strength=0.35)
m_granite = sl.pbr_mat("GranitePlinthMat", color=(0.16, 0.18, 0.20), roughness=0.34, polyhaven_tex="granite_tile", uv_scale=1.5, tint_strength=0.65)
m_orb = sl.pbr_mat("OrbMat", color={ob_rgb}, metallic={ob_met}, roughness={ob_rough})

sl.add_floor("CourtyardFloor", size=(14.0, 14.0), mat=m_plaza)
sl.add_box("CourtyardWall", xy=(0.0, 3.6), size=(14.0, 0.35, 1.15), z_base=0.0, mat=m_stone, bevel=0.02)
sl.add_arch("CourtyardArch", xy=(0.0, 0.75), span={span}, pillar_h={ph}, pillar_r=0.25, lintel_h=0.45, mat=m_stone)
sl.add_cyl("CenterPlinth", xy=(0.0, -0.55), radius=0.42, height={plinth_h}, z_base=0.0, mat=m_granite, bevel=0.012)
sl.add_sphere("MonumentOrb", xy=(0.0, -0.55), radius={orb_r}, z_base={plinth_h}, mat=m_orb)
"""
            instruction = (
                f"Build a sunlit courtyard monument on a stone plaza with a classical {st_name} arch "
                f"and a dark granite cylindrical plinth topped by a {ob_name} sphere."
            )
            keywords = ["floor", "pillar", "lintel", "plinth", "orb"]
        elif template == 3:
            # Enclosed photorealistic living lounge with sculpted Poly Haven sofa, coffee table, and lit floor lamp
            sf_name, sf_rgb, _, _, _ = rng.choice(fabrics)
            lp_name, lp_rgb, lp_met, lp_rough, _ = rng.choice(metals)
            sofa_id = rng.choice(("sofa_02", "sofa_03"))
            table_id = rng.choice(("CoffeeTable_01", "industrial_coffee_table"))
            add_rug_line = 'sl.add_rug("LoungeRug", xy=(0.0, 0.45), size=(3.0, 2.2))' if (idx % 2 == 0) else ""
            script = f"""import scene_lib as sl

sl.set_hdri("photo_studio_loft_hall", strength=0.30, sun_energy=0.0)
sl.set_camera(location=({cam_x - 0.2:.2f}, {cam_y}, {cam_z - 0.1:.2f}), target=(0.05, 0.55, 0.72), lens=38, dof_fstop=4.5)

m_floor = sl.pbr_mat("FloorMat", color={fl_rgb}, roughness={fl_rough}, polyhaven_tex="{fl_tex}", uv_scale=0.95, tint_strength={fl_tint})
m_wall = sl.pbr_mat("WallMat", color={wl_rgb}, roughness=0.80, polyhaven_tex="{wl_tex}", uv_scale=0.8, tint_strength=0.35)
m_lamp = sl.pbr_mat("LampMetalMat", color={lp_rgb}, metallic={lp_met}, roughness={lp_rough})
m_shade = sl.pbr_mat("ShadeMat", color=(0.97, 0.92, 0.80), roughness=0.68, emission_strength=0.45)

sl.add_room(width=5.8, depth=5.4, height=3.1, floor_mat=m_floor, wall_mat=m_wall, window_side="{win_side}", window_light_energy={win_e})
{add_rug_line}
sl.place_asset("{sofa_id}", name="LoungeSofa", xy=(-0.10, 1.25), z_base=0.0, target_height=0.86, tint_color={sf_rgb}, tint_strength=0.82)
sl.place_asset("{table_id}", name="CoffeeTable", xy=(-0.15, -0.15), z_base=0.0, target_height=0.42)
sl.add_floor_lamp("FloorLamp", xy=(1.55, 1.25), height=1.78, metal_mat=m_lamp, shade_mat=m_shade, bulb_energy=55.0)
"""
            instruction = (
                f"Design an enclosed living room lounge with {fl_name} floor, {wl_name} walls, "
                f"sculpted {sf_name} sofa, wooden coffee table, and a {lp_name} standing floor lamp."
            )
            keywords = ["floor", "sofa", "table", "lamp"]
        elif template == 4:
            # Sunlit Scandinavian bedroom with left window + sheer drapes + platform bed (or Hunyuan3D-2 GLB bed!)
            bed_glb = _find_bank_glb(bank, "scandi_bedroom_0_bed", "bed")
            if bed_glb:
                bed_line = f'bed = sl.place_glb("{bed_glb}", name="PlatformBed", xy=(0.0, 0.95), z_base=0.0, target_height=0.92, rot_z_deg=0)'
            else:
                bed_line = 'sl.add_bed("PlatformBed", xy=(0.0, 0.95), size=(1.75, 2.05, 0.50))'
            script = f"""import scene_lib as sl

sl.set_hdri("brown_photostudio_02", strength=0.35, sun_energy=0.0)
sl.set_camera(location=({cam_x - 0.1:.2f}, {cam_y - 0.2:.2f}, {cam_z - 0.1:.2f}), target=(0.0, 0.65, 0.72), lens=36, dof_fstop=4.5)

m_floor = sl.pbr_mat("OakFloorMat", color=(0.64, 0.48, 0.30), roughness=0.40, polyhaven_tex="wood_floor", uv_scale=0.95, tint_strength=0.25)
m_wall = sl.pbr_mat("WallMat", color={wl_rgb}, roughness=0.82, polyhaven_tex="{wl_tex}", uv_scale=0.8, tint_strength=0.35)

sl.add_room(width=5.8, depth=5.6, height=3.0, floor_mat=m_floor, wall_mat=m_wall, window_side="left", window_light_energy={win_e}, curtains=True)
sl.add_rug("BedroomRug", xy=(0.0, 0.40), size=(3.0, 2.2))
{bed_line}
sl.place_asset("ClassicNightstand_01", name="NightstandLeft", xy=(-1.55, 1.55), z_base=0.0, target_height=0.58)
sl.place_asset("ClassicNightstand_01", name="NightstandRight", xy=(1.55, 1.55), z_base=0.0, target_height=0.58)
sl.add_wall_art("BedArt", xy=(0.0, 2.25), width=1.05, height=0.75, z_center=1.75)
"""
            instruction = (
                f"Create a sunlit minimalist Scandinavian bedroom with oak hardwood floor, {wl_name} walls, "
                "left sunlit window with sheer drapes, wooden platform bed with crisp white bedding, flanking nightstands, area rug, and framed wall art."
            )
            keywords = ["floor", "bed", "nightstand", "rug"]
        elif template == 5:
            # Modern sunlit home office with left window + drapes + desk (or Hunyuan3D-2 GLB), chair, bookshelf, lamp, plant
            plant_id = rng.choice(("potted_plant_01", "potted_plant_02", "calathea_orbifolia_01"))
            desk_glb = _find_bank_glb(bank, "modern_home_office_0_desk", "desk")
            chair_glb = _find_bank_glb(bank, "modern_home_office_2_chair")
            desk_line = f'desk = sl.place_glb("{desk_glb}", name="OfficeDesk", xy=(0.0, 0.05), z_base=0.0, target_height=0.75)' if desk_glb else 'desk = sl.place_asset("metal_office_desk", name="OfficeDesk", xy=(0.0, 0.05), z_base=0.0, target_height=0.75)'
            chair_line = f'sl.place_glb("{chair_glb}", name="OfficeChair", xy=(0.0, db["min_y"] - 0.55), z_base=0.0, target_height=0.84, rot_z_deg=0)' if chair_glb else 'sl.place_asset("GreenChair_01", name="OfficeChair", xy=(0.0, db["min_y"] - 0.55), z_base=0.0, target_height=0.84, rot_z_deg=0, tint_color=(0.18, 0.22, 0.28), tint_strength=0.80)'
            script = f"""import scene_lib as sl

sl.set_hdri("studio_small_09", strength=0.35, sun_energy=0.0)
sl.set_camera(location=({cam_x - 0.1:.2f}, {cam_y}, {cam_z}), target=(0.0, 0.55, 0.85), lens=38, dof_fstop=5.0)

m_floor = sl.pbr_mat("FloorMat", color=(0.56, 0.38, 0.22), roughness=0.40, polyhaven_tex="wood_floor", uv_scale=0.95, tint_strength=0.25)
m_wall = sl.pbr_mat("WallMat", color=(0.86, 0.87, 0.88), roughness=0.80, polyhaven_tex="grey_plaster", uv_scale=0.8, tint_strength=0.30)

sl.add_room(width=5.8, depth=5.4, height=3.1, floor_mat=m_floor, wall_mat=m_wall, window_side="left", window_light_energy={win_e}, curtains=True)
{desk_line}
db = sl.bounds(desk)
{chair_line}
sl.place_asset("desk_lamp_arm_01", name="DeskLamp", xy=(db["max_x"] - 0.20, 0.05), z_base=db["max_z"], target_height=0.45)
sl.place_asset("Shelf_01", name="Bookshelf", xy=(-1.75, 1.55), z_base=0.0, target_height=1.95)
sl.place_asset("{plant_id}", name="CornerPlant", xy=(1.75, 1.45), z_base=0.0, target_height=1.15)
"""
            instruction = (
                "Create a sunlit modern home office with hardwood floor, light gray walls, left window with sheer drapes, "
                "office desk, chair, desk lamp, tall bookshelf against the back wall, and a potted plant in the corner."
            )
            keywords = ["floor", "desk", "chair", "shelf", "plant"]
        elif template == 6:
            # Minimalist modern kitchen island with barstools and pendant lamps
            script = f"""import scene_lib as sl

sl.set_hdri("studio_small_09", strength=0.35, sun_energy=0.0)
sl.set_camera(location=({cam_x}, {cam_y - 0.1:.2f}, {cam_z}), target=(0.0, 0.35, 0.92), lens=38, dof_fstop=5.6)

m_floor = sl.pbr_mat("FloorMat", color={fl_rgb}, roughness={fl_rough}, polyhaven_tex="{fl_tex}", uv_scale=0.9, tint_strength={fl_tint})
m_wall = sl.pbr_mat("WallMat", color={wl_rgb}, roughness=0.80, polyhaven_tex="{wl_tex}", uv_scale=0.8, tint_strength=0.35)
m_cab = sl.pbr_mat("CabinetMat", color=(0.74, 0.58, 0.38), roughness=0.42, polyhaven_tex="wood_floor", uv_scale=1.5, tint_strength=0.30)

sl.add_room(width=6.6, depth=5.8, height=3.1, floor_mat=m_floor, wall_mat=m_wall, window_side="right", window_light_energy={win_e})
sl.add_box("BackCabinets", xy=(0.0, 1.95), size=(4.2, 0.62, 0.90), z_base=0.0, mat=m_cab, bevel=0.008)
sl.add_kitchen_island("MarbleIsland", xy=(0.0, 0.25), size=(2.35, 0.95, 0.92))
for i, sx in enumerate((-0.72, 0.0, 0.72)):
    sl.place_asset("bar_chair_round_01", name=f"Barstool_{{i}}", xy=(sx, -0.58), z_base=0.0, target_height=0.68)
sl.add_pendant_lamp("PendantLeft", xy=(-0.58, 0.25), ceiling_z=3.1, drop=0.95)
sl.add_pendant_lamp("PendantRight", xy=(0.58, 0.25), ceiling_z=3.1, drop=0.95)
"""
            instruction = (
                "Create a minimalist modern kitchen with a white marble waterfall island, three barstools lined up "
                "in front, two hanging black-and-brass pendant lamps above the island, and oak back cabinets."
            )
            keywords = ["floor", "island", "barstool", "pendant"]
        elif template == 7:
            # Industrial brick loft studio with tall steel factory window OR Parisian cafe bistro with arched window
            if idx % 2 == 0:
                script = f"""import scene_lib as sl

sl.set_hdri("photo_studio_loft_hall", strength=0.35, sun_energy=0.0)
sl.set_camera(location=({cam_x - 0.1:.2f}, {cam_y}, {cam_z}), target=(0.0, 0.60, 0.85), lens=36, dof_fstop=4.5)

m_floor = sl.pbr_mat("LoftConcreteMat", color=(0.20, 0.21, 0.23), roughness=0.32, polyhaven_tex="concrete_floor_02", uv_scale=0.85, tint_strength=0.45)
m_brick = sl.pbr_mat("BrickWallMat", color=(0.56, 0.26, 0.18), roughness=0.78, polyhaven_tex="brick_4", uv_scale=0.75, tint_strength=0.40)

sl.add_room(width=6.4, depth=5.8, height=3.3, floor_mat=m_floor, wall_mat=m_brick, window_side="left", window_light_energy={win_e}, window_style="factory")
sl.place_asset("sofa_03", name="LeatherSofa", xy=(0.0, 1.30), z_base=0.0, target_height=0.86, tint_color=(0.48, 0.24, 0.12), tint_strength=0.78)
sl.place_asset("industrial_coffee_table", name="IndustrialTable", xy=(0.0, -0.15), z_base=0.0, target_height=0.44)
sl.add_wall_art("LoftCanvasArt", xy=(0.0, 2.35), width=1.35, height=0.95, z_center=1.78)
sl.place_asset("potted_plant_01", name="LoftPlant", xy=(1.85, 1.65), z_base=0.0, target_height=1.25)
"""
                instruction = (
                    "Create an industrial artist loft studio with exposed red brick walls, dark polished concrete floor, "
                    "tall left black steel factory window, cognac leather sofa, industrial coffee table, and large framed wall art."
                )
                keywords = ["floor", "sofa", "table", "art"]
            else:
                script = f"""import scene_lib as sl

sl.set_hdri("brown_photostudio_02", strength=0.40, sun_energy=0.0)
sl.set_camera(location=({cam_x - 0.2:.2f}, {cam_y + 0.2:.2f}, {cam_z - 0.1:.2f}), target=(0.0, 0.25, 0.75), lens=38, dof_fstop=4.5)

m_floor = sl.pbr_mat("TerracottaFloorMat", color=(0.70, 0.42, 0.28), roughness=0.58, polyhaven_tex="terracotta_floor_tiles", uv_scale=0.9, tint_strength=0.35)
m_wall = sl.pbr_mat("CreamWallMat", color=(0.93, 0.89, 0.81), roughness=0.80, polyhaven_tex="plastered_wall", uv_scale=0.8, tint_strength=0.30)

sl.add_room(width=5.6, depth=5.2, height=3.1, floor_mat=m_floor, wall_mat=m_wall, window_side="left", window_light_energy={win_e}, window_style="arched", curtains=False)
tbl = sl.place_asset("round_wooden_table_01", name="BistroTable", xy=(0.0, 0.25), z_base=0.0, target_height=0.75)
tb = sl.bounds(tbl)
sl.place_asset("dining_chair_02", name="CafeChairLeft", xy=(tb["min_x"] - 0.42, 0.25), z_base=0.0, target_height=0.82, rot_z_deg=90)
sl.place_asset("dining_chair_02", name="CafeChairRight", xy=(tb["max_x"] + 0.42, 0.25), z_base=0.0, target_height=0.82, rot_z_deg=-90)
sl.place_asset("ceramic_vase_01", name="TableVase", xy=(0.0, 0.25), z_base=tb["max_z"], target_height=0.22)
sl.place_asset("potted_plant_02", name="OlivePlant", xy=(-1.55, 1.55), z_base=0.0, target_height=1.25)
"""
                instruction = (
                    "Create a Parisian cafe bistro corner with terracotta tile floor, cream plaster walls, sunlit arched left window, "
                    "round bistro table, two cafe chairs, small ceramic vase, and a potted olive tree."
                )
                keywords = ["floor", "table", "chair", "plant"]
        elif template == 8:
            # Open-sky Japanese zen garden patio with cedar deck, shoji wall, stone lantern, and bonsai
            script = f"""import scene_lib as sl

sl.set_hdri("kloofendal_48d_partly_cloudy_puresky", strength=1.05, rotation_z_deg=55, sun_energy=4.2, sun_rot_deg=(38, 12, 50))
sl.set_camera(location=({cam_x + 0.4:.2f}, {cam_y - 0.6:.2f}, {cam_z}), target=(0.0, 0.45, 0.72), lens=40, dof_fstop=5.0)

m_gravel = sl.pbr_mat("GravelMat", color=(0.82, 0.81, 0.78), roughness=0.86, polyhaven_tex="monastery_stone_floor", uv_scale=1.2, tint_strength=0.45)
m_deck = sl.pbr_mat("CedarDeckMat", color=(0.60, 0.40, 0.22), roughness=0.48, polyhaven_tex="wood_floor_deck", uv_scale=1.1, tint_strength=0.30)

sl.add_floor("GravelGround", size=(12.0, 12.0), mat=m_gravel)
sl.add_box("CedarDeck", xy=(0.0, 1.15), size=(5.4, 2.4, 0.14), z_base=0.0, mat=m_deck, bevel=0.01)
sl.add_shoji_wall("ShojiBackWall", xy=(0.0, 2.35), width=5.4, height=2.55, z_base=0.14)
sl.place_asset("Lantern_01", name="StoneLantern", xy=(1.35, -0.55), z_base=0.0, target_height=0.95)
sl.place_asset("potted_plant_01", name="BonsaiPlanter", xy=(-1.15, 0.95), z_base=0.14, target_height=0.88)
"""
            instruction = (
                "Build an outdoor sunlit Japanese zen garden patio with raked white gravel, warm cedar wood deck, "
                "traditional shoji sliding doors in the background, stone lantern, and a potted bonsai tree."
            )
            keywords = ["floor", "shoji", "lantern", "plant"]
        else:
            # Open-sky Mediterranean sandstone colonnade OR airy glass botanical conservatory
            if idx % 2 == 0:
                script = f"""import scene_lib as sl

sl.set_hdri("kloofendal_48d_partly_cloudy_puresky", strength=1.15, rotation_z_deg=40, sun_energy=5.5, sun_rot_deg=(46, 12, 38))
sl.set_camera(location=({cam_x + 0.6:.2f}, {cam_y - 1.1:.2f}, {cam_z + 0.1:.2f}), target=(0.0, 0.75, 1.35), lens=38, dof_fstop=5.6)

m_tile = sl.pbr_mat("TerracottaFloorMat", color=(0.74, 0.44, 0.28), roughness=0.62, polyhaven_tex="terracotta_floor_tiles", uv_scale=0.85, tint_strength=0.35)
m_sand = sl.pbr_mat("SandstoneMat", color=(0.86, 0.78, 0.65), roughness=0.74, polyhaven_tex="clay_plaster", uv_scale=0.85, tint_strength=0.35)

sl.add_floor("ColonnadePlaza", size=(16.0, 16.0), mat=m_tile)
sl.add_colonnade("StoneColonnade", xy=(0.0, 1.25), count=3, span=1.95, pillar_h=2.55, pillar_r=0.22, lintel_h=0.44, mat=m_sand)
sl.place_asset("potted_plant_01", name="PlanterLeft", xy=(-1.95, -0.35), z_base=0.0, target_height=1.05)
sl.place_asset("potted_plant_02", name="PlanterRight", xy=(1.95, -0.35), z_base=0.0, target_height=1.05)
"""
                instruction = (
                    "Build an outdoor sunlit Mediterranean stone courtyard colonnade with three sandstone arch bays, "
                    "terracotta tile floor, and flanking potted Mediterranean plants under clear blue sky."
                )
                keywords = ["floor", "colonnade", "pillar", "plant"]
            else:
                script = f"""import scene_lib as sl

sl.set_hdri("kloofendal_48d_partly_cloudy_puresky", strength=1.0, rotation_z_deg=25, sun_energy=2.8, sun_rot_deg=(55, 10, 30))
sl.set_camera(location=({cam_x + 0.1:.2f}, {cam_y - 0.3:.2f}, {cam_z - 0.05:.2f}), target=(0.0, 0.45, 0.85), lens=38, dof_fstop=5.0)

m_floor = sl.pbr_mat("FlagstoneFloorMat", color=(0.62, 0.60, 0.56), roughness=0.68, polyhaven_tex="monastery_stone_floor", uv_scale=0.8, tint_strength=0.30)

sl.add_glass_conservatory("BotanicalConservatory", width=7.6, depth=7.8, height=3.6, floor_mat=m_floor)
sl.place_asset("painted_wooden_bench", name="GardenBench", xy=(0.0, 0.35), z_base=0.0, target_height=0.85, tint_color=(0.12, 0.28, 0.18), tint_strength=0.82)
sl.place_asset("potted_plant_01", name="PlantBackLeft", xy=(-2.15, 1.85), z_base=0.0, target_height=1.10)
sl.place_asset("potted_plant_02", name="PlantBackRight", xy=(2.15, 1.85), z_base=0.0, target_height=1.05)
sl.place_asset("calathea_orbifolia_01", name="PlantFrontLeft", xy=(-2.15, -0.85), z_base=0.0, target_height=0.72)
sl.place_asset("fern_02", name="PlantFrontRight", xy=(2.15, -0.85), z_base=0.0, target_height=0.65)
"""
                instruction = (
                    "Build a bright glass botanical conservatory greenhouse with wrought-iron glass walls, stone flagstone floor, "
                    "dark green garden bench in the center, and lush potted tropical plants and ferns around the perimeter."
                )
                keywords = ["floor", "bench", "plant"]

        generated.append(
            {
                "scene_id": f"proc_var_{idx:03d}",
                "instruction": instruction,
                "keywords": keywords,
                "script": script,
            }
        )
    return generated


def _perturb_script_for_multiturn(script: str, mode: int) -> str:
    """Create a realistic imperfect Turn-1 script (bad camera, wrong tint, collision, dark lighting, or missing prop)."""
    m = mode % 6
    if m == 0:
        # Camera zoomed way out (mimicking Phase 2 zoom-out failure)
        return re.sub(
            r"location=\([^)]+\)",
            "location=(4.8, -5.2, 3.2)",
            script,
            count=1,
        )
    if m == 1:
        # Wrong color tint on furniture
        if "tint_color=" in script:
            return re.sub(r"tint_color=\([^)]+\)", "tint_color=(0.75, 0.15, 0.15)", script, count=1)
        return re.sub(r"color=\([^)]+\)", "color=(0.20, 0.22, 0.25)", script, count=1)
    if m == 2:
        # Chair overlapping table (drops sl.bounds spacing)
        if 'tb["min_x"] - 0.38' in script:
            return script.replace('tb["min_x"] - 0.38', "-0.45").replace('tb["max_x"] + 0.38', "0.45")
        return re.sub(r"z_base=0\.0", "z_base=0.35", script, count=1)
    if m == 3:
        # Too-dark interior / dim window energy
        if "window_light_energy=" in script:
            return re.sub(r"window_light_energy=[0-9.]+", "window_light_energy=40.0", script, count=1)
        return re.sub(r"sun_energy=[0-9.]+", "sun_energy=0.6", script, count=1)
    if m == 4:
        # Wrong camera lens / framing (too wide or too narrow)
        if "lens=" in script:
            return re.sub(r"lens=[0-9.]+", "lens=22", script, count=1)
    # Missing last prop line (only if it does not define a variable used later)
    lines = [ln for ln in script.strip().splitlines() if ln.strip()]
    if len(lines) > 4 and "=" not in lines[-1].split("(")[0]:
        return "\n".join(lines[:-1]) + "\n"
    return re.sub(r"location=\([^)]+\)", "location=(3.8, -4.6, 2.4)", script, count=1)


def _build_multiturn_rl_record(
    base_rec: dict[str, Any],
    mode: int,
    image_size: int = 256,
    samples: int = 12,
) -> dict[str, Any] | None:
    """Render an imperfect Turn-1 perturbation and wrap it into a 2-image `(Target, PrevRender)` multi-turn RL task."""
    from .refiner import build_critique_prompt, make_side_by_side_image
    from .reward import BlenderSceneSpec, evaluate_blender_scene_result

    perturbed_code = _perturb_script_for_multiturn(base_rec["gt_code"], mode=mode)
    if perturbed_code.strip() == base_rec["gt_code"].strip():
        return None

    with tempfile.TemporaryDirectory(prefix="bld_mt_") as tmp:
        prev_png = Path(tmp) / "prev_turn1.png"
        prev_res = execute_headless_blender(
            perturbed_code,
            render_out_path=prev_png,
            samples=samples,
            resolution=image_size,
            auto_light=bool(base_rec.get("auto_light", False)),
            timeout_s=60.0,
        )
        if not prev_res.ok or not prev_png.exists():
            return None
        prev_img = Image.open(prev_png).convert("RGB")

    tgt_img = base_rec["image"].convert("RGB")
    spec = BlenderSceneSpec(
        prompt=base_rec["scene_prompt"],
        min_objects=int(base_rec["min_objects"]),
        min_materials=int(base_rec["min_materials"]),
        required_keywords=tuple(base_rec["required_keywords"]),
        target_image=tgt_img,
    )
    prev_rb = evaluate_blender_scene_result(prev_res, spec=spec, render_image=prev_img, use_image_embed=False, use_dinov2=False)
    critique_text = build_critique_prompt(
        base_rec["scene_prompt"],
        perturbed_code,
        prev_res,
        prev_rb,
        target_img=tgt_img,
        prev_render_img=prev_img,
    )
    comp_img = make_side_by_side_image(tgt_img, prev_img, tile_size=image_size)

    return {
        "part_id": f"{base_rec['part_id']}_mt{mode}",
        "image": comp_img,
        "prompt": [
            {"role": "system", "content": [{"type": "text", "text": BLENDER_SYSTEM_PROMPT}]},
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": critique_text},
                ],
            },
        ],
        "scene_prompt": base_rec["scene_prompt"],
        "target_png_bytes": base_rec["target_png_bytes"],
        "min_objects": base_rec["min_objects"],
        "min_materials": base_rec["min_materials"],
        "required_keywords": base_rec["required_keywords"],
        "auto_light": base_rec["auto_light"],
        "prev_reward": float(prev_rb.total),
        "gt_code": base_rec["gt_code"],
    }


def build_grpo_blender_dataset(
    num_hf_samples: int = 16,
    hf_dataset_id: str = "FreedomIntelligence/BlendNet",
    include_procedural: bool = True,
    num_procedural_variations: int = 0,
    multiturn_ratio: float = 0.0,
    glb_bank_dir: str | Path | None = None,
    image_size: int = 256,
    samples: int = 12,
    image_only: bool = False,
) -> Dataset:
    """Build an Arrow Dataset of `(images, prompt, target_png_bytes, prev_reward, scene_spec)` rows for Blender GRPO."""
    records: list[dict[str, Any]] = []

    if include_procedural:
        proc_items = list(PROCEDURAL_BLENDER_SCENES) + generate_procedural_blender_scenes(
            num_variations=num_procedural_variations,
            glb_bank_dir=glb_bank_dir,
        )
        # Render seed 0 first to populate Poly Haven SSD cache cleanly without parallel download races,
        # then render remaining procedural scenes concurrently across 4 Blender workers.
        first_rec = _compile_blender_record(
            scene_id=proc_items[0]["scene_id"],
            instruction=proc_items[0]["instruction"],
            bpy_code=proc_items[0]["script"],
            keywords=list(proc_items[0]["keywords"]),
            image_size=image_size,
            samples=samples,
            auto_light=False,
            image_only=image_only,
        )
        if first_rec is not None:
            first_rec["prev_reward"] = -1.0
            records.append(first_rec)

        rest = proc_items[1:]
        if rest:
            workers = max(1, min(len(rest), int(os.environ.get("BLENDER_REWARD_WORKERS", "4"))))

            def _build_one(item: dict[str, Any]) -> dict[str, Any] | None:
                return _compile_blender_record(
                    scene_id=item["scene_id"],
                    instruction=item["instruction"],
                    bpy_code=item["script"],
                    keywords=list(item["keywords"]),
                    image_size=image_size,
                    samples=samples,
                    auto_light=False,
                    image_only=image_only,
                )

            with ThreadPoolExecutor(max_workers=workers) as pool:
                for rec in pool.map(_build_one, rest):
                    if rec is not None:
                        rec["prev_reward"] = -1.0
                        records.append(rec)
        print(f"[Blender Dataset] Rendered {len(records)} procedural `scene_lib` + Poly Haven PBR environments.")

        # Optional multi-turn visual critique RL records (side-by-side Target + Imperfect Turn-1 Render)
        if multiturn_ratio > 0.0 and records:
            n_mt = max(1, int(round(len(records) * multiturn_ratio)))
            mt_inputs = [(records[i % len(records)], i % 6) for i in range(n_mt)]
            workers = max(1, min(len(mt_inputs), int(os.environ.get("BLENDER_REWARD_WORKERS", "4"))))
            mt_added = 0
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for mt_rec in pool.map(
                    lambda pair: _build_multiturn_rl_record(pair[0], mode=pair[1], image_size=image_size, samples=samples),
                    mt_inputs,
                ):
                    if mt_rec is not None:
                        records.append(mt_rec)
                        mt_added += 1
            print(f"[Blender Dataset] Built {mt_added} 2-image multi-turn visual-critique RL examples (total: {len(records)}).")

    if num_hf_samples > 0:
        print(f"[Blender Dataset] Loading up to {num_hf_samples} `bpy` tasks from {hf_dataset_id} ...")
        try:
            from datasets import load_dataset

            max_scan = max(num_hf_samples * 5, 60)
            try:
                ds_iter = iter(load_dataset(hf_dataset_id, split="train", streaming=True))
                first_row = next(ds_iter)

                def _chained():
                    yield first_row
                    yield from ds_iter

                ds: Any = _chained()
            except Exception as stream_exc:  # noqa: BLE001
                print(
                    f"[Blender Dataset] Streaming failed ({stream_exc}); "
                    f"falling back to non-streaming slice train[:{max_scan}] ..."
                )
                ds = load_dataset(hf_dataset_id, split=f"train[:{max_scan}]")

            added = 0
            for idx, row in enumerate(ds):
                if added >= num_hf_samples or idx >= max_scan:
                    break
                script = row.get("script") or row.get("code") or row.get("bpy_code") or ""
                instruction = (
                    row.get("instruction")
                    or row.get("prompt")
                    or row.get("description")
                    or row.get("name")
                    or ""
                )
                name = str(row.get("name") or f"blendnet_{idx}")
                if not script or "import bpy" not in script or len(script) > 4500:
                    continue

                clean_code = _sanitize_blendnet_script(script)
                kw_tokens = [w.lower() for w in re.findall(r"[A-Za-z]{4,}", name)[:3]]
                rec = _compile_blender_record(
                    scene_id=f"blendnet_{idx}",
                    instruction=str(instruction).strip(),
                    bpy_code=clean_code,
                    keywords=kw_tokens,
                    image_size=image_size,
                    samples=samples,
                    auto_light=True,
                )
                if rec is not None:
                    records.append(rec)
                    added += 1
            print(
                f"[Blender Dataset] Compiled & rendered {added} real {hf_dataset_id} scenes "
                f"(total dataset size: {len(records)})."
            )
        except Exception as exc:  # noqa: BLE001
            print(
                f"[Blender Dataset] Warning: Hugging Face dataset skipped ({exc}). "
                f"Using {len(records)} procedural environments."
            )

    if not records:
        raise RuntimeError("No valid Blender training scenes were compiled.")

    return Dataset.from_list(records)


_REAL_IMG_KEYWORDS: tuple[str, ...] = (
    "table", "chair", "sofa", "couch", "bed", "lamp", "rug", "carpet",
    "window", "curtain", "plant", "shelf", "bookshelf", "desk", "cabinet",
    "island", "stool", "vase", "art", "painting", "mirror", "bench", "floor", "wall",
)


def build_real_images_grpo_dataset(
    hf_dataset_id: str = "ellljoy/interior-design",
    num_samples: int = 200,
    image_size: int = 320,
    image_only: bool = False,
) -> Dataset:
    """Build a pure REAL-PHOTOGRAPHS GRPO dataset (no ground-truth bpy code needed!).

    Streams real interior/architectural photographs from Hugging Face (default `ellljoy/interior-design`),
    center-crops to square RGB, and packs `(image, prompt, target_png_bytes, scene_spec)` for verifiable
    Blender 3D Physics + Camera/Exposure + DINOv2/CLIP/LPIPS/FG-SSIM GRPO training.
    """
    from datasets import load_dataset

    print(f"[Real-Image Dataset] Loading up to {num_samples} real interior photos from {hf_dataset_id} ...")
    try:
        ds = load_dataset(hf_dataset_id, split="train", streaming=True)
    except Exception:
        ds = load_dataset(hf_dataset_id, split=f"train[:{num_samples * 2}]")

    records: list[dict[str, Any]] = []
    for idx, row in enumerate(ds):
        if len(records) >= num_samples or idx >= num_samples * 4:
            break
        im = row.get("images") or row.get("image")
        if im is None or not isinstance(im, Image.Image):
            continue
        im = im.convert("RGB")
        w, h = im.size
        if min(w, h) < 128:
            continue
        # Center-crop to square so aspect ratio matches 1:1 Blender renders
        side = min(w, h)
        left = (w - side) // 2
        top = (h - side) // 2
        im = im.crop((left, top, left + side, top + side)).resize((image_size, image_size), Image.Resampling.LANCZOS)

        buf = io.BytesIO()
        im.save(buf, format="PNG")
        png_bytes = buf.getvalue()

        raw_prompt = str(row.get("prompt") or row.get("caption") or row.get("text") or "Photorealistic interior room scene").strip()
        plower = raw_prompt.lower()
        kws = [kw for kw in _REAL_IMG_KEYWORDS if kw in plower][:5]
        if not kws:
            kws = ["floor", "wall"]

        if image_only:
            user_text = (
                "Reconstruct the 3D Blender scene shown in this real photograph using `scene_lib` (`import scene_lib as sl`). "
                "Match the room layout, sunlit windows/drapes, furniture, colors, camera framing, and lighting. "
                "Output a single ```python ... ``` block."
            )
        else:
            user_text = (
                f"Instruction: {raw_prompt}\n\n"
                "Reconstruct the 3D Blender scene shown in this real photograph and description using `scene_lib` (`import scene_lib as sl`). "
                "Match the room layout, sunlit windows/drapes, furniture, colors, camera framing, and lighting. "
                "Output a single ```python ... ``` block."
            )

        records.append(
            {
                "part_id": f"real_photo_{idx:04d}",
                "image": im,
                "prompt": [
                    {"role": "system", "content": [{"type": "text", "text": BLENDER_SYSTEM_PROMPT}]},
                    {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user_text}]},
                ],
                "scene_prompt": raw_prompt,
                "target_png_bytes": png_bytes,
                "min_objects": 5,
                "min_materials": 4,
                "required_keywords": kws,
                "auto_light": False,
                "prev_reward": -1.0,
            }
        )

    if not records:
        raise RuntimeError(f"Failed to load any real images from {hf_dataset_id}.")
    print(f"[Real-Image Dataset] Loaded {len(records)} real photographs from {hf_dataset_id}.")
    return Dataset.from_list(records)
