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
  - `sl.set_camera(location=(x, y, z), target=(tx, ty, tz), lens=42)`
- PBR Materials:
  - `sl.pbr_mat(name, color=(r, g, b), metallic=0.0, roughness=0.45, polyhaven_tex=None, uv_scale=1.5)`
  - Textures: "concrete_floor_02", "wood_floor_deck", "plastered_wall", "dark_wood", "limestone_wall", "fabric_pattern_07"
- Grounded Geometry & Furniture (`z_base=0.0` rests flush on Z=0 floor):
  - `sl.add_floor(name, size=(w, d), mat=...)`
  - `sl.add_wall(name, xy=(x, y), width=..., height=..., mat=...)`
  - `sl.add_box(name, xy=(x, y), size=(w, d, h), z_base=0.0, rot_z_deg=0.0, mat=...)`
  - `sl.add_cyl(name, xy=(x, y), radius=..., height=..., z_base=0.0, mat=...)`
  - `sl.add_sphere(name, xy=(x, y), radius=..., z_base=0.0, mat=...)`
  - `z_top = sl.add_table(name, xy=(x, y), size=(w, d, h), top_mat=..., leg_mat=...)`
  - `sl.add_chair(name, xy=(x, y), rot_z_deg=0.0, seat_mat=..., leg_mat=...)`
  - `sl.add_sofa(name, xy=(x, y), width=..., depth=..., seat_h=..., back_h=..., mat=...)`
  - `sl.add_floor_lamp(name, xy=(x, y), height=..., metal_mat=..., shade_mat=...)`
  - `sl.add_arch(name, xy=(x, y), span=..., pillar_h=..., pillar_r=..., lintel_h=..., mat=...)`
  - `sl.place_polyhaven_model("brass_vase_01", name=..., xy=(x, y), z_base=z_top, target_height=0.35)`

Rules:
1. Output ONLY one executable Python block fenced with ```python ... ``` starting with `import scene_lib as sl`.
2. Always include `sl.set_hdri(...)` and `sl.set_camera(...)` at the top so the scene is well-lit and framed to match the target image.
3. Match the target image's layout, proportions, camera framing, and PBR colors/materials accurately with zero floating or colliding meshes.
4. Never call `bpy.ops.render.render()` or `bpy.ops.wm.quit_blender()`.
"""

PROCEDURAL_BLENDER_SCENES: list[dict[str, Any]] = [
    {
        "scene_id": "seed_dining_nook",
        "instruction": "Create a modern dining nook with a dark concrete floor, warm plaster back wall, four-legged oak dining table, two teal upholstered chairs, and a polished brass vase on the table.",
        "keywords": ["floor", "wall", "table", "chair", "vase"],
        "script": """import scene_lib as sl

sl.set_hdri("brown_photostudio_02", strength=1.05, sun_energy=3.2)
sl.set_camera(location=(3.9, -4.2, 2.4), target=(0.0, 0.1, 0.85), lens=42)

m_floor = sl.pbr_mat("SlateFloorMat", color=(0.20, 0.22, 0.25), roughness=0.58, polyhaven_tex="concrete_floor_02", uv_scale=1.5)
m_wall = sl.pbr_mat("PlasterWallMat", color=(0.82, 0.79, 0.74), roughness=0.76, polyhaven_tex="plastered_wall", uv_scale=1.2)
m_oak = sl.pbr_mat("OakTableMat", color=(0.56, 0.36, 0.18), roughness=0.38, polyhaven_tex="wood_floor_deck", uv_scale=2.0)
m_teal = sl.pbr_mat("TealChairMat", color=(0.14, 0.42, 0.48), roughness=0.70, polyhaven_tex="fabric_pattern_07", uv_scale=3.0)
m_leg = sl.pbr_mat("DarkWoodLegMat", color=(0.18, 0.14, 0.11), roughness=0.42)
m_brass = sl.pbr_mat("BrassVaseMat", color=(0.90, 0.68, 0.22), metallic=0.94, roughness=0.14)

sl.add_floor("SlateFloor", size=(8.0, 8.0), mat=m_floor)
sl.add_wall("PlasterWall", xy=(0.0, 2.2), width=8.0, height=3.0, mat=m_wall)
z_top = sl.add_table("OakTable", xy=(0.0, 0.0), size=(1.60, 0.95, 0.78), top_mat=m_oak, leg_mat=m_oak)
sl.add_chair("ChairLeft", xy=(-1.18, 0.0), rot_z_deg=-90, seat_mat=m_teal, leg_mat=m_leg)
sl.add_chair("ChairRight", xy=(1.18, 0.0), rot_z_deg=90, seat_mat=m_teal, leg_mat=m_leg)
sl.place_polyhaven_model("brass_vase_01", name="BrassVase", xy=(0.0, 0.0), z_base=z_top, target_height=0.34, fallback_fn=lambda: sl.add_sphere("BrassVase", xy=(0.0, 0.0), radius=0.17, z_base=z_top, mat=m_brass))
""",
    },
    {
        "scene_id": "seed_courtyard_arch",
        "instruction": "Build a sunlit stone courtyard monument with a concrete plaza floor, two limestone pillars supporting an overhead arch lintel, and a granite plinth holding a metallic bronze orb.",
        "keywords": ["floor", "pillar", "lintel", "plinth", "orb"],
        "script": """import scene_lib as sl

sl.set_hdri("kloofendal_48d_partly_cloudy_puresky", strength=1.0, sun_energy=4.4, sun_rot_deg=(46, 12, 36))
sl.set_camera(location=(4.4, -4.6, 2.6), target=(0.0, 0.1, 1.1), lens=42)

m_plaza = sl.pbr_mat("PlazaFloorMat", color=(0.48, 0.46, 0.42), roughness=0.78, polyhaven_tex="concrete_floor_02", uv_scale=1.2)
m_stone = sl.pbr_mat("LimestoneMat", color=(0.76, 0.72, 0.65), roughness=0.72, polyhaven_tex="limestone_wall", uv_scale=1.5)
m_granite = sl.pbr_mat("GranitePlinthMat", color=(0.28, 0.30, 0.34), roughness=0.42)
m_bronze = sl.pbr_mat("BronzeOrbMat", color=(0.82, 0.52, 0.20), metallic=0.92, roughness=0.16)

sl.add_floor("CourtyardFloor", size=(9.0, 9.0), mat=m_plaza)
sl.add_arch("LimestoneArch", xy=(0.0, 0.50), span=2.2, pillar_h=2.2, pillar_r=0.24, lintel_h=0.36, mat=m_stone)
sl.add_cyl("GranitePlinth", xy=(0.0, -0.50), radius=0.44, height=0.72, z_base=0.0, mat=m_granite)
sl.add_sphere("BronzeOrb", xy=(0.0, -0.50), radius=0.34, z_base=0.72, mat=m_bronze)
""",
    },
    {
        "scene_id": "seed_gallery_pedestals",
        "instruction": "Create a museum gallery with dark concrete floor, white back wall, and three stepped white cylindrical pedestals supporting cobalt, gold, and terracotta spherical sculptures.",
        "keywords": ["floor", "pedestal", "gold", "cobalt", "terracotta"],
        "script": """import scene_lib as sl

sl.set_hdri("studio_small_09", strength=0.95, sun_energy=2.8)
sl.set_camera(location=(3.8, -4.3, 2.3), target=(0.0, 0.0, 0.95), lens=44)

m_floor = sl.pbr_mat("GalleryFloorMat", color=(0.20, 0.21, 0.24), roughness=0.52, polyhaven_tex="concrete_floor_02", uv_scale=1.4)
m_wall = sl.pbr_mat("GalleryWallMat", color=(0.86, 0.86, 0.84), roughness=0.75)
m_ped = sl.pbr_mat("WhitePedestalMat", color=(0.90, 0.90, 0.88), roughness=0.28)
m_cobalt = sl.pbr_mat("CobaltMat", color=(0.14, 0.40, 0.88), metallic=0.35, roughness=0.14)
m_gold = sl.pbr_mat("GoldMat", color=(0.95, 0.74, 0.22), metallic=0.96, roughness=0.10)
m_clay = sl.pbr_mat("TerracottaMat", color=(0.76, 0.34, 0.22), roughness=0.60)

sl.add_floor("GalleryFloor", size=(8.5, 8.5), mat=m_floor)
sl.add_wall("GalleryWall", xy=(0.0, 2.3), width=8.5, height=3.2, mat=m_wall)
sl.add_cyl("PedestalLeft", xy=(-1.2, 0.15), radius=0.40, height=0.72, z_base=0.0, mat=m_ped)
sl.add_cyl("PedestalCenter", xy=(0.0, 0.0), radius=0.46, height=1.10, z_base=0.0, mat=m_ped)
sl.add_cyl("PedestalRight", xy=(1.2, 0.15), radius=0.40, height=0.52, z_base=0.0, mat=m_ped)
sl.add_sphere("CobaltSculpt", xy=(-1.2, 0.15), radius=0.28, z_base=0.72, mat=m_cobalt)
sl.add_sphere("GoldSculpt", xy=(0.0, 0.0), radius=0.34, z_base=1.10, mat=m_gold)
sl.add_sphere("TerracottaSculpt", xy=(1.2, 0.15), radius=0.26, z_base=0.52, mat=m_clay)
""",
    },
    {
        "scene_id": "seed_living_lounge",
        "instruction": "Design a cozy living room lounge with warm hardwood floor, plaster back wall, navy fabric sofa, low walnut coffee table, and standing brass floor lamp beside the sofa.",
        "keywords": ["floor", "sofa", "table", "lamp"],
        "script": """import scene_lib as sl

sl.set_hdri("photo_studio_loft_hall", strength=1.0, sun_energy=3.0)
sl.set_camera(location=(4.0, -4.1, 2.3), target=(0.15, 0.45, 0.75), lens=40)

m_floor = sl.pbr_mat("OakFloorMat", color=(0.48, 0.34, 0.20), roughness=0.46, polyhaven_tex="wood_floor_deck", uv_scale=1.8)
m_wall = sl.pbr_mat("PlasterWallMat", color=(0.84, 0.81, 0.76), roughness=0.75, polyhaven_tex="plastered_wall", uv_scale=1.2)
m_sofa = sl.pbr_mat("NavySofaMat", color=(0.14, 0.22, 0.42), roughness=0.74, polyhaven_tex="fabric_pattern_07", uv_scale=3.0)
m_walnut = sl.pbr_mat("WalnutMat", color=(0.34, 0.20, 0.11), roughness=0.35, polyhaven_tex="dark_wood", uv_scale=2.0)
m_brass = sl.pbr_mat("BrassLampMat", color=(0.88, 0.68, 0.24), metallic=0.92, roughness=0.18)
m_shade = sl.pbr_mat("CreamShadeMat", color=(0.95, 0.91, 0.80), roughness=0.62)

sl.add_floor("HardwoodFloor", size=(8.0, 8.0), mat=m_floor)
sl.add_wall("LoungeWall", xy=(0.0, 2.1), width=8.0, height=3.0, mat=m_wall)
sl.add_sofa("NavySofa", xy=(0.0, 1.15), width=2.2, depth=0.86, seat_h=0.44, back_h=0.46, mat=m_sofa)
sl.add_table("CoffeeTable", xy=(0.0, -0.20), size=(1.32, 0.66, 0.42), top_thick=0.05, leg_w=0.05, top_mat=m_walnut, leg_mat=m_walnut)
sl.add_floor_lamp("BrassFloorLamp", xy=(1.55, 1.15), height=1.82, metal_mat=m_brass, shade_mat=m_shade)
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


def generate_procedural_blender_scenes(num_variations: int = 24, seed: int = 42) -> list[dict[str, Any]]:
    """Generate parameterized, physically grounded `scene_lib` + Poly Haven PBR scenes."""
    if num_variations <= 0:
        return []
    rng = random.Random(seed)
    generated: list[dict[str, Any]] = []
    metals = [m for m in _MATERIAL_PALETTES if m[2] >= 0.4]
    woods = [m for m in _MATERIAL_PALETTES if "wood" in m[0]]
    fabrics = [m for m in _MATERIAL_PALETTES if any(t in m[0] for t in ("fabric", "velvet", "linen", "clay"))]
    stones = [m for m in _MATERIAL_PALETTES if any(t in m[0] for t in ("limestone", "granite", "marble"))]

    for idx in range(num_variations):
        template = idx % 4
        fl_name, fl_rgb, fl_rough, fl_tex = rng.choice(_FLOOR_PALETTES)
        sky_name, hdri_id, sun_e = rng.choice(_HDRI_PALETTES)
        cam_x = round(rng.uniform(3.6, 4.5), 2)
        cam_y = round(rng.uniform(-4.6, -3.7), 2)
        cam_z = round(rng.uniform(2.2, 2.9), 2)

        if template == 0:
            tw = round(rng.uniform(1.35, 1.80), 2)
            td = round(rng.uniform(0.85, 1.05), 2)
            th = round(rng.uniform(0.74, 0.82), 2)
            vr = round(rng.uniform(0.15, 0.22), 2)
            w_name, w_rgb, w_met, w_rough, w_tex = rng.choice(woods)
            c_name, c_rgb, c_met, c_rough, c_tex = rng.choice(fabrics)
            v_name, v_rgb, v_met, v_rough, v_tex = rng.choice(metals)
            cx = round(tw / 2.0 + 0.40, 2)
            use_ph_vase = (idx % 8 == 0)
            vase_line = (
                'sl.place_polyhaven_model("brass_vase_01", name="CenterVase", xy=(0.0, 0.0), z_base=z_top, target_height=0.34, fallback_fn=lambda: sl.add_sphere("CenterVase", xy=(0.0, 0.0), radius=0.17, z_base=z_top, mat=m_vase))'
                if use_ph_vase
                else f'sl.add_sphere("CenterVase", xy=(0.0, 0.0), radius={vr}, z_base=z_top, mat=m_vase)'
            )
            script = f"""import scene_lib as sl

sl.set_hdri("{hdri_id}", strength=1.0, sun_energy={sun_e})
sl.set_camera(location=({cam_x}, {cam_y}, {cam_z}), target=(0.0, 0.1, 0.8), lens=42)

m_floor = {_mat_expr("FloorMat", fl_rgb, 0.0, fl_rough, fl_tex)}
m_wall = sl.pbr_mat("WallMat", color=(0.82, 0.79, 0.74), roughness=0.76, polyhaven_tex="plastered_wall", uv_scale=1.2)
m_table = {_mat_expr("TableMat", w_rgb, w_met, w_rough, w_tex)}
m_chair = {_mat_expr("ChairMat", c_rgb, c_met, c_rough, c_tex)}
m_vase = {_mat_expr("VaseMat", v_rgb, v_met, v_rough, v_tex)}

sl.add_floor("RoomFloor", size=(8.0, 8.0), mat=m_floor)
sl.add_wall("BackWall", xy=(0.0, 2.2), width=8.0, height=3.0, mat=m_wall)
z_top = sl.add_table("DiningTable", xy=(0.0, 0.0), size=({tw}, {td}, {th}), top_mat=m_table, leg_mat=m_table)
sl.add_chair("ChairLeft", xy=({-cx}, 0.0), rot_z_deg=-90, seat_mat=m_chair, leg_mat=m_table)
sl.add_chair("ChairRight", xy=({cx}, 0.0), rot_z_deg=90, seat_mat=m_chair, leg_mat=m_table)
{vase_line}
"""
            instruction = (
                f"Create a {sky_name} dining nook with a {fl_name} floor, plaster back wall, "
                f"{w_name} table, two {c_name} chairs, and a {v_name} centerpiece vase on the table."
            )
            keywords = ["floor", "table", "chair", "vase"]
        elif template == 1:
            h1 = round(rng.uniform(0.45, 0.80), 2)
            h2 = round(rng.uniform(0.92, 1.25), 2)
            h3 = round(rng.uniform(0.40, 0.72), 2)
            r1 = round(rng.uniform(0.22, 0.29), 2)
            r2 = round(rng.uniform(0.28, 0.35), 2)
            r3 = round(rng.uniform(0.22, 0.29), 2)
            p_name, p_rgb, p_met, p_rough, p_tex = rng.choice(stones)
            s1_name, s1_rgb, s1_met, s1_rough, s1_tex = rng.choice(metals + fabrics)
            s2_name, s2_rgb, s2_met, s2_rough, s2_tex = rng.choice(metals)
            s3_name, s3_rgb, s3_met, s3_rough, s3_tex = rng.choice(fabrics + metals)
            script = f"""import scene_lib as sl

sl.set_hdri("{hdri_id}", strength=1.0, sun_energy={sun_e})
sl.set_camera(location=({cam_x}, {cam_y}, {cam_z}), target=(0.0, 0.0, 0.9), lens=44)

m_floor = {_mat_expr("FloorMat", fl_rgb, 0.0, fl_rough, fl_tex)}
m_wall = sl.pbr_mat("GalleryWallMat", color=(0.86, 0.86, 0.84), roughness=0.75)
m_ped = {_mat_expr("PedestalMat", p_rgb, p_met, p_rough, p_tex)}
m_s1 = {_mat_expr("LeftMat", s1_rgb, s1_met, s1_rough, s1_tex)}
m_s2 = {_mat_expr("CenterMat", s2_rgb, s2_met, s2_rough, s2_tex)}
m_s3 = {_mat_expr("RightMat", s3_rgb, s3_met, s3_rough, s3_tex)}

sl.add_floor("GalleryFloor", size=(8.5, 8.5), mat=m_floor)
sl.add_wall("GalleryWall", xy=(0.0, 2.3), width=8.5, height=3.2, mat=m_wall)
sl.add_cyl("PedestalLeft", xy=(-1.22, 0.15), radius=0.40, height={h1}, z_base=0.0, mat=m_ped)
sl.add_cyl("PedestalCenter", xy=(0.0, 0.0), radius=0.46, height={h2}, z_base=0.0, mat=m_ped)
sl.add_cyl("PedestalRight", xy=(1.22, 0.15), radius=0.40, height={h3}, z_base=0.0, mat=m_ped)
sl.add_sphere("SculptLeft", xy=(-1.22, 0.15), radius={r1}, z_base={h1}, mat=m_s1)
sl.add_sphere("SculptCenter", xy=(0.0, 0.0), radius={r2}, z_base={h2}, mat=m_s2)
sl.add_sphere("SculptRight", xy=(1.22, 0.15), radius={r3}, z_base={h3}, mat=m_s3)
"""
            instruction = (
                f"Create a {sky_name} museum gallery with a {fl_name} floor and three stepped {p_name} "
                f"cylindrical pedestals holding {s1_name}, {s2_name}, and {s3_name} spherical sculptures."
            )
            keywords = ["floor", "pedestal", "sculpt"]
        elif template == 2:
            ph = round(rng.uniform(1.9, 2.4), 2)
            span = round(rng.uniform(2.0, 2.5), 2)
            plinth_h = round(rng.uniform(0.55, 0.85), 2)
            orb_r = round(rng.uniform(0.28, 0.36), 2)
            st_name, st_rgb, st_met, st_rough, st_tex = rng.choice(stones)
            pl_name, pl_rgb, pl_met, pl_rough, pl_tex = rng.choice(stones)
            ob_name, ob_rgb, ob_met, ob_rough, ob_tex = rng.choice(metals)
            script = f"""import scene_lib as sl

sl.set_hdri("kloofendal_48d_partly_cloudy_puresky", strength=1.0, sun_energy={sun_e})
sl.set_camera(location=({cam_x}, {cam_y}, {cam_z}), target=(0.0, 0.1, 1.05), lens=42)

m_floor = {_mat_expr("FloorMat", fl_rgb, 0.0, fl_rough, fl_tex)}
m_stone = {_mat_expr("StoneMat", st_rgb, st_met, st_rough, st_tex)}
m_plinth = {_mat_expr("PlinthMat", pl_rgb, pl_met, pl_rough, pl_tex)}
m_orb = {_mat_expr("OrbMat", ob_rgb, ob_met, ob_rough, ob_tex)}

sl.add_floor("CourtyardFloor", size=(9.0, 9.0), mat=m_floor)
sl.add_arch("CourtyardArch", xy=(0.0, 0.50), span={span}, pillar_h={ph}, pillar_r=0.24, lintel_h=0.36, mat=m_stone)
sl.add_cyl("CenterPlinth", xy=(0.0, -0.50), radius=0.44, height={plinth_h}, z_base=0.0, mat=m_plinth)
sl.add_sphere("MonumentOrb", xy=(0.0, -0.50), radius={orb_r}, z_base={plinth_h}, mat=m_orb)
"""
            instruction = (
                f"Build a sunlit courtyard monument on a {fl_name} plaza with two {st_name} pillars "
                f"supporting an arch lintel, plus a {pl_name} plinth topped by a {ob_name} orb."
            )
            keywords = ["floor", "pillar", "lintel", "plinth", "orb"]
        else:
            sf_name, sf_rgb, sf_met, sf_rough, sf_tex = rng.choice(fabrics)
            tb_name, tb_rgb, tb_met, tb_rough, tb_tex = rng.choice(woods)
            lp_name, lp_rgb, lp_met, lp_rough, lp_tex = rng.choice(metals)
            sw = round(rng.uniform(1.9, 2.35), 2)
            lamp_x = round(sw / 2.0 + 0.45, 2)
            script = f"""import scene_lib as sl

sl.set_hdri("{hdri_id}", strength=1.0, sun_energy={sun_e})
sl.set_camera(location=({cam_x}, {cam_y}, {cam_z}), target=(0.15, 0.45, 0.72), lens=40)

m_floor = {_mat_expr("FloorMat", fl_rgb, 0.0, fl_rough, fl_tex)}
m_wall = sl.pbr_mat("WallMat", color=(0.84, 0.81, 0.76), roughness=0.75, polyhaven_tex="plastered_wall", uv_scale=1.2)
m_sofa = {_mat_expr("SofaMat", sf_rgb, sf_met, sf_rough, sf_tex)}
m_table = {_mat_expr("TableMat", tb_rgb, tb_met, tb_rough, tb_tex)}
m_lamp = {_mat_expr("LampMetalMat", lp_rgb, lp_met, lp_rough, lp_tex)}
m_shade = sl.pbr_mat("ShadeMat", color=(0.95, 0.91, 0.80), roughness=0.62)

sl.add_floor("LoungeFloor", size=(8.0, 8.0), mat=m_floor)
sl.add_wall("LoungeWall", xy=(0.0, 2.1), width=8.0, height=3.0, mat=m_wall)
sl.add_sofa("LoungeSofa", xy=(0.0, 1.15), width={sw}, depth=0.86, seat_h=0.44, back_h=0.46, mat=m_sofa)
sl.add_table("CoffeeTable", xy=(0.0, -0.20), size=(1.32, 0.66, 0.42), top_thick=0.05, leg_w=0.05, top_mat=m_table, leg_mat=m_table)
sl.add_floor_lamp("FloorLamp", xy=({lamp_x}, 1.15), height=1.82, metal_mat=m_lamp, shade_mat=m_shade)
"""
            instruction = (
                f"Design a {sky_name} living room lounge with a {fl_name} floor, {sf_name} sofa, "
                f"low {tb_name} coffee table, and a {lp_name} standing floor lamp."
            )
            keywords = ["floor", "sofa", "table", "lamp"]

        generated.append(
            {
                "scene_id": f"proc_var_{idx:03d}",
                "instruction": instruction,
                "keywords": keywords,
                "script": script,
            }
        )
    return generated


def build_grpo_blender_dataset(
    num_hf_samples: int = 16,
    hf_dataset_id: str = "FreedomIntelligence/BlendNet",
    include_procedural: bool = True,
    num_procedural_variations: int = 0,
    image_size: int = 256,
    samples: int = 12,
    image_only: bool = False,
) -> Dataset:
    """Build an Arrow Dataset of `(image, prompt, target_png_bytes, scene_spec)` rows for Blender GRPO training."""
    records: list[dict[str, Any]] = []

    if include_procedural:
        proc_items = list(PROCEDURAL_BLENDER_SCENES) + generate_procedural_blender_scenes(
            num_variations=num_procedural_variations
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
                        records.append(rec)
        print(f"[Blender Dataset] Rendered {len(records)} procedural `scene_lib` + Poly Haven PBR environments.")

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
