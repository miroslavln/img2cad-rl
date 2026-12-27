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
        "split": "in_domain",
        "image": "modern_dining_room.png",
        "prompt": (
            "Modern minimalist dining room with dark slate tile floor, warm plaster back wall, "
            "central oak dining table, two flanking teal upholstered chairs, and a polished brass vase."
        ),
        "min_objects": 5,
        "min_materials": 4,
        "required_keywords": ["floor", "wall", "table", "chair", "vase"],
        "baseline_script": """import scene_lib as sl

sl.set_hdri("brown_photostudio_02", strength=0.35, sun_energy=0.0)
sl.set_camera(location=(2.2, -3.1, 1.55), target=(0.0, 0.25, 0.72), lens=38, dof_fstop=5.6)

m_floor = sl.pbr_mat("SlateFloorMat", color=(0.24, 0.26, 0.29), roughness=0.45, polyhaven_tex="patterned_slate_tiles", uv_scale=0.9, tint_strength=0.55)
m_wall = sl.pbr_mat("PlasterWallMat", color=(0.91, 0.88, 0.82), roughness=0.80, polyhaven_tex="plastered_wall", uv_scale=0.8, tint_strength=0.35)
m_oak = sl.pbr_mat("OakTableMat", color=(0.64, 0.44, 0.25), roughness=0.38, polyhaven_tex="wood_floor", uv_scale=1.6, tint_strength=0.35)
m_brass = sl.pbr_mat("BrassVaseMat", color=(0.92, 0.72, 0.24), metallic=0.95, roughness=0.14)

sl.add_room(width=6.4, depth=5.6, height=3.1, floor_mat=m_floor, wall_mat=m_wall, window_side="right", window_light_energy=320.0, window_color=(1.0, 0.96, 0.90))
tbl = sl.place_asset("WoodenTable_01", name="OakDiningTable", xy=(0.0, 0.25), z_base=0.0, target_height=0.76, rot_z_deg=0, fallback_fn=lambda: sl.add_table("OakDiningTable", xy=(0.0, 0.25), size=(1.65, 0.95, 0.76), top_mat=m_oak))
tb = sl.bounds(tbl)
sl.place_asset("GreenChair_01", name="TealChairLeft", xy=(tb["min_x"] - 0.38, 0.25), z_base=0.0, target_height=0.82, rot_z_deg=90, tint_color=(0.10, 0.38, 0.46), tint_strength=0.82)
sl.place_asset("GreenChair_01", name="TealChairRight", xy=(tb["max_x"] + 0.38, 0.25), z_base=0.0, target_height=0.82, rot_z_deg=-90, tint_color=(0.10, 0.38, 0.46), tint_strength=0.82)
sl.place_asset("brass_vase_03", name="BrassCenterpieceVase", xy=(0.0, 0.25), z_base=tb["max_z"], target_height=0.32, fallback_fn=lambda: sl.add_sphere("BrassCenterpieceVase", xy=(0.0, 0.25), radius=0.16, z_base=tb["max_z"], mat=m_brass))
""",
    },
    {
        "scene_id": "stone_courtyard_arch",
        "split": "in_domain",
        "image": "stone_courtyard_arch.png",
        "prompt": (
            "Sunlit limestone courtyard monument with stone plaza floor, two tall cylindrical limestone pillars "
            "supporting a rectangular stone lintel arch, and a dark granite cylindrical plinth holding a polished bronze sphere."
        ),
        "min_objects": 6,
        "min_materials": 4,
        "required_keywords": ["floor", "pillar", "lintel", "plinth", "bronze"],
        "baseline_script": """import scene_lib as sl

sl.set_hdri("kloofendal_48d_partly_cloudy_puresky", strength=1.1, rotation_z_deg=35, sun_energy=5.0, sun_rot_deg=(48, 10, 42))
sl.set_camera(location=(2.8, -4.3, 1.55), target=(0.0, 0.15, 1.30), lens=42, dof_fstop=5.6)

m_plaza = sl.pbr_mat("CourtyardFloorMat", color=(0.76, 0.73, 0.67), roughness=0.72, polyhaven_tex="monastery_stone_floor", uv_scale=0.65, tint_strength=0.30)
m_stone = sl.pbr_mat("LimestoneArchMat", color=(0.82, 0.77, 0.69), roughness=0.76, polyhaven_tex="clay_plaster", uv_scale=0.9, tint_strength=0.35)
m_granite = sl.pbr_mat("GranitePlinthMat", color=(0.16, 0.18, 0.20), roughness=0.34, polyhaven_tex="granite_tile", uv_scale=1.5, tint_strength=0.65)
m_bronze = sl.pbr_mat("BronzeOrbMat", color=(0.80, 0.52, 0.22), metallic=0.94, roughness=0.14)

sl.add_floor("CourtyardFloor", size=(14.0, 14.0), mat=m_plaza)
sl.add_wall("CourtyardLowWall", xy=(0.0, 3.6), width=14.0, height=1.15, thickness=0.35, mat=m_stone)
sl.add_arch("LimestoneArch", xy=(0.0, 0.75), span=2.0, pillar_h=2.55, pillar_r=0.25, lintel_h=0.46, mat=m_stone)
sl.add_cyl("GranitePlinth", xy=(0.0, -0.55), radius=0.42, height=1.02, z_base=0.0, mat=m_granite, bevel=0.012)
sl.add_sphere("BronzeSphere", xy=(0.0, -0.55), radius=0.36, z_base=1.02, mat=m_bronze)
""",
    },
    {
        "scene_id": "gallery_sculpture_hall",
        "split": "in_domain",
        "image": "gallery_sculpture_hall.png",
        "prompt": (
            "Contemporary art museum gallery with dark gray concrete floor and three stepped white cylindrical pedestals "
            "holding glossy cobalt blue, polished gold, and matte terracotta spherical sculptures."
        ),
        "min_objects": 7,
        "min_materials": 5,
        "required_keywords": ["floor", "pedestal", "cobalt", "gold", "terracotta"],
        "baseline_script": """import scene_lib as sl

sl.set_hdri("studio_small_09", strength=0.30, sun_energy=0.0)
sl.set_camera(location=(2.1, -3.5, 1.45), target=(0.0, 0.15, 0.95), lens=40, dof_fstop=5.6)

m_floor = sl.pbr_mat("GalleryConcreteFloorMat", color=(0.24, 0.25, 0.27), roughness=0.38, polyhaven_tex="concrete_floor_02", uv_scale=0.85, tint_strength=0.45)
m_wall = sl.pbr_mat("GalleryWallMat", color=(0.91, 0.91, 0.89), roughness=0.78)
m_ped = sl.pbr_mat("WhitePedestalMat", color=(0.93, 0.93, 0.91), roughness=0.30)
m_cobalt = sl.pbr_mat("CobaltMat", color=(0.08, 0.24, 0.76), metallic=0.18, roughness=0.08)
m_gold = sl.pbr_mat("GoldMat", color=(0.96, 0.76, 0.22), metallic=0.98, roughness=0.07)
m_clay = sl.pbr_mat("TerracottaMat", color=(0.74, 0.34, 0.20), roughness=0.68)

sl.add_room(width=6.6, depth=6.0, height=3.4, floor_mat=m_floor, wall_mat=m_wall, window_side="right", window_light_energy=190.0, window_color=(0.97, 0.98, 1.0), ceiling_spots=3)
sl.add_cyl("PedestalLeft", xy=(-1.18, 0.20), radius=0.36, height=0.82, z_base=0.0, mat=m_ped, bevel=0.008)
sl.add_cyl("PedestalCenter", xy=(0.0, 0.10), radius=0.40, height=1.18, z_base=0.0, mat=m_ped, bevel=0.008)
sl.add_cyl("PedestalRight", xy=(1.18, 0.20), radius=0.36, height=0.56, z_base=0.0, mat=m_ped, bevel=0.008)
sl.add_sphere("CobaltSculpt", xy=(-1.18, 0.20), radius=0.28, z_base=0.82, mat=m_cobalt)
sl.add_sphere("GoldSculpt", xy=(0.0, 0.10), radius=0.33, z_base=1.18, mat=m_gold)
sl.add_sphere("TerracottaSculpt", xy=(1.18, 0.20), radius=0.26, z_base=0.56, mat=m_clay)
""",
    },
    {
        "scene_id": "cozy_living_lounge",
        "split": "in_domain",
        "image": "cozy_living_lounge.png",
        "prompt": (
            "Cozy modern living room with warm hardwood oak floor, navy blue fabric sofa against the back wall, "
            "low walnut wood coffee table in front, and a tall brushed brass standing floor lamp with cream fabric shade."
        ),
        "min_objects": 5,
        "min_materials": 4,
        "required_keywords": ["floor", "sofa", "table", "lamp"],
        "baseline_script": """import scene_lib as sl

sl.set_hdri("photo_studio_loft_hall", strength=0.30, sun_energy=0.0)
sl.set_camera(location=(1.9, -3.1, 1.35), target=(0.05, 0.55, 0.72), lens=38, dof_fstop=4.5)

m_floor = sl.pbr_mat("OakHardwoodFloorMat", color=(0.56, 0.38, 0.22), roughness=0.40, polyhaven_tex="wood_floor", uv_scale=0.95, tint_strength=0.25)
m_wall = sl.pbr_mat("WarmWallMat", color=(0.91, 0.88, 0.82), roughness=0.80, polyhaven_tex="plastered_wall", uv_scale=0.8, tint_strength=0.35)
m_brass = sl.pbr_mat("BrassLampMat", color=(0.88, 0.68, 0.26), metallic=0.94, roughness=0.18)
m_shade = sl.pbr_mat("CreamShadeMat", color=(0.97, 0.92, 0.80), roughness=0.68, emission_strength=0.45)

sl.add_room(width=5.8, depth=5.4, height=3.1, floor_mat=m_floor, wall_mat=m_wall, window_side="right", window_light_energy=260.0, window_color=(1.0, 0.95, 0.87))
sl.place_asset("sofa_02", name="NavySofa", xy=(-0.10, 1.25), z_base=0.0, target_height=0.86, rot_z_deg=0, tint_color=(0.12, 0.20, 0.36), tint_strength=0.82)
sl.place_asset("CoffeeTable_01", name="WalnutCoffeeTable", xy=(-0.15, -0.15), z_base=0.0, target_height=0.42, rot_z_deg=0)
sl.add_floor_lamp("BrassFloorLamp", xy=(1.55, 1.25), height=1.78, metal_mat=m_brass, shade_mat=m_shade, bulb_energy=55.0)
""",
    },
    {
        "scene_id": "scandi_bedroom",
        "split": "out_of_domain",
        "image": "scandi_bedroom.jpg",
        "prompt": (
            "Sunlit minimalist Scandinavian bedroom with light oak hardwood floor, warm off-white plaster walls, "
            "low wooden platform bed with crisp white bedding, flanking wooden nightstands, woven beige area rug, "
            "and a tall window on the left with soft morning sunlight."
        ),
        "min_objects": 6,
        "min_materials": 4,
        "required_keywords": ["floor", "bed", "nightstand", "rug"],
        "baseline_script": """import scene_lib as sl

sl.set_hdri("brown_photostudio_02", strength=0.35, sun_energy=0.0)
sl.set_camera(location=(1.9, -3.2, 1.35), target=(0.0, 0.70, 0.70), lens=36, dof_fstop=4.5)

m_floor = sl.pbr_mat("OakFloorMat", color=(0.64, 0.48, 0.30), roughness=0.40, polyhaven_tex="wood_floor", uv_scale=0.95, tint_strength=0.25)
m_wall = sl.pbr_mat("PlasterWallMat", color=(0.93, 0.91, 0.87), roughness=0.82, polyhaven_tex="plastered_wall", uv_scale=0.8, tint_strength=0.30)

sl.add_room(width=5.8, depth=5.6, height=3.0, floor_mat=m_floor, wall_mat=m_wall, window_side="left", window_light_energy=280.0)
sl.add_rug("BedroomRug", xy=(0.0, 0.45), size=(3.0, 2.2))
sl.add_bed("PlatformBed", xy=(0.0, 0.95), size=(1.75, 2.05, 0.50))
sl.place_asset("ClassicNightstand_01", name="NightstandLeft", xy=(-1.32, 1.65), z_base=0.0, target_height=0.58)
sl.place_asset("ClassicNightstand_01", name="NightstandRight", xy=(1.32, 1.65), z_base=0.0, target_height=0.58)
""",
    },
    {
        "scene_id": "modern_home_office",
        "split": "out_of_domain",
        "image": "modern_home_office.jpg",
        "prompt": (
            "Modern sunlit home office with warm hardwood floor, light gray walls, oak wood desk, ergonomic chair, "
            "brass desk lamp, tall wooden bookshelf against the back wall, and a potted plant in the corner."
        ),
        "min_objects": 6,
        "min_materials": 4,
        "required_keywords": ["floor", "desk", "chair", "shelf", "plant"],
        "baseline_script": """import scene_lib as sl

sl.set_hdri("studio_small_09", strength=0.35, sun_energy=0.0)
sl.set_camera(location=(2.0, -3.1, 1.45), target=(0.0, 0.55, 0.85), lens=38, dof_fstop=5.0)

m_floor = sl.pbr_mat("OakFloorMat", color=(0.56, 0.38, 0.22), roughness=0.40, polyhaven_tex="wood_floor", uv_scale=0.95, tint_strength=0.25)
m_wall = sl.pbr_mat("GrayWallMat", color=(0.86, 0.87, 0.88), roughness=0.80, polyhaven_tex="grey_plaster", uv_scale=0.8, tint_strength=0.30)

sl.add_room(width=5.8, depth=5.4, height=3.1, floor_mat=m_floor, wall_mat=m_wall, window_side="right", window_light_energy=280.0)
desk = sl.place_asset("metal_office_desk", name="OfficeDesk", xy=(0.0, 0.05), z_base=0.0, target_height=0.75)
db = sl.bounds(desk)
sl.place_asset("GreenChair_01", name="OfficeChair", xy=(0.0, db["min_y"] - 0.55), z_base=0.0, target_height=0.84, rot_z_deg=0, tint_color=(0.18, 0.22, 0.28), tint_strength=0.80)
sl.place_asset("desk_lamp_arm_01", name="DeskLamp", xy=(db["max_x"] - 0.20, 0.05), z_base=db["max_z"], target_height=0.45)
sl.place_asset("Shelf_01", name="Bookshelf", xy=(-1.75, 1.55), z_base=0.0, target_height=1.95)
sl.place_asset("potted_plant_01", name="CornerPlant", xy=(1.75, 1.45), z_base=0.0, target_height=1.15)
""",
    },
    {
        "scene_id": "minimalist_kitchen_island",
        "split": "out_of_domain",
        "image": "minimalist_kitchen_island.jpg",
        "prompt": (
            "Minimalist modern kitchen with a white marble waterfall island in the center, three barstools lined up "
            "in front, two matte black brass-accented pendant lamps hanging above, and light oak back cabinets."
        ),
        "min_objects": 7,
        "min_materials": 4,
        "required_keywords": ["floor", "island", "barstool", "pendant"],
        "baseline_script": """import scene_lib as sl

sl.set_hdri("studio_small_09", strength=0.35, sun_energy=0.0)
sl.set_camera(location=(2.1, -3.2, 1.50), target=(0.0, 0.35, 0.92), lens=38, dof_fstop=5.6)

m_floor = sl.pbr_mat("FloorMat", color=(0.56, 0.40, 0.25), roughness=0.40, polyhaven_tex="wood_floor", uv_scale=0.95, tint_strength=0.25)
m_wall = sl.pbr_mat("WallMat", color=(0.93, 0.92, 0.90), roughness=0.80, polyhaven_tex="plastered_wall", uv_scale=0.8, tint_strength=0.30)
m_cab = sl.pbr_mat("CabinetMat", color=(0.74, 0.58, 0.38), roughness=0.42, polyhaven_tex="wood_floor", uv_scale=1.5, tint_strength=0.30)

sl.add_room(width=6.6, depth=5.8, height=3.1, floor_mat=m_floor, wall_mat=m_wall, window_side="right", window_light_energy=280.0)
sl.add_box("BackCabinets", xy=(0.0, 1.95), size=(4.2, 0.62, 0.90), z_base=0.0, mat=m_cab, bevel=0.008)
sl.add_kitchen_island("MarbleIsland", xy=(0.0, 0.25), size=(2.35, 0.95, 0.92))
for i, sx in enumerate((-0.72, 0.0, 0.72)):
    sl.place_asset("bar_chair_round_01", name=f"Barstool_{i}", xy=(sx, -0.58), z_base=0.0, target_height=0.68)
sl.add_pendant_lamp("PendantLeft", xy=(-0.58, 0.25), ceiling_z=3.1, drop=0.95)
sl.add_pendant_lamp("PendantRight", xy=(0.58, 0.25), ceiling_z=3.1, drop=0.95)
""",
    },
    {
        "scene_id": "cafe_bistro_corner",
        "split": "out_of_domain",
        "image": "cafe_bistro_corner.jpg",
        "prompt": (
            "Cozy cafe bistro corner with terracotta tile floor, warm cream walls, round marble-top bistro table, "
            "two bentwood cafe chairs, small ceramic vase on the table, window morning light, and a potted olive tree."
        ),
        "min_objects": 5,
        "min_materials": 4,
        "required_keywords": ["floor", "table", "chair", "plant"],
        "baseline_script": """import scene_lib as sl

sl.set_hdri("brown_photostudio_02", strength=0.40, sun_energy=0.0)
sl.set_camera(location=(1.8, -2.9, 1.38), target=(0.0, 0.25, 0.75), lens=38, dof_fstop=4.5)

m_floor = sl.pbr_mat("TerracottaFloorMat", color=(0.70, 0.42, 0.28), roughness=0.58, polyhaven_tex="terracotta_floor_tiles", uv_scale=0.9, tint_strength=0.35)
m_wall = sl.pbr_mat("CreamWallMat", color=(0.93, 0.89, 0.81), roughness=0.80, polyhaven_tex="plastered_wall", uv_scale=0.8, tint_strength=0.30)

sl.add_room(width=5.6, depth=5.2, height=3.1, floor_mat=m_floor, wall_mat=m_wall, window_side="right", window_light_energy=300.0)
tbl = sl.place_asset("round_wooden_table_01", name="BistroTable", xy=(0.0, 0.25), z_base=0.0, target_height=0.75)
tb = sl.bounds(tbl)
sl.place_asset("dining_chair_02", name="CafeChairLeft", xy=(tb["min_x"] - 0.36, 0.25), z_base=0.0, target_height=0.82, rot_z_deg=90)
sl.place_asset("dining_chair_02", name="CafeChairRight", xy=(tb["max_x"] + 0.36, 0.25), z_base=0.0, target_height=0.82, rot_z_deg=-90)
sl.place_asset("ceramic_vase_01", name="TableVase", xy=(0.0, 0.25), z_base=tb["max_z"], target_height=0.22)
sl.place_asset("potted_plant_02", name="OlivePlant", xy=(-1.55, 1.55), z_base=0.0, target_height=1.25)
""",
    },
    {
        "scene_id": "japanese_zen_patio",
        "split": "out_of_domain",
        "image": "japanese_zen_patio.jpg",
        "prompt": (
            "Serene Japanese zen garden patio with warm cedar wood deck, raked white gravel beside the deck, "
            "stone lantern, sculptural potted plant/bonsai, and soft golden afternoon sunlight."
        ),
        "min_objects": 5,
        "min_materials": 4,
        "required_keywords": ["floor", "lantern", "plant"],
        "baseline_script": """import scene_lib as sl

sl.set_hdri("kloofendal_48d_partly_cloudy_puresky", strength=1.05, rotation_z_deg=55, sun_energy=4.2, sun_rot_deg=(38, 12, 50))
sl.set_camera(location=(2.6, -3.8, 1.45), target=(0.0, 0.45, 0.72), lens=40, dof_fstop=5.0)

m_gravel = sl.pbr_mat("GravelMat", color=(0.82, 0.81, 0.78), roughness=0.86, polyhaven_tex="monastery_stone_floor", uv_scale=1.2, tint_strength=0.45)
m_deck = sl.pbr_mat("CedarDeckMat", color=(0.60, 0.40, 0.22), roughness=0.48, polyhaven_tex="wood_floor_deck", uv_scale=1.1, tint_strength=0.30)
m_shoji = sl.pbr_mat("ShojiWallMat", color=(0.92, 0.90, 0.85), roughness=0.78)
m_stone = sl.pbr_mat("StoneMat", color=(0.56, 0.56, 0.53), roughness=0.78)

sl.add_floor("GravelGround", size=(12.0, 12.0), mat=m_gravel)
sl.mark_structural(sl.add_box("CedarDeck", xy=(0.0, 1.15), size=(5.2, 2.4, 0.14), z_base=0.0, mat=m_deck, bevel=0.01), is_floor_like=True)
sl.add_wall("ShojiBackWall", xy=(0.0, 2.35), width=5.2, height=2.6, mat=m_shoji)
sl.place_asset("Lantern_01", name="StoneLantern", xy=(1.35, -0.55), z_base=0.0, target_height=0.95)
sl.place_asset("potted_plant_01", name="BonsaiPlanter", xy=(-1.15, 0.95), z_base=0.14, target_height=0.88)
""",
    },
    {
        "scene_id": "mediterranean_colonnade",
        "split": "out_of_domain",
        "image": "mediterranean_colonnade.jpg",
        "prompt": (
            "Sunlit Mediterranean stone courtyard colonnade with three repeating sandstone arches on cylindrical "
            "columns, warm terracotta floor tiles, terracotta planters with green plants, and deep blue clear sky."
        ),
        "min_objects": 6,
        "min_materials": 3,
        "required_keywords": ["floor", "colonnade", "pillar", "plant"],
        "baseline_script": """import scene_lib as sl

sl.set_hdri("kloofendal_48d_partly_cloudy_puresky", strength=1.15, rotation_z_deg=40, sun_energy=5.5, sun_rot_deg=(46, 12, 38))
sl.set_camera(location=(2.8, -4.4, 1.55), target=(0.0, 0.75, 1.35), lens=38, dof_fstop=5.6)

m_tile = sl.pbr_mat("TerracottaFloorMat", color=(0.74, 0.44, 0.28), roughness=0.62, polyhaven_tex="terracotta_floor_tiles", uv_scale=0.85, tint_strength=0.35)
m_sand = sl.pbr_mat("SandstoneMat", color=(0.86, 0.78, 0.65), roughness=0.74, polyhaven_tex="clay_plaster", uv_scale=0.85, tint_strength=0.35)

sl.add_floor("ColonnadePlaza", size=(16.0, 16.0), mat=m_tile)
sl.add_colonnade("StoneColonnade", xy=(0.0, 1.25), count=3, span=1.95, pillar_h=2.55, pillar_r=0.22, lintel_h=0.44, mat=m_sand)
sl.place_asset("potted_plant_01", name="PlanterLeft", xy=(-1.95, -0.35), z_base=0.0, target_height=1.05)
sl.place_asset("potted_plant_02", name="PlanterRight", xy=(1.95, -0.35), z_base=0.0, target_height=1.05)
""",
    },
    {
        "scene_id": "industrial_loft_studio",
        "split": "out_of_domain",
        "image": "industrial_loft_studio.jpg",
        "prompt": (
            "Industrial artist loft studio with exposed red brick back wall, dark polished concrete floor, "
            "cognac brown leather sofa, low metal-and-wood coffee table, large framed wall art, and tall left window."
        ),
        "min_objects": 5,
        "min_materials": 4,
        "required_keywords": ["floor", "sofa", "table", "art"],
        "baseline_script": """import scene_lib as sl

sl.set_hdri("photo_studio_loft_hall", strength=0.35, sun_energy=0.0)
sl.set_camera(location=(1.9, -3.2, 1.40), target=(0.0, 0.60, 0.85), lens=36, dof_fstop=4.5)

m_floor = sl.pbr_mat("LoftConcreteMat", color=(0.20, 0.21, 0.23), roughness=0.32, polyhaven_tex="concrete_floor_02", uv_scale=0.85, tint_strength=0.45)
m_brick = sl.pbr_mat("BrickWallMat", color=(0.56, 0.26, 0.18), roughness=0.78, polyhaven_tex="brick_4", uv_scale=0.75, tint_strength=0.40)

sl.add_room(width=6.4, depth=5.8, height=3.3, floor_mat=m_floor, wall_mat=m_brick, window_side="left", window_light_energy=290.0)
sl.place_asset("sofa_03", name="LeatherSofa", xy=(0.0, 1.30), z_base=0.0, target_height=0.86, tint_color=(0.48, 0.24, 0.12), tint_strength=0.78)
sl.place_asset("industrial_coffee_table", name="IndustrialTable", xy=(0.0, -0.15), z_base=0.0, target_height=0.44)
sl.add_wall_art("LoftCanvasArt", xy=(0.0, 2.35), width=1.35, height=0.95, z_center=1.78)
sl.place_asset("potted_plant_01", name="LoftPlant", xy=(1.85, 1.65), z_base=0.0, target_height=1.25)
""",
    },
    {
        "scene_id": "botanical_conservatory",
        "split": "out_of_domain",
        "image": "botanical_conservatory.jpg",
        "prompt": (
            "Bright glass botanical conservatory greenhouse with stone flagstone floor, dark garden bench in the center, "
            "and lush terracotta-potted tropical plants and ferns arranged around the perimeter in diffused daylight."
        ),
        "min_objects": 6,
        "min_materials": 3,
        "required_keywords": ["floor", "bench", "plant"],
        "baseline_script": """import scene_lib as sl

sl.set_hdri("kloofendal_48d_partly_cloudy_puresky", strength=1.0, rotation_z_deg=25, sun_energy=2.5, sun_rot_deg=(55, 10, 30))
sl.set_camera(location=(2.2, -3.5, 1.42), target=(0.0, 0.45, 0.78), lens=38, dof_fstop=5.0)

m_floor = sl.pbr_mat("FlagstoneFloorMat", color=(0.62, 0.60, 0.56), roughness=0.68, polyhaven_tex="monastery_stone_floor", uv_scale=0.8, tint_strength=0.30)

sl.add_floor("ConservatoryFloor", size=(10.0, 10.0), mat=m_floor)
sl.place_asset("painted_wooden_bench", name="GardenBench", xy=(0.0, 0.45), z_base=0.0, target_height=0.85, tint_color=(0.12, 0.28, 0.18), tint_strength=0.82)
sl.place_asset("potted_plant_01", name="PlantBackLeft", xy=(-1.55, 1.45), z_base=0.0, target_height=1.20)
sl.place_asset("potted_plant_02", name="PlantBackRight", xy=(1.55, 1.45), z_base=0.0, target_height=1.15)
sl.place_asset("calathea_orbifolia_01", name="PlantFrontLeft", xy=(-1.65, -0.35), z_base=0.0, target_height=0.75)
sl.place_asset("fern_02", name="PlantFrontRight", xy=(1.65, -0.35), z_base=0.0, target_height=0.68)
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
        out_depth_png = out_dir / f"{sid}_depth.png"
        t_s = time.perf_counter()
        res = execute_headless_blender(
            code,
            render_out_path=out_png,
            depth_render_out_path=out_depth_png,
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
                "split": task.get("split", "in_domain"),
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
    in_items = [x for x in report_items if x.get("split") == "in_domain"]
    ood_items = [x for x in report_items if x.get("split") == "out_of_domain"]
    in_mean = round(sum(x["reward"]["total"] for x in in_items) / len(in_items), 4) if in_items else 0.0
    ood_mean = round(sum(x["reward"]["total"] for x in ood_items) / len(ood_items), 4) if ood_items else 0.0
    summary = {
        "adapter": args.adapter,
        "total_runtime_s": round(time.perf_counter() - t0, 2),
        "num_scenes": len(report_items),
        "mean_reward": round(sum(x["reward"]["total"] for x in report_items) / len(report_items), 4),
        "in_domain_mean_reward": in_mean,
        "out_of_domain_mean_reward": ood_mean,
        "compile_rate": round(sum(1.0 for x in report_items if x["ok"]) / len(report_items), 4),
        "contact_sheet": str(sheet_path),
        "items": report_items,
    }
    (out_dir / "nano_banana_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"\nMean Reward ({len(report_items)} scenes): {summary['mean_reward']:.4f} "
        f"(In-Domain 4: {in_mean:.4f} | Out-of-Domain 8: {ood_mean:.4f}) | Compile Rate: {summary['compile_rate']:.0%}"
    )
    print(f"Saved Nano Banana contact sheet -> {sheet_path}")


if __name__ == "__main__":
    main()
