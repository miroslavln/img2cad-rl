"""Phase 10 End-to-End Trainer (`Qwen2.5-VL-7B`):
  Stage A: Grounded Atomic-Tool + Perturbation-Recovery SFT (teaches metric 3D prior usage + Turn-2 top-down collision/yaw fixes).
  Stage B: Real-Photo Atomic-Tool GRPO on `ellljoy/interior-design` (100% compile rate -> dense visual + physics RL gradients!).
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import os
from pathlib import Path
import random
import sys
from typing import Any

# Unsloth MUST be imported before trl/transformers/peft
if "--help" not in sys.argv and "-h" not in sys.argv:
    os.environ.setdefault("UNSLOTH_VLLM_STANDBY", "0")
    try:
        import unsloth  # noqa: F401
    except Exception:
        pass

from datasets import Dataset, load_dataset
from PIL import Image

from blender_env.headless_blender import execute_headless_blender
from blender_env.reward import BlenderSceneSpec, evaluate_blender_scene_result
from blender_env.scene_graph_tools import (
    ATOMIC_TOOL_SYSTEM_PROMPT,
    DeclarativeSceneGraph,
    make_three_panel_feedback_image,
    parse_atomic_tool_calls,
)
from blender_env.vision_priors import MetricDepthPriorExtractor, format_geometry_prior_for_prompt


def _tc(name: str, args: dict[str, Any]) -> str:
    return f"<tool_call>\n{json.dumps({'name': name, 'arguments': args}, ensure_ascii=False)}\n</tool_call>"


def _tr(name: str, res: dict[str, Any]) -> str:
    return f"<tool_response>\n{json.dumps({'name': name, 'result': res}, ensure_ascii=False)}\n</tool_response>"


# 12 diverse architectural scene templates spanning all indoor & outdoor archetypes
PHASE10_ARCHETYPES: list[dict[str, Any]] = [
    {
        "id": "arch_dining_room",
        "prompt": "Modern sunlit dining room with slate tile floor, warm plaster walls, sheer window drapes, oak dining table, two teal chairs facing the table, and a brass vase centerpiece.",
        "env": {"kind": "room", "width": 6.2, "depth": 5.6, "height": 3.1, "floor_tex": "patterned_slate_tiles", "floor_rgb": [0.24, 0.26, 0.29], "wall_tex": "plastered_wall", "wall_rgb": [0.90, 0.87, 0.82], "window_side": "right", "window_light_energy": 310.0, "curtains": True, "hdri": "brown_photostudio_02", "hdri_strength": 0.40, "sun_energy": 1.0, "cam_loc": [-0.35, -3.15, 1.50], "cam_target": [0.0, 0.25, 0.74], "lens": 38},
        "objects": [
            {"name": "OakTable", "kind": "polyhaven", "source": "WoodenTable_01", "xy": [0.0, 0.25], "z_base": 0.0, "target_height_m": 0.76, "rot_z_deg": 0.0},
            {"name": "ChairLeft", "kind": "polyhaven", "source": "GreenChair_01", "xy": [-1.15, 0.25], "z_base": 0.0, "target_height_m": 0.83, "rot_z_deg": 90.0, "color_rgb": [0.12, 0.42, 0.48]},
            {"name": "ChairRight", "kind": "polyhaven", "source": "GreenChair_01", "xy": [1.15, 0.25], "z_base": 0.0, "target_height_m": 0.83, "rot_z_deg": 270.0, "color_rgb": [0.12, 0.42, 0.48]},
            {"name": "BrassVase", "kind": "polyhaven", "source": "brass_vase_03", "xy": [0.0, 0.25], "on_top_of": "OakTable", "target_height_m": 0.30, "rot_z_deg": 0.0},
        ],
        "perturb": {"obj": "ChairLeft", "bad_xy": [-0.35, 0.25], "bad_rot": 0.0},
    },
    {
        "id": "arch_stone_courtyard",
        "prompt": "Sunlit limestone courtyard monument with stone plaza floor, classical stone arch, dark granite plinth, and polished bronze sphere.",
        "env": {"kind": "outdoor", "width": 7.5, "depth": 7.0, "height": 3.5, "floor_tex": "monastery_stone_floor", "floor_rgb": [0.74, 0.71, 0.65], "wall_tex": "clay_plaster", "wall_rgb": [0.81, 0.76, 0.68], "window_side": "none", "hdri": "kloofendal_48d_partly_cloudy_puresky", "hdri_strength": 1.1, "sun_energy": 4.8, "cam_loc": [0.55, -4.1, 1.55], "cam_target": [0.0, 0.15, 1.25], "lens": 42},
        "objects": [
            {"name": "LimestoneArch", "kind": "arch", "xy": [0.0, 0.85], "size": [2.05, 0.5, 2.55], "target_height_m": 2.55, "color_rgb": [0.82, 0.77, 0.69], "roughness": 0.75},
            {"name": "GranitePlinth", "kind": "pedestal", "xy": [0.0, -0.45], "size": [0.84, 0.84, 1.0], "target_height_m": 1.0, "color_rgb": [0.16, 0.18, 0.20], "roughness": 0.34},
            {"name": "BronzeSphere", "kind": "sphere", "xy": [0.0, -0.45], "on_top_of": "GranitePlinth", "target_height_m": 0.68, "color_rgb": [0.82, 0.54, 0.22], "metallic": 0.94, "roughness": 0.14},
        ],
        "perturb": {"obj": "GranitePlinth", "bad_xy": [0.85, 0.85], "bad_rot": 0.0},
    },
    {
        "id": "arch_gallery_hall",
        "prompt": "Minimalist museum gallery with polished concrete floor, white walls, ceiling spotlights, and three white cylindrical pedestals holding cobalt, gold, and terracotta spheres.",
        "env": {"kind": "room", "width": 6.6, "depth": 6.0, "height": 3.4, "floor_tex": "concrete_floor_02", "floor_rgb": [0.26, 0.27, 0.29], "wall_tex": "plastered_wall", "wall_rgb": [0.92, 0.92, 0.90], "window_side": "right", "window_light_energy": 200.0, "ceiling_spots": 3, "hdri": "studio_small_09", "hdri_strength": 0.35, "sun_energy": 0.0, "cam_loc": [0.40, -3.55, 1.45], "cam_target": [0.0, 0.15, 0.95], "lens": 40},
        "objects": [
            {"name": "PedLeft", "kind": "pedestal", "xy": [-1.18, 0.20], "size": [0.70, 0.70, 0.82], "target_height_m": 0.82, "color_rgb": [0.93, 0.93, 0.91], "roughness": 0.30},
            {"name": "PedCenter", "kind": "pedestal", "xy": [0.0, 0.15], "size": [0.78, 0.78, 1.16], "target_height_m": 1.16, "color_rgb": [0.93, 0.93, 0.91], "roughness": 0.30},
            {"name": "PedRight", "kind": "pedestal", "xy": [1.18, 0.20], "size": [0.70, 0.70, 0.58], "target_height_m": 0.58, "color_rgb": [0.93, 0.93, 0.91], "roughness": 0.30},
            {"name": "CobaltOrb", "kind": "sphere", "xy": [-1.18, 0.20], "on_top_of": "PedLeft", "target_height_m": 0.54, "color_rgb": [0.08, 0.25, 0.78], "metallic": 0.2, "roughness": 0.08},
            {"name": "GoldOrb", "kind": "sphere", "xy": [0.0, 0.15], "on_top_of": "PedCenter", "target_height_m": 0.64, "color_rgb": [0.96, 0.76, 0.22], "metallic": 0.98, "roughness": 0.08},
            {"name": "ClayOrb", "kind": "sphere", "xy": [1.18, 0.20], "on_top_of": "PedRight", "target_height_m": 0.50, "color_rgb": [0.74, 0.34, 0.20], "roughness": 0.68},
        ],
        "perturb": {"obj": "PedLeft", "bad_xy": [-0.30, 0.16], "bad_rot": 0.0},
    },
    {
        "id": "arch_cozy_lounge",
        "prompt": "Cozy living room lounge with warm oak floor, cream plaster walls, window daylight on the right, navy sofa, wooden coffee table in front, woven rug, and brass floor lamp.",
        "env": {"kind": "room", "width": 6.0, "depth": 5.5, "height": 3.1, "floor_tex": "wood_floor", "floor_rgb": [0.55, 0.38, 0.22], "wall_tex": "plastered_wall", "wall_rgb": [0.91, 0.88, 0.82], "window_side": "right", "window_light_energy": 280.0, "curtains": True, "hdri": "photo_studio_loft_hall", "hdri_strength": 0.38, "sun_energy": 1.0, "cam_loc": [-0.30, -3.15, 1.42], "cam_target": [0.0, 0.45, 0.70], "lens": 38},
        "objects": [
            {"name": "LoungeRug", "kind": "rug", "xy": [0.0, 0.35], "size": [2.8, 2.0, 0.02], "target_height_m": 0.02},
            {"name": "NavySofa", "kind": "polyhaven", "source": "sofa_02", "xy": [0.0, 1.25], "z_base": 0.0, "target_height_m": 0.86, "rot_z_deg": 0.0, "color_rgb": [0.12, 0.22, 0.38]},
            {"name": "CoffeeTable", "kind": "polyhaven", "source": "CoffeeTable_01", "xy": [0.0, -0.05], "z_base": 0.0, "target_height_m": 0.43, "rot_z_deg": 0.0},
            {"name": "FloorLamp", "kind": "floor_lamp", "xy": [1.55, 1.20], "target_height_m": 1.75},
        ],
        "perturb": {"obj": "CoffeeTable", "bad_xy": [0.0, 1.05], "bad_rot": 45.0},
    },
    {
        "id": "arch_scandi_bedroom",
        "prompt": "Bright Scandinavian bedroom with light oak floor, sheer white curtains on left sunlit window, double platform bed, two wooden nightstands, and woven rug.",
        "env": {"kind": "room", "width": 6.0, "depth": 5.6, "height": 3.0, "floor_tex": "wood_floor", "floor_rgb": [0.68, 0.54, 0.38], "wall_tex": "plastered_wall", "wall_rgb": [0.92, 0.90, 0.86], "window_side": "left", "window_light_energy": 320.0, "curtains": True, "hdri": "brown_photostudio_02", "hdri_strength": 0.45, "sun_energy": 1.5, "cam_loc": [0.30, -3.25, 1.45], "cam_target": [0.0, 0.65, 0.72], "lens": 38},
        "objects": [
            {"name": "BedRug", "kind": "rug", "xy": [0.0, 0.65], "size": [2.9, 2.4, 0.02], "target_height_m": 0.02},
            {"name": "MainBed", "kind": "bed", "xy": [0.0, 0.95], "target_height_m": 0.55},
            {"name": "NightstandLeft", "kind": "polyhaven", "source": "ClassicNightstand_01", "xy": [-1.25, 1.55], "z_base": 0.0, "target_height_m": 0.60},
            {"name": "NightstandRight", "kind": "polyhaven", "source": "ClassicNightstand_01", "xy": [1.25, 1.55], "z_base": 0.0, "target_height_m": 0.60},
        ],
        "perturb": {"obj": "NightstandLeft", "bad_xy": [-0.55, 1.15], "bad_rot": 35.0},
    },
    {
        "id": "arch_home_office",
        "prompt": "Modern home office with sunlit left window and sheer curtains, wooden desk, office chair, tall wooden bookshelf on right, desk lamp, and potted plant.",
        "env": {"kind": "room", "width": 5.8, "depth": 5.4, "height": 3.0, "floor_tex": "wood_floor", "floor_rgb": [0.58, 0.42, 0.26], "wall_tex": "plastered_wall", "wall_rgb": [0.90, 0.88, 0.84], "window_side": "left", "window_light_energy": 300.0, "curtains": True, "hdri": "brown_photostudio_02", "hdri_strength": 0.42, "sun_energy": 1.2, "cam_loc": [0.25, -3.15, 1.45], "cam_target": [0.0, 0.55, 0.85], "lens": 38},
        "objects": [
            {"name": "OfficeDesk", "kind": "polyhaven", "source": "metal_office_desk", "xy": [-0.25, 0.65], "z_base": 0.0, "target_height_m": 0.76, "rot_z_deg": 0.0},
            {"name": "OfficeChair", "kind": "polyhaven", "source": "ArmChair_01", "xy": [-0.25, -0.15], "z_base": 0.0, "target_height_m": 0.86, "rot_z_deg": 180.0},
            {"name": "Bookshelf", "kind": "polyhaven", "source": "Shelf_01", "xy": [1.55, 1.15], "z_base": 0.0, "target_height_m": 1.85, "rot_z_deg": 0.0},
            {"name": "FloorPlant", "kind": "polyhaven", "source": "potted_plant_01", "xy": [-1.55, 0.85], "z_base": 0.0, "target_height_m": 0.95},
        ],
        "perturb": {"obj": "OfficeChair", "bad_xy": [-0.25, 0.60], "bad_rot": 0.0},
    },
    {
        "id": "arch_kitchen_island",
        "prompt": "Minimalist modern kitchen with white marble waterfall island, three wooden bar stools lined in front, oak cabinetry behind, and two black pendant lamps.",
        "env": {"kind": "room", "width": 6.4, "depth": 5.8, "height": 3.1, "floor_tex": "wood_floor", "floor_rgb": [0.64, 0.50, 0.35], "wall_tex": "plastered_wall", "wall_rgb": [0.93, 0.92, 0.90], "window_side": "left", "window_light_energy": 280.0, "hdri": "studio_small_09", "hdri_strength": 0.48, "sun_energy": 1.0, "cam_loc": [0.0, -3.35, 1.50], "cam_target": [0.0, 0.45, 0.90], "lens": 38},
        "objects": [
            {"name": "MarbleIsland", "kind": "kitchen_island", "xy": [0.0, 0.35], "target_height_m": 0.92},
            {"name": "StoolLeft", "kind": "polyhaven", "source": "bar_chair_round_01", "xy": [-0.68, -0.42], "z_base": 0.0, "target_height_m": 0.68},
            {"name": "StoolMid", "kind": "polyhaven", "source": "bar_chair_round_01", "xy": [0.0, -0.42], "z_base": 0.0, "target_height_m": 0.68},
            {"name": "StoolRight", "kind": "polyhaven", "source": "bar_chair_round_01", "xy": [0.68, -0.42], "z_base": 0.0, "target_height_m": 0.68},
            {"name": "BackCabinet", "kind": "polyhaven", "source": "modern_wooden_cabinet", "xy": [0.0, 1.95], "z_base": 0.0, "target_height_m": 1.95},
            {"name": "PendantLeft", "kind": "pendant_lamp", "xy": [-0.55, 0.35], "target_height_m": 0.95},
            {"name": "PendantRight", "kind": "pendant_lamp", "xy": [0.55, 0.35], "target_height_m": 0.95},
        ],
        "perturb": {"obj": "StoolMid", "bad_xy": [0.0, 0.30], "bad_rot": 90.0},
    },
    {
        "id": "arch_cafe_bistro",
        "prompt": "Parisian cafe bistro corner with arched sunlit left window, warm wood floor, round bistro table, two wooden cafe chairs, potted olive tree, and tabletop ceramic vase.",
        "env": {"kind": "room", "width": 5.6, "depth": 5.2, "height": 3.2, "floor_tex": "wood_floor", "floor_rgb": [0.48, 0.32, 0.19], "wall_tex": "clay_plaster", "wall_rgb": [0.89, 0.86, 0.80], "window_side": "left", "window_style": "arched", "window_light_energy": 310.0, "hdri": "brown_photostudio_02", "hdri_strength": 0.42, "sun_energy": 1.5, "cam_loc": [0.35, -2.95, 1.42], "cam_target": [0.0, 0.35, 0.78], "lens": 40},
        "objects": [
            {"name": "BistroTable", "kind": "polyhaven", "source": "round_wooden_table_01", "xy": [0.10, 0.35], "z_base": 0.0, "target_height_m": 0.75},
            {"name": "BistroChairL", "kind": "polyhaven", "source": "dining_chair_02", "xy": [-0.68, 0.35], "z_base": 0.0, "target_height_m": 0.84, "rot_z_deg": 90.0},
            {"name": "BistroChairR", "kind": "polyhaven", "source": "dining_chair_02", "xy": [0.88, 0.35], "z_base": 0.0, "target_height_m": 0.84, "rot_z_deg": 270.0},
            {"name": "OliveTree", "kind": "polyhaven", "source": "potted_plant_01", "xy": [-1.45, 0.85], "z_base": 0.0, "target_height_m": 1.35},
            {"name": "TableVase", "kind": "polyhaven", "source": "ceramic_vase_01", "xy": [0.10, 0.35], "on_top_of": "BistroTable", "target_height_m": 0.22},
        ],
        "perturb": {"obj": "BistroChairL", "bad_xy": [0.05, 0.35], "bad_rot": 0.0},
    },
    {
        "id": "arch_zen_patio",
        "prompt": "Japanese zen garden patio with raked pale gravel ground, cedar wooden veranda deck on left, shoji sliding screen wall, stone lantern, and bonsai plant.",
        "env": {"kind": "zen_patio", "width": 6.6, "depth": 6.2, "height": 3.0, "floor_tex": "concrete_floor_02", "floor_rgb": [0.78, 0.78, 0.76], "wall_tex": "wood_floor_deck", "wall_rgb": [0.52, 0.35, 0.20], "hdri": "kloofendal_48d_partly_cloudy_puresky", "hdri_strength": 0.95, "sun_energy": 3.2, "cam_loc": [0.45, -3.75, 1.45], "cam_target": [0.0, 0.55, 0.90], "lens": 40},
        "objects": [
            {"name": "StoneLantern", "kind": "polyhaven", "source": "Lantern_01", "xy": [0.35, 0.55], "z_base": 0.0, "target_height_m": 0.92},
            {"name": "BonsaiPlant", "kind": "polyhaven", "source": "potted_plant_01", "xy": [1.15, 0.85], "z_base": 0.0, "target_height_m": 0.85},
        ],
        "perturb": {"obj": "StoneLantern", "bad_xy": [1.12, 0.84], "bad_rot": 40.0},
    },
    {
        "id": "arch_mediterranean_colonnade",
        "prompt": "Sunlit Mediterranean stone colonnade with terracotta tile courtyard floor, three limestone arches, and terracotta potted olive and palm plants.",
        "env": {"kind": "colonnade", "width": 7.4, "depth": 7.0, "height": 3.4, "floor_tex": "terracotta_floor_tiles", "floor_rgb": [0.68, 0.38, 0.24], "wall_tex": "clay_plaster", "wall_rgb": [0.84, 0.74, 0.58], "hdri": "kloofendal_48d_partly_cloudy_puresky", "hdri_strength": 1.1, "sun_energy": 4.8, "cam_loc": [0.0, -4.15, 1.55], "cam_target": [0.0, 0.65, 1.25], "lens": 40},
        "objects": [
            {"name": "OliveLeft", "kind": "polyhaven", "source": "potted_plant_01", "xy": [-1.35, 0.25], "z_base": 0.0, "target_height_m": 1.35},
            {"name": "PalmRight", "kind": "polyhaven", "source": "calathea_orbifolia_01", "xy": [1.35, 0.25], "z_base": 0.0, "target_height_m": 1.25},
        ],
        "perturb": {"obj": "OliveLeft", "bad_xy": [-0.92, 0.95], "bad_rot": 0.0},
    },
    {
        "id": "arch_industrial_loft",
        "prompt": "Industrial brick loft studio with factory steel-grid left window, dark hardwood floor, red brick wall with framed abstract art, cognac leather sofa, and metal coffee table.",
        "env": {"kind": "room", "width": 6.2, "depth": 5.8, "height": 3.3, "floor_tex": "wood_floor", "floor_rgb": [0.36, 0.24, 0.16], "wall_tex": "brick_4", "wall_rgb": [0.54, 0.28, 0.20], "window_side": "left", "window_style": "factory", "window_light_energy": 320.0, "hdri": "photo_studio_loft_hall", "hdri_strength": 0.42, "sun_energy": 1.5, "cam_loc": [0.25, -3.35, 1.45], "cam_target": [0.0, 0.65, 0.85], "lens": 38},
        "objects": [
            {"name": "LoftRug", "kind": "rug", "xy": [0.0, 0.55], "size": [2.8, 2.0, 0.02], "target_height_m": 0.02},
            {"name": "LeatherSofa", "kind": "polyhaven", "source": "sofa_02", "xy": [0.0, 1.35], "z_base": 0.0, "target_height_m": 0.85, "color_rgb": [0.58, 0.31, 0.15]},
            {"name": "LoftCoffeeTable", "kind": "polyhaven", "source": "industrial_coffee_table", "xy": [0.0, 0.10], "z_base": 0.0, "target_height_m": 0.42},
            {"name": "LoftArt", "kind": "wall_art", "xy": [0.0, 2.75], "size": [1.35, 0.06, 0.95], "target_height_m": 0.95},
        ],
        "perturb": {"obj": "LoftCoffeeTable", "bad_xy": [0.0, 1.15], "bad_rot": 50.0},
    },
    {
        "id": "arch_botanical_conservatory",
        "prompt": "Victorian wrought-iron and glass botanical conservatory greenhouse with stone pathway floor, dark garden bench in center, and lush terracotta potted ferns and plants flanking both sides.",
        "env": {"kind": "conservatory", "width": 6.8, "depth": 7.2, "height": 3.6, "floor_tex": "monastery_stone_floor", "floor_rgb": [0.52, 0.51, 0.48], "wall_tex": "grey_plaster", "wall_rgb": [0.85, 0.87, 0.86], "hdri": "kloofendal_48d_partly_cloudy_puresky", "hdri_strength": 1.15, "sun_energy": 3.8, "cam_loc": [0.0, -3.65, 1.42], "cam_target": [0.0, 0.45, 0.85], "lens": 38},
        "objects": [
            {"name": "GardenBench", "kind": "polyhaven", "source": "painted_wooden_bench", "xy": [0.0, 0.45], "z_base": 0.0, "target_height_m": 0.82, "color_rgb": [0.16, 0.28, 0.22]},
            {"name": "PlantLeft1", "kind": "polyhaven", "source": "potted_plant_01", "xy": [-1.55, -0.15], "z_base": 0.0, "target_height_m": 1.15},
            {"name": "PlantLeft2", "kind": "polyhaven", "source": "fern_02", "xy": [-1.65, 1.05], "z_base": 0.0, "target_height_m": 1.05},
            {"name": "PlantRight1", "kind": "polyhaven", "source": "calathea_orbifolia_01", "xy": [1.55, -0.15], "z_base": 0.0, "target_height_m": 1.10},
            {"name": "PlantRight2", "kind": "polyhaven", "source": "potted_plant_01", "xy": [1.65, 1.05], "z_base": 0.0, "target_height_m": 1.20},
        ],
        "perturb": {"obj": "PlantLeft1", "bad_xy": [-0.25, 0.45], "bad_rot": 0.0},
    },
]


def build_phase10_sft_examples(cache_dir: Path, repeats: int = 3) -> list[dict[str, Any]]:
    """Render all 12 archetypes + perturbed Turn-1 pairs to build grounded multi-turn atomic-tool SFT data."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    prior_ext = MetricDepthPriorExtractor(mock_mode=False)
    examples: list[dict[str, Any]] = []

    for arch in PHASE10_ARCHETYPES:
        aid = arch["id"]
        g_clean = DeclarativeSceneGraph()
        g_clean.apply_set_environment(arch["env"])
        for o in arch["objects"]:
            g_clean.apply_upsert_object(o)

        tgt_png = cache_dir / f"{aid}_clean.png"
        top_png = cache_dir / f"{aid}_clean_top.png"
        if not tgt_png.exists():
            res = execute_headless_blender(
                g_clean.compile_to_python(),
                render_out_path=tgt_png,
                top_render_out_path=top_png,
                samples=14,
                resolution=320,
                auto_light=False,
                timeout_s=75.0,
            )
            if not res.ok or not tgt_png.exists():
                print(f"[Phase 10 SFT] Warning: skipped {aid} ({res.error})")
                continue

        tgt_im = Image.open(tgt_png).convert("RGB")
        top_im = Image.open(top_png).convert("RGB") if top_png.exists() else None

        # Synthetic 2D detections corresponding to objects for metric prior formatting
        fake_dets = []
        for idx, o in enumerate(arch["objects"][:4]):
            cx = int(500 + float(o["xy"][0]) * 180)
            cy = int(620 - float(o["xy"][1]) * 90)
            fake_dets.append(
                {
                    "label": o["name"],
                    "bbox_2d": [max(40, cx - 110), max(120, cy - 130), min(960, cx + 110), min(940, cy + 130)],
                    "est_height_m": o.get("target_height_m", 0.8),
                }
            )
        prior = prior_ext.analyze_photo(tgt_im, detections=fake_dets, prompt_hint=arch["prompt"])
        prior_text = format_geometry_prior_for_prompt(prior)

        user_t1 = (
            f"Scene description: {arch['prompt']}\n\n"
            f"{prior_text}\n\n"
            "Build the complete 3D scene using `set_environment`, `upsert_object` (use the pre-generated "
            "`glb_path`s where listed, plus supporting furniture/lamps/props), and end Turn 1 with `render_and_critique`."
        )

        # Clean Turn-1 assistant tool calls
        t1_clean_calls = [_tc("set_environment", arch["env"])]
        for o in arch["objects"]:
            t1_clean_calls.append(_tc("upsert_object", o))
        t1_clean_calls.append(_tc("render_and_critique", {}))

        panel_clean = make_three_panel_feedback_image(tgt_im, tgt_im, top_im, tile_size=192)
        clean_res = {
            "ok": True,
            "error": None,
            "reward_total": 0.45,
            "r_physics": 1.0,
            "r_camera_light": 1.0,
            "r_visual": 0.68,
            "collision_pairs_count": 0,
            "colliding_object_pairs": [],
            "floating_ratio": 0.0,
            "camera_visible_ratio": 1.0,
            "visual_notes": [],
        }
        follow_up = (
            "\n\nInspect `[1. TARGET PHOTO | 2. YOUR CAMERA RENDER | 3. TOP-DOWN BLUEPRINT]` and the metrics above. "
            "If `colliding_object_pairs` is non-empty, separate those objects in `xy` using `upsert_object`. "
            "Also refine `rot_z_deg`, `cam_loc`/`cam_target`, or lighting via `upsert_object` / `set_environment` "
            "followed by `render_and_critique`, or call `finish_scene` if well-aligned."
        )

        # Trajectory Type 1: Direct clean assembly -> finish
        conv_clean = [
            {"role": "system", "content": [{"type": "text", "text": ATOMIC_TOOL_SYSTEM_PROMPT}]},
            {"role": "user", "content": [{"type": "image", "image": tgt_im}, {"type": "text", "text": user_t1}]},
            {"role": "assistant", "content": [{"type": "text", "text": "\n".join(t1_clean_calls)}]},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": panel_clean},
                    {"type": "text", "text": _tr("render_and_critique", clean_res) + follow_up},
                ],
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": _tc("finish_scene", {"summary": f"Completed {aid} with 0 collisions."})}],
            },
        ]

        # Trajectory Type 2: Perturbed Turn 1 (collision + wrong rotation) -> Surgical Turn-2 `upsert_object` recovery!
        pert = arch["perturb"]
        bad_objs = copy.deepcopy(arch["objects"])
        good_target_obj = None
        for bo in bad_objs:
            if bo["name"] == pert["obj"]:
                good_target_obj = copy.deepcopy(bo)
                bo["xy"] = pert["bad_xy"]
                bo["rot_z_deg"] = pert["bad_rot"]
                break

        g_bad = DeclarativeSceneGraph()
        g_bad.apply_set_environment(arch["env"])
        for bo in bad_objs:
            g_bad.apply_upsert_object(bo)

        bad_png = cache_dir / f"{aid}_bad.png"
        bad_top = cache_dir / f"{aid}_bad_top.png"
        if not bad_png.exists():
            execute_headless_blender(
                g_bad.compile_to_python(),
                render_out_path=bad_png,
                top_render_out_path=bad_top,
                samples=10,
                resolution=256,
                auto_light=False,
                timeout_s=60.0,
            )
        bad_cam_im = Image.open(bad_png).convert("RGB") if bad_png.exists() else tgt_im
        bad_top_im = Image.open(bad_top).convert("RGB") if bad_top.exists() else top_im
        panel_bad = make_three_panel_feedback_image(tgt_im, bad_cam_im, bad_top_im, tile_size=192)

        t1_bad_calls = [_tc("set_environment", arch["env"])] + [_tc("upsert_object", bo) for bo in bad_objs] + [_tc("render_and_critique", {})]
        bad_res = {
            "ok": True,
            "error": None,
            "reward_total": 0.16,
            "r_physics": 0.65,
            "r_camera_light": 0.85,
            "r_visual": 0.28,
            "collision_pairs_count": 1,
            "colliding_object_pairs": [[pert["obj"], arch["objects"][0]["name"]]],
            "floating_ratio": 0.0,
            "camera_visible_ratio": 1.0,
            "visual_notes": [f"- COLLISION: Separate {pert['obj']} and align its rotation to match TARGET."],
        }
        fix_args = {
            "name": good_target_obj["name"],
            "xy": good_target_obj["xy"],
            "rot_z_deg": good_target_obj.get("rot_z_deg", 0.0),
        }
        t2_fix_calls = "\n".join([_tc("upsert_object", fix_args), _tc("render_and_critique", {})])

        conv_recovery = [
            {"role": "system", "content": [{"type": "text", "text": ATOMIC_TOOL_SYSTEM_PROMPT}]},
            {"role": "user", "content": [{"type": "image", "image": tgt_im}, {"type": "text", "text": user_t1}]},
            {"role": "assistant", "content": [{"type": "text", "text": "\n".join(t1_bad_calls)}]},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": panel_bad},
                    {"type": "text", "text": _tr("render_and_critique", bad_res) + follow_up},
                ],
            },
            {"role": "assistant", "content": [{"type": "text", "text": t2_fix_calls}]},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": panel_clean},
                    {"type": "text", "text": _tr("render_and_critique", clean_res) + follow_up},
                ],
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": _tc("finish_scene", {"summary": f"Resolved collision on {pert['obj']} and aligned layout."})}],
            },
        ]

        for rep in range(repeats):
            if rep % 2 == 1:
                # Half of SFT trajectories explicitly train copying `glb_path` + `est_xy` from Metric 3D Vision Prior!
                glb_dets = copy.deepcopy(fake_dets)
                glb_objs = copy.deepcopy(arch["objects"])
                for idx, o in enumerate(glb_objs[: min(3, len(glb_dets))]):
                    if o["kind"] == "polyhaven":
                        gp = f"/workspace/hy3d_cache/glbs/{aid}_{idx}_{o['name'].lower()}.glb"
                        glb_dets[idx]["glb_path"] = gp
                        o["kind"] = "glb"
                        o["source"] = gp
                glb_prior = prior_ext.analyze_photo(tgt_im, detections=glb_dets, prompt_hint=arch["prompt"])
                glb_user_t1 = (
                    f"Scene description: {arch['prompt']}\n\n"
                    f"{format_geometry_prior_for_prompt(glb_prior)}\n\n"
                    "Build the complete 3D scene using `set_environment`, `upsert_object` (use the pre-generated "
                    "`glb_path`s where listed, plus supporting furniture/lamps/props), and end Turn 1 with `render_and_critique`."
                )
                glb_t1_calls = [_tc("set_environment", arch["env"])] + [_tc("upsert_object", o) for o in glb_objs] + [_tc("render_and_critique", {})]
                conv_glb = [
                    {"role": "system", "content": [{"type": "text", "text": ATOMIC_TOOL_SYSTEM_PROMPT}]},
                    {"role": "user", "content": [{"type": "image", "image": tgt_im}, {"type": "text", "text": glb_user_t1}]},
                    {"role": "assistant", "content": [{"type": "text", "text": "\n".join(glb_t1_calls)}]},
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": panel_clean},
                            {"type": "text", "text": _tr("render_and_critique", clean_res) + follow_up},
                        ],
                    },
                    {
                        "role": "assistant",
                        "content": [{"type": "text", "text": _tc("finish_scene", {"summary": f"Completed {aid} using Hunyuan3D-2 GLBs."})}],
                    },
                ]
                examples.append({"messages": conv_glb})
            else:
                examples.append({"messages": conv_clean})
            examples.append({"messages": conv_recovery})

    prior_ext.offload()
    random.Random(42).shuffle(examples)
    print(f"[Phase 10 SFT] Prepared {len(examples)} grounded + perturbation-recovery trajectories across {len(PHASE10_ARCHETYPES)} archetypes.")
    return examples


def run_stage_a_sft(
    model_id: str,
    init_lora: str | None,
    out_dir: Path,
    sft_steps: int = 80,
    lr: float = 8e-5,
) -> Path:
    from unsloth import FastVisionModel
    from unsloth.trainer import UnslothVisionDataCollator
    import torch
    from trl import SFTConfig, SFTTrainer

    sft_dir = out_dir / "stage_a_sft"
    sft_dir.mkdir(parents=True, exist_ok=True)
    adapter_out = sft_dir / "sft_lora_adapter"
    if (adapter_out / "adapter_model.safetensors").exists():
        print(f"[Phase 10 Stage A] Found existing SFT adapter at {adapter_out}; skipping Stage A.")
        return adapter_out

    examples = build_phase10_sft_examples(sft_dir / "renders", repeats=3)
    load_target = init_lora if init_lora else model_id
    print(f"[Phase 10 Stage A] Loading {load_target} for Perturbation-Recovery Atomic-Tool SFT ({sft_steps} steps) ...")
    model, tokenizer = FastVisionModel.from_pretrained(
        model_name=load_target,
        load_in_4bit=True,
        use_gradient_checkpointing="unsloth",
    )
    if not init_lora:
        model = FastVisionModel.get_peft_model(
            model,
            finetune_vision_layers=True,
            finetune_language_layers=True,
            finetune_attention_modules=True,
            finetune_mlp_modules=True,
            r=32,
            lora_alpha=32,
            lora_dropout=0.0,
            bias="none",
            random_state=42,
        )
    FastVisionModel.for_training(model)

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        data_collator=UnslothVisionDataCollator(model, tokenizer, max_seq_length=8192),
        train_dataset=examples,
        args=SFTConfig(
            per_device_train_batch_size=1,
            gradient_accumulation_steps=4,
            warmup_steps=8,
            max_steps=sft_steps,
            learning_rate=lr,
            bf16=torch.cuda.is_bf16_supported(),
            fp16=not torch.cuda.is_bf16_supported(),
            logging_steps=10,
            optim="adamw_8bit",
            weight_decay=0.01,
            lr_scheduler_type="cosine",
            seed=42,
            output_dir=str(sft_dir / "checkpoints"),
            report_to="none",
            remove_unused_columns=False,
            dataset_text_field="",
            dataset_kwargs={"skip_prepare_dataset": True},
            max_length=8192,
        ),
    )
    trainer.train()
    model.save_pretrained(str(adapter_out))
    tokenizer.save_pretrained(str(adapter_out))
    del trainer, model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[Phase 10 Stage A] Saved SFT adapter -> {adapter_out}")
    return adapter_out


def build_real_photo_atomic_grpo_dataset(
    hf_dataset_id: str = "ellljoy/interior-design",
    num_photos: int = 80,
    image_size: int = 384,
) -> Dataset:
    """Build a real-photograph GRPO dataset enriched with `Depth-Anything-V2-Metric` 3D priors."""
    print(f"[Phase 10 Stage B] Loading {num_photos} real photos from {hf_dataset_id} + computing Metric 3D Priors ...")
    try:
        ds = load_dataset(hf_dataset_id, split="train", streaming=True)
    except Exception:
        ds = load_dataset(hf_dataset_id, split="train")
    prior_ext = MetricDepthPriorExtractor(mock_mode=False)

    records: list[dict[str, Any]] = []
    for idx, row in enumerate(ds):
        if len(records) >= num_photos or idx >= num_photos * 4:
            break
        raw_im = row.get("images") or row.get("image") or row.get("img")
        if isinstance(raw_im, list) and raw_im:
            raw_im = raw_im[0]
        if raw_im is None or not hasattr(raw_im, "convert"):
            continue
        rgb = raw_im.convert("RGB")
        w, h = rgb.size
        if min(w, h) < 128:
            continue
        side = min(w, h)
        im = rgb.crop(((w - side) // 2, (h - side) // 2, (w + side) // 2, (h + side) // 2)).resize(
            (image_size, image_size), Image.Resampling.LANCZOS
        )
        caption = str(row.get("prompt") or row.get("caption") or row.get("text") or "Photorealistic interior room design.").strip()

        prior = prior_ext.analyze_photo(im, detections=[], prompt_hint=caption)
        prior_text = format_geometry_prior_for_prompt(prior)
        user_text = (
            f"Scene description: {caption}\n\n"
            f"{prior_text}\n\n"
            "Build the complete 3D scene matching this photograph using `set_environment`, `upsert_object` "
            "(place all main furniture, lighting, rugs, and props with zero collisions), and end with `render_and_critique`."
        )
        records.append(
            {
                "scene_id": f"real_{idx}",
                "image": im,
                "caption": caption,
                "prompt": [
                    {"role": "system", "content": [{"type": "text", "text": ATOMIC_TOOL_SYSTEM_PROMPT}]},
                    {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user_text}]},
                ],
            }
        )

    prior_ext.offload()
    print(f"[Phase 10 Stage B] Built {len(records)} real-photo atomic-tool GRPO prompts.")
    return Dataset.from_list(records)


def make_atomic_grpo_reward_fn(work_dir: Path, samples: int = 10, resolution: int = 256):
    """Verifiable Blender 4.2 Cycles + Physics + DINOv2/CLIP/LPIPS/Depth reward for atomic `<tool_call>` completions."""
    work_dir.mkdir(parents=True, exist_ok=True)
    step_counter = {"n": 0}

    def reward_fn(prompts, completions, image=None, caption=None, **kwargs) -> list[float]:
        step_counter["n"] += 1
        scores: list[float] = []
        for i, comp in enumerate(completions):
            if isinstance(comp, list):
                text = " ".join(
                    ( blk.get("text", "") if isinstance(blk, dict) else str(blk) )
                    for msg in comp
                    for blk in (msg.get("content", []) if isinstance(msg, dict) and isinstance(msg.get("content"), list) else [msg.get("content", "") if isinstance(msg, dict) else msg])
                )
            else:
                text = str(comp)

            calls = parse_atomic_tool_calls(text)
            if not calls:
                scores.append(0.0)
                continue

            graph = DeclarativeSceneGraph()
            n_env = 0
            n_obj = 0
            for c in calls[:12]:
                if c["name"] == "set_environment":
                    graph.apply_set_environment(c["arguments"])
                    n_env += 1
                elif c["name"] == "upsert_object":
                    graph.apply_upsert_object(c["arguments"])
                    n_obj += 1

            if n_obj == 0:
                scores.append(0.01 * min(1, n_env))
                continue

            code = graph.compile_to_python()
            png_p = work_dir / f"grpo_s{step_counter['n']}_c{i}.png"
            depth_p = work_dir / f"grpo_s{step_counter['n']}_c{i}_depth.png"
            tgt_im = image[i].convert("RGB") if image is not None and i < len(image) else None
            cap_str = str(caption[i]) if caption is not None and i < len(caption) else "Interior scene"

            bres = execute_headless_blender(
                code,
                render_out_path=png_p,
                depth_render_out_path=depth_p,
                samples=samples,
                resolution=resolution,
                auto_light=False,
                timeout_s=55.0,
            )
            spec = BlenderSceneSpec(
                prompt=cap_str,
                min_objects=3,
                min_materials=3,
                required_keywords=(),
                target_image=tgt_im,
            )
            rb = evaluate_blender_scene_result(bres, spec=spec, use_image_embed=True, use_dinov2=True)
            # Mild format bonus for clean `<tool_call>` structure + `render_and_critique`
            has_render_call = any(c["name"] == "render_and_critique" for c in calls)
            fmt_bonus = 0.02 if (n_env >= 1 and n_obj >= 2 and has_render_call) else 0.0
            total = float(rb.total) + fmt_bonus
            scores.append(round(total, 5))
            # Clean temporary renders to keep disk lean
            for fp in (png_p, depth_p):
                if fp.exists():
                    try:
                        fp.unlink()
                    except Exception:
                        pass

        mean_s = sum(scores) / max(len(scores), 1)
        print(f"  [Atomic GRPO Rollout #{step_counter['n']}] scores={[round(s, 4) for s in scores]} | mean={mean_s:.4f}")
        return scores

    return reward_fn


def run_stage_b_grpo(
    sft_adapter: Path,
    out_dir: Path,
    grpo_steps: int = 160,
    num_photos: int = 80,
    lr: float = 1.5e-5,
) -> Path:
    from unsloth import FastVisionModel
    import torch
    from trl import GRPOConfig, GRPOTrainer

    grpo_dir = out_dir / "stage_b_grpo"
    grpo_dir.mkdir(parents=True, exist_ok=True)
    final_out = out_dir / "final_phase10_lora_adapter"

    dataset = build_real_photo_atomic_grpo_dataset(num_photos=num_photos)
    print(f"[Phase 10 Stage B] Loading SFT adapter {sft_adapter} for Real-Photo Atomic-Tool GRPO ({grpo_steps} steps) ...")
    model, processor = FastVisionModel.from_pretrained(
        model_name=str(sft_adapter),
        load_in_4bit=True,
        use_gradient_checkpointing="unsloth",
    )
    FastVisionModel.for_training(model)

    reward_fn = make_atomic_grpo_reward_fn(grpo_dir / "rollout_tmp", samples=10, resolution=256)
    cfg = GRPOConfig(
        output_dir=str(grpo_dir / "checkpoints"),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=2,
        num_generations=4,
        max_prompt_length=1536,
        max_completion_length=640,
        max_steps=grpo_steps,
        learning_rate=lr,
        warmup_steps=10,
        logging_steps=5,
        save_steps=max(40, grpo_steps // 2),
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(),
        optim="adamw_8bit",
        lr_scheduler_type="cosine",
        temperature=0.85,
        beta=0.02,
        report_to="none",
        remove_unused_columns=False,
        seed=42,
    )
    trainer = GRPOTrainer(
        model=model,
        processing_class=processor,
        reward_funcs=[reward_fn],
        args=cfg,
        train_dataset=dataset,
    )
    trainer.train()
    model.save_pretrained(str(final_out))
    processor.save_pretrained(str(final_out))
    del trainer, model, processor
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[Phase 10 Stage B] Saved final Phase 10 Atomic-Tool GRPO LoRA -> {final_out}")
    return final_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 10 Grounded SFT + Real-Photo Atomic-Tool GRPO Trainer")
    parser.add_argument("--model", default="unsloth/Qwen2.5-VL-7B-Instruct-bnb-4bit")
    parser.add_argument("--init-lora", default=None, help="Optional Phase 8 LoRA warm-start")
    parser.add_argument("--out-dir", default="outputs/phase10_7b_atomic")
    parser.add_argument("--sft-steps", type=int, default=80)
    parser.add_argument("--grpo-steps", type=int, default=160)
    parser.add_argument("--num-photos", type=int, default=80)
    parser.add_argument("--skip-grpo", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    sft_adapter = run_stage_a_sft(
        model_id=args.model,
        init_lora=args.init_lora,
        out_dir=out_dir,
        sft_steps=args.sft_steps,
    )
    if not args.skip_grpo and args.grpo_steps > 0:
        run_stage_b_grpo(
            sft_adapter=sft_adapter,
            out_dir=out_dir,
            grpo_steps=args.grpo_steps,
            num_photos=args.num_photos,
        )


if __name__ == "__main__":
    main()
