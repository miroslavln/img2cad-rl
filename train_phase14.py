"""Phase 14 End-to-End Dense Multi-Object & Outdoor Environment Trainer (`Qwen2.5-VL-7B`):

  1. Step 0 Baseline Eval (`eval_step_0`): Benchmarks `--init-lora` with Phase 14 courtyard-calibrated
     `Depth-Anything-V2-Metric-Outdoor`, full-height `cabinet_wall`, 4-yaw `.glb` calibration, and
     aisle-preserving `resolve_collisions()`.
  2. Stage A — Dense & Outdoor Structured-Tool SFT (`--sft-steps 70`, warm-started from `--init-lora`):
     Teaches native `place_array`, `scatter_foliage(aisle_half_width=...)`, `kind='cabinet_wall'`,
     calibrated outdoor/conservatory layout, and Turn-2 collision / aisle-clearance recovery, followed
     by a full 12-scene `512x512` checkpoint evaluation (`eval_after_sft`).
  3. Stage B — Unclipped (`max_completion_length=1408`) Mixed Real-Photo + Outdoor/Dense GRPO (`--grpo-steps 80`):
     Executes all 5 graph tools (`set_environment`, `upsert_object`, `place_array`, `scatter_foliage`,
     `remove_object`) inside the live Blender Cycles + 2D Reprojection IoU + DINOv2/CLIP/LPIPS reward loop,
     with periodic 12-scene `512x512` evaluations (`--eval-every 40`) preserving `best_phase14_lora_adapter`.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import os
from pathlib import Path
import random
import re
import shutil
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
    compute_reprojection_alignment,
    make_three_panel_feedback_image,
    parse_atomic_tool_calls,
)
from blender_env.vision_priors import MetricDepthPriorExtractor, format_geometry_prior_for_prompt

_JSON_ARRAY_RE = re.compile(r"\[.*\]", re.DOTALL)


def _tc(name: str, args: dict[str, Any]) -> str:
    return f"<tool_call>\n{json.dumps({'name': name, 'arguments': args}, ensure_ascii=False)}\n</tool_call>"


def _tr(name: str, res: dict[str, Any]) -> str:
    return f"<tool_response>\n{json.dumps({'name': name, 'result': res}, ensure_ascii=False)}\n</tool_response>"


def _apply_calls_to_graph(graph: DeclarativeSceneGraph, calls: list[dict[str, Any]], max_calls: int = 18) -> tuple[int, int, int]:
    """Execute declarative scene-graph calls (`set_environment`, `upsert_object`, `place_array`, `scatter_foliage`, `remove_object`).

    Returns `(n_env_calls, total_objects, n_structured_array_or_foliage_calls)`.
    """
    n_env = 0
    n_struct_tools = 0
    seen_names: set[str] = set()
    for c in calls[:max_calls]:
        cname = c.get("name", "")
        cargs = dict(c.get("arguments", {}) or {})
        if cname == "set_environment":
            graph.apply_set_environment(cargs)
            n_env += 1
        elif cname == "upsert_object":
            raw_nm = re.sub(r"[^a-zA-Z0-9_]+", "_", str(cargs.get("name", f"Obj_{len(graph.objects)+1}"))).strip("_") or "Obj"
            if raw_nm in seen_names:
                k_idx = 2
                while f"{raw_nm}_{k_idx}" in seen_names or f"{raw_nm}_{k_idx}" in graph.objects:
                    k_idx += 1
                cargs["name"] = f"{raw_nm}_{k_idx}"
                raw_nm = cargs["name"]
            seen_names.add(raw_nm)
            graph.apply_upsert_object(cargs)
        elif cname == "place_array":
            graph.apply_place_array(cargs)
            n_struct_tools += 1
        elif cname == "scatter_foliage":
            graph.apply_scatter_foliage(cargs)
            n_struct_tools += 1
        elif cname == "remove_object":
            graph.apply_remove_object(str(cargs.get("name", "")))
    return n_env, len(graph.objects), n_struct_tools


# 14 Rich Phase 14 Archetypes explicitly teaching `place_array`, `scatter_foliage`, `cabinet_wall`, & calibrated outdoor scenes
PHASE14_ARCHETYPES: list[dict[str, Any]] = [
    {
        "id": "p14_kitchen_array",
        "prompt": "Minimalist modern kitchen with white marble waterfall island, three wooden bar stools lined evenly in front, full-height oak wall cabinetry behind, and two black ceiling pendant lamps.",
        "env": {"kind": "room", "width": 6.4, "depth": 5.8, "height": 3.1, "floor_tex": "wood_floor", "floor_rgb": [0.64, 0.50, 0.35], "wall_tex": "plastered_wall", "wall_rgb": [0.93, 0.92, 0.90], "window_side": "left", "window_light_energy": 290.0, "hdri": "studio_small_09", "hdri_strength": 0.48, "sun_energy": 1.0, "cam_loc": [0.0, -3.35, 1.48], "cam_target": [0.0, 0.45, 0.92], "lens": 38},
        "calls": [
            ("upsert_object", {"name": "MarbleIsland", "kind": "kitchen_island", "xy": [0.0, 0.35], "target_height_m": 0.92}),
            ("upsert_object", {"name": "BackCabinetWall", "kind": "cabinet_wall", "xy": [0.0, 2.25], "size": [4.2, 0.58, 2.40], "target_height_m": 2.40}),
            ("place_array", {"name": "BarStool", "kind": "polyhaven", "source": "bar_chair_round_01", "start_xy": [-0.72, -0.45], "end_xy": [0.72, -0.45], "count": 3, "target_height_m": 0.68}),
            ("place_array", {"name": "IslandPendant", "kind": "pendant_lamp", "start_xy": [-0.58, 0.35], "end_xy": [0.58, 0.35], "count": 2, "target_height_m": 0.95}),
        ],
        "bad_extra": {"name": "BarStool_2", "kind": "polyhaven", "source": "bar_chair_round_01", "xy": [0.0, 0.32], "target_height_m": 0.68},
        "fix_call": ("upsert_object", {"name": "BarStool_2", "xy": [0.0, -0.45], "rot_z_deg": 0.0}),
    },
    {
        "id": "p14_conservatory_aisle",
        "prompt": "Victorian barrel-vaulted wrought-iron and glass botanical conservatory with stone pathway floor, dark green garden bench centered in the open walkway, and lush terracotta potted ferns and plants flanking both left and right borders.",
        "env": {"kind": "conservatory", "width": 6.8, "depth": 7.2, "height": 3.6, "floor_tex": "monastery_stone_floor", "floor_rgb": [0.54, 0.52, 0.48], "wall_tex": "grey_plaster", "wall_rgb": [0.86, 0.88, 0.86], "hdri": "kloofendal_48d_partly_cloudy_puresky", "hdri_strength": 1.15, "sun_energy": 3.8, "cam_loc": [0.0, -3.65, 1.42], "cam_target": [0.0, 0.45, 0.85], "lens": 38},
        "calls": [
            ("upsert_object", {"name": "GardenBench", "kind": "polyhaven", "source": "painted_wooden_bench", "xy": [0.0, 0.45], "z_base": 0.0, "target_height_m": 0.82, "color_rgb": [0.14, 0.26, 0.20]}),
            ("scatter_foliage", {"name": "BorderPlant", "zone": "aisle_borders", "count": 6, "aisle_half_width": 1.45, "target_height_m": 1.05}),
        ],
        "bad_extra": {"name": "BorderPlant_1", "kind": "polyhaven", "source": "potted_plant_01", "xy": [-0.10, 0.40], "target_height_m": 1.10},
        "fix_call": ("upsert_object", {"name": "BorderPlant_1", "xy": [-1.55, -0.65]}),
    },
    {
        "id": "p14_mediterranean_colonnade",
        "prompt": "Sunlit Mediterranean limestone three-arch colonnade courtyard with warm terracotta tile floor, sunlit villa wall behind, and symmetrical terracotta potted olive and palm plants flanking the arches.",
        "env": {"kind": "colonnade", "width": 7.4, "depth": 7.0, "height": 3.4, "floor_tex": "terracotta_floor_tiles", "floor_rgb": [0.68, 0.38, 0.24], "wall_tex": "clay_plaster", "wall_rgb": [0.84, 0.74, 0.58], "hdri": "kloofendal_48d_partly_cloudy_puresky", "hdri_strength": 1.10, "sun_energy": 4.6, "cam_loc": [0.0, -4.15, 1.52], "cam_target": [0.0, 0.75, 1.22], "lens": 40},
        "calls": [
            ("place_array", {"name": "LeftArchPlanter", "kind": "polyhaven", "source": "potted_plant_01", "start_xy": [-1.75, -0.25], "end_xy": [-1.25, 0.65], "count": 2, "target_height_m": 1.15}),
            ("place_array", {"name": "RightArchPlanter", "kind": "polyhaven", "source": "calathea_orbifolia_01", "start_xy": [1.75, -0.25], "end_xy": [1.25, 0.65], "count": 2, "target_height_m": 1.12}),
        ],
        "bad_extra": {"name": "LeftArchPlanter_1", "kind": "polyhaven", "source": "potted_plant_01", "xy": [0.0, -1.85], "target_height_m": 1.80},
        "fix_call": ("upsert_object", {"name": "LeftArchPlanter_1", "xy": [-1.75, -0.25], "target_height_m": 1.15}),
    },
    {
        "id": "p14_japanese_zen_patio",
        "prompt": "Serene Japanese zen garden patio with raked pale gravel ground, cedar wooden veranda deck on left, timber shoji sliding screen pavilion with overhanging roof eave and lush green tree canopy behind, stone lantern, and sculpted bonsai tree.",
        "env": {"kind": "zen_patio", "width": 6.6, "depth": 6.2, "height": 3.0, "floor_tex": "concrete_floor_02", "floor_rgb": [0.78, 0.78, 0.76], "wall_tex": "wood_floor_deck", "wall_rgb": [0.48, 0.31, 0.18], "hdri": "kloofendal_48d_partly_cloudy_puresky", "hdri_strength": 0.95, "sun_energy": 3.4, "cam_loc": [0.35, -3.75, 1.42], "cam_target": [0.0, 0.55, 0.92], "lens": 40},
        "calls": [
            ("upsert_object", {"name": "StoneLantern", "kind": "polyhaven", "source": "Lantern_01", "xy": [0.25, 0.55], "z_base": 0.0, "target_height_m": 0.92}),
            ("upsert_object", {"name": "BonsaiTree", "kind": "polyhaven", "source": "potted_plant_01", "xy": [1.05, 0.35], "z_base": 0.0, "target_height_m": 0.88}),
            ("upsert_object", {"name": "PatioShrub", "kind": "polyhaven", "source": "fern_02", "xy": [1.65, 1.25], "z_base": 0.0, "target_height_m": 0.95}),
        ],
        "bad_extra": {"name": "StoneLantern", "kind": "polyhaven", "source": "Lantern_01", "xy": [1.02, 0.36], "target_height_m": 0.92},
        "fix_call": ("upsert_object", {"name": "StoneLantern", "xy": [0.25, 0.55]}),
    },
    {
        "id": "p14_stone_courtyard_arch",
        "prompt": "Sunlit limestone courtyard monument with weathered stone plaza floor, open classical limestone arch framing blue sky, dark granite plinth in front, and polished bronze sphere.",
        "env": {"kind": "outdoor", "width": 7.5, "depth": 7.0, "height": 3.5, "floor_tex": "monastery_stone_floor", "floor_rgb": [0.74, 0.71, 0.65], "wall_tex": "clay_plaster", "wall_rgb": [0.81, 0.76, 0.68], "window_side": "none", "hdri": "kloofendal_48d_partly_cloudy_puresky", "hdri_strength": 1.10, "sun_energy": 4.8, "cam_loc": [0.45, -4.10, 1.52], "cam_target": [0.0, 0.15, 1.22], "lens": 42},
        "calls": [
            ("upsert_object", {"name": "LimestoneArch", "kind": "arch", "xy": [0.0, 0.85], "size": [2.15, 0.50, 2.55], "target_height_m": 2.55, "color_rgb": [0.82, 0.77, 0.69], "roughness": 0.75}),
            ("upsert_object", {"name": "GranitePlinth", "kind": "pedestal", "xy": [0.0, -0.45], "size": [0.82, 0.82, 1.00], "target_height_m": 1.00, "color_rgb": [0.16, 0.18, 0.20], "roughness": 0.34}),
            ("upsert_object", {"name": "BronzeSphere", "kind": "sphere", "xy": [0.0, -0.45], "on_top_of": "GranitePlinth", "target_height_m": 0.66, "color_rgb": [0.82, 0.54, 0.22], "metallic": 0.94, "roughness": 0.14}),
        ],
        "bad_extra": {"name": "GranitePlinth", "kind": "pedestal", "xy": [0.95, 0.85], "size": [0.82, 0.82, 1.0], "target_height_m": 1.0},
        "fix_call": ("upsert_object", {"name": "GranitePlinth", "xy": [0.0, -0.45]}),
    },
    {
        "id": "p14_gallery_triad",
        "prompt": "Minimalist museum sculpture gallery with dark concrete floor, white walls, three white cylindrical pedestals in a row, and cobalt blue, polished gold, and terracotta spheres on top.",
        "env": {"kind": "room", "width": 6.6, "depth": 6.0, "height": 3.4, "floor_tex": "concrete_floor_02", "floor_rgb": [0.26, 0.27, 0.29], "wall_tex": "plastered_wall", "wall_rgb": [0.92, 0.92, 0.90], "window_side": "right", "window_light_energy": 210.0, "ceiling_spots": 3, "hdri": "studio_small_09", "hdri_strength": 0.36, "sun_energy": 0.0, "cam_loc": [0.35, -3.55, 1.45], "cam_target": [0.0, 0.15, 0.95], "lens": 40},
        "calls": [
            ("upsert_object", {"name": "Pedestal_1", "kind": "pedestal", "xy": [-1.18, 0.20], "size": [0.70, 0.70, 0.84], "target_height_m": 0.84, "color_rgb": [0.93, 0.93, 0.91]}),
            ("upsert_object", {"name": "Pedestal_2", "kind": "pedestal", "xy": [0.0, 0.15], "size": [0.76, 0.76, 1.14], "target_height_m": 1.14, "color_rgb": [0.93, 0.93, 0.91]}),
            ("upsert_object", {"name": "Pedestal_3", "kind": "pedestal", "xy": [1.18, 0.20], "size": [0.70, 0.70, 0.62], "target_height_m": 0.62, "color_rgb": [0.93, 0.93, 0.91]}),
            ("upsert_object", {"name": "Sculpture_1", "kind": "sphere", "xy": [-1.18, 0.20], "on_top_of": "Pedestal_1", "target_height_m": 0.54, "color_rgb": [0.08, 0.25, 0.78], "roughness": 0.10}),
            ("upsert_object", {"name": "Sculpture_2", "kind": "sphere", "xy": [0.0, 0.15], "on_top_of": "Pedestal_2", "target_height_m": 0.62, "color_rgb": [0.95, 0.76, 0.22], "metallic": 0.96, "roughness": 0.08}),
            ("upsert_object", {"name": "Sculpture_3", "kind": "sphere", "xy": [1.18, 0.20], "on_top_of": "Pedestal_3", "target_height_m": 0.50, "color_rgb": [0.74, 0.34, 0.20], "roughness": 0.68}),
        ],
        "bad_extra": {"name": "Pedestal_1", "kind": "pedestal", "xy": [-0.15, 0.16], "size": [0.70, 0.70, 0.84], "target_height_m": 0.84},
        "fix_call": ("upsert_object", {"name": "Pedestal_1", "xy": [-1.18, 0.20]}),
    },
    {
        "id": "p14_home_office_complete",
        "prompt": "Modern home office with sunlit left window and sheer curtains, oak writing desk, dark ergonomic office chair facing desk, brass desk lamp on desk, tall wooden bookshelf on right, woven rug, and corner potted plant.",
        "env": {"kind": "room", "width": 5.8, "depth": 5.4, "height": 3.0, "floor_tex": "wood_floor", "floor_rgb": [0.58, 0.42, 0.26], "wall_tex": "plastered_wall", "wall_rgb": [0.90, 0.88, 0.84], "window_side": "left", "window_light_energy": 300.0, "curtains": True, "hdri": "brown_photostudio_02", "hdri_strength": 0.42, "sun_energy": 1.2, "cam_loc": [0.22, -3.15, 1.44], "cam_target": [0.0, 0.55, 0.84], "lens": 38},
        "calls": [
            ("upsert_object", {"name": "OfficeRug", "kind": "rug", "xy": [-0.15, 0.25], "size": [2.2, 1.6, 0.02], "target_height_m": 0.02}),
            ("upsert_object", {"name": "WritingDesk", "kind": "polyhaven", "source": "WoodenTable_01", "xy": [-0.25, 0.75], "z_base": 0.0, "target_height_m": 0.76, "rot_z_deg": 0.0}),
            ("upsert_object", {"name": "DeskChair", "kind": "polyhaven", "source": "ArmChair_01", "xy": [-0.25, -0.05], "z_base": 0.0, "target_height_m": 0.85, "rot_z_deg": 180.0}),
            ("upsert_object", {"name": "DeskLamp", "kind": "polyhaven", "source": "desk_lamp_arm_01", "xy": [-0.62, 0.78], "on_top_of": "WritingDesk", "target_height_m": 0.44}),
            ("upsert_object", {"name": "Bookshelf", "kind": "polyhaven", "source": "Shelf_01", "xy": [1.58, 1.20], "z_base": 0.0, "target_height_m": 1.88}),
            ("upsert_object", {"name": "CornerPlant", "kind": "polyhaven", "source": "potted_plant_01", "xy": [-1.58, 0.90], "z_base": 0.0, "target_height_m": 0.95}),
        ],
        "bad_extra": {"name": "DeskChair", "kind": "polyhaven", "source": "ArmChair_01", "xy": [-0.25, 0.72], "target_height_m": 0.85, "rot_z_deg": 0.0},
        "fix_call": ("upsert_object", {"name": "DeskChair", "xy": [-0.25, -0.05], "rot_z_deg": 180.0}),
    },
    {
        "id": "p14_scandi_bedroom_symmetric",
        "prompt": "Bright Scandinavian bedroom with light oak floor, sheer white curtains on left sunlit window, centered wooden double platform bed, matching wooden nightstands on left and right with table lamps, and soft woven area rug.",
        "env": {"kind": "room", "width": 6.0, "depth": 5.6, "height": 3.0, "floor_tex": "wood_floor", "floor_rgb": [0.68, 0.54, 0.38], "wall_tex": "plastered_wall", "wall_rgb": [0.92, 0.90, 0.86], "window_side": "left", "window_light_energy": 320.0, "curtains": True, "hdri": "brown_photostudio_02", "hdri_strength": 0.45, "sun_energy": 1.5, "cam_loc": [0.18, -3.25, 1.44], "cam_target": [0.0, 0.70, 0.72], "lens": 38},
        "calls": [
            ("upsert_object", {"name": "BedroomRug", "kind": "rug", "xy": [0.0, 0.65], "size": [2.9, 2.3, 0.02], "target_height_m": 0.02}),
            ("upsert_object", {"name": "PlatformBed", "kind": "bed", "xy": [0.0, 0.98], "target_height_m": 0.56}),
            ("upsert_object", {"name": "Nightstand_1", "kind": "polyhaven", "source": "ClassicNightstand_01", "xy": [-1.28, 1.62], "z_base": 0.0, "target_height_m": 0.58}),
            ("upsert_object", {"name": "Nightstand_2", "kind": "polyhaven", "source": "ClassicNightstand_01", "xy": [1.28, 1.62], "z_base": 0.0, "target_height_m": 0.58}),
            ("upsert_object", {"name": "BedLamp_1", "kind": "polyhaven", "source": "desk_lamp_arm_01", "xy": [-1.28, 1.62], "on_top_of": "Nightstand_1", "target_height_m": 0.38}),
            ("upsert_object", {"name": "BedLamp_2", "kind": "polyhaven", "source": "desk_lamp_arm_01", "xy": [1.28, 1.62], "on_top_of": "Nightstand_2", "target_height_m": 0.38}),
        ],
        "bad_extra": {"name": "Nightstand_1", "kind": "polyhaven", "source": "ClassicNightstand_01", "xy": [-0.30, -0.45], "target_height_m": 0.58},
        "fix_call": ("upsert_object", {"name": "Nightstand_1", "xy": [-1.28, 1.62]}),
    },
    {
        "id": "p14_modern_dining",
        "prompt": "Modern sunlit dining room with slate tile floor, warm plaster walls, sheer right window drapes, oak dining table, two teal dining chairs facing each other, and brass vase centerpiece.",
        "env": {"kind": "room", "width": 6.2, "depth": 5.6, "height": 3.1, "floor_tex": "patterned_slate_tiles", "floor_rgb": [0.24, 0.26, 0.29], "wall_tex": "plastered_wall", "wall_rgb": [0.90, 0.87, 0.82], "window_side": "right", "window_light_energy": 310.0, "curtains": True, "hdri": "brown_photostudio_02", "hdri_strength": 0.40, "sun_energy": 1.0, "cam_loc": [-0.30, -3.15, 1.48], "cam_target": [0.0, 0.25, 0.74], "lens": 38},
        "calls": [
            ("upsert_object", {"name": "DiningTable", "kind": "polyhaven", "source": "WoodenTable_01", "xy": [0.0, 0.25], "z_base": 0.0, "target_height_m": 0.76}),
            ("upsert_object", {"name": "Chair_1", "kind": "polyhaven", "source": "GreenChair_01", "xy": [-1.12, 0.25], "z_base": 0.0, "target_height_m": 0.83, "rot_z_deg": 90.0, "color_rgb": [0.12, 0.42, 0.48]}),
            ("upsert_object", {"name": "Chair_2", "kind": "polyhaven", "source": "GreenChair_01", "xy": [1.12, 0.25], "z_base": 0.0, "target_height_m": 0.83, "rot_z_deg": 270.0, "color_rgb": [0.12, 0.42, 0.48]}),
            ("upsert_object", {"name": "CenterVase", "kind": "polyhaven", "source": "brass_vase_03", "xy": [0.0, 0.25], "on_top_of": "DiningTable", "target_height_m": 0.28}),
        ],
        "bad_extra": {"name": "Chair_1", "kind": "polyhaven", "source": "GreenChair_01", "xy": [-0.25, 0.25], "target_height_m": 0.83, "rot_z_deg": 0.0},
        "fix_call": ("upsert_object", {"name": "Chair_1", "xy": [-1.12, 0.25], "rot_z_deg": 90.0}),
    },
    {
        "id": "p14_cozy_lounge",
        "prompt": "Cozy living room lounge with warm oak floor, cream plaster walls, window daylight on the right, navy sofa, wooden coffee table in front, woven rug, and brass floor lamp.",
        "env": {"kind": "room", "width": 6.0, "depth": 5.5, "height": 3.1, "floor_tex": "wood_floor", "floor_rgb": [0.55, 0.38, 0.22], "wall_tex": "plastered_wall", "wall_rgb": [0.91, 0.88, 0.82], "window_side": "right", "window_light_energy": 280.0, "curtains": True, "hdri": "photo_studio_loft_hall", "hdri_strength": 0.38, "sun_energy": 1.0, "cam_loc": [-0.28, -3.15, 1.42], "cam_target": [0.0, 0.45, 0.70], "lens": 38},
        "calls": [
            ("upsert_object", {"name": "LoungeRug", "kind": "rug", "xy": [0.0, 0.35], "size": [2.8, 2.0, 0.02], "target_height_m": 0.02}),
            ("upsert_object", {"name": "NavySofa", "kind": "polyhaven", "source": "sofa_02", "xy": [0.0, 1.25], "z_base": 0.0, "target_height_m": 0.86, "color_rgb": [0.12, 0.22, 0.38]}),
            ("upsert_object", {"name": "CoffeeTable", "kind": "polyhaven", "source": "CoffeeTable_01", "xy": [0.0, -0.05], "z_base": 0.0, "target_height_m": 0.43}),
            ("upsert_object", {"name": "FloorLamp", "kind": "floor_lamp", "xy": [1.55, 1.20], "target_height_m": 1.72}),
        ],
        "bad_extra": {"name": "CoffeeTable", "kind": "polyhaven", "source": "CoffeeTable_01", "xy": [0.0, 1.10], "target_height_m": 0.43, "rot_z_deg": 45.0},
        "fix_call": ("upsert_object", {"name": "CoffeeTable", "xy": [0.0, -0.05], "rot_z_deg": 0.0}),
    },
    {
        "id": "p14_cafe_bistro",
        "prompt": "Parisian cafe bistro corner with arched sunlit left window, warm wood floor, round bistro table, two wooden cafe chairs facing the table, potted olive tree in corner, and ceramic vase.",
        "env": {"kind": "room", "width": 5.6, "depth": 5.2, "height": 3.2, "floor_tex": "wood_floor", "floor_rgb": [0.48, 0.32, 0.19], "wall_tex": "clay_plaster", "wall_rgb": [0.89, 0.86, 0.80], "window_side": "left", "window_style": "arched", "window_light_energy": 310.0, "hdri": "brown_photostudio_02", "hdri_strength": 0.42, "sun_energy": 1.5, "cam_loc": [0.30, -2.95, 1.42], "cam_target": [0.0, 0.35, 0.78], "lens": 40},
        "calls": [
            ("upsert_object", {"name": "BistroTable", "kind": "polyhaven", "source": "round_wooden_table_01", "xy": [0.08, 0.35], "z_base": 0.0, "target_height_m": 0.75}),
            ("upsert_object", {"name": "CafeChair_1", "kind": "polyhaven", "source": "dining_chair_02", "xy": [-0.68, 0.35], "z_base": 0.0, "target_height_m": 0.84, "rot_z_deg": 90.0}),
            ("upsert_object", {"name": "CafeChair_2", "kind": "polyhaven", "source": "dining_chair_02", "xy": [0.84, 0.35], "z_base": 0.0, "target_height_m": 0.84, "rot_z_deg": 270.0}),
            ("upsert_object", {"name": "OliveTree", "kind": "polyhaven", "source": "potted_plant_01", "xy": [-1.48, 0.88], "z_base": 0.0, "target_height_m": 1.25}),
            ("upsert_object", {"name": "TableVase", "kind": "polyhaven", "source": "ceramic_vase_01", "xy": [0.08, 0.35], "on_top_of": "BistroTable", "target_height_m": 0.22}),
        ],
        "bad_extra": {"name": "CafeChair_1", "kind": "polyhaven", "source": "dining_chair_02", "xy": [0.06, 0.35], "target_height_m": 0.84},
        "fix_call": ("upsert_object", {"name": "CafeChair_1", "xy": [-0.68, 0.35], "rot_z_deg": 90.0}),
    },
    {
        "id": "p14_industrial_loft",
        "prompt": "Industrial brick loft studio with factory steel-grid left window, dark hardwood floor, red brick wall with framed abstract art, cognac leather sofa, and metal coffee table.",
        "env": {"kind": "room", "width": 6.2, "depth": 5.8, "height": 3.3, "floor_tex": "wood_floor", "floor_rgb": [0.36, 0.24, 0.16], "wall_tex": "brick_4", "wall_rgb": [0.54, 0.28, 0.20], "window_side": "left", "window_style": "factory", "window_light_energy": 320.0, "hdri": "photo_studio_loft_hall", "hdri_strength": 0.42, "sun_energy": 1.5, "cam_loc": [0.24, -3.35, 1.45], "cam_target": [0.0, 0.65, 0.85], "lens": 38},
        "calls": [
            ("upsert_object", {"name": "LoftRug", "kind": "rug", "xy": [0.0, 0.55], "size": [2.8, 2.0, 0.02], "target_height_m": 0.02}),
            ("upsert_object", {"name": "CognacSofa", "kind": "polyhaven", "source": "sofa_02", "xy": [0.0, 1.35], "z_base": 0.0, "target_height_m": 0.85, "color_rgb": [0.58, 0.31, 0.15]}),
            ("upsert_object", {"name": "MetalCoffeeTable", "kind": "polyhaven", "source": "industrial_coffee_table", "xy": [0.0, 0.10], "z_base": 0.0, "target_height_m": 0.42}),
            ("upsert_object", {"name": "AbstractArt", "kind": "wall_art", "xy": [0.0, 2.75], "size": [1.35, 0.06, 0.95], "target_height_m": 0.95}),
        ],
        "bad_extra": {"name": "MetalCoffeeTable", "kind": "polyhaven", "source": "industrial_coffee_table", "xy": [0.0, 1.22], "target_height_m": 0.42},
        "fix_call": ("upsert_object", {"name": "MetalCoffeeTable", "xy": [0.0, 0.10]}),
    },
    {
        "id": "p14_banquet_dining_row",
        "prompt": "Large architectural dining hall with warm oak floor, long banquet table, six chairs arranged three per side, and three brass ceiling pendant lamps overhead.",
        "env": {"kind": "room", "width": 7.0, "depth": 6.2, "height": 3.3, "floor_tex": "wood_floor", "floor_rgb": [0.54, 0.39, 0.24], "wall_tex": "plastered_wall", "wall_rgb": [0.91, 0.89, 0.85], "window_side": "right", "window_light_energy": 320.0, "curtains": True, "hdri": "brown_photostudio_02", "hdri_strength": 0.44, "sun_energy": 1.2, "cam_loc": [-0.35, -3.55, 1.55], "cam_target": [0.0, 0.35, 0.82], "lens": 38},
        "calls": [
            ("upsert_object", {"name": "BanquetTable", "kind": "polyhaven", "source": "WoodenTable_01", "xy": [0.0, 0.35], "z_base": 0.0, "target_height_m": 0.77}),
            ("place_array", {"name": "FrontChair", "kind": "polyhaven", "source": "dining_chair_02", "start_xy": [-0.75, -0.38], "end_xy": [0.75, -0.38], "count": 3, "target_height_m": 0.84, "rot_z_deg": 0.0}),
            ("place_array", {"name": "BackChair", "kind": "polyhaven", "source": "dining_chair_02", "start_xy": [-0.75, 1.08], "end_xy": [0.75, 1.08], "count": 3, "target_height_m": 0.84, "rot_z_deg": 180.0}),
            ("place_array", {"name": "BanquetPendant", "kind": "pendant_lamp", "start_xy": [-0.80, 0.35], "end_xy": [0.80, 0.35], "count": 3, "target_height_m": 0.95}),
        ],
        "bad_extra": {"name": "FrontChair_2", "kind": "polyhaven", "source": "dining_chair_02", "xy": [0.0, 0.35], "target_height_m": 0.84},
        "fix_call": ("upsert_object", {"name": "FrontChair_2", "xy": [0.0, -0.38], "rot_z_deg": 0.0}),
    },
    {
        "id": "p14_courtyard_garden_walk",
        "prompt": "Sunlit European stone garden courtyard with limestone paving, wooden bench under open arch, and lush potted garden plants lining both sides of the stone walkway.",
        "env": {"kind": "outdoor", "width": 7.6, "depth": 7.2, "height": 3.5, "floor_tex": "monastery_stone_floor", "floor_rgb": [0.70, 0.67, 0.61], "wall_tex": "clay_plaster", "wall_rgb": [0.83, 0.77, 0.67], "hdri": "kloofendal_48d_partly_cloudy_puresky", "hdri_strength": 1.08, "sun_energy": 4.4, "cam_loc": [0.25, -4.05, 1.50], "cam_target": [0.0, 0.55, 1.05], "lens": 40},
        "calls": [
            ("upsert_object", {"name": "GardenArch", "kind": "arch", "xy": [0.0, 1.25], "size": [2.25, 0.50, 2.55], "target_height_m": 2.55}),
            ("upsert_object", {"name": "CourtyardBench", "kind": "polyhaven", "source": "painted_wooden_bench", "xy": [0.0, 0.55], "z_base": 0.0, "target_height_m": 0.82}),
            ("scatter_foliage", {"name": "WalkwayPlant", "zone": "aisle_borders", "count": 6, "aisle_half_width": 1.45, "target_height_m": 1.05}),
        ],
        "bad_extra": {"name": "WalkwayPlant_1", "kind": "polyhaven", "source": "potted_plant_01", "xy": [0.05, -0.35], "target_height_m": 1.15},
        "fix_call": ("upsert_object", {"name": "WalkwayPlant_1", "xy": [-1.55, -0.55]}),
    },
]


def build_phase14_sft_examples(cache_dir: Path, repeats: int = 2) -> list[dict[str, Any]]:
    """Render all 14 dense/outdoor archetypes + perturbed Turn-1 pairs to build grounded structured-tool SFT trajectories."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    prior_ext = MetricDepthPriorExtractor(mock_mode=False)
    examples: list[dict[str, Any]] = []

    for arch in PHASE14_ARCHETYPES:
        aid = arch["id"]
        g_clean = DeclarativeSceneGraph()
        g_clean.apply_set_environment(arch["env"])
        for cname, cargs in arch["calls"]:
            if cname == "upsert_object":
                g_clean.apply_upsert_object(cargs)
            elif cname == "place_array":
                g_clean.apply_place_array(cargs)
            elif cname == "scatter_foliage":
                g_clean.apply_scatter_foliage(cargs)

        tgt_png = cache_dir / f"{aid}_clean.png"
        top_png = cache_dir / f"{aid}_clean_top.png"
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
            print(f"[Phase 14 SFT] Warning: skipped {aid} ({res.error})")
            continue

        tgt_im = Image.open(tgt_png).convert("RGB")
        top_im = Image.open(top_png).convert("RGB") if top_png.exists() else None
        proj_boxes = (res.diagnostics or {}).get("projected_boxes_2d", [])
        dets_for_prior = [
            {
                "label": pb["name"],
                "bbox_2d": pb["bbox_2d"],
                "est_height_m": max(0.35, min(2.4, float(pb.get("height_m", 0.85)))),
            }
            for pb in proj_boxes[:8]
        ]
        prior = prior_ext.analyze_photo(tgt_im, detections=dets_for_prior, prompt_hint=arch["prompt"])
        prior_text = format_geometry_prior_for_prompt(prior)

        user_t1 = (
            f"Scene description: {arch['prompt']}\n\n"
            f"{prior_text}\n\n"
            "Build the complete 3D scene using `set_environment`, `upsert_object`, `place_array` (for repeated rows "
            "of stools/chairs/pendants/planters), or `scatter_foliage` (for flanking plant borders keeping central "
            "walkways clear), and end Turn 1 with `render_and_critique`."
        )

        t1_clean_calls = [_tc("set_environment", arch["env"])]
        for cname, cargs in arch["calls"]:
            t1_clean_calls.append(_tc(cname, cargs))
        t1_clean_calls.append(_tc("render_and_critique", {}))

        panel_clean = make_three_panel_feedback_image(tgt_im, tgt_im, top_im, tile_size=192)
        clean_res = {
            "ok": True,
            "error": None,
            "reward_total": 0.44,
            "r_physics": 1.0,
            "r_camera_light": 1.0,
            "r_visual": 0.66,
            "r_reproj_2d": 0.72,
            "collision_pairs_count": 0,
            "colliding_object_pairs": [],
            "floating_ratio": 0.0,
            "camera_visible_ratio": 1.0,
            "visual_notes": [],
        }
        follow_up = (
            "\n\nInspect `[1. TARGET PHOTO | 2. YOUR CAMERA RENDER | 3. TOP-DOWN BLUEPRINT]` and the metrics above. "
            "If `colliding_object_pairs` is non-empty or central walkways are blocked, separate objects in `xy` using "
            "`upsert_object` / `remove_object`. Refine `rot_z_deg`, `cam_loc`/`cam_target`, or lighting followed by "
            "`render_and_critique`, or call `finish_scene` if well-aligned."
        )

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
                "content": [{"type": "text", "text": _tc("finish_scene", {"summary": f"Completed {aid} cleanly with zero collisions."})}],
            },
        ]

        # Perturbed Turn-1 -> Surgical Turn-2 Recovery Trajectory
        g_bad = DeclarativeSceneGraph(auto_resolve_collisions=False)
        g_bad.apply_set_environment(arch["env"])
        t1_bad_calls = [_tc("set_environment", arch["env"])]
        for cname, cargs in arch["calls"]:
            if cname == "upsert_object":
                g_bad.apply_upsert_object(cargs)
            elif cname == "place_array":
                g_bad.apply_place_array(cargs)
            elif cname == "scatter_foliage":
                g_bad.apply_scatter_foliage(cargs)
            t1_bad_calls.append(_tc(cname, cargs))
        g_bad.apply_upsert_object(arch["bad_extra"])
        t1_bad_calls.append(_tc("upsert_object", arch["bad_extra"]))
        t1_bad_calls.append(_tc("render_and_critique", {}))

        bad_png = cache_dir / f"{aid}_bad.png"
        bad_top = cache_dir / f"{aid}_bad_top.png"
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
        bad_nm = arch["bad_extra"]["name"]
        fix_cname, fix_cargs = arch["fix_call"]
        bad_res = {
            "ok": True,
            "error": None,
            "reward_total": 0.16,
            "r_physics": 0.66,
            "r_camera_light": 0.86,
            "r_visual": 0.27,
            "r_reproj_2d": 0.34,
            "collision_pairs_count": 1,
            "colliding_object_pairs": [[bad_nm, "MainFixture"]],
            "floating_ratio": 0.0,
            "camera_visible_ratio": 1.0,
            "visual_notes": [
                f"- 2D ALIGNMENT / AISLE CLEARANCE (`{bad_nm}`): misplaced or blocking center walkway/furniture; move `{bad_nm}` to `xy={fix_cargs.get('xy')}`."
            ],
        }
        t2_fix = "\n".join([_tc(fix_cname, fix_cargs), _tc("render_and_critique", {})])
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
            {"role": "assistant", "content": [{"type": "text", "text": t2_fix}]},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": panel_clean},
                    {"type": "text", "text": _tr("render_and_critique", clean_res) + follow_up},
                ],
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": _tc("finish_scene", {"summary": f"Aligned {bad_nm} and cleared collisions."})}],
            },
        ]

        for rep in range(repeats):
            if rep % 2 == 1:
                # Explicitly train `.glb` binding alongside `place_array` / `scatter_foliage`
                glb_dets = copy.deepcopy(dets_for_prior)
                glb_calls = copy.deepcopy(arch["calls"])
                g_idx = 0
                for ci, (cn, ca) in enumerate(glb_calls):
                    if cn == "upsert_object" and ca.get("kind") == "polyhaven" and g_idx < min(4, len(glb_dets)):
                        gp = f"/workspace/hy3d_cache/glbs/{aid}_{g_idx}_{ca['name'].lower()}.glb"
                        glb_dets[g_idx]["glb_path"] = gp
                        ca["kind"] = "glb"
                        ca["source"] = gp
                        g_idx += 1
                glb_prior = prior_ext.analyze_photo(tgt_im, detections=glb_dets, prompt_hint=arch["prompt"])
                glb_user_t1 = (
                    f"Scene description: {arch['prompt']}\n\n"
                    f"{format_geometry_prior_for_prompt(glb_prior)}\n\n"
                    "Build the complete 3D scene using `set_environment`, `upsert_object` (bind pre-generated "
                    "`glb_path`s where listed), `place_array`, or `scatter_foliage`, and end Turn 1 with `render_and_critique`."
                )
                glb_t1_calls = [_tc("set_environment", arch["env"])] + [_tc(cn, ca) for cn, ca in glb_calls] + [_tc("render_and_critique", {})]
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
                        "content": [{"type": "text", "text": _tc("finish_scene", {"summary": f"Completed {aid} with Hunyuan3D-2 GLBs."})}],
                    },
                ]
                examples.append({"messages": conv_glb})
            else:
                examples.append({"messages": conv_clean})
            examples.append({"messages": conv_recovery})

    prior_ext.offload()
    random.Random(42).shuffle(examples)
    print(f"[Phase 14 Stage A] Prepared {len(examples)} dense/outdoor trajectories across {len(PHASE14_ARCHETYPES)} archetypes.")
    return examples


def run_stage_a_phase14_sft(
    init_lora: str,
    out_dir: Path,
    sft_steps: int = 70,
    lr: float = 3.5e-5,
) -> Path:
    from unsloth import FastVisionModel
    from unsloth.trainer import UnslothVisionDataCollator
    import torch
    from trl import SFTConfig, SFTTrainer

    sft_dir = out_dir / "stage_a_sft"
    sft_dir.mkdir(parents=True, exist_ok=True)
    adapter_out = out_dir / "sft_phase14_lora_adapter"
    if (adapter_out / "adapter_model.safetensors").exists():
        print(f"[Phase 14 Stage A] Found existing Stage A adapter at {adapter_out}; skipping SFT.")
        return adapter_out

    examples = build_phase14_sft_examples(sft_dir / "renders", repeats=2)
    print(f"[Phase 14 Stage A] Warm-starting from {init_lora} for {sft_steps} Dense/Outdoor Structured-Tool SFT steps ...")
    model, tokenizer = FastVisionModel.from_pretrained(
        model_name=init_lora,
        load_in_4bit=True,
        use_gradient_checkpointing="unsloth",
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
            warmup_steps=6,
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
    print(f"[Phase 14 Stage A] Saved Dense/Outdoor SFT LoRA -> {adapter_out}")
    return adapter_out


def _detect_real_photo_bboxes_dense(
    photos: list[tuple[str, Image.Image, str]],
    cache_path: Path,
    detector_model_id: str = "unsloth/Qwen2.5-VL-7B-Instruct-bnb-4bit",
) -> dict[str, list[dict[str, Any]]]:
    """Run fast 2D hero bbox detection (up to 7 objects/scene, hollow-arch filtered) on training photos."""
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    from unsloth import FastVisionModel
    import torch

    print(f"[Phase 14 Data] Detecting up to 7 2D hero boxes on {len(photos)} photos with {detector_model_id} ...")
    model, processor = FastVisionModel.from_pretrained(model_name=detector_model_id, load_in_4bit=True)
    FastVisionModel.for_inference(model)
    device = next(model.parameters()).device

    det_prompt = (
        "Identify the 3 to 7 most prominent individual freestanding furniture, chair, stool, table, sofa, bed, "
        "cabinet, lamp, sculpture, bench, or potted plant objects in this photo (list repeated items individually; "
        "do NOT include floors, walls, ceilings, windows, or hollow stone arches/columns). "
        "Return ONLY a JSON array where each item has:\n"
        '  {"label": "short_snake_case_name", "bbox_2d": [x1, y1, x2, y2], "est_height_m": 0.85}\n'
        "with integer coordinates in [0, 1000]."
    )

    out_dets: dict[str, list[dict[str, Any]]] = {}
    for pid, im, caption in photos:
        msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": f"Photo caption: {caption}\n\n{det_prompt}"},
                ],
            }
        ]
        prompt_str = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[prompt_str], images=[im], return_tensors="pt")
        inputs = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inputs.items()}
        with torch.inference_mode():
            out_ids = model.generate(**inputs, max_new_tokens=448, do_sample=False)
        raw = processor.decode(out_ids[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)

        parsed: list[dict[str, Any]] = []
        m = _JSON_ARRAY_RE.search(raw)
        if m:
            try:
                parsed = json.loads(m.group(0))
            except Exception:
                parsed = []
        if not parsed:
            for rm in re.finditer(
                r'"label"\s*:\s*"([^"]+)"[^{}]*"bbox_2d"\s*:\s*\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)',
                raw,
            ):
                parsed.append(
                    {
                        "label": rm.group(1),
                        "bbox_2d": [int(rm.group(2)), int(rm.group(3)), int(rm.group(4)), int(rm.group(5))],
                        "est_height_m": 0.82,
                    }
                )

        clean_objs: list[dict[str, Any]] = []
        for item in parsed[:7]:
            bb = item.get("bbox_2d")
            lbl = re.sub(r"[^a-zA-Z0-9_]+", "_", str(item.get("label", "furniture"))).strip("_").lower()
            if any(k in lbl for k in ("arch", "colonnade", "pillar", "column", "wall", "floor", "ceiling", "window")):
                continue
            if isinstance(bb, list) and len(bb) == 4:
                x1, y1, x2, y2 = [max(0, min(1000, int(float(v)))) for v in bb]
                if (x2 - x1) >= 35 and (y2 - y1) >= 35:
                    clean_objs.append(
                        {
                            "label": lbl,
                            "bbox_2d": [x1, y1, x2, y2],
                            "est_height_m": round(float(item.get("est_height_m", 0.82)), 2),
                        }
                    )
        out_dets[pid] = clean_objs

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(out_dets, indent=2), encoding="utf-8")
    del model, processor
    gc.collect()
    torch.cuda.empty_cache()
    return out_dets


def _build_novel_outdoor_and_dense_renders(cache_dir: Path, image_size: int = 384) -> list[tuple[str, Image.Image, str, list[dict[str, Any]]]]:
    """Synthesize 20 novel randomized outdoor courtyard, colonnade, zen patio, greenhouse, and dense kitchen/gallery targets
    (strictly distinct from `Nano Banana v2` eval prompts) so GRPO gets direct RL gradients on outdoor & dense scenes!
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(202614)
    novel_specs: list[tuple[str, str, dict[str, Any], list[tuple[str, dict[str, Any]]]]] = []

    for k in range(5):
        cx = round(rng.uniform(-0.45, 0.45), 2)
        novel_specs.append(
            (
                f"novel_conservatory_{k}",
                "Sunlit glasshouse conservatory with stone walkway, central wooden bench, and lush flanking potted ferns and tropical plants along both borders.",
                {"kind": "conservatory", "width": round(rng.uniform(6.4, 7.2), 2), "depth": round(rng.uniform(6.6, 7.4), 2), "height": 3.6, "floor_tex": "monastery_stone_floor", "floor_rgb": [0.53, 0.51, 0.47], "hdri": "kloofendal_48d_partly_cloudy_puresky", "hdri_strength": 1.15, "sun_energy": 3.8, "cam_loc": [cx, -3.55, 1.44], "cam_target": [0.0, 0.45, 0.85], "lens": 38},
                [
                    ("upsert_object", {"name": "CenterBench", "kind": "polyhaven", "source": "painted_wooden_bench", "xy": [0.0, round(rng.uniform(0.25, 0.65), 2)], "target_height_m": 0.82}),
                    ("scatter_foliage", {"name": "AislePlant", "zone": "aisle_borders", "count": 6, "aisle_half_width": 1.42, "target_height_m": 1.05}),
                ],
            )
        )
    for k in range(5):
        cx = round(rng.uniform(-0.5, 0.5), 2)
        novel_specs.append(
            (
                f"novel_colonnade_{k}",
                "Mediterranean sunlit limestone colonnade courtyard with warm terracotta tile floor and flanking potted olive and palm planters.",
                {"kind": "colonnade", "width": 7.4, "depth": 7.0, "height": 3.4, "floor_tex": "terracotta_floor_tiles", "floor_rgb": [0.67, 0.39, 0.25], "wall_tex": "clay_plaster", "wall_rgb": [0.84, 0.75, 0.59], "hdri": "kloofendal_48d_partly_cloudy_puresky", "hdri_strength": 1.1, "sun_energy": 4.6, "cam_loc": [cx, -4.10, 1.52], "cam_target": [0.0, 0.70, 1.20], "lens": 40},
                [
                    ("place_array", {"name": "LeftPlanter", "kind": "polyhaven", "source": "potted_plant_01", "start_xy": [-1.75, -0.30], "end_xy": [-1.30, 0.65], "count": 2, "target_height_m": 1.12}),
                    ("place_array", {"name": "RightPlanter", "kind": "polyhaven", "source": "calathea_orbifolia_01", "start_xy": [1.75, -0.30], "end_xy": [1.30, 0.65], "count": 2, "target_height_m": 1.10}),
                ],
            )
        )
    for k in range(5):
        cx = round(rng.uniform(-0.3, 0.55), 2)
        novel_specs.append(
            (
                f"novel_zen_{k}",
                "Japanese zen garden courtyard with raked pale gravel, cedar veranda deck, shoji pavilion roof eave and green tree canopy, stone lantern, and bonsai.",
                {"kind": "zen_patio", "width": 6.6, "depth": 6.2, "height": 3.0, "floor_rgb": [0.78, 0.78, 0.75], "hdri": "kloofendal_48d_partly_cloudy_puresky", "hdri_strength": 0.96, "sun_energy": 3.4, "cam_loc": [cx, -3.70, 1.44], "cam_target": [0.0, 0.55, 0.92], "lens": 40},
                [
                    ("upsert_object", {"name": "Lantern", "kind": "polyhaven", "source": "Lantern_01", "xy": [round(rng.uniform(0.1, 0.45), 2), 0.55], "target_height_m": 0.90}),
                    ("upsert_object", {"name": "Bonsai", "kind": "polyhaven", "source": "potted_plant_01", "xy": [round(rng.uniform(0.95, 1.30), 2), 0.38], "target_height_m": 0.86}),
                ],
            )
        )
    for k in range(5):
        n_stools = 3 if k % 2 == 0 else 4
        novel_specs.append(
            (
                f"novel_kitchen_{k}",
                f"Modern sunlit kitchen with marble waterfall island, {n_stools} bar stools lined evenly in front, full-height oak wall cabinets behind, and two pendant lights.",
                {"kind": "room", "width": 6.4, "depth": 5.8, "height": 3.1, "floor_tex": "wood_floor", "floor_rgb": [0.62, 0.48, 0.33], "wall_tex": "plastered_wall", "wall_rgb": [0.92, 0.91, 0.89], "window_side": "left" if k % 2 == 0 else "right", "window_light_energy": 290.0, "hdri": "studio_small_09", "hdri_strength": 0.48, "sun_energy": 1.0, "cam_loc": [round(rng.uniform(-0.35, 0.35), 2), -3.35, 1.48], "cam_target": [0.0, 0.45, 0.92], "lens": 38},
                [
                    ("upsert_object", {"name": "Island", "kind": "kitchen_island", "xy": [0.0, 0.35], "target_height_m": 0.92}),
                    ("upsert_object", {"name": "BackWallCabinets", "kind": "cabinet_wall", "xy": [0.0, 2.25], "target_height_m": 2.38}),
                    ("place_array", {"name": "Stool", "kind": "polyhaven", "source": "bar_chair_round_01", "start_xy": [-0.75, -0.45], "end_xy": [0.75, -0.45], "count": n_stools, "target_height_m": 0.68}),
                    ("place_array", {"name": "Pendant", "kind": "pendant_lamp", "start_xy": [-0.58, 0.35], "end_xy": [0.58, 0.35], "count": 2, "target_height_m": 0.95}),
                ],
            )
        )

    out_items: list[tuple[str, Image.Image, str, list[dict[str, Any]]]] = []
    for sid, cap, env_d, call_list in novel_specs:
        png_p = cache_dir / f"{sid}.png"
        g = DeclarativeSceneGraph()
        g.apply_set_environment(env_d)
        for cn, ca in call_list:
            if cn == "upsert_object":
                g.apply_upsert_object(ca)
            elif cn == "place_array":
                g.apply_place_array(ca)
            elif cn == "scatter_foliage":
                g.apply_scatter_foliage(ca)
        bres = execute_headless_blender(
            g.compile_to_python(),
            render_out_path=png_p,
            samples=12,
            resolution=image_size,
            auto_light=False,
            timeout_s=70.0,
        )
        if bres.ok and png_p.exists():
            im = Image.open(png_p).convert("RGB")
            pboxes = (bres.diagnostics or {}).get("projected_boxes_2d", [])
            dets = [
                {"label": pb["name"], "bbox_2d": pb["bbox_2d"], "est_height_m": round(float(pb.get("height_m", 0.85)), 2)}
                for pb in pboxes[:7]
            ]
            out_items.append((sid, im, cap, dets))
    print(f"[Phase 14 Data] Rendered {len(out_items)} novel outdoor/conservatory/dense-kitchen GRPO reference scenes.")
    return out_items


def build_phase14_mixed_grpo_dataset(
    out_dir: Path,
    hf_dataset_id: str = "ellljoy/interior-design",
    num_real_photos: int = 52,
    image_size: int = 384,
) -> Dataset:
    """Build a mixed 72-scene GRPO dataset: 52 real interior photos + 20 novel outdoor/conservatory/dense targets."""
    print(f"[Phase 14 Data] Streaming {num_real_photos} real photos from {hf_dataset_id} ...")
    try:
        ds = load_dataset(hf_dataset_id, split="train", streaming=True)
    except Exception:
        ds = load_dataset(hf_dataset_id, split="train")

    real_photos: list[tuple[str, Image.Image, str]] = []
    for idx, row in enumerate(ds):
        if len(real_photos) >= num_real_photos or idx >= num_real_photos * 4:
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
        caption = str(row.get("prompt") or row.get("caption") or row.get("text") or "Photorealistic interior room scene.").strip()
        real_photos.append((f"real_{idx:04d}", im, caption))

    dets_map = _detect_real_photo_bboxes_dense(real_photos, cache_path=out_dir / "real_photo_detections_p14.json")
    novel_outdoor_dense = _build_novel_outdoor_and_dense_renders(out_dir / "novel_grpo_targets", image_size=image_size)

    all_entries: list[tuple[str, Image.Image, str, list[dict[str, Any]]]] = []
    for pid, im, cap in real_photos:
        all_entries.append((pid, im, cap, dets_map.get(pid, [])))
    all_entries.extend(novel_outdoor_dense)
    random.Random(14).shuffle(all_entries)

    prior_ext = MetricDepthPriorExtractor(mock_mode=False)
    records: list[dict[str, Any]] = []
    for pid, im, caption, dets in all_entries:
        prior = prior_ext.analyze_photo(im, detections=dets, prompt_hint=caption)
        prior_text = format_geometry_prior_for_prompt(prior)
        user_text = (
            f"Scene description: {caption}\n\n"
            f"{prior_text}\n\n"
            "Build the complete 3D scene matching this photograph using `set_environment`, `upsert_object`, "
            "`place_array` (for repeated rows of stools/chairs/pendants/planters), or `scatter_foliage` "
            "(for flanking garden/conservatory plant borders keeping central walkways open), and end with `render_and_critique`."
        )
        records.append(
            {
                "scene_id": pid,
                "image": im,
                "caption": caption,
                "target_dets_json": json.dumps(prior.get("objects_3d", [])),
                "prompt": [
                    {"role": "system", "content": [{"type": "text", "text": ATOMIC_TOOL_SYSTEM_PROMPT}]},
                    {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user_text}]},
                ],
            }
        )
    prior_ext.offload()
    print(f"[Phase 14 Data] Built {len(records)} mixed Real-Photo + Outdoor/Dense GRPO records.")
    return Dataset.from_list(records)


def make_phase14_grpo_reward_fn(work_dir: Path, samples: int = 10, resolution: int = 256):
    """Full Phase 14 Blender Cycles + 2D Reprojection IoU + Physics + Multi-Object Completeness reward."""
    work_dir.mkdir(parents=True, exist_ok=True)
    step_counter = {"n": 0}

    def reward_fn(prompts, completions, image=None, caption=None, target_dets_json=None, **kwargs) -> list[float]:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        step_counter["n"] += 1
        scores: list[float] = []
        reproj_scores: list[float] = []
        obj_counts: list[int] = []

        for i, comp in enumerate(completions):
            if isinstance(comp, list):
                text = " ".join(
                    (blk.get("text", "") if isinstance(blk, dict) else str(blk))
                    for msg in comp
                    for blk in (
                        msg.get("content", [])
                        if isinstance(msg, dict) and isinstance(msg.get("content"), list)
                        else [msg.get("content", "") if isinstance(msg, dict) else msg]
                    )
                )
            else:
                text = str(comp)

            calls = parse_atomic_tool_calls(text)
            if not calls:
                scores.append(0.0)
                reproj_scores.append(0.0)
                obj_counts.append(0)
                continue

            graph = DeclarativeSceneGraph()
            n_env, n_obj, n_struct = _apply_calls_to_graph(graph, calls, max_calls=18)
            obj_counts.append(n_obj)
            if n_obj == 0:
                scores.append(0.005 * min(1, n_env))
                reproj_scores.append(0.0)
                continue

            target_dets: list[dict[str, Any]] = []
            if target_dets_json is not None and i < len(target_dets_json):
                try:
                    target_dets = json.loads(target_dets_json[i])
                except Exception:
                    target_dets = []

            req_objs = max(3, min(7, len(target_dets) if target_dets else 4))
            completeness_gate = min(1.0, float(n_obj) / float(req_objs)) ** 1.5

            code = graph.compile_to_python()
            png_p = work_dir / f"p14_s{step_counter['n']}_c{i}.png"
            depth_p = work_dir / f"p14_s{step_counter['n']}_c{i}_depth.png"
            tgt_im = image[i].convert("RGB") if image is not None and i < len(image) else None
            cap_str = str(caption[i]) if caption is not None and i < len(caption) else "Interior or outdoor scene"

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
                min_objects=min(5, req_objs),
                min_materials=3,
                required_keywords=(),
                target_image=tgt_im,
            )
            rb = evaluate_blender_scene_result(bres, spec=spec, use_image_embed=True, use_dinov2=True)
            proj_boxes = (bres.diagnostics or {}).get("projected_boxes_2d", []) if bres.ok else []
            r_reproj, _ = compute_reprojection_alignment(proj_boxes, target_dets)
            reproj_scores.append(r_reproj)

            has_render = any(c["name"] == "render_and_critique" for c in calls)
            closed_tags = text.count("</tool_call>") >= len(calls)
            fmt_bonus = 0.02 if (n_env >= 1 and n_obj >= req_objs and has_render and closed_tags) else 0.0
            struct_bonus = 0.015 if (req_objs >= 5 and n_struct >= 1 and rb.collision_pairs == 0) else 0.0

            raw_r = float(rb.total) + 0.22 * float(rb.r_physics) * float(r_reproj)
            final_r = completeness_gate * raw_r + fmt_bonus + struct_bonus
            scores.append(round(final_r, 5))

            for fp in (png_p, depth_p):
                if fp.exists():
                    try:
                        fp.unlink()
                    except Exception:
                        pass

        mean_s = sum(scores) / max(len(scores), 1)
        mean_rep = sum(reproj_scores) / max(len(reproj_scores), 1)
        print(
            f"  [Phase 14 GRPO #{step_counter['n']}] objs={obj_counts} | reproj2d={mean_rep:.3f} "
            f"| scores={[round(s, 4) for s in scores]} | mean={mean_s:.4f}"
        )
        return scores

    return reward_fn


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 14 Dense Multi-Object & Outdoor SFT + Unclipped GRPO Trainer")
    parser.add_argument("--init-lora", required=True, help="Warm-start LoRA adapter (`lora_grpo100`, Mean R=0.2470)")
    parser.add_argument("--out-dir", default="outputs/phase14_7b_dense_outdoor")
    parser.add_argument("--glbs-cache-dir", default="/workspace/hy3d_cache")
    parser.add_argument("--sft-steps", type=int, default=70)
    parser.add_argument("--sft-lr", type=float, default=3.5e-5)
    parser.add_argument("--grpo-steps", type=int, default=80)
    parser.add_argument("--eval-every", type=int, default=40)
    parser.add_argument("--num-real-photos", type=int, default=52)
    parser.add_argument("--grpo-lr", type=float, default=6e-6)
    args = parser.parse_args()

    from unsloth import FastVisionModel
    import torch
    from transformers import TrainerCallback
    from trl import GRPOConfig, GRPOTrainer
    from run_phase10_eval import evaluate_phase10_benchmark

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    glbs_cache = Path(args.glbs_cache_dir)
    best_adapter_dir = out_dir / "best_phase14_lora_adapter"

    # 1. Step 0 Baseline Eval (measures pure lift from Phase 14 courtyard depth calibration + cabinet_wall + aisle solver + 4-yaw!)
    print("\n=== [Phase 14 Step 0] Evaluating Init LoRA With Phase 14 Environment & Courtyard Depth Calibration ===")
    step0_summary = evaluate_phase10_benchmark(
        adapter_dir=args.init_lora,
        out_dir=out_dir / "eval_step_0",
        glbs_cache_dir=glbs_cache,
        max_turns=3,
        turn2_candidates=2,
        samples=24,
        resolution=512,
    )
    state = {"best_r": float(step0_summary["mean_reward"]), "best_stage": "step_0"}
    if best_adapter_dir.exists():
        shutil.rmtree(best_adapter_dir)
    shutil.copytree(args.init_lora, best_adapter_dir)
    print(f"[Phase 14] Step 0 Baseline Mean R={state['best_r']:.4f} (In-Dom={step0_summary['in_domain_mean_reward']:.4f}, OOD={step0_summary['out_of_domain_mean_reward']:.4f})")

    # 2. Stage A: Dense & Outdoor Structured-Tool SFT (`place_array`, `scatter_foliage`, `cabinet_wall`, aisle recovery)
    sft_summary = None
    active_grpo_init = Path(args.init_lora)
    if args.sft_steps > 0:
        sft_adapter = run_stage_a_phase14_sft(
            init_lora=args.init_lora,
            out_dir=out_dir,
            sft_steps=args.sft_steps,
            lr=args.sft_lr,
        )
        print("\n=== [Phase 14 Post-SFT Eval] Evaluating Stage A Dense/Outdoor Tool SFT Checkpoint ===")
        sft_summary = evaluate_phase10_benchmark(
            adapter_dir=str(sft_adapter),
            out_dir=out_dir / "eval_after_sft",
            glbs_cache_dir=glbs_cache,
            max_turns=3,
            turn2_candidates=2,
            samples=24,
            resolution=512,
        )
        active_grpo_init = sft_adapter
        if float(sft_summary["mean_reward"]) >= state["best_r"]:
            state["best_r"] = float(sft_summary["mean_reward"])
            state["best_stage"] = "after_sft"
            if best_adapter_dir.exists():
                shutil.rmtree(best_adapter_dir)
            shutil.copytree(sft_adapter, best_adapter_dir)
            print(f"[Phase 14] NEW BEST Mean R={state['best_r']:.4f} after Stage A SFT!")

    if args.grpo_steps <= 0:
        return

    # 3. Stage B: Mixed Real-Photo + Outdoor/Dense Unclipped (`1408`-token) GRPO
    dataset = build_phase14_mixed_grpo_dataset(out_dir=out_dir, num_real_photos=args.num_real_photos)
    print(f"\n=== [Phase 14 Stage B] Loading {active_grpo_init} for {args.grpo_steps} Unclipped (1408-token) GRPO Steps ===")
    model, processor = FastVisionModel.from_pretrained(
        model_name=str(active_grpo_init),
        load_in_4bit=True,
        use_gradient_checkpointing="unsloth",
    )
    FastVisionModel.for_training(model)

    eval_history: list[dict[str, Any]] = [
        {"stage": "step_0", "mean_reward": step0_summary["mean_reward"], "in_domain": step0_summary["in_domain_mean_reward"], "ood": step0_summary["out_of_domain_mean_reward"]},
    ]
    if sft_summary is not None:
        eval_history.append(
            {"stage": "after_sft", "mean_reward": sft_summary["mean_reward"], "in_domain": sft_summary["in_domain_mean_reward"], "ood": sft_summary["out_of_domain_mean_reward"]}
        )

    class PeriodicEvalCallback(TrainerCallback):
        def on_step_end(self, cb_args, cb_state, cb_control, **cb_kwargs):
            step = cb_state.global_step
            if args.eval_every > 0 and step > 0 and step < args.grpo_steps and (step % args.eval_every == 0):
                ckpt_dir = out_dir / f"step_{step}_lora"
                model.save_pretrained(str(ckpt_dir))
                processor.save_pretrained(str(ckpt_dir))
                gc.collect()
                torch.cuda.empty_cache()
                print(f"\n=== [Phase 14 Periodic Eval] Running 12-Scene 512px Eval at GRPO Step {step} ===")
                s = evaluate_phase10_benchmark(
                    adapter_dir=str(ckpt_dir),
                    out_dir=out_dir / f"eval_step_{step}",
                    glbs_cache_dir=glbs_cache,
                    max_turns=3,
                    turn2_candidates=2,
                    samples=24,
                    resolution=512,
                )
                FastVisionModel.for_training(model)
                eval_history.append(
                    {"stage": f"grpo_step_{step}", "mean_reward": s["mean_reward"], "in_domain": s["in_domain_mean_reward"], "ood": s["out_of_domain_mean_reward"]}
                )
                if float(s["mean_reward"]) > state["best_r"]:
                    state["best_r"] = float(s["mean_reward"])
                    state["best_stage"] = f"grpo_step_{step}"
                    if best_adapter_dir.exists():
                        shutil.rmtree(best_adapter_dir)
                    shutil.copytree(ckpt_dir, best_adapter_dir)
                    print(f"[Phase 14] NEW BEST Mean R={state['best_r']:.4f} at GRPO Step {step}!")

    reward_fn = make_phase14_grpo_reward_fn(out_dir / "rollout_tmp", samples=10, resolution=256)
    cfg = GRPOConfig(
        output_dir=str(out_dir / "checkpoints"),
        per_device_train_batch_size=4,
        gradient_accumulation_steps=1,
        num_generations=4,
        max_completion_length=1408,
        max_steps=args.grpo_steps,
        learning_rate=args.grpo_lr,
        warmup_steps=8,
        logging_steps=5,
        save_steps=max(20, args.eval_every),
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(),
        optim="adamw_8bit",
        lr_scheduler_type="cosine",
        temperature=0.80,
        beta=0.04,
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
        callbacks=[PeriodicEvalCallback()],
    )
    trainer.train()

    final_dir = out_dir / "final_phase14_lora_adapter"
    model.save_pretrained(str(final_dir))
    processor.save_pretrained(str(final_dir))
    del trainer, model, processor
    gc.collect()
    torch.cuda.empty_cache()

    # 4. Final 12-scene 512px evaluation
    print(f"\n=== [Phase 14 Final Eval] Running 12-Scene 512px Eval at GRPO Step {args.grpo_steps} ===")
    final_summary = evaluate_phase10_benchmark(
        adapter_dir=str(final_dir),
        out_dir=out_dir / f"eval_step_{args.grpo_steps}",
        glbs_cache_dir=glbs_cache,
        max_turns=3,
        turn2_candidates=2,
        samples=24,
        resolution=512,
    )
    eval_history.append(
        {"stage": f"grpo_step_{args.grpo_steps}", "mean_reward": final_summary["mean_reward"], "in_domain": final_summary["in_domain_mean_reward"], "ood": final_summary["out_of_domain_mean_reward"]}
    )
    if float(final_summary["mean_reward"]) > state["best_r"]:
        state["best_r"] = float(final_summary["mean_reward"])
        state["best_stage"] = f"grpo_step_{args.grpo_steps}"
        if best_adapter_dir.exists():
            shutil.rmtree(best_adapter_dir)
        shutil.copytree(final_dir, best_adapter_dir)
        print(f"[Phase 14] NEW BEST Mean R={state['best_r']:.4f} at Final Step {args.grpo_steps}!")

    progression = {
        "best_mean_reward": state["best_r"],
        "best_stage": state["best_stage"],
        "best_adapter": str(best_adapter_dir),
        "history": eval_history,
    }
    (out_dir / "phase14_progression.json").write_text(json.dumps(progression, indent=2), encoding="utf-8")
    print(f"\n[Phase 14 Complete] Progression: {json.dumps(progression, indent=2)}")


if __name__ == "__main__":
    main()
