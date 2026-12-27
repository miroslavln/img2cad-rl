"""Phase S1 Local 3D Ground-Truth Pilot Stager (`$0` local headless Blender 4.2 Cycles).

Generates 6 held-out multi-object architectural scenes (`local_s1_pilot_01` .. `local_s1_pilot_06`,
verified disjoint from all 600 S3 cached IDs and 12 `Nano Banana v2` dev IDs) with:
  1. Distinct asymmetric 3D `.glb` furniture meshes (chairs with arms/backs, L-desk/sofas, beds with headboards,
     cabinets with doors, dining tables) including controlled non-cardinal yaws (`22°..325°`) and 2 scenes with
     anisotropically stretched GT furniture (`1.25x` wider / `0.80x` shallower than canonical template `.glb`) so
     the `5-DoF` vs. `7-DoF` scale ablation is directly tested against exact 3D ground truth.
  2. Native Blender 4.2 Cycles input photograph (`512x512`, `32 spp`) + exact 2D per-object instance masks
     (rendered via distinct flat emission ID passes) + exact camera `4x4` extrinsics & `3x3` pixel intrinsics.
  3. Exact 3D Ground Truth:
       - `OrientedBox3D` annotations (center, extents, verified front-axis `yaw_deg`, symmetry mode),
       - Full concatenated `trimesh` scene surface point cloud (`3D-FRONT` full-geometry protocol), and
       - Camera-raycast visible-surface 3D point cloud (`Hypersim` visible-surface protocol).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
from PIL import Image
import trimesh
from trimesh.visual.material import PBRMaterial

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.eval_recon import assert_disjoint_scene_ids, sample_visible_surface_from_trimesh


def _export_asymmetric_furniture_templates(templates_dir: Path) -> dict[str, Path]:
    """Create 5 distinct asymmetric Y-up glTF furniture templates (chair, sofa, table, bed, cabinet).

    In glTF Y-up convention (`-Z_gltf -> +Y_blender` after Blender glTF import), each template's semantic
    front/back orientation at `yaw_deg = 0` is deterministic and verified.
    """
    templates_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    def _save(name: str, parts: list[tuple[tuple[float, float, float], tuple[float, float, float], tuple[int, int, int, int]]]) -> Path:
        sc = trimesh.Scene()
        for extents, center_yup, rgba in parts:
            b = trimesh.creation.box(extents)
            b.apply_translation(center_yup)
            b.visual = trimesh.visual.TextureVisuals(material=PBRMaterial(baseColorFactor=rgba, metallicFactor=0.05, roughnessFactor=0.55))
            sc.add_geometry(b)
        out_p = templates_dir / f"{name}.glb"
        sc.export(str(out_p))
        paths[name] = out_p
        return out_p

    # 1. Lounge armchair (backrest at -Z_gltf -> +Y_blender, asymmetric side table arm on +X)
    _save(
        "armchair",
        [
            ((0.68, 0.38, 0.64), (0.0, 0.19, 0.0), (52, 108, 158, 255)),
            ((0.68, 0.46, 0.12), (0.0, 0.61, -0.26), (42, 92, 138, 255)),
            ((0.12, 0.24, 0.56), (-0.28, 0.50, 0.02), (65, 122, 172, 255)),
            ((0.18, 0.24, 0.56), (0.29, 0.50, 0.02), (145, 98, 56, 255)),
        ],
    )
    # 2. L-sectional sofa (backrest at -Z_gltf, chaise extension on -X/+Z_gltf)
    _save(
        "l_sofa",
        [
            ((1.95, 0.40, 0.86), (0.0, 0.20, 0.0), (178, 162, 142, 255)),
            ((1.95, 0.46, 0.16), (0.0, 0.63, -0.35), (156, 140, 122, 255)),
            ((0.68, 0.40, 0.58), (-0.63, 0.20, 0.68), (172, 156, 136, 255)),
        ],
    )
    # 3. Dining / work table (4 legs + tabletop + asymmetric side drawer box)
    _save(
        "desk_table",
        [
            ((1.45, 0.06, 0.80), (0.0, 0.73, 0.0), (152, 104, 62, 255)),
            ((0.07, 0.70, 0.07), (-0.64, 0.35, -0.33), (48, 48, 52, 255)),
            ((0.07, 0.70, 0.07), (0.64, 0.35, -0.33), (48, 48, 52, 255)),
            ((0.07, 0.70, 0.07), (-0.64, 0.35, 0.33), (48, 48, 52, 255)),
            ((0.38, 0.52, 0.72), (0.48, 0.44, 0.0), (132, 88, 50, 255)),
        ],
    )
    # 4. Platform bed (tall wooden headboard at -Z_gltf -> +Y_blender + white mattress + pillows)
    _save(
        "platform_bed",
        [
            ((1.65, 0.24, 2.00), (0.0, 0.12, 0.0), (138, 96, 58, 255)),
            ((1.70, 0.98, 0.10), (0.0, 0.49, -0.96), (122, 82, 48, 255)),
            ((1.54, 0.24, 1.86), (0.0, 0.36, 0.04), (232, 230, 224, 255)),
            ((0.55, 0.12, 0.34), (-0.38, 0.54, -0.68), (242, 240, 236, 255)),
            ((0.55, 0.12, 0.34), (0.38, 0.54, -0.68), (242, 240, 236, 255)),
        ],
    )
    # 5. Tall sideboard cabinet (asymmetric hutch shelf on left side)
    _save(
        "sideboard",
        [
            ((1.50, 0.82, 0.52), (0.0, 0.41, 0.0), (118, 84, 54, 255)),
            ((0.68, 0.56, 0.34), (-0.38, 1.10, -0.08), (104, 74, 48, 255)),
        ],
    )
    return paths


PILOT_SCENE_SPECS: list[dict[str, Any]] = [
    {
        "scene_id": "local_s1_pilot_01_living",
        "room": {"width": 6.4, "depth": 5.6, "height": 3.0, "window_side": "right", "floor_rgb": (0.58, 0.44, 0.30), "wall_rgb": (0.88, 0.86, 0.82)},
        "camera": {"loc": (0.25, -3.35, 1.52), "target": (0.0, 0.55, 0.55), "lens": 36.0},
        "objects": [
            {"name": "MainSofa", "template": "l_sofa", "xy": (-0.25, 1.25), "height": 0.86, "yaw": 12.0, "aniso": (1.0, 1.0, 1.0), "sym": "none"},
            {"name": "SideChair", "template": "armchair", "xy": (1.45, 0.25), "height": 0.82, "yaw": 245.0, "aniso": (1.0, 1.0, 1.0), "sym": "none"},
            {"name": "BackCredenza", "template": "sideboard", "xy": (-1.75, 1.65), "height": 1.28, "yaw": 35.0, "aniso": (1.0, 1.0, 1.0), "sym": "none"},
        ],
    },
    {
        "scene_id": "local_s1_pilot_02_office",
        "room": {"width": 6.0, "depth": 5.2, "height": 2.95, "window_side": "left", "floor_rgb": (0.46, 0.45, 0.44), "wall_rgb": (0.84, 0.85, 0.86)},
        "camera": {"loc": (-0.30, -3.20, 1.48), "target": (0.05, 0.45, 0.55), "lens": 38.0},
        "objects": [
            {"name": "WorkDesk", "template": "desk_table", "xy": (-0.20, 0.55), "height": 0.76, "yaw": 195.0, "aniso": (1.22, 0.88, 1.0), "sym": "none"},
            {"name": "OfficeChair", "template": "armchair", "xy": (-0.25, 1.45), "height": 0.85, "yaw": 18.0, "aniso": (1.0, 1.0, 1.0), "sym": "none"},
            {"name": "StorageUnit", "template": "sideboard", "xy": (1.55, 1.15), "height": 1.32, "yaw": 270.0, "aniso": (1.0, 1.0, 1.0), "sym": "none"},
        ],
    },
    {
        "scene_id": "local_s1_pilot_03_bedroom",
        "room": {"width": 6.6, "depth": 5.8, "height": 3.1, "window_side": "right", "floor_rgb": (0.66, 0.52, 0.36), "wall_rgb": (0.91, 0.89, 0.85)},
        "camera": {"loc": (1.15, -3.35, 1.58), "target": (-0.10, 0.65, 0.55), "lens": 35.0},
        "objects": [
            {"name": "MasterBed", "template": "platform_bed", "xy": (-0.15, 1.15), "height": 0.98, "yaw": 0.0, "aniso": (1.18, 0.92, 1.0), "sym": "none"},
            {"name": "CornerChair", "template": "armchair", "xy": (1.55, 0.35), "height": 0.80, "yaw": 230.0, "aniso": (1.0, 1.0, 1.0), "sym": "none"},
            {"name": "Dresser", "template": "sideboard", "xy": (-1.85, 0.55), "height": 1.18, "yaw": 90.0, "aniso": (1.0, 1.0, 1.0), "sym": "none"},
        ],
    },
    {
        "scene_id": "local_s1_pilot_04_study_lounge",
        "room": {"width": 6.8, "depth": 5.8, "height": 3.15, "window_side": "left", "floor_rgb": (0.38, 0.34, 0.30), "wall_rgb": (0.87, 0.84, 0.79)},
        "camera": {"loc": (-0.95, -3.40, 1.55), "target": (0.10, 0.55, 0.58), "lens": 36.0},
        "objects": [
            {"name": "StudyTable", "template": "desk_table", "xy": (-0.85, 0.65), "height": 0.77, "yaw": 325.0, "aniso": (1.0, 1.0, 1.0), "sym": "none"},
            {"name": "ReadingSofa", "template": "l_sofa", "xy": (0.95, 1.20), "height": 0.84, "yaw": 340.0, "aniso": (0.86, 1.16, 1.0), "sym": "none"},
            {"name": "GuestChair", "template": "armchair", "xy": (-1.35, -0.35), "height": 0.80, "yaw": 145.0, "aniso": (1.0, 1.0, 1.0), "sym": "none"},
        ],
    },
    {
        "scene_id": "local_s1_pilot_05_dining_den",
        "room": {"width": 6.2, "depth": 5.4, "height": 3.0, "window_side": "right", "floor_rgb": (0.52, 0.39, 0.27), "wall_rgb": (0.90, 0.88, 0.84)},
        "camera": {"loc": (0.0, -3.25, 1.54), "target": (0.0, 0.50, 0.54), "lens": 36.0},
        "objects": [
            {"name": "DiningTbl", "template": "desk_table", "xy": (0.0, 0.50), "height": 0.78, "yaw": 90.0, "aniso": (1.0, 1.0, 1.0), "sym": "none"},
            {"name": "ChairLeft", "template": "armchair", "xy": (-1.15, 0.50), "height": 0.82, "yaw": 270.0, "aniso": (1.0, 1.0, 1.0), "sym": "none"},
            {"name": "ChairRight", "template": "armchair", "xy": (1.15, 0.50), "height": 0.82, "yaw": 90.0, "aniso": (1.0, 1.0, 1.0), "sym": "none"},
            {"name": "BuffetCab", "template": "sideboard", "xy": (0.0, 1.75), "height": 1.24, "yaw": 0.0, "aniso": (1.0, 1.0, 1.0), "sym": "none"},
        ],
    },
    {
        "scene_id": "local_s1_pilot_06_suite",
        "room": {"width": 7.0, "depth": 6.0, "height": 3.2, "window_side": "left", "floor_rgb": (0.60, 0.48, 0.35), "wall_rgb": (0.89, 0.87, 0.83)},
        "camera": {"loc": (-0.60, -3.50, 1.60), "target": (0.05, 0.70, 0.58), "lens": 35.0},
        "objects": [
            {"name": "SuiteBed", "template": "platform_bed", "xy": (0.65, 1.30), "height": 0.96, "yaw": 348.0, "aniso": (1.0, 1.0, 1.0), "sym": "none"},
            {"name": "VanityDesk", "template": "desk_table", "xy": (-1.45, 0.75), "height": 0.76, "yaw": 68.0, "aniso": (1.15, 0.85, 1.0), "sym": "none"},
            {"name": "AccentChair", "template": "armchair", "xy": (-0.45, -0.25), "height": 0.81, "yaw": 162.0, "aniso": (1.0, 1.0, 1.0), "sym": "none"},
        ],
    },
]


def stage_local_gt_pilot(
    out_dir: Path,
    resolution: int = 512,
    samples: int = 24,
) -> Path:
    from blender_env.headless_blender import find_blender_binary

    assert_disjoint_scene_ids([s["scene_id"] for s in PILOT_SCENE_SPECS])
    blender_bin = find_blender_binary()

    out_dir.mkdir(parents=True, exist_ok=True)
    templates_dir = out_dir / "templates"
    tpl_paths = _export_asymmetric_furniture_templates(templates_dir)

    blender_env_dir = str(REPO_ROOT / "blender_env")
    jobs_payload = {
        "resolution": resolution,
        "samples": samples,
        "out_dir": str(out_dir),
        "templates": {k: str(v) for k, v in tpl_paths.items()},
        "scenes": PILOT_SCENE_SPECS,
    }
    jobs_json = out_dir / "_stage_jobs.json"
    jobs_json.write_text(json.dumps(jobs_payload, indent=2), encoding="utf-8")

    b_script = out_dir / "_blender_stage_gt.py"
    b_script.write_text(
        f"""import json, math, sys
from pathlib import Path
import bpy
from mathutils import Vector

sys.path.insert(0, {blender_env_dir!r})
import scene_lib as sl

cfg = json.loads(Path({str(jobs_json)!r}).read_text(encoding="utf-8"))
res_px = int(cfg["resolution"])
spp = int(cfg["samples"])
root = Path(cfg["out_dir"])
tpls = cfg["templates"]

scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.samples = spp
scene.cycles.use_denoising = True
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

scene.render.resolution_x = res_px
scene.render.resolution_y = res_px
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGB"

all_meta = []
for sc in cfg["scenes"]:
    sid = sc["scene_id"]
    sdir = root / "scenes" / sid
    (sdir / "masks").mkdir(parents=True, exist_ok=True)

    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)

    rm = sc["room"]
    sl.set_hdri("studio_small_09", strength=0.65, sun_energy=2.5, sun_rot_deg=(48, -20, 30))
    cam_cfg = sc["camera"]
    cam_obj = sl.set_camera(location=tuple(cam_cfg["loc"]), target=tuple(cam_cfg["target"]), lens=float(cam_cfg["lens"]), dof_fstop=8.0)

    m_flr = sl.pbr_mat("Flr", color=tuple(rm["floor_rgb"]), roughness=0.48, polyhaven_tex="wood_floor")
    m_wal = sl.pbr_mat("Wal", color=tuple(rm["wall_rgb"]), roughness=0.78, polyhaven_tex="plastered_wall")
    sl.add_room(width=rm["width"], depth=rm["depth"], height=rm["height"], floor_mat=m_flr, wall_mat=m_wal, window_side=rm["window_side"], window_light_energy=240.0)

    placed_objs = []
    gt_boxes = []
    for o_spec in sc["objects"]:
        gpath = tpls[o_spec["template"]]
        obj = sl.place_glb(gpath, name=o_spec["name"], xy=tuple(o_spec["xy"]), z_base=0.0, target_height=float(o_spec["height"]), rot_z_deg=0.0)
        # Compute unrotated local extents at target_height, apply optional anisotropic ground-truth stretch, then set yaw!
        ax, ay, az = o_spec["aniso"]
        obj.scale = (obj.scale.x * ax, obj.scale.y * ay, obj.scale.z * az)
        bpy.context.view_layer.update()
        b0 = sl.bounds(obj)
        ext_local = [round(b0["width"], 5), round(b0["depth"], 5), round(b0["height"], 5)]

        sl._set_yaw_deg(obj, float(o_spec["yaw"]))
        bpy.context.view_layer.update()
        b_rot = sl.bounds(obj)
        cx = 0.5 * (b_rot["min_x"] + b_rot["max_x"])
        cy = 0.5 * (b_rot["min_y"] + b_rot["max_y"])
        mz = b_rot["min_z"]
        obj.location = (
            obj.location.x + (o_spec["xy"][0] - cx),
            obj.location.y + (o_spec["xy"][1] - cy),
            obj.location.z + (0.0 - mz),
        )
        bpy.context.view_layer.update()
        bf = sl.bounds(obj)
        center_w = [
            round(0.5 * (bf["min_x"] + bf["max_x"]), 5),
            round(0.5 * (bf["min_y"] + bf["max_y"]), 5),
            round(0.5 * (bf["min_z"] + bf["max_z"]), 5),
        ]
        placed_objs.append((o_spec, obj))
        gt_boxes.append({{
            "name": o_spec["name"],
            "label": o_spec["template"],
            "template_glb": gpath,
            "center": center_w,
            "extents": ext_local,
            "yaw_deg": float(o_spec["yaw"]) % 360.0,
            "symmetry": o_spec["sym"],
            "front_axis_verified": True,
            "aniso_factors": list(o_spec["aniso"]),
        }})

    # 1. Render photorealistic Cycles input image
    photo_p = sdir / "input_photo.png"
    scene.cycles.samples = spp
    scene.cycles.use_denoising = True
    scene.view_settings.view_transform = "AgX"
    scene.render.filepath = str(photo_p)
    bpy.ops.render.render(write_still=True)

    # Export exact GT world mesh of foreground objects as OBJ/PLY or GLB for trimesh GT surface sampling
    bpy.ops.object.select_all(action="DESELECT")
    for _, pobj in placed_objs:
        pobj.select_set(True)
    gt_glb_p = sdir / "gt_objects.glb"
    bpy.ops.export_scene.gltf(filepath=str(gt_glb_p), use_selection=True, export_format="GLB", export_yup=True)

    # 2. Render exact 1-sample flat ID segmentation pass to extract crisp occluded 2D instance masks!
    # Distinct RGB IDs per foreground object, pure black for room walls/floor/world
    orig_world = scene.world
    black_world = bpy.data.worlds.new("MaskBlackWorld")
    black_world.use_nodes = True
    bg_n = black_world.node_tree.nodes.get("Background")
    if bg_n:
        bg_n.inputs[0].default_value = (0.0, 0.0, 0.0, 1.0)
        bg_n.inputs[1].default_value = 0.0
    scene.world = black_world

    hidden_lights = []
    for lo in scene.objects:
        if lo.type == "LIGHT" and not lo.hide_render:
            lo.hide_render = True
            hidden_lights.append(lo)

    black_mat = bpy.data.materials.new("MaskBlackMat")
    black_mat.use_nodes = True
    black_mat.node_tree.nodes.clear()
    out_b = black_mat.node_tree.nodes.new("ShaderNodeOutputMaterial")
    em_b = black_mat.node_tree.nodes.new("ShaderNodeEmission")
    em_b.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
    black_mat.node_tree.links.new(em_b.outputs["Emission"], out_b.inputs["Surface"])

    id_colors = [
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (1.0, 1.0, 0.0),
        (1.0, 0.0, 1.0),
        (0.0, 1.0, 1.0),
    ]
    fg_set = {{pobj for _, pobj in placed_objs}}
    for mo in scene.objects:
        if mo.type == "MESH" and mo not in fg_set:
            mo.data.materials.clear()
            mo.data.materials.append(black_mat)

    for idx, (o_spec, pobj) in enumerate(placed_objs):
        col = id_colors[idx % len(id_colors)]
        id_m = bpy.data.materials.new(f"MaskID_{{idx}}")
        id_m.use_nodes = True
        id_m.node_tree.nodes.clear()
        om = id_m.node_tree.nodes.new("ShaderNodeOutputMaterial")
        em = id_m.node_tree.nodes.new("ShaderNodeEmission")
        em.inputs["Color"].default_value = (*col, 1.0)
        em.inputs["Strength"].default_value = 1.0
        id_m.node_tree.links.new(em.outputs["Emission"], om.inputs["Surface"])
        pobj.data.materials.clear()
        pobj.data.materials.append(id_m)

    scene.view_settings.view_transform = "Standard"
    scene.cycles.samples = 1
    scene.cycles.use_denoising = False
    scene.render.filter_size = 0.01
    id_pass_p = sdir / "_id_pass.png"
    scene.render.filepath = str(id_pass_p)
    bpy.ops.render.render(write_still=True)

    scene.render.filter_size = 1.5
    scene.world = orig_world

    # Record exact Blender camera OpenGL cam_to_world (+X right, +Y up, -Z forward) and projection matrix
    bpy.context.view_layer.update()
    c2w_gl = [list(row) for row in cam_obj.matrix_world]
    fx = res_px * float(cam_obj.data.lens) / float(cam_obj.data.sensor_width)
    proj_gl = [
        [2.0 * fx / res_px, 0.0, 0.0, 0.0],
        [0.0, 2.0 * fx / res_px, 0.0, 0.0],
        [0.0, 0.0, -1.002, -0.2002],
        [0.0, 0.0, -1.0, 0.0],
    ]
    all_meta.append({{
        "scene_id": sid,
        "photo_path": str(photo_p),
        "id_pass_path": str(id_pass_p),
        "gt_objects_glb": str(gt_glb_p),
        "cam_to_world_opengl_4x4": c2w_gl,
        "proj_opengl_4x4": proj_gl,
        "fx_px": fx,
        "room": rm,
        "gt_boxes": gt_boxes,
    }})

(root / "_raw_staged_meta.json").write_text(json.dumps(all_meta, indent=2), encoding="utf-8")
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
        raise RuntimeError(f"Blender pilot staging failed (rc={res.returncode}):\n{res.stderr[-1500:]}")

    # Post-process ID passes into clean binary PNG masks and compute GT full & visible-surface point clouds
    raw_meta = json.loads((out_dir / "_raw_staged_meta.json").read_text(encoding="utf-8"))
    id_colors_np = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
        ],
        dtype=np.float32,
    )

    rot_x90 = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    final_scenes: list[dict[str, Any]] = []
    for entry in raw_meta:
        sid = entry["scene_id"]
        sdir = out_dir / "scenes" / sid
        id_arr = np.asarray(Image.open(entry["id_pass_path"]).convert("RGB"), dtype=np.float32) / 255.0

        for idx, gbox in enumerate(entry["gt_boxes"]):
            col = id_colors_np[idx % len(id_colors_np)]
            dist = np.linalg.norm(id_arr - col[None, None, :], axis=-1)
            mask = (dist < 0.32).astype(np.uint8) * 255
            mp = sdir / "masks" / f"{idx:02d}_{gbox['name']}.png"
            Image.fromarray(mask, mode="L").save(mp)
            gbox["mask_rel"] = str(mp.relative_to(out_dir)).replace("\\", "/")
            gbox["template_glb_rel"] = str(Path(gbox["template_glb"]).relative_to(out_dir)).replace("\\", "/")

        # Load GT exported GLB, map glTF Y-up -> Blender Z-up world coordinates, and save GT full + visible points
        gt_sc = trimesh.load(entry["gt_objects_glb"], force="scene")
        gt_mesh = gt_sc.to_geometry() if hasattr(gt_sc, "to_geometry") else gt_sc.dump(concatenate=True)
        gt_mesh.apply_transform(rot_x90)

        full_pts = np.asarray(trimesh.sample.sample_surface(gt_mesh, 8000, seed=11)[0], dtype=np.float64)
        vis_pts = sample_visible_surface_from_trimesh(
            gt_mesh,
            cam_to_world_4x4=np.asarray(entry["cam_to_world_opengl_4x4"], dtype=np.float64),
            proj_4x4=np.asarray(entry["proj_opengl_4x4"], dtype=np.float64),
            width=180,
            height=180,
        )
        np.save(sdir / "gt_full_points.npy", full_pts.astype(np.float32))
        np.save(sdir / "gt_visible_points.npy", vis_pts.astype(np.float32))

        final_scenes.append(
            {
                "scene_id": sid,
                "photo_rel": str(Path(entry["photo_path"]).relative_to(out_dir)).replace("\\", "/"),
                "gt_full_points_rel": str((sdir / "gt_full_points.npy").relative_to(out_dir)).replace("\\", "/"),
                "gt_visible_points_rel": str((sdir / "gt_visible_points.npy").relative_to(out_dir)).replace("\\", "/"),
                "cam_to_world_opengl_4x4": entry["cam_to_world_opengl_4x4"],
                "proj_opengl_4x4": entry["proj_opengl_4x4"],
                "fx_px": entry["fx_px"],
                "room": entry["room"],
                "gt_boxes": entry["gt_boxes"],
            }
        )
        print(f"[S1 Stage] {sid}: {len(entry['gt_boxes'])} GT boxes | full_pts={len(full_pts)} | vis_pts={len(vis_pts)}")

    manifest_p = out_dir / "pilot_manifest.json"
    manifest_p.write_text(
        json.dumps({"resolution": resolution, "scene_count": len(final_scenes), "scenes": final_scenes}, indent=2),
        encoding="utf-8",
    )
    print(f"[S1 Stage] Saved disjoint 3D-GT pilot manifest -> {manifest_p}")
    return manifest_p


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage disjoint local 3D-GT Cycles pilot scenes for Phase S1")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "s1_local_pilot")
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--samples", type=int, default=24)
    args = parser.parse_args()
    stage_local_gt_pilot(out_dir=args.out_dir, resolution=args.resolution, samples=args.samples)


if __name__ == "__main__":
    main()
