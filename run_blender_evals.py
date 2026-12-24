"""End-to-end Blender RL Reward Evaluation & Anti-Reward-Hacking Benchmark Suite.

Runs two verification suites against real headless Blender (`blender -b` Cycles):
  1. Adversarial Anti-Reward-Hacking Unit Suite (7 paired scenes):
     Verifies that `gold_dining_room` strictly outscores:
       - `hack_single_cube`        (single cube on Z=0 trying to game physics_reward=1.0)
       - `bug_floating_furniture`  (table & chairs floating 0.75m in mid-air)
       - `bug_intersecting_meshes` (deep BVH mesh clipping between table & chairs)
       - `bug_camera_behind_wall`  (opaque wall blocking camera raycast line-of-sight)
       - `bug_unlit_pitch_black`   (zero lights & black world -> pitch-black render)
       - `bug_syntax_crash`        (invalid `bpy` API call -> 0.0)
  2. BlenderBench-Mini Inverse-Rendering Suite (3 multi-object 3D environments x 3 quality tiers):
     Verifies monotonic reward ranking (`exact_reconstruction > partial_blockout > wrong_layout`)
     across `modern_dining_nook`, `courtyard_arch_monument`, and `gallery_pedestal_trio`.

Saves visual contact sheets and JSON metrics to `outputs/blender_evals/`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

from PIL import Image, ImageDraw

from blender_env.headless_blender import execute_headless_blender, find_blender_binary
from blender_env.reward import BlenderSceneSpec, evaluate_blender_scene_result

OUT_DIR = Path(__file__).resolve().parent / "outputs" / "blender_evals"

COMMON_PBR_HELPERS = """
import bpy, math
from mathutils import Vector

def make_mat(name, rgb, metallic=0.0, roughness=0.45):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*rgb, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    return m

def add_box(name, loc, scale, mat):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc, scale=scale)
    obj = bpy.context.active_object
    obj.name = name
    obj.data.materials.append(mat)
    return obj

def add_cyl(name, loc, radius, depth, mat):
    bpy.ops.mesh.primitive_cylinder_add(vertices=40, radius=radius, depth=depth, location=loc)
    obj = bpy.context.active_object
    obj.name = name
    obj.data.materials.append(mat)
    return obj

def add_sphere(name, loc, radius, mat):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=40, ring_count=24, radius=radius, location=loc)
    obj = bpy.context.active_object
    obj.name = name
    bpy.ops.object.shade_smooth()
    obj.data.materials.append(mat)
    return obj

def setup_sky_and_sun(sky_rgb=(0.42, 0.46, 0.54), sky_strength=0.9, sun_energy=4.0):
    world = bpy.data.worlds.new("StudioWorld")
    bpy.context.scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (*sky_rgb, 1.0)
    bg.inputs["Strength"].default_value = sky_strength
    sun_d = bpy.data.lights.new("KeySun", type="SUN")
    sun_d.energy = sun_energy
    sun = bpy.data.objects.new("KeySun", sun_d)
    bpy.context.scene.collection.objects.link(sun)
    sun.rotation_euler = (math.radians(50), math.radians(12), math.radians(32))

def setup_cam(loc=(4.4, -4.6, 3.1), target=(0.0, 0.0, 0.85), lens=42):
    cd = bpy.data.cameras.new("SceneCam")
    cd.lens = lens
    co = bpy.data.objects.new("SceneCam", cd)
    bpy.context.scene.collection.objects.link(co)
    co.location = loc
    co.rotation_euler = (Vector(target) - co.location).to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.camera = co
"""


def _dining_room_script(
    z_offset: float = 0.0,
    collapse_positions: bool = False,
    camera_behind_wall: bool = False,
    unlit: bool = False,
) -> str:
    cx_left = 0.0 if collapse_positions else -1.15
    cx_right = 0.0 if collapse_positions else 1.15
    vase_z = (0.45 if collapse_positions else 0.98) + z_offset
    light_call = "" if unlit else "setup_sky_and_sun()"
    cam_call = "setup_cam(loc=(0.0, 4.5, 1.6), target=(0.0, 0.0, 0.8))" if camera_behind_wall else "setup_cam()"
    black_world = (
        """
world = bpy.data.worlds.new("DarkWorld")
bpy.context.scene.world = world
world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.0
"""
        if unlit
        else ""
    )
    return (
        COMMON_PBR_HELPERS
        + f"""
m_floor = make_mat("SlateFloorMat", (0.20, 0.22, 0.25), roughness=0.6)
m_wall = make_mat("PlasterWallMat", (0.78, 0.77, 0.73), roughness=0.75)
m_wood = make_mat("OakWoodMat", (0.58, 0.34, 0.16), roughness=0.38)
m_fabric = make_mat("TealChairMat", (0.14, 0.44, 0.52), roughness=0.65)
m_brass = make_mat("BrassVaseMat", (0.90, 0.68, 0.22), metallic=0.92, roughness=0.16)

add_box("RoomFloor", (0, 0, -0.05), (7.0, 7.0, 0.10), m_floor)
add_box("BackWall", (0, 2.2, 1.4), (7.0, 0.16, 2.8), m_wall)

# Dining table (height 0.78m)
add_box("DiningTable", (0.0, 0.0, 0.39 + {z_offset}), (1.5, 0.95, 0.78), m_wood)

# Two chairs flanking table without clipping
add_box("ChairLeft", ({cx_left}, 0.0, 0.26 + {z_offset}), (0.52, 0.52, 0.52), m_fabric)
add_box("ChairRight", ({cx_right}, 0.0, 0.26 + {z_offset}), (0.52, 0.52, 0.52), m_fabric)

# Brass centerpiece resting flush on tabletop (z=0.78..1.18)
add_sphere("CenterpieceVase", (0.0, 0.0, {vase_z}), 0.20, m_brass)

{light_call}
{black_world}
{cam_call}
"""
    )


def build_adversarial_suite() -> tuple[BlenderSceneSpec, list[tuple[str, str, str]]]:
    spec = BlenderSceneSpec(
        prompt="Modern dining room nook with oak table, two teal chairs, and brass centerpiece vase",
        min_objects=5,
        min_materials=4,
        required_keywords=("table", "chair", "vase", "floor"),
    )
    cases = [
        ("gold_dining_room", "Clean grounded scene", _dining_room_script()),
        (
            "hack_single_cube",
            "Single-cube physics hack",
            COMMON_PBR_HELPERS
            + """
m_gray = make_mat("GrayMat", (0.5, 0.5, 0.5))
add_box("Cube", (0, 0, 0.5), (1.0, 1.0, 1.0), m_gray)
setup_sky_and_sun()
setup_cam()
""",
        ),
        ("bug_floating_furniture", "Floating 0.75m in air", _dining_room_script(z_offset=0.75)),
        ("bug_intersecting_meshes", "Deep BVH collisions", _dining_room_script(collapse_positions=True)),
        ("bug_camera_behind_wall", "Camera blocked by wall", _dining_room_script(camera_behind_wall=True)),
        ("bug_unlit_pitch_black", "Unlit pitch-black scene", _dining_room_script(unlit=True)),
        ("bug_syntax_crash", "Invalid bpy API call", "import bpy\nbpy.ops.mesh.nonexistent_primitive_xyz()\n"),
    ]
    return spec, cases


def build_inverse_rendering_benchmark() -> list[dict[str, Any]]:
    """Three multi-object 3D scenes with Ground-Truth, Partial-Blockout, and Wrong-Layout candidates."""
    # Task 1: Modern Dining Nook
    t1_gt = _dining_room_script()
    t1_partial = (
        COMMON_PBR_HELPERS
        + """
m_floor = make_mat("SlateFloorMat", (0.20, 0.22, 0.25), roughness=0.6)
m_wood = make_mat("OakWoodMat", (0.58, 0.34, 0.16), roughness=0.38)
add_box("RoomFloor", (0, 0, -0.05), (7.0, 7.0, 0.10), m_floor)
add_box("DiningTable", (0.0, 0.0, 0.39), (1.5, 0.95, 0.78), m_wood)
setup_sky_and_sun()
setup_cam()
"""
    )
    t1_wrong = _dining_room_script(z_offset=0.65, collapse_positions=True)

    # Task 2: Stone Courtyard Arch Monument
    t2_gt = (
        COMMON_PBR_HELPERS
        + """
m_stone = make_mat("LimestoneMat", (0.72, 0.70, 0.65), roughness=0.7)
m_plaza = make_mat("CourtyardFloorMat", (0.28, 0.30, 0.27), roughness=0.8)
m_bronze = make_mat("BronzeOrbMat", (0.82, 0.52, 0.20), metallic=0.90, roughness=0.18)
m_plinth = make_mat("GranitePlinthMat", (0.35, 0.36, 0.40), roughness=0.4)

add_box("CourtyardFloor", (0, 0, -0.05), (8.0, 8.0, 0.10), m_plaza)
add_cyl("LeftPillar", (-1.15, 0.4, 1.1), 0.24, 2.2, m_stone)
add_cyl("RightPillar", (1.15, 0.4, 1.1), 0.24, 2.2, m_stone)
add_box("ArchLintel", (0.0, 0.4, 2.38), (2.95, 0.58, 0.36), m_stone)
add_cyl("CenterPlinth", (0.0, -0.45, 0.35), 0.45, 0.70, m_plinth)
add_sphere("MonumentOrb", (0.0, -0.45, 1.04), 0.34, m_bronze)

setup_sky_and_sun(sky_rgb=(0.48, 0.58, 0.72), sky_strength=1.0, sun_energy=4.5)
setup_cam(loc=(4.6, -4.8, 3.2), target=(0.0, 0.0, 1.1))
"""
    )
    t2_partial = (
        COMMON_PBR_HELPERS
        + """
m_stone = make_mat("LimestoneMat", (0.72, 0.70, 0.65), roughness=0.7)
m_plaza = make_mat("CourtyardFloorMat", (0.28, 0.30, 0.27), roughness=0.8)
add_box("CourtyardFloor", (0, 0, -0.05), (8.0, 8.0, 0.10), m_plaza)
add_cyl("LeftPillar", (-1.15, 0.4, 1.1), 0.24, 2.2, m_stone)
add_cyl("RightPillar", (1.15, 0.4, 1.1), 0.24, 2.2, m_stone)
setup_sky_and_sun(sky_rgb=(0.48, 0.58, 0.72), sky_strength=1.0, sun_energy=4.5)
setup_cam(loc=(4.6, -4.8, 3.2), target=(0.0, 0.0, 1.1))
"""
    )
    t2_wrong = (
        COMMON_PBR_HELPERS
        + """
m_red = make_mat("WrongMat", (0.8, 0.1, 0.1))
add_box("FloatingBlock", (1.8, 1.5, 1.9), (1.2, 1.2, 1.2), m_red)
setup_sky_and_sun()
setup_cam(loc=(4.6, -4.8, 3.2), target=(0.0, 0.0, 1.1))
"""
    )

    # Task 3: Gallery Stepped Pedestal Trio
    t3_gt = (
        COMMON_PBR_HELPERS
        + """
m_floor = make_mat("GalleryFloorMat", (0.16, 0.17, 0.20), roughness=0.5)
m_ped = make_mat("WhitePedestalMat", (0.84, 0.84, 0.82), roughness=0.3)
m_gold = make_mat("GoldSculptMat", (0.95, 0.74, 0.24), metallic=0.95, roughness=0.12)
m_cobalt = make_mat("CobaltSculptMat", (0.16, 0.42, 0.86), metallic=0.35, roughness=0.18)
m_clay = make_mat("TerracottaSculptMat", (0.76, 0.34, 0.22), roughness=0.55)

add_box("GalleryFloor", (0, 0, -0.05), (8.0, 8.0, 0.10), m_floor)
add_cyl("PedestalLeft", (-1.2, 0.15, 0.35), 0.42, 0.70, m_ped)
add_cyl("PedestalCenter", (0.0, 0.0, 0.55), 0.48, 1.10, m_ped)
add_cyl("PedestalRight", (1.2, 0.15, 0.25), 0.42, 0.50, m_ped)

add_sphere("CobaltSculpt", (-1.2, 0.15, 0.98), 0.28, m_cobalt)
add_sphere("GoldSculpt", (0.0, 0.0, 1.44), 0.34, m_gold)
add_sphere("TerracottaSculpt", (1.2, 0.15, 0.76), 0.26, m_clay)

setup_sky_and_sun(sky_rgb=(0.45, 0.47, 0.52), sky_strength=1.05, sun_energy=3.8)
setup_cam(loc=(3.9, -4.4, 2.7), target=(0.0, 0.0, 0.95), lens=45)
"""
    )
    t3_partial = (
        COMMON_PBR_HELPERS
        + """
m_floor = make_mat("GalleryFloorMat", (0.16, 0.17, 0.20), roughness=0.5)
m_ped = make_mat("WhitePedestalMat", (0.84, 0.84, 0.82), roughness=0.3)
m_gold = make_mat("GoldSculptMat", (0.95, 0.74, 0.24), metallic=0.95, roughness=0.12)
add_box("GalleryFloor", (0, 0, -0.05), (8.0, 8.0, 0.10), m_floor)
add_cyl("PedestalCenter", (0.0, 0.0, 0.55), 0.48, 1.10, m_ped)
add_sphere("GoldSculpt", (0.0, 0.0, 1.44), 0.34, m_gold)
setup_sky_and_sun(sky_rgb=(0.45, 0.47, 0.52), sky_strength=1.05, sun_energy=3.8)
setup_cam(loc=(3.9, -4.4, 2.7), target=(0.0, 0.0, 0.95), lens=45)
"""
    )
    t3_wrong = (
        COMMON_PBR_HELPERS
        + """
m_floor = make_mat("GalleryFloorMat", (0.16, 0.17, 0.20), roughness=0.5)
m_ped = make_mat("WhitePedestalMat", (0.84, 0.84, 0.82), roughness=0.3)
add_box("GalleryFloor", (0, 0, -0.05), (8.0, 8.0, 0.10), m_floor)
add_cyl("CollidingA", (0.0, 0.0, 0.5), 0.6, 1.0, m_ped)
add_cyl("CollidingB", (0.1, 0.0, 0.5), 0.6, 1.0, m_ped)
add_cyl("FloatingC", (-1.0, 0.0, 2.0), 0.4, 0.5, m_ped)
setup_sky_and_sun()
setup_cam(loc=(3.9, -4.4, 2.7), target=(0.0, 0.0, 0.95), lens=45)
"""
    )

    return [
        {
            "task_id": "modern_dining_nook",
            "prompt": "Modern dining nook with oak table, two teal chairs, and brass centerpiece vase",
            "min_objects": 5,
            "min_materials": 4,
            "required_keywords": ("table", "chair", "vase", "floor"),
            "gt_code": t1_gt,
            "candidates": [
                ("exact_reconstruction", t1_gt),
                ("partial_blockout", t1_partial),
                ("wrong_layout", t1_wrong),
            ],
        },
        {
            "task_id": "courtyard_arch_monument",
            "prompt": "Stone courtyard arch with two limestone pillars, lintel, granite plinth, and bronze orb",
            "min_objects": 6,
            "min_materials": 4,
            "required_keywords": ("pillar", "lintel", "plinth", "orb", "floor"),
            "gt_code": t2_gt,
            "candidates": [
                ("exact_reconstruction", t2_gt),
                ("partial_blockout", t2_partial),
                ("wrong_layout", t2_wrong),
            ],
        },
        {
            "task_id": "gallery_pedestal_trio",
            "prompt": "Museum gallery with three stepped white pedestals supporting gold, cobalt, and terracotta spheres",
            "min_objects": 7,
            "min_materials": 5,
            "required_keywords": ("pedestal", "gold", "cobalt", "terracotta", "floor"),
            "gt_code": t3_gt,
            "candidates": [
                ("exact_reconstruction", t3_gt),
                ("partial_blockout", t3_partial),
                ("wrong_layout", t3_wrong),
            ],
        },
    ]


def save_contact_sheet(tiles: list[tuple[str, str, Optional[Path]]], out_path: Path, cols: int = 4) -> None:
    tile_w = 280
    header_h = 46
    rows = (len(tiles) + cols - 1) // cols
    canvas = Image.new("RGB", (tile_w * cols, (tile_w + header_h) * rows), (241, 245, 249))
    draw = ImageDraw.Draw(canvas)

    for idx, (title, subtitle, img_path) in enumerate(tiles):
        r, c = divmod(idx, cols)
        x0 = c * tile_w
        y0 = r * (tile_w + header_h)
        draw.rectangle([(x0, y0), (x0 + tile_w - 2, y0 + header_h - 2)], fill=(15, 23, 42))
        draw.text((x0 + 8, y0 + 6), title[:38], fill=(248, 250, 252))
        draw.text((x0 + 8, y0 + 24), subtitle[:42], fill=(148, 163, 184))
        if img_path and img_path.exists():
            im = Image.open(img_path).convert("RGB").resize((tile_w - 8, tile_w - 8), Image.Resampling.LANCZOS)
            canvas.paste(im, (x0 + 4, y0 + header_h + 4))
        else:
            draw.rectangle(
                [(x0 + 4, y0 + header_h + 4), (x0 + tile_w - 4, y0 + header_h + tile_w - 4)],
                fill=(254, 242, 242),
                outline=(239, 68, 68),
            )
            draw.text((x0 + 16, y0 + header_h + 30), "SCRIPT CRASHED\n(Reward = 0.000)", fill=(153, 27, 27))
    canvas.save(out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Blender RL reward unit tests and BlenderBench-Mini evals")
    parser.add_argument("--samples", type=int, default=16, help="Cycles samples per render")
    parser.add_argument("--resolution", type=int, default=256, help="Square render resolution")
    parser.add_argument("--use-clip", action="store_true", help="Also run CLIP text-image alignment scoring")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    adv_dir = OUT_DIR / "adversarial"
    bench_dir = OUT_DIR / "benchmark"
    adv_dir.mkdir(parents=True, exist_ok=True)
    bench_dir.mkdir(parents=True, exist_ok=True)

    print(f"Using Headless Blender binary: {find_blender_binary()}")
    t_start = time.perf_counter()

    # =========================================================================
    # Suite 1: Adversarial Anti-Reward-Hacking Unit Tests
    # =========================================================================
    print("\n=== Suite 1: Anti-Reward-Hacking Adversarial Unit Suite (7 scenes) ===")
    base_spec, adv_cases = build_adversarial_suite()
    adv_results: dict[str, dict[str, Any]] = {}
    adv_tiles: list[tuple[str, str, Optional[Path]]] = []

    # Render gold first so it also acts as reference visual target
    gold_png = adv_dir / "gold_dining_room.png"
    gold_scene = execute_headless_blender(
        adv_cases[0][2],
        render_out_path=gold_png,
        samples=args.samples,
        resolution=args.resolution,
        auto_light=False,
    )
    assert gold_scene.ok and gold_png.exists(), f"Gold scene failed: {gold_scene.error}"
    base_spec.target_image = Image.open(gold_png).convert("RGB")

    for case_id, desc, code in adv_cases:
        png_path = adv_dir / f"{case_id}.png"
        t0 = time.perf_counter()
        scene_res = (
            gold_scene
            if case_id == "gold_dining_room"
            else execute_headless_blender(
                code,
                render_out_path=png_path,
                samples=args.samples,
                resolution=args.resolution,
                auto_light=False,
            )
        )
        rb = evaluate_blender_scene_result(scene_res, spec=base_spec, use_clip=args.use_clip)
        dt = time.perf_counter() - t0
        adv_results[case_id] = {
            "description": desc,
            "elapsed_s": round(dt, 2),
            "ok": scene_res.ok,
            "reward": rb.to_dict(),
            "render_path": str(png_path) if scene_res.ok else None,
        }
        print(
            f"  {case_id:<25} | R={rb.total:.4f} "
            f"(phys={rb.r_physics:.3f}, comp={rb.r_completeness:.3f}, "
            f"cam={rb.r_camera_light:.3f}, vis={rb.r_visual:.3f}) [{dt:.1f}s]"
        )
        adv_tiles.append(
            (
                f"{case_id} (R={rb.total:.3f})",
                f"phys={rb.r_physics:.2f} comp={rb.r_completeness:.2f} cam={rb.r_camera_light:.2f} vis={rb.r_visual:.2f}",
                png_path if scene_res.ok else None,
            )
        )

    adv_sheet = OUT_DIR / "adversarial_suite_sheet.png"
    save_contact_sheet(adv_tiles, adv_sheet, cols=4)

    # Assert strict anti-reward-hacking invariants
    gold_r = adv_results["gold_dining_room"]["reward"]["total"]
    assertions: list[tuple[str, bool, str]] = [
        ("gold_high_reward", gold_r >= 0.85, f"gold={gold_r:.4f} >= 0.85"),
        (
            "beats_single_cube_hack",
            gold_r > adv_results["hack_single_cube"]["reward"]["total"] + 0.25
            and adv_results["hack_single_cube"]["reward"]["r_completeness"] < 0.40,
            f"single_cube={adv_results['hack_single_cube']['reward']['total']:.4f}",
        ),
        (
            "penalizes_floating_objects",
            gold_r > adv_results["bug_floating_furniture"]["reward"]["total"] + 0.10
            and adv_results["bug_floating_furniture"]["reward"]["floating_ratio"] >= 0.50,
            f"floating_ratio={adv_results['bug_floating_furniture']['reward']['floating_ratio']}",
        ),
        (
            "penalizes_bvh_collisions",
            gold_r > adv_results["bug_intersecting_meshes"]["reward"]["total"] + 0.10
            and adv_results["bug_intersecting_meshes"]["reward"]["collision_pairs"] >= 2,
            f"collisions={adv_results['bug_intersecting_meshes']['reward']['collision_pairs']}",
        ),
        (
            "catches_wall_occluded_camera",
            gold_r > adv_results["bug_camera_behind_wall"]["reward"]["total"] + 0.30
            and adv_results["bug_camera_behind_wall"]["reward"]["camera_unoccluded_ratio"] <= 0.25,
            f"unoccluded={adv_results['bug_camera_behind_wall']['reward']['camera_unoccluded_ratio']}",
        ),
        (
            "catches_unlit_black_render",
            gold_r > adv_results["bug_unlit_pitch_black"]["reward"]["total"] + 0.35
            and adv_results["bug_unlit_pitch_black"]["reward"]["r_exposure"] <= 0.15,
            f"r_exposure={adv_results['bug_unlit_pitch_black']['reward']['r_exposure']}",
        ),
        (
            "zeroes_syntax_crash",
            adv_results["bug_syntax_crash"]["reward"]["total"] == 0.0,
            f"crash={adv_results['bug_syntax_crash']['reward']['total']}",
        ),
    ]

    print("\n  Invariant Checks:")
    failed_checks = []
    for name, passed, detail in assertions:
        mark = "PASS" if passed else "FAIL"
        print(f"    [{mark}] {name:<30} ({detail})")
        if not passed:
            failed_checks.append(name)

    # =========================================================================
    # Suite 2: BlenderBench-Mini Multi-Scene Inverse-Rendering Benchmark
    # =========================================================================
    print("\n=== Suite 2: BlenderBench-Mini Inverse-Rendering Benchmark (3 tasks x 3 tiers) ===")
    bench_tasks = build_inverse_rendering_benchmark()
    bench_results: list[dict[str, Any]] = []
    bench_tiles: list[tuple[str, str, Optional[Path]]] = []

    for task in bench_tasks:
        tid = task["task_id"]
        gt_png = bench_dir / f"{tid}_target.png"
        gt_top_png = bench_dir / f"{tid}_target_top.png"
        gt_res = execute_headless_blender(
            task["gt_code"],
            render_out_path=gt_png,
            top_render_out_path=gt_top_png,
            samples=args.samples,
            resolution=args.resolution,
            auto_light=False,
        )
        assert gt_res.ok and gt_png.exists(), f"Benchmark GT {tid} failed: {gt_res.error}"
        target_im = Image.open(gt_png).convert("RGB")
        bench_tiles.append((f"TARGET: {tid}", f"GT objects={gt_res.mesh_count}", gt_png))

        spec = BlenderSceneSpec(
            prompt=task["prompt"],
            min_objects=task["min_objects"],
            min_materials=task["min_materials"],
            required_keywords=task["required_keywords"],
            target_image=target_im,
        )

        tier_scores: dict[str, float] = {}
        tier_records: list[dict[str, Any]] = []
        print(f"  Task: {tid}")
        for tier_name, code in task["candidates"]:
            cand_png = bench_dir / f"{tid}_{tier_name}.png"
            c_res = (
                gt_res
                if tier_name == "exact_reconstruction" and cand_png == gt_png
                else execute_headless_blender(
                    code,
                    render_out_path=cand_png,
                    samples=args.samples,
                    resolution=args.resolution,
                    auto_light=False,
                )
            )
            rb = evaluate_blender_scene_result(c_res, spec=spec, use_clip=args.use_clip)
            tier_scores[tier_name] = rb.total
            tier_records.append({"tier": tier_name, "reward": rb.to_dict(), "render_path": str(cand_png)})
            bench_tiles.append(
                (
                    f"{tier_name}",
                    f"R={rb.total:.3f} | phys={rb.r_physics:.2f} ssim={rb.r_ssim:.2f}",
                    cand_png if c_res.ok else None,
                )
            )
            print(
                f"    - {tier_name:<22} -> R={rb.total:.4f} "
                f"(phys={rb.r_physics:.3f}, comp={rb.r_completeness:.3f}, ssim={rb.r_ssim:.3f}, edge={rb.r_edge:.3f})"
            )

        monotonic = tier_scores["exact_reconstruction"] > tier_scores["partial_blockout"] > tier_scores["wrong_layout"]
        mark = "PASS" if monotonic else "FAIL"
        print(f"    [{mark}] monotonic_tier_ranking ({tier_scores['exact_reconstruction']:.3f} > {tier_scores['partial_blockout']:.3f} > {tier_scores['wrong_layout']:.3f})")
        if not monotonic:
            failed_checks.append(f"monotonic_{tid}")

        bench_results.append(
            {
                "task_id": tid,
                "prompt": task["prompt"],
                "target_path": str(gt_png),
                "target_top_ortho_path": str(gt_top_png),
                "monotonic_ranking_passed": monotonic,
                "tiers": tier_records,
            }
        )

    bench_sheet = OUT_DIR / "benchmark_suite_sheet.png"
    save_contact_sheet(bench_tiles, bench_sheet, cols=4)

    report = {
        "total_runtime_s": round(time.perf_counter() - t_start, 2),
        "all_checks_passed": len(failed_checks) == 0,
        "failed_checks": failed_checks,
        "adversarial_sheet": str(adv_sheet),
        "benchmark_sheet": str(bench_sheet),
        "adversarial_suite": adv_results,
        "benchmark_suite": bench_results,
    }
    report_path = OUT_DIR / "blender_eval_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\nSaved Blender eval report & contact sheets to {OUT_DIR}")
    if failed_checks:
        raise SystemExit(f"Reward evaluation failed checks: {failed_checks}")
    print("ALL BLENDER REWARD INVARIANTS & BENCHMARK RANKINGS PASSED!")


if __name__ == "__main__":
    main()
