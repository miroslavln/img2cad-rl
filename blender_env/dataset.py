"""Blender (`bpy`) GRPO RL dataset builder:
  1. Procedural PBR multi-object indoor & outdoor 3D environments (guaranteed grounded, zero-collision, lit & framed).
  2. Live Hugging Face streaming from `FreedomIntelligence/BlendNet` (~12,000 open `(instruction, bpy_script)` pairs),
     compiled and rendered on-the-fly with `execute_headless_blender` into `(target_image, prompt, scene_spec)` rows.
"""

from __future__ import annotations

import io
import re
import tempfile
from pathlib import Path
from typing import Any

from datasets import Dataset
from PIL import Image

from .headless_blender import execute_headless_blender

BLENDER_SYSTEM_PROMPT = """You are an expert 3D technical artist writing Blender 4.2 Python (`bpy`) scripts to reconstruct 3D environments and objects from target images and instructions.

Rules:
1. Output ONLY one executable Python block fenced with ```python ... ``` starting with `import bpy, math`.
2. Grounding & collision physics:
   - Z=0 is the ground floor plane (`+Z` points UP). Every object must rest on Z=0 (`z_min == 0`) or flush on top of a supporting surface without deep mesh interpenetration.
3. Materials, Lighting & Camera:
   - Assign named PBR materials (`bpy.data.materials.new(...)`, `use_nodes=True`, `Principled BSDF`) with descriptive object and material names.
   - Include world sky / sun / area lighting (`bpy.data.lights.new(..., type="SUN")`) and a clear unoccluded camera (`bpy.context.scene.camera`) framed on the scene.
4. Never call `bpy.ops.wm.quit_blender()` or `bpy.ops.render.render()` — the evaluation harness renders and checks physics automatically.
5. Keep the script compact (under 35 lines, no comments or prose outside the ```python ... ``` block) and always close the final ``` fence.
"""

_SEED_HELPER = """import bpy, math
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
    o = bpy.context.active_object
    o.name = name
    o.data.materials.append(mat)
    return o

def add_cyl(name, loc, radius, depth, mat):
    bpy.ops.mesh.primitive_cylinder_add(vertices=40, radius=radius, depth=depth, location=loc)
    o = bpy.context.active_object
    o.name = name
    o.data.materials.append(mat)
    return o

def add_sphere(name, loc, radius, mat):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=40, ring_count=24, radius=radius, location=loc)
    o = bpy.context.active_object
    o.name = name
    bpy.ops.object.shade_smooth()
    o.data.materials.append(mat)
    return o

def setup_light_cam(sky=(0.44, 0.48, 0.56), sun_e=4.0, cam_loc=(4.4, -4.6, 3.1), target=(0.0, 0.0, 0.85)):
    w = bpy.data.worlds.new("RLWorld")
    bpy.context.scene.world = w
    w.use_nodes = True
    bg = w.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (*sky, 1.0)
    bg.inputs["Strength"].default_value = 0.95
    sd = bpy.data.lights.new("KeySun", type="SUN")
    sd.energy = sun_e
    so = bpy.data.objects.new("KeySun", sd)
    bpy.context.scene.collection.objects.link(so)
    so.rotation_euler = (math.radians(50), math.radians(14), math.radians(32))
    cd = bpy.data.cameras.new("SceneCam")
    cd.lens = 42
    co = bpy.data.objects.new("SceneCam", cd)
    bpy.context.scene.collection.objects.link(co)
    co.location = cam_loc
    co.rotation_euler = (Vector(target) - co.location).to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.camera = co
"""

PROCEDURAL_BLENDER_SCENES: list[dict[str, Any]] = [
    {
        "scene_id": "seed_dining_nook",
        "instruction": "Create a modern dining nook with a slate floor, plaster back wall, oak dining table, two teal chairs, and a brass centerpiece vase on the table.",
        "keywords": ["floor", "table", "chair", "vase"],
        "script": _SEED_HELPER
        + """
add_box("SlateFloor", (0, 0, -0.05), (7.0, 7.0, 0.10), make_mat("FloorMat", (0.20, 0.22, 0.25), roughness=0.6))
add_box("PlasterWall", (0, 2.2, 1.4), (7.0, 0.16, 2.8), make_mat("WallMat", (0.78, 0.77, 0.73), roughness=0.75))
add_box("OakTable", (0, 0, 0.39), (1.5, 0.95, 0.78), make_mat("OakMat", (0.58, 0.34, 0.16), roughness=0.38))
chair_m = make_mat("TealChairMat", (0.14, 0.44, 0.52), roughness=0.65)
add_box("ChairLeft", (-1.15, 0, 0.26), (0.52, 0.52, 0.52), chair_m)
add_box("ChairRight", (1.15, 0, 0.26), (0.52, 0.52, 0.52), chair_m)
add_sphere("BrassVase", (0, 0, 0.98), 0.20, make_mat("BrassMat", (0.90, 0.68, 0.22), metallic=0.92, roughness=0.16))
setup_light_cam()
""",
    },
    {
        "scene_id": "seed_courtyard_arch",
        "instruction": "Build a stone courtyard monument with two limestone pillars supporting an overhead arch lintel, and a granite plinth holding a metallic bronze orb.",
        "keywords": ["floor", "pillar", "lintel", "plinth", "orb"],
        "script": _SEED_HELPER
        + """
stone = make_mat("LimestoneMat", (0.72, 0.70, 0.65), roughness=0.7)
add_box("CourtyardFloor", (0, 0, -0.05), (8.0, 8.0, 0.10), make_mat("PlazaMat", (0.28, 0.30, 0.27), roughness=0.8))
add_cyl("LeftPillar", (-1.15, 0.4, 1.1), 0.24, 2.2, stone)
add_cyl("RightPillar", (1.15, 0.4, 1.1), 0.24, 2.2, stone)
add_box("ArchLintel", (0.0, 0.4, 2.38), (2.95, 0.58, 0.36), stone)
add_cyl("GranitePlinth", (0.0, -0.45, 0.35), 0.45, 0.70, make_mat("GraniteMat", (0.35, 0.36, 0.40), roughness=0.4))
add_sphere("BronzeOrb", (0.0, -0.45, 1.04), 0.34, make_mat("BronzeMat", (0.82, 0.52, 0.20), metallic=0.90, roughness=0.18))
setup_light_cam(sky=(0.48, 0.58, 0.72), sun_e=4.5, cam_loc=(4.6, -4.8, 3.2), target=(0.0, 0.0, 1.1))
""",
    },
    {
        "scene_id": "seed_gallery_pedestals",
        "instruction": "Create a museum gallery floor with three stepped white cylindrical pedestals supporting cobalt, gold, and terracotta spherical sculptures.",
        "keywords": ["floor", "pedestal", "gold", "cobalt", "terracotta"],
        "script": _SEED_HELPER
        + """
ped = make_mat("WhitePedestalMat", (0.84, 0.84, 0.82), roughness=0.3)
add_box("GalleryFloor", (0, 0, -0.05), (8.0, 8.0, 0.10), make_mat("GalleryFloorMat", (0.16, 0.17, 0.20), roughness=0.5))
add_cyl("PedestalLeft", (-1.2, 0.15, 0.35), 0.42, 0.70, ped)
add_cyl("PedestalCenter", (0.0, 0.0, 0.55), 0.48, 1.10, ped)
add_cyl("PedestalRight", (1.2, 0.15, 0.25), 0.42, 0.50, ped)
add_sphere("CobaltSculpt", (-1.2, 0.15, 0.98), 0.28, make_mat("CobaltMat", (0.16, 0.42, 0.86), metallic=0.35, roughness=0.18))
add_sphere("GoldSculpt", (0.0, 0.0, 1.44), 0.34, make_mat("GoldMat", (0.95, 0.74, 0.24), metallic=0.95, roughness=0.12))
add_sphere("TerracottaSculpt", (1.2, 0.15, 0.76), 0.26, make_mat("TerracottaMat", (0.76, 0.34, 0.22), roughness=0.55))
setup_light_cam(cam_loc=(3.9, -4.4, 2.7), target=(0.0, 0.0, 0.95))
""",
    },
    {
        "scene_id": "seed_living_lounge",
        "instruction": "Design a cozy living room lounge with hardwood floor, sofa seat and backrest, low walnut coffee table, and standing floor lamp beside the sofa.",
        "keywords": ["floor", "sofa", "table", "lamp"],
        "script": _SEED_HELPER
        + """
sofa_m = make_mat("NavySofaMat", (0.15, 0.24, 0.42), roughness=0.72)
wood_m = make_mat("WalnutMat", (0.36, 0.22, 0.12), roughness=0.35)
add_box("HardwoodFloor", (0, 0, -0.05), (7.5, 7.5, 0.10), make_mat("OakFloorMat", (0.48, 0.34, 0.20), roughness=0.48))
add_box("SofaBase", (0.0, 1.15, 0.22), (2.2, 0.85, 0.44), sofa_m)
add_box("SofaBackrest", (0.0, 1.48, 0.68), (2.2, 0.20, 0.48), sofa_m)
add_box("CoffeeTable", (0.0, -0.15, 0.20), (1.3, 0.65, 0.40), wood_m)
add_cyl("LampBase", (1.55, 1.15, 0.04), 0.22, 0.08, make_mat("BrassLampMat", (0.85, 0.68, 0.24), metallic=0.9, roughness=0.2))
add_cyl("LampPole", (1.55, 1.15, 0.83), 0.04, 1.50, make_mat("PoleMat", (0.85, 0.68, 0.24), metallic=0.9, roughness=0.2))
add_cyl("LampShade", (1.55, 1.15, 1.76), 0.28, 0.36, make_mat("CreamShadeMat", (0.94, 0.90, 0.78), roughness=0.6))
setup_light_cam(cam_loc=(4.2, -4.2, 3.0), target=(0.2, 0.5, 0.65))
""",
    },
    {
        "scene_id": "seed_zen_garden",
        "instruction": "Create an outdoor zen garden with moss ground, stepping stone slab, wooden garden bench, stacked stone lantern, and decorative boulder.",
        "keywords": ["ground", "stone", "bench", "lantern"],
        "script": _SEED_HELPER
        + """
stone_m = make_mat("GraniteStoneMat", (0.52, 0.53, 0.50), roughness=0.78)
add_box("MossGround", (0, 0, -0.05), (8.0, 8.0, 0.10), make_mat("MossMat", (0.22, 0.34, 0.18), roughness=0.88))
add_cyl("SteppingStone", (-0.3, -0.7, 0.04), 0.55, 0.08, stone_m)
add_box("WoodenBench", (-0.9, 0.65, 0.24), (1.5, 0.48, 0.48), make_mat("CedarWoodMat", (0.52, 0.30, 0.16), roughness=0.55))
add_cyl("LanternBase", (1.1, 0.55, 0.35), 0.26, 0.70, stone_m)
add_box("LanternBox", (1.1, 0.55, 0.90), (0.38, 0.38, 0.40), make_mat("WarmLanternMat", (0.88, 0.78, 0.55), roughness=0.4))
add_sphere("GardenBoulder", (0.95, -0.75, 0.32), 0.32, stone_m)
setup_light_cam(sky=(0.52, 0.64, 0.76), sun_e=4.2, cam_loc=(4.3, -4.5, 3.1), target=(0.1, 0.0, 0.55))
""",
    },
    {
        "scene_id": "seed_workshop_bench",
        "instruction": "Build a garage workshop corner with concrete floor, back wall, sturdy wooden workbench table, red metal toolbox on the bench, and steel anvil block.",
        "keywords": ["floor", "wall", "workbench", "toolbox"],
        "script": _SEED_HELPER
        + """
add_box("ConcreteFloor", (0, 0, -0.05), (7.0, 7.0, 0.10), make_mat("ConcreteMat", (0.30, 0.31, 0.33), roughness=0.75))
add_box("WorkshopWall", (0, 1.8, 1.4), (7.0, 0.16, 2.8), make_mat("BrickWallMat", (0.48, 0.46, 0.44), roughness=0.8))
add_box("WorkbenchBase", (0.0, 0.95, 0.42), (2.2, 0.85, 0.84), make_mat("MapleBenchMat", (0.64, 0.46, 0.24), roughness=0.45))
add_box("RedToolbox", (-0.55, 0.95, 1.00), (0.62, 0.34, 0.32), make_mat("RedEnamelMat", (0.78, 0.14, 0.14), metallic=0.45, roughness=0.25))
add_box("SteelAnvil", (0.55, 0.95, 0.96), (0.44, 0.28, 0.24), make_mat("SteelMat", (0.38, 0.40, 0.44), metallic=0.88, roughness=0.28))
setup_light_cam(cam_loc=(3.8, -3.9, 2.8), target=(0.0, 0.8, 0.85))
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
) -> dict[str, Any] | None:
    with tempfile.TemporaryDirectory(prefix="bld_ds_") as tmp:
        out_png = Path(tmp) / "target.png"
        res = execute_headless_blender(
            bpy_code,
            render_out_path=out_png,
            samples=samples,
            resolution=image_size,
            auto_light=auto_light,
            timeout_s=45.0,
        )
        if not res.ok or res.mesh_count < 1 or not out_png.exists():
            return None
        png_bytes = out_png.read_bytes()
        img = Image.open(io.BytesIO(png_bytes)).convert("RGB")

    user_text = (
        f"Instruction: {instruction}\n\n"
        "Reconstruct the 3D Blender scene shown in the target image and instruction using Python `bpy`. "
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


def build_grpo_blender_dataset(
    num_hf_samples: int = 16,
    hf_dataset_id: str = "FreedomIntelligence/BlendNet",
    include_procedural: bool = True,
    image_size: int = 256,
    samples: int = 12,
) -> Dataset:
    """Build an Arrow Dataset of `(image, prompt, target_png_bytes, scene_spec)` rows for Blender GRPO training."""
    records: list[dict[str, Any]] = []

    if include_procedural:
        for item in PROCEDURAL_BLENDER_SCENES:
            rec = _compile_blender_record(
                scene_id=item["scene_id"],
                instruction=item["instruction"],
                bpy_code=item["script"],
                keywords=list(item["keywords"]),
                image_size=image_size,
                samples=samples,
                auto_light=False,
            )
            if rec is not None:
                records.append(rec)
        print(f"[Blender Dataset] Rendered {len(records)} procedural multi-object PBR environments.")

    if num_hf_samples > 0:
        print(f"[Blender Dataset] Streaming up to {num_hf_samples} `bpy` tasks from {hf_dataset_id} ...")
        try:
            from datasets import load_dataset

            ds = load_dataset(hf_dataset_id, split="train", streaming=True)
            added = 0
            for idx, row in enumerate(ds):
                if added >= num_hf_samples or idx >= max(num_hf_samples * 5, 60):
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
                f"[Blender Dataset] Warning: Hugging Face streaming skipped ({exc}). "
                f"Using {len(records)} procedural environments."
            )

    if not records:
        raise RuntimeError("No valid Blender training scenes were compiled.")

    return Dataset.from_list(records)
