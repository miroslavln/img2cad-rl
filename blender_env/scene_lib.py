"""High-level Blender 4.2 photorealistic scene construction & CC0 Poly Haven asset library (`scene_lib`).

Features:
  1. Write-through SSD cache (`~/.cache/blender_rl_assets`) for CC0 Poly Haven HDRIs, PBR textures,
     and real sculpted GLTF 3D furniture/prop models (522 models & 878 PBR textures available).
  2. Semantic asset lookup (`sl.place_asset("teal dining chair", ...)`) with optional PBR color tinting
     that preserves normal/roughness/fabric wrinkle maps.
  3. Real architectural rooms (`sl.add_room(...)`) with enclosed walls, ceiling, baseboards, recessed
     window opening + directional window area portal light, beveled architectural arches/pedestals,
     and AgX-ready lighting + camera Depth of Field.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Callable, Optional
import urllib.request

try:
    from .headless_blender import DEFAULT_CACHE_DIR, fetch_polyhaven_hdri
except Exception:
    DEFAULT_CACHE_DIR = Path(
        os.environ.get("BLENDER_ASSET_CACHE", Path.home() / ".cache" / "blender_rl_assets")
    )

    def fetch_polyhaven_hdri(
        asset_id: str = "studio_small_09",
        resolution: str = "1k",
        cache_dir: Path = DEFAULT_CACHE_DIR,
    ) -> Path:
        dest_dir = cache_dir / "hdris" / resolution
        dest_dir.mkdir(parents=True, exist_ok=True)
        out_file = dest_dir / f"{asset_id}_{resolution}.hdr"
        if out_file.exists() and out_file.stat().st_size > 1024:
            return out_file
        req = urllib.request.Request(
            f"https://api.polyhaven.com/files/{asset_id}", headers={"User-Agent": "img2cad-rl/1.0"}
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        hdri_entry = (
            data.get("hdri", {}).get(resolution, {}).get("hdr")
            or data.get("hdri", {}).get(resolution, {}).get("exr")
        )
        if not hdri_entry or "url" not in hdri_entry:
            raise ValueError(f"Poly Haven HDRI '{asset_id}' not available at '{resolution}'.")
        dl_req = urllib.request.Request(hdri_entry["url"], headers={"User-Agent": "img2cad-rl/1.0"})
        with urllib.request.urlopen(dl_req, timeout=60) as dl_resp:
            out_file.write_bytes(dl_resp.read())
        return out_file


# Verified CC0 Poly Haven asset catalogs
POLYHAVEN_HDRIS: tuple[str, ...] = (
    "studio_small_09",
    "brown_photostudio_02",
    "kloofendal_48d_partly_cloudy_puresky",
    "sunflowers_puresky",
    "photo_studio_loft_hall",
)

POLYHAVEN_TEXTURES: tuple[str, ...] = (
    "patterned_slate_tiles",
    "monastery_stone_floor",
    "clay_plaster",
    "plastered_wall",
    "grey_plaster",
    "wood_floor",
    "wood_floor_deck",
    "american_walnut_veneer",
    "dark_wood",
    "concrete_floor_02",
    "granite_tile",
    "granite_wall",
    "marble_01",
    "terracotta_floor_tiles",
    "brick_4",
    "denim_fabric",
    "fabric_pattern_07",
    "fabric_leather_01",
)

POLYHAVEN_MODELS: tuple[str, ...] = (
    # Tables & Desks
    "WoodenTable_01",
    "WoodenTable_02",
    "WoodenTable_03",
    "dining_table",
    "round_wooden_table_01",
    "coffee_table_round_01",
    "CoffeeTable_01",
    "industrial_coffee_table",
    "modern_coffee_table_01",
    "metal_office_desk",
    "ClassicNightstand_01",
    "ClassicConsole_01",
    "side_table_01",
    # Seating
    "GreenChair_01",
    "ArmChair_01",
    "WoodenChair_01",
    "dining_chair_02",
    "mid_century_lounge_chair",
    "modern_arm_chair_01",
    "bar_chair_round_01",
    "metal_stool_01",
    "painted_wooden_bench",
    "Ottoman_01",
    "Sofa_01",
    "sofa_02",
    "sofa_03",
    # Storage & Beds
    "modern_wooden_cabinet",
    "Shelf_01",
    "GothicBed_01",
    "vintage_day_bed",
    # Lighting
    "desk_lamp_arm_01",
    "modern_ceiling_lamp_01",
    "hanging_industrial_lamp",
    "Chandelier_01",
    "Lantern_01",
    # Plants & Decor
    "brass_vase_01",
    "brass_vase_02",
    "brass_vase_03",
    "ceramic_vase_01",
    "calathea_orbifolia_01",
    "anthurium_botany_01",
    "fern_02",
    "potted_plant_01",
    "potted_plant_02",
    "potted_plant_04",
    "planter_box_01",
    "hanging_picture_frame_01",
    "book_encyclopedia_set_01",
)

# Semantic keyword -> verified CC0 Poly Haven model ID
ASSET_CATALOG: dict[str, str] = {
    "dining_table": "WoodenTable_01",
    "wooden_table": "WoodenTable_01",
    "table": "WoodenTable_01",
    "round_table": "round_wooden_table_01",
    "bistro_table": "coffee_table_round_01",
    "coffee_table": "CoffeeTable_01",
    "modern_coffee_table": "modern_coffee_table_01",
    "desk": "metal_office_desk",
    "office_desk": "metal_office_desk",
    "nightstand": "ClassicNightstand_01",
    "side_table": "side_table_01",
    "console": "ClassicConsole_01",
    "dining_chair": "GreenChair_01",
    "upholstered_chair": "GreenChair_01",
    "chair": "GreenChair_01",
    "cafe_chair": "dining_chair_02",
    "armchair": "ArmChair_01",
    "lounge_chair": "mid_century_lounge_chair",
    "modern_chair": "modern_arm_chair_01",
    "wooden_chair": "WoodenChair_01",
    "barstool": "bar_chair_round_01",
    "stool": "metal_stool_01",
    "bench": "painted_wooden_bench",
    "ottoman": "Ottoman_01",
    "sofa": "sofa_02",
    "couch": "sofa_02",
    "modern_sofa": "sofa_02",
    "leather_sofa": "sofa_03",
    "bed": "vintage_day_bed",
    "brass_vase": "brass_vase_03",
    "vase": "brass_vase_03",
    "ceramic_vase": "ceramic_vase_01",
    "plant": "potted_plant_01",
    "potted_plant": "potted_plant_01",
    "fern": "fern_02",
    "planter": "planter_box_01",
    "cabinet": "modern_wooden_cabinet",
    "shelf": "Shelf_01",
    "bookshelf": "Shelf_01",
    "books": "book_encyclopedia_set_01",
    "desk_lamp": "desk_lamp_arm_01",
    "pendant_lamp": "hanging_industrial_lamp",
    "ceiling_lamp": "modern_ceiling_lamp_01",
    "chandelier": "Chandelier_01",
    "lantern": "Lantern_01",
    "picture_frame": "hanging_picture_frame_01",
}

_UA = {"User-Agent": "img2cad-rl/1.0"}


def _fetch_json(url: str, timeout: float = 20.0) -> dict[str, Any]:
    req = urllib.request.Request(url, headers=_UA)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _download_file(url: str, dest: Path, timeout: float = 45.0) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 256:
        return dest
    req = urllib.request.Request(url, headers=_UA)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        dest.write_bytes(resp.read())
    return dest


def fetch_polyhaven_texture(
    asset_id: str,
    resolution: str = "1k",
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> dict[str, Path]:
    """Download CC0 Poly Haven PBR texture maps (`diffuse`, `roughness`, `normal`) into local SSD cache."""
    dest_dir = cache_dir / "textures" / asset_id / resolution
    meta_cache = dest_dir / "_manifest.json"
    if meta_cache.exists():
        saved = json.loads(meta_cache.read_text(encoding="utf-8"))
        paths = {k: Path(v) for k, v in saved.items() if Path(v).exists()}
        if "diffuse" in paths:
            return paths

    data = _fetch_json(f"https://api.polyhaven.com/files/{asset_id}")
    channel_aliases = {
        "diffuse": ("Diffuse", "diff", "col", "Color", "albedo"),
        "roughness": ("Rough", "rough", "Roughness"),
        "normal": ("nor_gl", "Normal", "nor_dx"),
    }
    downloaded: dict[str, Path] = {}
    for canonical, keys in channel_aliases.items():
        for k in keys:
            if k not in data or not isinstance(data[k], dict):
                continue
            res_map = data[k].get(resolution) or data[k].get("1k")
            if not isinstance(res_map, dict):
                continue
            fmt_entry = res_map.get("jpg") or res_map.get("png") or next(iter(res_map.values()), None)
            if isinstance(fmt_entry, dict) and "url" in fmt_entry:
                url = fmt_entry["url"]
                ext = Path(url.split("?")[0]).suffix or ".jpg"
                out_p = _download_file(url, dest_dir / f"{asset_id}_{canonical}{ext}")
                downloaded[canonical] = out_p
                break

    if downloaded:
        dest_dir.mkdir(parents=True, exist_ok=True)
        meta_cache.write_text(json.dumps({k: str(v) for k, v in downloaded.items()}, indent=2), encoding="utf-8")
    return downloaded


def fetch_polyhaven_model(
    asset_id: str,
    resolution: str = "1k",
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> Path:
    """Download a CC0 Poly Haven GLTF 3D model + referenced `.bin`/texture files into local SSD cache."""
    dest_dir = cache_dir / "models" / asset_id / resolution
    existing_gltf = list(dest_dir.glob("*.gltf")) + list(dest_dir.glob("*.glb"))
    if existing_gltf and existing_gltf[0].stat().st_size > 256:
        return existing_gltf[0]

    data = _fetch_json(f"https://api.polyhaven.com/files/{asset_id}")
    gltf_root = data.get("gltf") or {}
    res_block = gltf_root.get(resolution) or gltf_root.get("1k") or {}
    entry = res_block.get("gltf") or res_block.get("glb")
    if not isinstance(entry, dict) or "url" not in entry:
        raise ValueError(f"Poly Haven model '{asset_id}' has no GLTF entry at resolution '{resolution}'.")

    main_url = entry["url"]
    main_name = Path(main_url.split("?")[0]).name or f"{asset_id}.gltf"
    main_path = _download_file(main_url, dest_dir / main_name)

    includes = entry.get("include") or {}
    if isinstance(includes, dict):
        for rel_path, inc_info in includes.items():
            if isinstance(inc_info, dict) and "url" in inc_info:
                _download_file(inc_info["url"], dest_dir / rel_path)

    return main_path


def resolve_asset_id(query_or_id: str) -> str:
    """Resolve either an exact Poly Haven ID or a natural-language furniture query to a verified model ID."""
    if query_or_id in POLYHAVEN_MODELS:
        return query_or_id
    norm = query_or_id.strip().lower().replace(" ", "_")
    if norm in ASSET_CATALOG:
        return ASSET_CATALOG[norm]
    for key, model_id in ASSET_CATALOG.items():
        if key in norm or any(tok in norm for tok in key.split("_") if len(tok) > 3):
            return model_id
    return query_or_id


# ---------------------------------------------------------------------------
# Blender (`bpy`) High-Level Photorealistic Scene Builders
# ---------------------------------------------------------------------------


def _default_asset_res(resolution: Optional[str] = None) -> str:
    return resolution or os.environ.get("BLENDER_ASSET_RES", "1k")


def set_hdri(
    asset_id: str = "studio_small_09",
    strength: float = 1.0,
    rotation_z_deg: float = 0.0,
    sun_energy: float = 2.8,
    sun_rot_deg: tuple[float, float, float] = (48.0, 14.0, 32.0),
    fallback_sky: tuple[float, float, float] = (0.46, 0.52, 0.62),
    resolution: Optional[str] = None,
) -> None:
    """Configure World lighting with a CC0 Poly Haven HDRI (or clean sky fallback) + key directional sun."""
    import bpy

    res = _default_asset_res(resolution)

    world = bpy.data.worlds.new(f"World_{asset_id}")
    bpy.context.scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = strength
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    hdri_loaded = False
    if asset_id and os.environ.get("BLENDER_OFFLINE", "0") != "1":
        try:
            hdr_path = fetch_polyhaven_hdri(asset_id=asset_id, resolution=res)
            tex_coord = nt.nodes.new("ShaderNodeTexCoord")
            mapping = nt.nodes.new("ShaderNodeMapping")
            mapping.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(rotation_z_deg))
            env_tex = nt.nodes.new("ShaderNodeTexEnvironment")
            env_tex.image = bpy.data.images.load(str(hdr_path), check_existing=True)
            nt.links.new(tex_coord.outputs["Generated"], mapping.inputs["Vector"])
            nt.links.new(mapping.outputs["Vector"], env_tex.inputs["Vector"])
            nt.links.new(env_tex.outputs["Color"], bg.inputs["Color"])
            hdri_loaded = True
        except Exception:
            hdri_loaded = False

    if not hdri_loaded:
        bg.inputs["Color"].default_value = (*fallback_sky, 1.0)

    if sun_energy > 0:
        sd = bpy.data.lights.new("KeySun", type="SUN")
        sd.energy = sun_energy
        sd.angle = math.radians(2.2)  # Soft realistic solar penumbra
        so = bpy.data.objects.new("KeySun", sd)
        bpy.context.scene.collection.objects.link(so)
        so.rotation_euler = tuple(math.radians(a) for a in sun_rot_deg)


def set_camera(
    location: tuple[float, float, float] = (4.2, -4.4, 2.8),
    target: tuple[float, float, float] = (0.0, 0.0, 0.85),
    lens: float = 42.0,
    name: str = "SceneCam",
    dof_fstop: Optional[float] = None,
):
    """Create and aim the active scene camera, with optional realistic lens Depth of Field."""
    import bpy
    from mathutils import Vector

    cd = bpy.data.cameras.new(name)
    cd.lens = lens
    co = bpy.data.objects.new(name, cd)
    bpy.context.scene.collection.objects.link(co)
    co.location = location
    vec = Vector(target) - co.location
    co.rotation_euler = vec.to_track_quat("-Z", "Y").to_euler()
    if dof_fstop is not None and dof_fstop > 0:
        cd.dof.use_dof = True
        cd.dof.focus_distance = float(vec.length)
        cd.dof.aperture_fstop = float(dof_fstop)
    bpy.context.scene.camera = co
    return co


def pbr_mat(
    name: str,
    color: tuple[float, float, float] = (0.7, 0.7, 0.7),
    metallic: float = 0.0,
    roughness: float = 0.45,
    polyhaven_tex: Optional[str] = None,
    uv_scale: float = 2.0,
    tint_strength: float = 0.0,
    emission_strength: float = 0.0,
    resolution: Optional[str] = None,
):
    """Create a Principled BSDF PBR material, optionally backed by CC0 Poly Haven image textures + color tint."""
    import bpy

    res = _default_asset_res(resolution)

    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if emission_strength > 0 and "Emission Color" in bsdf.inputs:
        bsdf.inputs["Emission Color"].default_value = (*color, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emission_strength

    if polyhaven_tex and os.environ.get("BLENDER_OFFLINE", "0") != "1":
        try:
            maps = fetch_polyhaven_texture(polyhaven_tex, resolution=res)
            if maps:
                tc = nt.nodes.new("ShaderNodeTexCoord")
                mp = nt.nodes.new("ShaderNodeMapping")
                mp.inputs["Scale"].default_value = (uv_scale, uv_scale, uv_scale)
                nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])

                if "diffuse" in maps:
                    tex = nt.nodes.new("ShaderNodeTexImage")
                    tex.projection = "BOX"
                    tex.projection_blend = 0.2
                    tex.image = bpy.data.images.load(str(maps["diffuse"]), check_existing=True)
                    nt.links.new(mp.outputs["Vector"], tex.inputs["Vector"])
                    if tint_strength > 0.0:
                        mix = nt.nodes.new("ShaderNodeMix")
                        mix.data_type = "RGBA"
                        mix.blend_type = "MULTIPLY"
                        mix.inputs["Factor"].default_value = min(1.0, max(0.0, tint_strength))
                        mix.inputs["B"].default_value = (*color, 1.0)
                        nt.links.new(tex.outputs["Color"], mix.inputs["A"])
                        nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
                    else:
                        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])

                if "roughness" in maps:
                    rtex = nt.nodes.new("ShaderNodeTexImage")
                    rtex.projection = "BOX"
                    rtex.projection_blend = 0.2
                    rtex.image = bpy.data.images.load(str(maps["roughness"]), check_existing=True)
                    rtex.image.colorspace_settings.name = "Non-Color"
                    nt.links.new(mp.outputs["Vector"], rtex.inputs["Vector"])
                    nt.links.new(rtex.outputs["Color"], bsdf.inputs["Roughness"])

                if "normal" in maps:
                    ntex = nt.nodes.new("ShaderNodeTexImage")
                    ntex.projection = "BOX"
                    ntex.projection_blend = 0.2
                    ntex.image = bpy.data.images.load(str(maps["normal"]), check_existing=True)
                    ntex.image.colorspace_settings.name = "Non-Color"
                    nmap = nt.nodes.new("ShaderNodeNormalMap")
                    nmap.inputs["Strength"].default_value = 0.65
                    nt.links.new(mp.outputs["Vector"], ntex.inputs["Vector"])
                    nt.links.new(ntex.outputs["Color"], nmap.inputs["Color"])
                    nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
        except Exception:
            pass
    return mat


def _assign_mat(obj: Any, mat: Any) -> None:
    if mat is None:
        return
    if len(obj.data.materials) == 0:
        obj.data.materials.append(mat)
    else:
        obj.data.materials[0] = mat


def _add_bevel(obj: Any, width: float = 0.012, segments: int = 2) -> None:
    mod = obj.modifiers.new(name="Bevel", type="BEVEL")
    mod.width = width
    mod.segments = segments


def add_box(
    name: str,
    xy: tuple[float, float] = (0.0, 0.0),
    size: tuple[float, float, float] = (1.0, 1.0, 1.0),
    z_base: float = 0.0,
    rot_z_deg: float = 0.0,
    mat: Any = None,
    bevel: float = 0.0,
    **_extra: Any,
):
    """Add a box whose bottom rests flush at `z_base`."""
    import bpy

    w, d, h = size
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(xy[0], xy[1], z_base + 0.5 * h), scale=(w, d, h))
    obj = bpy.context.active_object
    obj.name = name
    obj.rotation_euler = (0.0, 0.0, math.radians(rot_z_deg))
    if bevel > 0:
        bpy.ops.object.transform_apply(scale=True)
        _add_bevel(obj, width=bevel, segments=2)
    _assign_mat(obj, mat)
    return obj


def add_cyl(
    name: str,
    xy: tuple[float, float] = (0.0, 0.0),
    radius: float = 0.4,
    height: float = 0.8,
    z_base: float = 0.0,
    vertices: int = 48,
    mat: Any = None,
    bevel: float = 0.0,
    **_extra: Any,
):
    """Add a smooth cylinder whose bottom rests flush at `z_base`."""
    import bpy

    bpy.ops.mesh.primitive_cylinder_add(
        vertices=vertices, radius=radius, depth=height, location=(xy[0], xy[1], z_base + 0.5 * height)
    )
    obj = bpy.context.active_object
    obj.name = name
    if bevel > 0:
        _add_bevel(obj, width=bevel, segments=2)
    _assign_mat(obj, mat)
    return obj


def add_sphere(
    name: str,
    xy: tuple[float, float] = (0.0, 0.0),
    radius: float = 0.25,
    z_base: float = 0.0,
    mat: Any = None,
    **_extra: Any,
):
    """Add a smooth UV sphere whose bottom rests flush at `z_base`."""
    import bpy

    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=48, ring_count=32, radius=radius, location=(xy[0], xy[1], z_base + radius)
    )
    obj = bpy.context.active_object
    obj.name = name
    bpy.ops.object.shade_smooth()
    _assign_mat(obj, mat)
    return obj


def _rot_xy(xy: tuple[float, float], lx: float, ly: float, rot_z_deg: float) -> tuple[float, float]:
    """Rotate local `(lx, ly)` offset around world `xy` by `rot_z_deg` degrees."""
    if abs(rot_z_deg) < 1e-6:
        return (xy[0] + lx, xy[1] + ly)
    rad = math.radians(rot_z_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    return (xy[0] + lx * ca - ly * sa, xy[1] + lx * sa + ly * ca)


def mark_structural(
    objs: Any,
    *,
    is_rug: bool = False,
    is_glass_or_border: bool = False,
    is_floor_like: bool = False,
    is_aisle_arch: bool = False,
) -> Any:
    """Attach typed architectural custom properties to Blender mesh object(s).

    Physics checks read these properties directly instead of matching object name substrings,
    closing the name-spoofing exploit where arbitrary props named `*Wall*`/`*Art*`/`*Rug*` escaped penalties.
    """
    if objs is None:
        return None
    seq = objs if isinstance(objs, (list, tuple, set)) else [objs]
    for o in seq:
        if o is not None and hasattr(o, "type") and o.type == "MESH":
            o["is_structural"] = True
            if is_rug:
                o["is_rug"] = True
            if is_glass_or_border:
                o["is_glass_or_border"] = True
            if is_floor_like:
                o["is_floor_like"] = True
            if is_aisle_arch:
                o["is_aisle_arch"] = True
    return objs


def add_floor(
    name: str = "RoomFloor",
    size: tuple[float, float] = (8.0, 8.0),
    mat: Any = None,
):
    """Add a ground floor slab whose top surface is flush at `Z = 0.0`."""
    obj = add_box(name=name, xy=(0.0, 0.0), size=(size[0], size[1], 0.10), z_base=-0.10, mat=mat)
    return mark_structural(obj, is_floor_like=True)


def add_rug(
    name: str = "AreaRug",
    xy: tuple[float, float] = (0.0, 0.25),
    size: tuple[float, float] = (2.8, 2.0),
    thickness: float = 0.014,
    rot_z_deg: float = 0.0,
    mat: Any = None,
):
    """Add a subtle beveled woven area rug resting flush on `Z = 0.0`."""
    rm = mat or pbr_mat(f"{name}_Mat", color=(0.76, 0.72, 0.65), roughness=0.88, polyhaven_tex="fabric_pattern_07", uv_scale=2.5, tint_strength=0.45)
    obj = add_box(name=name, xy=xy, size=(size[0], size[1], thickness), z_base=0.0, rot_z_deg=rot_z_deg, mat=rm, bevel=0.005)
    return mark_structural(obj, is_rug=True, is_floor_like=True)


def add_wall(
    name: str = "BackWall",
    xy: tuple[float, float] = (0.0, 2.2),
    width: float = 7.5,
    height: float = 2.8,
    thickness: float = 0.16,
    rot_z_deg: float = 0.0,
    mat: Any = None,
):
    """Add a vertical wall resting flush on `Z = 0.0`."""
    obj = add_box(name=name, xy=xy, size=(width, thickness, height), z_base=0.0, rot_z_deg=rot_z_deg, mat=mat)
    return mark_structural(obj)


def add_curtains(
    name: str = "WindowCurtains",
    wall_x: float = -3.1,
    center_y: float = 0.0,
    span_y: float = 3.2,
    height: float = 2.75,
    inward_sign: float = 1.0,
    color: tuple[float, float, float] = (0.94, 0.92, 0.88),
    mat: Any = None,
) -> None:
    """Add a curtain rod + pleated floor-to-ceiling sheer linen drapes flanking a side window."""
    import bpy

    before = set(bpy.context.scene.objects)
    cm = mat or pbr_mat(f"{name}_Mat", color=color, roughness=0.82, polyhaven_tex="fabric_pattern_07", uv_scale=3.0, tint_strength=0.65)
    rod_m = pbr_mat(f"{name}_RodMat", color=(0.14, 0.13, 0.12), metallic=0.85, roughness=0.30)
    cx = wall_x + inward_sign * 0.14
    # Horizontal curtain rod spanning slightly past window edges
    add_box(f"{name}_Rod", xy=(cx, center_y), size=(0.025, span_y + 0.55, 0.025), z_base=height - 0.12, mat=rod_m, bevel=0.004)
    # Two pleated side panels (5 soft vertical folds each) hanging flush from rod to floor
    panel_w = 0.52
    folds = 5
    fold_y = panel_w / folds
    for tag, side_sgn in (("Back", 1.0), ("Front", -1.0)):
        base_y = center_y + side_sgn * (0.5 * span_y - 0.15)
        for fi in range(folds):
            fy = base_y + side_sgn * (fi - 1.5) * fold_y
            fx = cx + inward_sign * (0.025 if fi % 2 == 0 else -0.015)
            add_cyl(
                f"{name}_{tag}Fold{fi}",
                xy=(fx, fy),
                radius=0.055,
                height=height - 0.14,
                z_base=0.02,
                vertices=16,
                mat=cm,
            )
    mark_structural([o for o in bpy.context.scene.objects if o not in before])


def add_room(
    width: float = 6.4,
    depth: float = 5.6,
    height: float = 3.2,
    floor_mat: Any = None,
    wall_mat: Any = None,
    ceiling_mat: Any = None,
    trim_mat: Any = None,
    window_side: str = "right",
    window_light_energy: float = 220.0,
    window_color: tuple[float, float, float] = (1.0, 0.96, 0.90),
    window_style: str = "modern",
    curtains: bool = False,
    curtain_color: tuple[float, float, float] = (0.94, 0.92, 0.88),
    ceiling_spots: int = 0,
) -> None:
    """Build an enclosed architectural room (floor, 3 walls + ceiling, baseboards, sunlit window + optional drapes)."""
    import bpy

    before = set(bpy.context.scene.objects)
    half_w = 0.5 * width
    back_y = 0.42 * depth
    thick = 0.16
    wm = wall_mat or pbr_mat("RoomWallMat", color=(0.86, 0.84, 0.80), roughness=0.78)
    cm = ceiling_mat or pbr_mat("RoomCeilingMat", color=(0.94, 0.94, 0.92), roughness=0.85)
    tm = trim_mat or pbr_mat("RoomBaseboardMat", color=(0.88, 0.87, 0.84), roughness=0.55)

    # Floor & Ceiling
    add_floor("RoomFloor", size=(width + 0.4, depth + 0.4), mat=floor_mat)
    ceil_obj = add_box("RoomCeiling", xy=(0.0, back_y - 0.5 * depth), size=(width + 0.4, depth + 0.4, 0.12), z_base=height, mat=cm)
    mark_structural(ceil_obj, is_floor_like=True)

    # Back wall + baseboard
    add_box("RoomWallBack", xy=(0.0, back_y), size=(width, thick, height), z_base=0.0, mat=wm)
    add_box("RoomBaseboardBack", xy=(0.0, back_y - 0.5 * thick - 0.015), size=(width - 0.04, 0.03, 0.11), z_base=0.0, mat=tm)

    # Side walls: support window opening on "right", "left", or "none"
    side_cy = back_y - 0.5 * depth

    def _build_window_wall(side_tag: str, wall_x: float, light_x_offset: float, rot_y_deg: float) -> None:
        sill_h = 0.25 if window_style == "factory" else 0.50
        head_h = 0.35 if window_style == "factory" else 0.42
        win_h = max(0.9, height - sill_h - head_h)
        win_span = max(1.0, depth - 2.0)
        add_box(f"RoomWall{side_tag}Sill", xy=(wall_x, side_cy), size=(thick, depth, sill_h), z_base=0.0, mat=wm)
        add_box(f"RoomWall{side_tag}Header", xy=(wall_x, side_cy), size=(thick, depth, head_h), z_base=height - head_h, mat=wm)
        add_box(f"RoomWall{side_tag}BackPier", xy=(wall_x, back_y - 0.50), size=(thick, 1.0, win_h), z_base=sill_h, mat=wm)
        add_box(f"RoomWall{side_tag}FrontPier", xy=(wall_x, back_y - depth + 0.50), size=(thick, 1.0, win_h), z_base=sill_h, mat=wm)

        frame_m = pbr_mat("WindowFrameMat", color=(0.10, 0.10, 0.11), metallic=0.80, roughness=0.30)
        add_box(f"RoomWindowFrameBottom{side_tag}", xy=(wall_x, side_cy), size=(thick + 0.02, win_span, 0.05), z_base=sill_h, mat=frame_m)
        add_box(f"RoomWindowFrameTop{side_tag}", xy=(wall_x, side_cy), size=(thick + 0.02, win_span, 0.05), z_base=sill_h + win_h - 0.05, mat=frame_m)

        # Sunlit frosted-daylight exterior backing pane so windows ALWAYS glow bright instead of a black void
        sky_m = pbr_mat(f"WindowSkyPaneMat{side_tag}", color=window_color, roughness=0.95, emission_strength=3.4)
        pane_x = wall_x - (0.11 if light_x_offset > 0 else -0.11)
        pane_obj = add_box(f"RoomWindowSkyPane{side_tag}", xy=(pane_x, side_cy), size=(0.02, win_span + 0.06, win_h + 0.04), z_base=sill_h, mat=sky_m)
        mark_structural(pane_obj, is_glass_or_border=True)

        # Window mullions: single center bar ("modern"), steel grid ("factory"), or arched ("arched")
        if window_style == "factory":
            for mi in range(3):
                my = side_cy + (mi - 1) * (win_span / 3.2)
                add_box(f"RoomWindowVMullion{side_tag}_{mi}", xy=(wall_x, my), size=(thick + 0.01, 0.032, win_h), z_base=sill_h, mat=frame_m)
            for hi in range(1, 4):
                hz = sill_h + hi * (win_h / 4.0)
                add_box(f"RoomWindowHMullion{side_tag}_{hi}", xy=(wall_x, side_cy), size=(thick + 0.01, win_span, 0.030), z_base=hz, mat=frame_m)
        elif window_style == "arched":
            # Parisian arched window trim with double mullions and curved arch header accent
            for mi in (-0.28, 0.28):
                add_box(f"RoomWindowVMullion{side_tag}_{mi:+.2f}", xy=(wall_x, side_cy + mi * win_span), size=(thick + 0.01, 0.035, win_h), z_base=sill_h, mat=frame_m)
            add_box(f"RoomWindowHMullion{side_tag}", xy=(wall_x, side_cy), size=(thick + 0.01, win_span, 0.035), z_base=sill_h + 0.58 * win_h, mat=frame_m)
            add_box(f"RoomWindowArchCrown{side_tag}", xy=(wall_x, side_cy), size=(thick + 0.03, win_span * 0.85, 0.09), z_base=sill_h + win_h - 0.09, mat=wm, bevel=0.02)
        else:
            add_box(f"RoomWindowMullion{side_tag}", xy=(wall_x, side_cy), size=(thick + 0.01, 0.04, win_h), z_base=sill_h, mat=frame_m)

        if curtains:
            inward = 1.0 if light_x_offset > 0 else -1.0
            add_curtains(
                name=f"RoomCurtains{side_tag}",
                wall_x=wall_x,
                center_y=side_cy,
                span_y=win_span,
                height=height - 0.15,
                inward_sign=inward,
                color=curtain_color,
            )

        ld = bpy.data.lights.new(f"WindowDaylight{side_tag}", type="AREA")
        ld.shape = "RECTANGLE"
        ld.size = max(1.6, depth - 2.2)
        ld.size_y = max(1.6, win_h - 0.1)
        ld.energy = window_light_energy
        ld.color = window_color
        if hasattr(ld, "spread"):
            ld.spread = math.radians(88.0)
        lo = bpy.data.objects.new(f"WindowDaylight{side_tag}", ld)
        bpy.context.scene.collection.objects.link(lo)
        lo.location = (wall_x + light_x_offset, side_cy + 0.10, sill_h + 0.5 * win_h)
        lo.rotation_euler = (0.0, math.radians(rot_y_deg), 0.0)

    if window_side == "left":
        _build_window_wall("Left", -half_w, 0.15, -82.0)
        add_box("RoomWallRight", xy=(half_w, side_cy), size=(thick, depth, height), z_base=0.0, mat=wm)
        add_box("RoomBaseboardRight", xy=(half_w - 0.5 * thick - 0.015, side_cy), size=(0.03, depth - 0.04, 0.11), z_base=0.0, mat=tm)
    elif window_side == "right":
        add_box("RoomWallLeft", xy=(-half_w, side_cy), size=(thick, depth, height), z_base=0.0, mat=wm)
        add_box("RoomBaseboardLeft", xy=(-half_w + 0.5 * thick + 0.015, side_cy), size=(0.03, depth - 0.04, 0.11), z_base=0.0, mat=tm)
        _build_window_wall("Right", half_w, -0.15, 82.0)
    else:
        add_box("RoomWallLeft", xy=(-half_w, side_cy), size=(thick, depth, height), z_base=0.0, mat=wm)
        add_box("RoomBaseboardLeft", xy=(-half_w + 0.5 * thick + 0.015, side_cy), size=(0.03, depth - 0.04, 0.11), z_base=0.0, mat=tm)
        add_box("RoomWallRight", xy=(half_w, side_cy), size=(thick, depth, height), z_base=0.0, mat=wm)
        add_box("RoomBaseboardRight", xy=(half_w - 0.5 * thick - 0.015, side_cy), size=(0.03, depth - 0.04, 0.11), z_base=0.0, mat=tm)

    # Optional gallery ceiling spotlights
    if ceiling_spots > 0:
        span = min(width - 1.6, 3.0)
        for i in range(ceiling_spots):
            frac = 0.0 if ceiling_spots == 1 else (i / (ceiling_spots - 1) - 0.5)
            sx = frac * span
            sd = bpy.data.lights.new(f"GallerySpot_{i}", type="SPOT")
            sd.energy = 160.0
            sd.spot_size = math.radians(52.0)
            sd.spot_blend = 0.55
            sd.shadow_soft_size = 0.18
            sd.color = (1.0, 0.97, 0.92)
            so = bpy.data.objects.new(f"GallerySpot_{i}", sd)
            bpy.context.scene.collection.objects.link(so)
            so.location = (sx, -0.35, height - 0.12)
            so.rotation_euler = (math.radians(-12.0), 0.0, 0.0)

    mark_structural([o for o in bpy.context.scene.objects if o not in before])


def add_table(
    name: str = "DiningTable",
    xy: tuple[float, float] = (0.0, 0.0),
    size: tuple[float, float, float] = (1.5, 0.95, 0.78),
    top_thick: float = 0.05,
    leg_w: float = 0.06,
    rot_z_deg: float = 0.0,
    top_mat: Any = None,
    leg_mat: Any = None,
) -> float:
    """Build a physically grounded 4-legged beveled table resting on `Z=0` and return tabletop `z_top`."""
    w, d, h = size
    leg_h = max(0.1, h - top_thick)
    lm = leg_mat or top_mat
    dx = 0.5 * w - leg_w * 1.4
    dy = 0.5 * d - leg_w * 1.4
    for idx, (sx, sy) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1))):
        add_box(
            f"{name}_Leg{idx}",
            xy=_rot_xy(xy, sx * dx, sy * dy, rot_z_deg),
            size=(leg_w, leg_w, leg_h),
            z_base=0.0,
            rot_z_deg=rot_z_deg,
            mat=lm,
            bevel=0.006,
        )
    add_box(f"{name}_Top", xy=xy, size=(w, d, top_thick), z_base=leg_h, rot_z_deg=rot_z_deg, mat=top_mat, bevel=0.008)
    return h


def add_chair(
    name: str = "Chair",
    xy: tuple[float, float] = (-1.15, 0.0),
    rot_z_deg: float = 0.0,
    seat_mat: Any = None,
    leg_mat: Any = None,
) -> None:
    """Build a physically grounded beveled chair resting flush on `Z=0`."""
    rad = math.radians(rot_z_deg)
    ca, sa = math.cos(rad), math.sin(rad)

    def _rot(lx: float, ly: float) -> tuple[float, float]:
        return (xy[0] + lx * ca - ly * sa, xy[1] + lx * sa + ly * ca)

    lm = leg_mat or seat_mat
    for idx, (lx, ly) in enumerate(((-0.20, -0.20), (0.20, -0.20), (-0.20, 0.20), (0.20, 0.20))):
        add_box(f"{name}_Leg{idx}", xy=_rot(lx, ly), size=(0.04, 0.04, 0.44), z_base=0.0, rot_z_deg=rot_z_deg, mat=lm, bevel=0.005)
    add_box(f"{name}_Seat", xy=xy, size=(0.48, 0.48, 0.06), z_base=0.44, rot_z_deg=rot_z_deg, mat=seat_mat, bevel=0.014)
    add_box(f"{name}_Back", xy=_rot(0.0, 0.21), size=(0.48, 0.06, 0.42), z_base=0.50, rot_z_deg=rot_z_deg, mat=seat_mat, bevel=0.014)


def add_sofa(
    name: str = "Sofa",
    xy: tuple[float, float] = (0.0, 1.15),
    width: float = 2.2,
    depth: float = 0.85,
    seat_h: float = 0.44,
    back_h: float = 0.46,
    rot_z_deg: float = 0.0,
    mat: Any = None,
) -> Any:
    """Build a grounded beveled sofa with seat, backrest, and armrests."""
    seat = add_box(f"{name}_Seat", xy=xy, size=(width, depth, seat_h), z_base=0.0, rot_z_deg=rot_z_deg, mat=mat, bevel=0.03)
    add_box(
        f"{name}_Back",
        xy=_rot_xy(xy, 0.0, 0.5 * depth - 0.11, rot_z_deg),
        size=(width, 0.22, back_h),
        z_base=seat_h,
        rot_z_deg=rot_z_deg,
        mat=mat,
        bevel=0.03,
    )
    arm_w = 0.18
    for side, sgn in (("L", -1.0), ("R", 1.0)):
        add_box(
            f"{name}_Arm{side}",
            xy=_rot_xy(xy, sgn * (0.5 * width - 0.5 * arm_w), -0.11, rot_z_deg),
            size=(arm_w, depth - 0.22, 0.22),
            z_base=seat_h,
            rot_z_deg=rot_z_deg,
            mat=mat,
            bevel=0.025,
        )
    return seat


def add_floor_lamp(
    name: str = "FloorLamp",
    xy: tuple[float, float] = (1.55, 1.15),
    height: float = 1.85,
    metal_mat: Any = None,
    shade_mat: Any = None,
    bulb_energy: float = 45.0,
) -> None:
    """Build a grounded standing floor lamp (beveled brass base + slim pole + warm lit shade)."""
    import bpy

    add_cyl(f"{name}_Base", xy=xy, radius=0.18, height=0.03, z_base=0.0, mat=metal_mat, bevel=0.006)
    pole_h = max(0.5, height - 0.42)
    add_cyl(f"{name}_Pole", xy=xy, radius=0.016, height=pole_h, z_base=0.03, mat=metal_mat)
    sm = shade_mat or pbr_mat(f"{name}_ShadeMat", color=(0.96, 0.91, 0.80), roughness=0.68, emission_strength=0.45)
    add_cyl(f"{name}_Shade", xy=xy, radius=0.22, height=0.36, z_base=0.03 + pole_h, mat=sm, bevel=0.005)
    if bulb_energy > 0:
        bd = bpy.data.lights.new(f"{name}_Bulb", type="POINT")
        bd.energy = bulb_energy
        bd.color = (1.0, 0.88, 0.70)
        bd.shadow_soft_size = 0.15
        bo = bpy.data.objects.new(f"{name}_Bulb", bd)
        bpy.context.scene.collection.objects.link(bo)
        bo.location = (xy[0], xy[1], 0.03 + pole_h + 0.16)


def add_arch(
    name: str = "Arch",
    xy: tuple[float, float] = (0.0, 0.45),
    span: float = 2.3,
    pillar_h: float = 2.2,
    pillar_r: float = 0.24,
    lintel_h: float = 0.42,
    rot_z_deg: float = 0.0,
    mat: Any = None,
    **_extra: Any,
) -> Any:
    """Build a classical grounded limestone arch with stepped plinth bases, capitals, and beveled lintel."""
    import bpy

    before = set(bpy.context.scene.objects)
    mat = mat or _extra.get("pillar_mat") or _extra.get("lintel_mat") or _extra.get("stone_mat")
    half = 0.5 * span
    base_h = 0.14
    cap_h = 0.12
    shaft_h = max(0.4, pillar_h - base_h - cap_h)
    for tag, sx in (("L", -half), ("R", half)):
        pxy = _rot_xy(xy, sx, 0.0, rot_z_deg)
        add_box(f"{name}_Base{tag}", xy=pxy, size=(pillar_r * 2.5, pillar_r * 2.5, base_h), z_base=0.0, rot_z_deg=rot_z_deg, mat=mat, bevel=0.012)
        add_cyl(f"{name}_Pillar{tag}", xy=pxy, radius=pillar_r, height=shaft_h, z_base=base_h, mat=mat, bevel=0.008)
        add_box(f"{name}_Cap{tag}", xy=pxy, size=(pillar_r * 2.6, pillar_r * 2.6, cap_h), z_base=base_h + shaft_h, rot_z_deg=rot_z_deg, mat=mat, bevel=0.012)
    lintel = add_box(
        f"{name}_Lintel",
        xy=xy,
        size=(span + pillar_r * 2.8, pillar_r * 2.5, lintel_h),
        z_base=pillar_h,
        rot_z_deg=rot_z_deg,
        mat=mat,
        bevel=0.016,
    )
    mark_structural([o for o in bpy.context.scene.objects if o not in before])
    mark_structural(lintel, is_floor_like=True)
    return lintel


def _tint_imported_materials(obj: Any, tint_color: tuple[float, float, float], strength: float = 0.65) -> None:
    """Blend a target RGB tint into imported GLTF PBR materials while preserving normal/roughness detail."""
    for slot in obj.material_slots:
        mat = slot.material
        if mat is None or not mat.use_nodes or mat.node_tree is None:
            continue
        # Copy material per object so tinting one chair doesn't mutate another
        mat = mat.copy()
        slot.material = mat
        nt = mat.node_tree
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is None:
            continue
        bc_in = bsdf.inputs["Base Color"]
        if bc_in.is_linked:
            src_sock = bc_in.links[0].from_socket
            nt.links.remove(bc_in.links[0])
            mix = nt.nodes.new("ShaderNodeMix")
            mix.data_type = "RGBA"
            mix.blend_type = "COLOR"
            mix.inputs["Factor"].default_value = min(1.0, max(0.0, strength))
            mix.inputs["B"].default_value = (*tint_color, 1.0)
            nt.links.new(src_sock, mix.inputs["A"])
            nt.links.new(mix.outputs["Result"], bc_in)
        else:
            bc_in.default_value = (*tint_color, 1.0)


def _set_yaw_deg(obj: Any, rot_z_deg: float) -> None:
    """Set world yaw on an imported object.

    The glTF importer leaves objects in `QUATERNION` mode, where Blender silently ignores `rotation_euler`.
    """
    obj.rotation_mode = "XYZ"
    obj.rotation_euler = (0.0, 0.0, math.radians(rot_z_deg))


def place_polyhaven_model(
    asset_id: str,
    name: Optional[str] = None,
    xy: tuple[float, float] = (0.0, 0.0),
    z_base: float = 0.0,
    target_height: Optional[float] = None,
    rot_z_deg: float = 0.0,
    tint_color: Optional[tuple[float, float, float]] = None,
    tint_strength: float = 0.65,
    resolution: str = "1k",
    fallback_fn: Optional[Callable[[], Any]] = None,
):
    """Import a real CC0 Poly Haven GLTF 3D model, center at `xy`, scale to `target_height`, and ground at `z_base`."""
    import bpy
    from mathutils import Vector

    if os.environ.get("BLENDER_OFFLINE", "0") == "1":
        return fallback_fn() if callable(fallback_fn) else None

    try:
        resolved_id = resolve_asset_id(asset_id)
        gltf_path = fetch_polyhaven_model(asset_id=resolved_id, resolution=resolution)
        before = set(bpy.context.scene.objects)
        bpy.ops.import_scene.gltf(filepath=str(gltf_path))
        new_objs = [o for o in bpy.context.scene.objects if o not in before]
        new_meshes = [o for o in new_objs if o.type == "MESH"]
        non_mesh_names = [o.name for o in new_objs if o.type != "MESH"]
        if not new_meshes:
            raise RuntimeError(f"Imported GLTF '{resolved_id}' contained no meshes.")

        bpy.ops.object.select_all(action="DESELECT")
        for m in new_meshes:
            m.select_set(True)
        bpy.context.view_layer.objects.active = new_meshes[0]
        if len(new_meshes) > 1:
            bpy.ops.object.join()
        obj = bpy.context.view_layer.objects.active
        for oname in non_mesh_names:
            rem = bpy.data.objects.get(oname)
            if rem is not None and rem != obj:
                bpy.data.objects.remove(rem, do_unlink=True)

        obj.name = name or f"PH_{resolved_id}"
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
        bpy.ops.object.origin_set(type="ORIGIN_GEOMETRY", center="BOUNDS")
        bpy.context.view_layer.update()

        corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
        min_z = min(c.z for c in corners)
        max_z = max(c.z for c in corners)
        cur_h = max(max_z - min_z, 1e-4)

        scale_f = (target_height / cur_h) if target_height is not None else 1.0
        obj.scale = (scale_f, scale_f, scale_f)
        _set_yaw_deg(obj, rot_z_deg)
        bpy.context.view_layer.update()

        corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
        cx = 0.5 * (min(c.x for c in corners) + max(c.x for c in corners))
        cy = 0.5 * (min(c.y for c in corners) + max(c.y for c in corners))
        mz = min(c.z for c in corners)
        obj.location = (
            obj.location.x + (xy[0] - cx),
            obj.location.y + (xy[1] - cy),
            obj.location.z + (z_base - mz),
        )
        bpy.context.view_layer.update()

        if tint_color is not None:
            _tint_imported_materials(obj, tint_color=tint_color, strength=tint_strength)
        return obj
    except Exception:
        if callable(fallback_fn):
            return fallback_fn()
        # Last-resort graceful geometric fallback so an unknown Poly Haven ID never crashes a valid scene
        lname = f"{asset_id} {name or ''}".lower()
        h = float(target_height or 0.75)
        fb_mat = pbr_mat(f"{name or asset_id}_FallbackMat", color=tint_color or (0.65, 0.60, 0.54), roughness=0.45)
        if any(tok in lname for tok in ("sphere", "orb", "ball", "globe")):
            return add_sphere(name or f"FB_{asset_id}", xy=xy, radius=0.5 * h, z_base=z_base, mat=fb_mat)
        if any(tok in lname for tok in ("vase", "lantern", "plinth", "column", "pillar", "stool")):
            return add_cyl(name or f"FB_{asset_id}", xy=xy, radius=0.28 * h, height=h, z_base=z_base, mat=fb_mat, bevel=0.008)
        return add_box(name or f"FB_{asset_id}", xy=xy, size=(h * 0.9, h * 0.7, h), z_base=z_base, rot_z_deg=rot_z_deg, mat=fb_mat, bevel=0.01)


def bounds(obj: Any) -> dict[str, float]:
    """Return world-space AABB bounds and dimensions for any Blender mesh object (or scalar tabletop height)."""
    if isinstance(obj, (int, float)):
        zf = float(obj)
        return {
            "min_x": 0.0,
            "max_x": 0.0,
            "min_y": 0.0,
            "max_y": 0.0,
            "min_z": 0.0,
            "max_z": zf,
            "width": 0.0,
            "depth": 0.0,
            "height": zf,
        }
    import bpy
    from mathutils import Vector

    bpy.context.view_layer.update()
    corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    xs = [c.x for c in corners]
    ys = [c.y for c in corners]
    zs = [c.z for c in corners]
    return {
        "min_x": min(xs),
        "max_x": max(xs),
        "min_y": min(ys),
        "max_y": max(ys),
        "min_z": min(zs),
        "max_z": max(zs),
        "width": max(xs) - min(xs),
        "depth": max(ys) - min(ys),
        "height": max(zs) - min(zs),
    }


def add_pendant_lamp(
    name: str = "PendantLamp",
    xy: tuple[float, float] = (0.0, 0.25),
    ceiling_z: float = 3.1,
    drop: float = 0.95,
    metal_mat: Any = None,
    shade_mat: Any = None,
    bulb_energy: float = 40.0,
) -> Any:
    """Build a ceiling-mounted pendant lamp (canopy + cord + metallic dome shade + warm point bulb)."""
    import bpy

    before = set(bpy.context.scene.objects)
    mm = metal_mat or pbr_mat(f"{name}_MetalMat", color=(0.12, 0.12, 0.13), metallic=0.88, roughness=0.28)
    sm = shade_mat or pbr_mat(f"{name}_ShadeMat", color=(0.94, 0.78, 0.36), metallic=0.92, roughness=0.20)
    z_shade = max(1.6, ceiling_z - drop)
    cord_h = max(0.15, ceiling_z - (z_shade + 0.22))
    add_cyl(f"{name}_Canopy", xy=xy, radius=0.07, height=0.03, z_base=ceiling_z - 0.03, mat=mm)
    add_cyl(f"{name}_Cord", xy=xy, radius=0.008, height=cord_h, z_base=z_shade + 0.22, mat=mm)
    shade = add_cyl(f"{name}_Shade", xy=xy, radius=0.19, height=0.22, z_base=z_shade, mat=mm, bevel=0.015)
    add_cyl(f"{name}_Trim", xy=xy, radius=0.16, height=0.03, z_base=z_shade - 0.01, mat=sm)
    if bulb_energy > 0:
        bd = bpy.data.lights.new(f"{name}_Bulb", type="POINT")
        bd.energy = bulb_energy
        bd.color = (1.0, 0.90, 0.74)
        bd.shadow_soft_size = 0.12
        bo = bpy.data.objects.new(f"{name}_Bulb", bd)
        bpy.context.scene.collection.objects.link(bo)
        bo.location = (xy[0], xy[1], z_shade - 0.04)
    mark_structural([o for o in bpy.context.scene.objects if o not in before])
    return shade


def add_colonnade(
    name: str = "Colonnade",
    xy: tuple[float, float] = (0.0, 1.2),
    count: int = 3,
    span: float = 1.9,
    pillar_h: float = 2.25,
    pillar_r: float = 0.21,
    lintel_h: float = 0.44,
    mat: Any = None,
    rounded_arches: bool = True,
    include_backdrop: bool = True,
) -> None:
    """Build a multi-bay Mediterranean stone colonnade with semicircular Roman arches, sunlit courtyard backdrop, and front fill light."""
    import bpy

    before = set(bpy.context.scene.objects)
    sm = mat or pbr_mat(f"{name}_LimestoneMat", color=(0.84, 0.75, 0.59), roughness=0.72, polyhaven_tex="clay_plaster", uv_scale=1.1, tint_strength=0.45)
    total_w = count * span
    x0 = xy[0] - 0.5 * total_w
    base_h = 0.14
    cap_h = 0.12
    shaft_h = max(0.5, pillar_h - base_h - cap_h)

    for i in range(count + 1):
        px = x0 + i * span
        add_box(f"{name}_Base{i}", xy=(px, xy[1]), size=(pillar_r * 2.4, pillar_r * 2.4, base_h), z_base=0.0, mat=sm, bevel=0.012)
        add_cyl(f"{name}_Pillar{i}", xy=(px, xy[1]), radius=pillar_r, height=shaft_h, z_base=base_h, mat=sm, bevel=0.008)
        add_box(f"{name}_Cap{i}", xy=(px, xy[1]), size=(pillar_r * 2.5, pillar_r * 2.5, cap_h), z_base=base_h + shaft_h, mat=sm, bevel=0.012)

    arch_r = 0.5 * (span - pillar_r * 1.6)
    depth_t = pillar_r * 2.35
    crown_z = pillar_h + (arch_r if rounded_arches else 0.0) + 0.22

    if rounded_arches and arch_r > 0.25:
        n_voussoirs = 9
        seg_len = (math.pi * arch_r) / n_voussoirs * 1.12
        ring_thick = 0.22
        for bi in range(count):
            cx = x0 + (bi + 0.5) * span
            for vi in range(n_voussoirs):
                theta = math.pi * (vi + 0.5) / n_voussoirs
                vx = cx - (arch_r + 0.45 * ring_thick) * math.cos(theta)
                vz = pillar_h + (arch_r + 0.45 * ring_thick) * math.sin(theta)
                bpy.ops.mesh.primitive_cube_add(
                    size=1.0,
                    location=(vx, xy[1], vz),
                    scale=(seg_len, depth_t, ring_thick),
                )
                vo = bpy.context.active_object
                vo.name = f"{name}_ArchRing{bi}_{vi}"
                vo.rotation_euler = (0.0, theta - 0.5 * math.pi, 0.0)
                _assign_mat(vo, sm)
            # Spandrel piers above column capitals flanking the curved arch
            for side_s, tag in ((-1.0, "L"), (1.0, "R")):
                sx = cx + side_s * (0.5 * span - 0.16)
                add_box(
                    f"{name}_Spandrel{bi}{tag}",
                    xy=(sx, xy[1]),
                    size=(0.34, depth_t * 0.94, arch_r + 0.18),
                    z_base=pillar_h,
                    mat=sm,
                    bevel=0.008,
                )

    add_box(
        f"{name}_Entablature",
        xy=xy,
        size=(total_w + pillar_r * 3.0, depth_t * 1.08, lintel_h * 0.72),
        z_base=crown_z,
        mat=sm,
        bevel=0.014,
    )

    if include_backdrop:
        villa_m = pbr_mat(f"{name}_VillaWallMat", color=(0.88, 0.78, 0.62), roughness=0.76, polyhaven_tex="plastered_wall", uv_scale=0.9, tint_strength=0.45)
        roof_m = pbr_mat(f"{name}_TerraRoofMat", color=(0.68, 0.34, 0.20), roughness=0.65, polyhaven_tex="terracotta_floor_tiles", uv_scale=1.6, tint_strength=0.45)
        by = xy[1] + 5.2
        add_box(f"{name}_CourtyardBackVilla", xy=(xy[0], by), size=(total_w + 5.5, 0.35, 2.85), z_base=0.0, mat=villa_m, bevel=0.015)
        add_box(f"{name}_CourtyardRoofCoping", xy=(xy[0], by - 0.12), size=(total_w + 5.7, 0.55, 0.18), z_base=2.85, mat=roof_m, bevel=0.012)
        for tag, sx in (("L", -0.5 * total_w - 2.2), ("R", 0.5 * total_w + 2.2)):
            add_box(f"{name}_CourtyardSideWall{tag}", xy=(xy[0] + sx, xy[1] + 2.4), size=(0.35, 6.2, 2.45), z_base=0.0, mat=villa_m, bevel=0.015)
        # Warm front-fill courtyard bounce light so camera-facing columns are golden-lit instead of dark silhouettes
        ld = bpy.data.lights.new(f"{name}_FrontSunFill", type="AREA")
        ld.energy = 420.0
        ld.color = (1.0, 0.93, 0.80)
        ld.size = 6.0
        lo = bpy.data.objects.new(f"{name}_FrontSunFill", ld)
        bpy.context.scene.collection.objects.link(lo)
        lo.location = (xy[0] + 1.8, xy[1] - 3.6, 3.2)
        lo.rotation_euler = (math.radians(62.0), 0.0, math.radians(22.0))

    mark_structural([o for o in bpy.context.scene.objects if o not in before], is_aisle_arch=True)


def add_bed(
    name: str = "PlatformBed",
    xy: tuple[float, float] = (0.0, 0.95),
    size: tuple[float, float, float] = (1.75, 2.05, 0.50),
    rot_z_deg: float = 0.0,
    wood_mat: Any = None,
    linen_mat: Any = None,
    pillow_mat: Any = None,
) -> Any:
    """Build a grounded minimalist wooden platform bed with headboard, crisp linen mattress, and two pillows."""
    w, d, h = size
    wm = wood_mat or pbr_mat(f"{name}_WoodMat", color=(0.64, 0.48, 0.30), roughness=0.42, polyhaven_tex="wood_floor", uv_scale=1.5, tint_strength=0.35)
    lm = linen_mat or pbr_mat(f"{name}_LinenMat", color=(0.94, 0.93, 0.90), roughness=0.82, polyhaven_tex="fabric_pattern_07", uv_scale=3.0, tint_strength=0.55)
    pm = pillow_mat or pbr_mat(f"{name}_PillowMat", color=(0.96, 0.95, 0.93), roughness=0.84)
    base_h = 0.24
    matt_h = max(0.18, h - base_h)
    add_box(f"{name}_Frame", xy=xy, size=(w, d, base_h), z_base=0.0, rot_z_deg=rot_z_deg, mat=wm, bevel=0.015)
    add_box(
        f"{name}_Headboard",
        xy=_rot_xy(xy, 0.0, 0.5 * d - 0.04, rot_z_deg),
        size=(w + 0.04, 0.08, 1.05),
        z_base=0.0,
        rot_z_deg=rot_z_deg,
        mat=wm,
        bevel=0.015,
    )
    matt = add_box(
        f"{name}_Mattress",
        xy=_rot_xy(xy, 0.0, -0.03, rot_z_deg),
        size=(w - 0.08, d - 0.12, matt_h),
        z_base=base_h,
        rot_z_deg=rot_z_deg,
        mat=lm,
        bevel=0.03,
    )
    for tag, sx in (("L", -0.36), ("R", 0.36)):
        add_box(
            f"{name}_Pillow{tag}",
            xy=_rot_xy(xy, sx, 0.5 * d - 0.32, rot_z_deg),
            size=(0.58, 0.36, 0.14),
            z_base=base_h + matt_h,
            rot_z_deg=rot_z_deg,
            mat=pm,
            bevel=0.04,
        )
    return matt


def add_kitchen_island(
    name: str = "KitchenIsland",
    xy: tuple[float, float] = (0.0, 0.25),
    size: tuple[float, float, float] = (2.25, 0.95, 0.92),
    rot_z_deg: float = 0.0,
    counter_mat: Any = None,
    base_mat: Any = None,
) -> float:
    """Build a grounded modern waterfall marble kitchen island and return counter top `z_top`."""
    w, d, h = size
    cm = counter_mat or pbr_mat(f"{name}_MarbleMat", color=(0.93, 0.92, 0.90), roughness=0.18, polyhaven_tex="marble_01", uv_scale=1.2, tint_strength=0.25)
    bm = base_mat or pbr_mat(f"{name}_BaseMat", color=(0.76, 0.60, 0.40), roughness=0.45, polyhaven_tex="wood_floor", uv_scale=1.6, tint_strength=0.35)
    top_t = 0.06
    add_box(f"{name}_Cabinet", xy=xy, size=(w - 0.12, d - 0.16, h - top_t), z_base=0.0, rot_z_deg=rot_z_deg, mat=bm, bevel=0.008)
    add_box(f"{name}_Countertop", xy=xy, size=(w, d, top_t), z_base=h - top_t, rot_z_deg=rot_z_deg, mat=cm, bevel=0.010)
    for tag, sgn in (("L", -1.0), ("R", 1.0)):
        add_box(
            f"{name}_Waterfall{tag}",
            xy=_rot_xy(xy, sgn * (0.5 * w - 0.03), 0.0, rot_z_deg),
            size=(0.06, d, h - top_t),
            z_base=0.0,
            rot_z_deg=rot_z_deg,
            mat=cm,
            bevel=0.008,
        )
    return h


def add_cabinet_wall(
    name: str = "WallCabinetUnit",
    xy: tuple[float, float] = (0.0, 2.25),
    width: float = 4.2,
    depth: float = 0.58,
    height: float = 2.40,
    rot_z_deg: float = 0.0,
    wood_mat: Any = None,
    counter_mat: Any = None,
    **_extra: Any,
) -> Any:
    """Build a full-height modern oak kitchen back-wall cabinetry unit with pantry towers, recessed counter niche, and upper cabinets."""
    import bpy

    before = set(bpy.context.scene.objects)
    wm = wood_mat or pbr_mat(f"{name}_OakMat", color=(0.74, 0.57, 0.38), roughness=0.44, polyhaven_tex="wood_floor", uv_scale=1.5, tint_strength=0.35)
    cm = counter_mat or pbr_mat(f"{name}_StoneNicheMat", color=(0.91, 0.90, 0.88), roughness=0.26, polyhaven_tex="marble_01", uv_scale=1.2, tint_strength=0.25)
    pantry_w = min(0.72, width * 0.18)
    mid_w = max(1.2, width - 2.0 * pantry_w)
    for tag, sgn in (("L", -1.0), ("R", 1.0)):
        pxy = _rot_xy(xy, sgn * (0.5 * mid_w + 0.5 * pantry_w), 0.0, rot_z_deg)
        add_box(f"{name}_WallCabinetPantry{tag}", xy=pxy, size=(pantry_w - 0.01, depth, height), z_base=0.0, rot_z_deg=rot_z_deg, mat=wm, bevel=0.008)
    add_box(f"{name}_WallCabinetLower", xy=xy, size=(mid_w, depth, 0.88), z_base=0.0, rot_z_deg=rot_z_deg, mat=wm, bevel=0.008)
    counter = add_box(f"{name}_WallCabinetCounter", xy=xy, size=(mid_w, depth + 0.02, 0.04), z_base=0.88, rot_z_deg=rot_z_deg, mat=cm, bevel=0.006)
    add_box(
        f"{name}_WallCabinetSplash",
        xy=_rot_xy(xy, 0.0, 0.5 * depth - 0.03, rot_z_deg),
        size=(mid_w, 0.04, 0.62),
        z_base=0.92,
        rot_z_deg=rot_z_deg,
        mat=cm,
    )
    add_box(
        f"{name}_WallCabinetUpper",
        xy=_rot_xy(xy, 0.0, 0.10, rot_z_deg),
        size=(mid_w, depth * 0.66, max(0.55, height - 1.54)),
        z_base=1.54,
        rot_z_deg=rot_z_deg,
        mat=wm,
        bevel=0.008,
    )
    mark_structural([o for o in bpy.context.scene.objects if o not in before])
    return counter


def make_raked_gravel_mat(name: str = "ZenRakedGravelMat", color: tuple[float, float, float] = (0.78, 0.78, 0.76)):
    """Create a procedural raked zen-garden gravel material with 3D wave bump ripples."""
    import bpy

    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.88
    tc = nt.nodes.new("ShaderNodeTexCoord")
    wave = nt.nodes.new("ShaderNodeTexWave")
    wave.wave_type = "RINGS"
    wave.rings_direction = "Z"
    wave.inputs["Scale"].default_value = 16.0
    wave.inputs["Distortion"].default_value = 1.2
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.42
    bump.inputs["Distance"].default_value = 0.03
    nt.links.new(tc.outputs["Object"], wave.inputs["Vector"])
    nt.links.new(wave.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def add_shoji_wall(
    name: str = "ShojiWall",
    xy: tuple[float, float] = (0.0, 2.35),
    width: float = 5.4,
    height: float = 2.55,
    z_base: float = 0.0,
    wood_mat: Any = None,
    paper_mat: Any = None,
    include_eave_and_canopy: bool = True,
    **_extra: Any,
) -> None:
    """Build a traditional Japanese shoji pavilion wall with overhanging timber roof eave and lush garden tree canopy backdrop."""
    import bpy

    before = set(bpy.context.scene.objects)
    wm = wood_mat or pbr_mat(f"{name}_WoodMat", color=(0.42, 0.26, 0.14), roughness=0.48, polyhaven_tex="wood_floor_deck", uv_scale=1.5, tint_strength=0.35)
    dark_roof_m = pbr_mat(f"{name}_RoofMat", color=(0.16, 0.14, 0.13), roughness=0.62)
    pm = paper_mat or pbr_mat(f"{name}_PaperMat", color=(0.96, 0.93, 0.85), roughness=0.82, emission_strength=0.45)
    add_box(f"{name}_Panel", xy=xy, size=(width, 0.05, height), z_base=z_base, mat=pm)
    add_box(f"{name}_TopRail", xy=xy, size=(width + 0.12, 0.11, 0.10), z_base=z_base + height - 0.10, mat=wm)
    add_box(f"{name}_BotRail", xy=xy, size=(width + 0.12, 0.11, 0.08), z_base=z_base, mat=wm)
    for i in range(7):
        vx = xy[0] - 0.5 * width + i * (width / 6.0)
        add_box(f"{name}_VBar{i}", xy=(vx, xy[1] - 0.02), size=(0.04, 0.045, height), z_base=z_base, mat=wm)
    for j in range(1, 6):
        hz = z_base + j * (height / 6.0)
        add_box(f"{name}_HBar{j}", xy=(xy[0], xy[1] - 0.02), size=(width, 0.035, 0.028), z_base=hz, mat=wm)

    if include_eave_and_canopy:
        # Cantilevered Japanese timber roof eave + rafters
        add_box(f"{name}_RoofEave", xy=(xy[0], xy[1] - 0.35), size=(width + 1.2, 1.35, 0.14), z_base=z_base + height, mat=dark_roof_m, bevel=0.015)
        for ri in range(7):
            rx = xy[0] - 0.5 * width + ri * (width / 6.0)
            add_box(f"{name}_RoofRafter{ri}", xy=(rx, xy[1] - 0.32), size=(0.06, 1.25, 0.08), z_base=z_base + height - 0.08, mat=wm)
        # Side garden timber wall + lush green forest tree canopy rising behind the pavilion roof
        add_box(f"{name}_GardenWallR", xy=(xy[0] + 0.5 * width + 0.8, xy[1] - 0.6), size=(1.8, 0.18, 1.95), z_base=0.0, mat=wm)
        leaf_dark = pbr_mat(f"{name}_CanopyDarkMat", color=(0.14, 0.28, 0.12), roughness=0.78)
        leaf_mid = pbr_mat(f"{name}_CanopyMidMat", color=(0.22, 0.38, 0.16), roughness=0.74)
        trunk_m = pbr_mat(f"{name}_TrunkMat", color=(0.28, 0.20, 0.14), roughness=0.82)
        tree_specs = [
            (-2.2, xy[1] + 1.8, 3.4, 1.35, leaf_dark),
            (-0.4, xy[1] + 2.2, 3.8, 1.55, leaf_mid),
            (1.5, xy[1] + 1.7, 3.3, 1.40, leaf_dark),
            (2.6, xy[1] + 0.9, 2.9, 1.15, leaf_mid),
        ]
        for ti, (tx, ty, tz, tr, lmat) in enumerate(tree_specs):
            add_cyl(f"{name}_WindowTreeTrunk{ti}", xy=(tx, ty), radius=0.11, height=tz * 0.72, z_base=0.0, mat=trunk_m)
            add_sphere(f"{name}_WindowTreeCrownA{ti}", xy=(tx, ty), radius=tr, z_base=tz - tr * 1.1, mat=lmat)
            add_sphere(f"{name}_WindowTreeCrownB{ti}", xy=(tx + 0.45, ty - 0.2), radius=tr * 0.78, z_base=tz - tr * 0.85, mat=leaf_mid)
    mark_structural([o for o in bpy.context.scene.objects if o not in before])


def add_glass_conservatory(
    name: str = "Conservatory",
    width: float = 6.8,
    depth: float = 7.2,
    height: float = 3.6,
    floor_mat: Any = None,
    iron_mat: Any = None,
    include_border_plants: bool = True,
    **_extra: Any,
) -> None:
    """Build a Victorian barrel-vaulted wrought-iron & glass botanical conservatory with lush potted plant borders."""
    import bpy

    before = set(bpy.context.scene.objects)
    fm = floor_mat or pbr_mat(f"{name}_FloorMat", color=(0.56, 0.54, 0.50), roughness=0.68, polyhaven_tex="monastery_stone_floor", uv_scale=0.8, tint_strength=0.30)
    im = iron_mat or pbr_mat(f"{name}_IronMat", color=(0.11, 0.14, 0.12), metallic=0.82, roughness=0.34)
    glass_m = pbr_mat(f"{name}_GlassMat", color=(0.90, 0.95, 0.92), roughness=0.10, emission_strength=1.15)

    add_floor(f"{name}_RoomFloor", size=(width + 1.4, depth + 1.4), mat=fm)
    half_w = 0.5 * width
    back_y = 0.45 * depth
    side_cy = back_y - 0.5 * depth
    eave_h = height * 0.64
    vault_r = half_w

    # Bright daylight glass side/back walls
    panes = [
        add_box(f"{name}_WindowPaneBack", xy=(0.0, back_y), size=(width, 0.025, eave_h), z_base=0.0, mat=glass_m),
        add_box(f"{name}_WindowPaneLeft", xy=(-half_w, side_cy), size=(0.025, depth, eave_h), z_base=0.0, mat=glass_m),
        add_box(f"{name}_WindowPaneRight", xy=(half_w, side_cy), size=(0.025, depth, eave_h), z_base=0.0, mat=glass_m),
    ]
    mark_structural(panes, is_glass_or_border=True)

    # Wrought-iron vertical columns + curved semicircular barrel-vault roof ribs!
    n_bays = 6
    n_arc = 10
    arc_seg = (math.pi * vault_r) / n_arc * 1.08
    for bi in range(n_bays):
        by = back_y - bi * (depth / (n_bays - 1))
        add_box(f"{name}_WindowRibL{bi}", xy=(-half_w + 0.04, by), size=(0.07, 0.07, eave_h), z_base=0.0, mat=im)
        add_box(f"{name}_WindowRibR{bi}", xy=(half_w - 0.04, by), size=(0.07, 0.07, eave_h), z_base=0.0, mat=im)
        for ai in range(n_arc):
            theta = math.pi * (ai + 0.5) / n_arc
            ax = -vault_r * math.cos(theta)
            az = eave_h + (height - eave_h) * math.sin(theta)
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(ax, by, az), scale=(arc_seg, 0.06, 0.06))
            ao = bpy.context.active_object
            ao.name = f"{name}_WindowVaultRib{bi}_{ai}"
            ao.rotation_euler = (0.0, (theta - 0.5 * math.pi) * 0.65, 0.0)
            _assign_mat(ao, im)
    # Ridge purlins running lengthwise along the glass dome
    for pi, frac in enumerate((0.25, 0.5, 0.75)):
        th = math.pi * frac
        px = -vault_r * math.cos(th)
        pz = eave_h + (height - eave_h) * math.sin(th)
        add_box(f"{name}_WindowPurlin{pi}", xy=(px, side_cy), size=(0.05, depth, 0.05), z_base=pz, mat=im)
    for xi in range(7):
        bx = -half_w + xi * (width / 6.0)
        add_box(f"{name}_WindowBackPost{xi}", xy=(bx, back_y - 0.04), size=(0.06, 0.06, eave_h), z_base=0.0, mat=im)

    if include_border_plants:
        # Populate lush flanking terracotta & tropical foliage aisles (named with `WindowBorderPlant` so structural tag keeps physics clean)
        plant_catalog = ("potted_plant_01", "fern_02", "calathea_orbifolia_01", "potted_plant_02")
        border_slots = [
            (-2.65, -1.35, 1.05, 15), (-2.95, -0.55, 1.45, 70), (-2.55, 0.20, 0.92, 140),
            (-2.90, 1.05, 1.55, 210), (-2.60, 1.85, 1.15, 295), (-2.95, 2.45, 1.65, 40),
            (2.65, -1.35, 1.10, 45), (2.95, -0.55, 1.50, 120), (2.55, 0.20, 0.95, 200),
            (2.90, 1.05, 1.58, 260), (2.60, 1.85, 1.12, 320), (2.95, 2.45, 1.62, 85),
        ]
        for idx, (px, py, ph, prot) in enumerate(border_slots):
            pid = plant_catalog[idx % len(plant_catalog)]
            p_obj = place_asset(pid, name=f"{name}_WindowPlant{idx}", xy=(px, py), z_base=0.0, target_height=ph, rot_z_deg=prot)
            mark_structural(p_obj, is_glass_or_border=True)

    mark_structural([o for o in bpy.context.scene.objects if o not in before], is_aisle_arch=True)


def add_wall_art(
    name: str = "RoomWallArt",
    xy: tuple[float, float] = (0.0, 2.25),
    width: float = 1.1,
    height: float = 0.85,
    z_center: float = 1.65,
    rot_z_deg: float = 0.0,
    frame_mat: Any = None,
    canvas_mat: Any = None,
):
    """Hang a framed minimalist artwork flush on a wall."""
    fm = frame_mat or pbr_mat(f"{name}_FrameMat", color=(0.16, 0.13, 0.10), roughness=0.40)
    cm = canvas_mat or pbr_mat(f"{name}_CanvasMat", color=(0.86, 0.82, 0.74), roughness=0.82)
    z0 = z_center - 0.5 * height
    frame = add_box(f"{name}_Frame", xy=xy, size=(width, 0.04, height), z_base=z0, rot_z_deg=rot_z_deg, mat=fm, bevel=0.005)
    canvas = add_box(
        f"{name}_Canvas",
        xy=_rot_xy(xy, 0.0, -0.018, rot_z_deg),
        size=(width - 0.07, 0.015, height - 0.07),
        z_base=z0 + 0.035,
        rot_z_deg=rot_z_deg,
        mat=cm,
    )
    mark_structural([frame, canvas])
    return canvas


def _fix_imported_glb_materials(obj: Any, label_hint: str = "") -> None:
    """Repair glTF/trimesh Hunyuan3D-2 material quirks (`Metallic=1.0` black-metal bug, `KHR_materials_unlit`, vertex colors)."""
    import bpy

    low = f"{label_hint} {obj.name}".lower()
    is_metal = any(
        k in low for k in ("brass", "gold", "bronze", "chrome", "silver", "steel", "copper", "iron", "metal_lamp")
    )
    if any(k in low for k in ("bench", "table", "desk", "chair", "sofa", "bed", "shelf", "bookshelf", "island", "stool")):
        if not any(k in low for k in ("brass", "gold", "bronze")):
            is_metal = False

    target_metallic = 0.85 if is_metal else 0.04
    target_roughness = 0.24 if is_metal else 0.52

    vcol_name = None
    if hasattr(obj.data, "color_attributes") and len(obj.data.color_attributes) > 0:
        vcol_name = obj.data.color_attributes[0].name
    elif hasattr(obj.data, "vertex_colors") and len(obj.data.vertex_colors) > 0:
        vcol_name = obj.data.vertex_colors[0].name

    if len(obj.material_slots) == 0 or all(s.material is None for s in obj.material_slots):
        mat = bpy.data.materials.new(f"{obj.name}_HY3DMat")
        mat.use_nodes = True
        nt = mat.node_tree
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is not None:
            bsdf.inputs["Metallic"].default_value = target_metallic
            bsdf.inputs["Roughness"].default_value = target_roughness
            if vcol_name:
                vc = nt.nodes.new("ShaderNodeVertexColor")
                vc.layer_name = vcol_name
                nt.links.new(vc.outputs["Color"], bsdf.inputs["Base Color"])
        _assign_mat(obj, mat)
        return

    for slot in obj.material_slots:
        mat = slot.material
        if mat is None:
            continue
        mat = mat.copy()
        slot.material = mat
        mat.use_nodes = True
        nt = mat.node_tree
        if nt is None:
            continue

        out_node = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None)
        if out_node is None:
            out_node = nt.nodes.new("ShaderNodeOutputMaterial")

        tex_nodes = [n for n in nt.nodes if n.type == "TEX_IMAGE" and getattr(n, "image", None) is not None]
        albedo_tex = None
        for tn in tex_nodes:
            iname = (tn.image.name or "").lower()
            if not any(k in iname for k in ("normal", "norm", "rough", "metal", "orm")):
                albedo_tex = tn
                break
        if albedo_tex is None and tex_nodes:
            albedo_tex = tex_nodes[0]

        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is None:
            bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")

        for lk in list(out_node.inputs["Surface"].links):
            if lk.from_node != bsdf:
                nt.links.remove(lk)
        if not out_node.inputs["Surface"].is_linked:
            nt.links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])

        bc_in = bsdf.inputs["Base Color"]
        if albedo_tex is not None:
            try:
                albedo_tex.image.colorspace_settings.name = "sRGB"
            except Exception:
                pass
            if not bc_in.is_linked:
                nt.links.new(albedo_tex.outputs["Color"], bc_in)
            bc_in.default_value = (1.0, 1.0, 1.0, 1.0)
        elif not bc_in.is_linked and vcol_name:
            vc = nt.nodes.new("ShaderNodeVertexColor")
            vc.layer_name = vcol_name
            nt.links.new(vc.outputs["Color"], bc_in)
        elif not bc_in.is_linked:
            cur_c = bc_in.default_value
            if (cur_c[0] + cur_c[1] + cur_c[2]) < 0.12:
                bc_in.default_value = (0.62, 0.56, 0.48, 1.0)

        met_in = bsdf.inputs["Metallic"]
        rough_in = bsdf.inputs["Roughness"]
        if not is_metal:
            for lk in list(met_in.links):
                nt.links.remove(lk)
        met_in.default_value = target_metallic
        if not rough_in.is_linked:
            rough_in.default_value = target_roughness
        elif rough_in.default_value > 0.92 and not is_metal:
            rough_in.default_value = target_roughness

        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = 0.5


def resolve_collisions(margin: float = 0.028, max_iters: int = 30) -> int:
    """Deterministically push overlapping movable 3D furniture assemblies apart & off walls (`collision_pairs -> 0`)."""
    import bpy
    from mathutils import Vector

    scene = bpy.context.scene
    bpy.context.view_layer.update()
    meshes = [o for o in scene.objects if o.type == "MESH" and not o.hide_render]
    if len(meshes) < 2:
        return 0

    def _is_struct(o: Any) -> bool:
        return bool(o.get("is_structural", False))

    def _is_floor_like(o: Any, ab: tuple[float, float, float, float, float, float]) -> bool:
        return bool(o.get("is_floor_like", False)) or bool(o.get("is_rug", False)) or ab[5] <= 0.04

    def _world_aabb(o: Any) -> tuple[float, float, float, float, float, float]:
        pts = [o.matrix_world @ Vector(c) for c in o.bound_box]
        xs = [p.x for p in pts]
        ys = [p.y for p in pts]
        zs = [p.z for p in pts]
        return (min(xs), max(xs), min(ys), max(ys), min(zs), max(zs))

    groups: dict[str, list[Any]] = {}
    struct_objs: list[Any] = []
    for o in meshes:
        if _is_struct(o):
            struct_objs.append(o)
        else:
            gkey = o.name.split("_", 1)[0] if "_" in o.name else o.name
            groups.setdefault(gkey, []).append(o)

    if not groups:
        return 0

    def _group_aabb(g_objs: list[Any]) -> tuple[float, float, float, float, float, float]:
        boxes = [_world_aabb(o) for o in g_objs]
        return (
            min(b[0] for b in boxes),
            max(b[1] for b in boxes),
            min(b[2] for b in boxes),
            max(b[3] for b in boxes),
            min(b[4] for b in boxes),
            max(b[5] for b in boxes),
        )

    def _translate_group(g_objs: list[Any], dx: float, dy: float) -> None:
        for o in g_objs:
            o.location.x += dx
            o.location.y += dy

    nudges = 0
    eps = 0.012
    g_keys = list(groups.keys())
    has_aisle_arch = any(bool(o.get("is_aisle_arch", False)) for o in meshes)

    def _is_foliage_group(gk: str) -> bool:
        gl = gk.lower()
        return any(k in gl for k in ("plant", "fern", "palm", "olive", "foliage", "pot", "shrub"))

    # In conservatory/colonnade walkway scenes, keep movable potted plants out of the central foreground walkway (`|x| < 1.18`)
    if has_aisle_arch:
        for gk in g_keys:
            if not _is_foliage_group(gk):
                continue
            ax0, ax1, ay0, ay1, az0, az1 = _group_aabb(groups[gk])
            if az0 > 0.08:
                continue  # Skip tabletop plants
            acx, acy = 0.5 * (ax0 + ax1), 0.5 * (ay0 + ay1)
            if abs(acx) < 1.18 and acy < 1.75:
                target_cx = (-1.32 if acx < 0.0 else 1.32) if abs(acx) > 0.05 else (-1.32 if (hash(gk) % 2 == 0) else 1.32)
                _translate_group(groups[gk], target_cx - acx, 0.0)
                nudges += 1

    for _it in range(max_iters):
        bpy.context.view_layer.update()
        moved_any = False
        g_boxes = {k: _group_aabb(groups[k]) for k in g_keys}

        parent_of: dict[str, str] = {}
        for ck in g_keys:
            cx0, cx1, cy0, cy1, cz0, cz1 = g_boxes[ck]
            if cz0 <= 0.06:
                continue
            for pk in g_keys:
                if ck == pk:
                    continue
                px0, px1, py0, py1, pz0, pz1 = g_boxes[pk]
                if (min(cx1, px1) - max(cx0, px0) > 0.02) and (min(cy1, py1) - max(cy0, py0) > 0.02) and abs(cz0 - pz1) <= 0.09:
                    parent_of[ck] = pk
                    break

        for gk in g_keys:
            if gk in parent_of:
                continue
            ax0, ax1, ay0, ay1, az0, az1 = g_boxes[gk]
            for so in struct_objs:
                sb = _world_aabb(so)
                if _is_floor_like(so, sb):
                    continue
                bx0, bx1, by0, by1, bz0, bz1 = sb
                ox = min(ax1, bx1) - max(ax0, bx0)
                oy = min(ay1, by1) - max(ay0, by0)
                oz = min(az1, bz1) - max(az0, bz0)
                if ox > eps and oy > eps and oz > eps:
                    acx, acy = 0.5 * (ax0 + ax1), 0.5 * (ay0 + ay1)
                    bcx, bcy = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
                    if ox < oy:
                        sgn = 1.0 if acx >= bcx else -1.0
                        dx, dy = sgn * (ox + margin), 0.0
                    else:
                        sgn = 1.0 if acy >= bcy else -1.0
                        dx, dy = 0.0, sgn * (oy + margin)
                    _translate_group(groups[gk], dx, dy)
                    for child_k, par_k in parent_of.items():
                        if par_k == gk:
                            _translate_group(groups[child_k], dx, dy)
                    g_boxes[gk] = (ax0 + dx, ax1 + dx, ay0 + dy, ay1 + dy, az0, az1)
                    ax0, ax1, ay0, ay1, az0, az1 = g_boxes[gk]
                    moved_any = True
                    nudges += 1

        for i in range(len(g_keys)):
            ki = g_keys[i]
            for j in range(i + 1, len(g_keys)):
                kj = g_keys[j]
                if parent_of.get(ki) == kj or parent_of.get(kj) == ki:
                    continue
                ax0, ax1, ay0, ay1, az0, az1 = g_boxes[ki]
                bx0, bx1, by0, by1, bz0, bz1 = g_boxes[kj]
                if abs(az0 - bz1) <= 0.07 or abs(bz0 - az1) <= 0.07:
                    continue
                ox = min(ax1, bx1) - max(ax0, bx0)
                oy = min(ay1, by1) - max(ay0, by0)
                oz = min(az1, bz1) - max(az0, bz0)
                if ox > eps and oy > eps and oz > eps:
                    vol_i = max(0.01, (ax1 - ax0) * (ay1 - ay0) * (az1 - az0))
                    vol_j = max(0.01, (bx1 - bx0) * (by1 - by0) * (bz1 - bz0))
                    wi = vol_j / (vol_i + vol_j)
                    wj = vol_i / (vol_i + vol_j)
                    acx, acy = 0.5 * (ax0 + ax1), 0.5 * (ay0 + ay1)
                    bcx, bcy = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
                    both_foliage = has_aisle_arch and (_is_foliage_group(ki) or _is_foliage_group(kj))
                    # In aisle scenes, separate flanking plants along Y (aisle depth) rather than shoving them into the center walkway!
                    if (not both_foliage) and ox <= oy:
                        sgn = -1.0 if acx <= bcx else 1.0
                        sep = ox + margin
                        dxi, dyi = sgn * sep * wi, 0.0
                        dxj, dyj = -sgn * sep * wj, 0.0
                    else:
                        sgn = -1.0 if acy <= bcy else 1.0
                        sep = oy + margin
                        dxi, dyi = 0.0, sgn * sep * wi
                        dxj, dyj = 0.0, -sgn * sep * wj
                    _translate_group(groups[ki], dxi, dyi)
                    _translate_group(groups[kj], dxj, dyj)
                    for child_k, par_k in parent_of.items():
                        if par_k == ki:
                            _translate_group(groups[child_k], dxi, dyi)
                        elif par_k == kj:
                            _translate_group(groups[child_k], dxj, dyj)
                    g_boxes[ki] = (ax0 + dxi, ax1 + dxi, ay0 + dyi, ay1 + dyi, az0, az1)
                    g_boxes[kj] = (bx0 + dxj, bx1 + dxj, by0 + dyj, by1 + dyj, bz0, bz1)
                    moved_any = True
                    nudges += 1

        if not moved_any:
            break

    bpy.context.view_layer.update()
    return nudges


def _import_and_ground_glb(
    glb_path: Path,
    name: str,
    xy: tuple[float, float] = (0.0, 0.0),
    z_base: float = 0.0,
    target_height: Optional[float] = None,
    rot_z_deg: float = 0.0,
    tint_color: Optional[tuple[float, float, float]] = None,
    tint_strength: float = 0.65,
):
    import bpy
    from mathutils import Vector

    before = set(bpy.context.scene.objects)
    bpy.ops.import_scene.gltf(filepath=str(glb_path))
    new_objs = [o for o in bpy.context.scene.objects if o not in before]
    new_meshes = [o for o in new_objs if o.type == "MESH"]
    non_mesh_names = [o.name for o in new_objs if o.type != "MESH"]
    if not new_meshes:
        raise RuntimeError(f"Imported GLTF '{glb_path}' contained no meshes.")

    bpy.ops.object.select_all(action="DESELECT")
    for m in new_meshes:
        m.select_set(True)
    bpy.context.view_layer.objects.active = new_meshes[0]
    if len(new_meshes) > 1:
        bpy.ops.object.join()
    obj = bpy.context.view_layer.objects.active
    for oname in non_mesh_names:
        rem = bpy.data.objects.get(oname)
        if rem is not None and rem != obj:
            bpy.data.objects.remove(rem, do_unlink=True)

    obj.name = name
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    bpy.ops.object.origin_set(type="ORIGIN_GEOMETRY", center="BOUNDS")
    bpy.context.view_layer.update()

    corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    min_z = min(c.z for c in corners)
    max_z = max(c.z for c in corners)
    cur_h = max(max_z - min_z, 1e-4)

    scale_f = (target_height / cur_h) if target_height is not None else 1.0
    obj.scale = (scale_f, scale_f, scale_f)
    _set_yaw_deg(obj, rot_z_deg)
    bpy.context.view_layer.update()

    corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    cx = 0.5 * (min(c.x for c in corners) + max(c.x for c in corners))
    cy = 0.5 * (min(c.y for c in corners) + max(c.y for c in corners))
    mz = min(c.z for c in corners)
    obj.location = (
        obj.location.x + (xy[0] - cx),
        obj.location.y + (xy[1] - cy),
        obj.location.z + (z_base - mz),
    )
    bpy.context.view_layer.update()

    _fix_imported_glb_materials(obj, label_hint=name)
    if tint_color is not None:
        _tint_imported_materials(obj, tint_color=tint_color, strength=tint_strength)
    return obj


def place_hunyuan_asset(
    image_or_glb: str | Path,
    name: str = "HunyuanHeroAsset",
    xy: tuple[float, float] = (0.0, 0.0),
    z_base: float = 0.0,
    target_height: Optional[float] = None,
    rot_z_deg: float = 0.0,
    crop_box: Optional[tuple[float, float, float, float]] = None,
    tint_color: Optional[tuple[float, float, float]] = None,
    tint_strength: float = 0.65,
    fallback_asset: Optional[str] = None,
    fallback_fn: Optional[Callable[[], Any]] = None,
):
    """Generate a custom 3D `.glb` mesh via Hunyuan3D-2 from a reference image/crop and place it grounded in Blender."""
    try:
        src = Path(image_or_glb)
        if src.suffix.lower() in (".glb", ".gltf") and src.exists():
            glb_path = src
        else:
            from blender_env.hunyuan3d import crop_hero_object, generate_hunyuan3d_glb

            inp = crop_hero_object(src, box_norm=crop_box) if crop_box is not None else src
            glb_path = generate_hunyuan3d_glb(inp)
        return _import_and_ground_glb(
            glb_path=glb_path,
            name=name,
            xy=xy,
            z_base=z_base,
            target_height=target_height,
            rot_z_deg=rot_z_deg,
            tint_color=tint_color,
            tint_strength=tint_strength,
        )
    except Exception:
        if fallback_asset:
            return place_asset(
                fallback_asset,
                name=name,
                xy=xy,
                z_base=z_base,
                target_height=target_height,
                rot_z_deg=rot_z_deg,
                tint_color=tint_color,
                tint_strength=tint_strength,
                fallback_fn=fallback_fn,
            )
        if callable(fallback_fn):
            return fallback_fn()
        raise


def place_glb(
    glb_path: str | Path,
    name: Optional[str] = None,
    xy: tuple[float, float] = (0.0, 0.0),
    z_base: float = 0.0,
    target_height: Optional[float] = None,
    rot_z_deg: float = 0.0,
    tint_color: Optional[tuple[float, float, float]] = None,
    tint_strength: float = 0.65,
    **_extra: Any,
):
    """Import any local `.glb`/`.gltf` mesh (e.g. Hunyuan3D-2 output), center at `xy`, scale, and ground at `z_base`."""
    import bpy
    from mathutils import Vector

    p = Path(glb_path)
    if not p.exists():
        # Graceful fallback to Poly Haven catalog if a hallucinated/missing GLB path is passed
        return place_asset(
            query_or_id=name or p.stem,
            name=name or p.stem,
            xy=xy,
            z_base=z_base,
            target_height=target_height,
            rot_z_deg=rot_z_deg,
            tint_color=tint_color,
            tint_strength=tint_strength,
        )

    before = set(bpy.context.scene.objects)
    bpy.ops.import_scene.gltf(filepath=str(p))
    new_objs = [o for o in bpy.context.scene.objects if o not in before]
    new_meshes = [o for o in new_objs if o.type == "MESH"]
    non_mesh_names = [o.name for o in new_objs if o.type != "MESH"]
    if not new_meshes:
        raise RuntimeError(f"Imported GLB '{p.name}' contained no meshes.")

    bpy.ops.object.select_all(action="DESELECT")
    for m in new_meshes:
        m.select_set(True)
    bpy.context.view_layer.objects.active = new_meshes[0]
    if len(new_meshes) > 1:
        bpy.ops.object.join()
    obj = bpy.context.view_layer.objects.active
    for oname in non_mesh_names:
        rem = bpy.data.objects.get(oname)
        if rem is not None and rem != obj:
            bpy.data.objects.remove(rem, do_unlink=True)

    obj.name = name or f"GLB_{p.stem}"
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    bpy.ops.object.origin_set(type="ORIGIN_GEOMETRY", center="BOUNDS")
    bpy.context.view_layer.update()

    corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    cur_h = max(max(c.z for c in corners) - min(c.z for c in corners), 1e-4)
    scale_f = (target_height / cur_h) if target_height is not None else 1.0
    obj.scale = (scale_f, scale_f, scale_f)
    _set_yaw_deg(obj, rot_z_deg)
    bpy.context.view_layer.update()

    corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    cx = 0.5 * (min(c.x for c in corners) + max(c.x for c in corners))
    cy = 0.5 * (min(c.y for c in corners) + max(c.y for c in corners))
    mz = min(c.z for c in corners)
    obj.location = (
        obj.location.x + (xy[0] - cx),
        obj.location.y + (xy[1] - cy),
        obj.location.z + (z_base - mz),
    )
    bpy.context.view_layer.update()

    _fix_imported_glb_materials(obj, label_hint=name or p.stem)
    if tint_color is not None:
        _tint_imported_materials(obj, tint_color=tint_color, strength=tint_strength)
    return obj


def generate_asset(
    prompt: str,
    name: Optional[str] = None,
    xy: tuple[float, float] = (0.0, 0.0),
    z_base: float = 0.0,
    target_height: Optional[float] = 0.8,
    rot_z_deg: float = 0.0,
    image_path: Optional[str | Path] = None,
    tint_color: Optional[tuple[float, float, float]] = None,
    tint_strength: float = 0.65,
    fallback_asset: Optional[str] = None,
    fallback_fn: Optional[Callable[[], Any]] = None,
):
    """Mode B: Generate a bespoke 3D asset via Hunyuan3D-2 (cached by hash), falling back cleanly to Poly Haven."""
    glb_path: Optional[Path] = None
    try:
        import importlib.util as _ilu

        hy_path = Path(__file__).resolve().parent / "hunyuan3d.py"
        if hy_path.exists():
            spec = _ilu.spec_from_file_location("hunyuan3d", str(hy_path))
            if spec and spec.loader:
                hy_mod = _ilu.module_from_spec(spec)
                spec.loader.exec_module(hy_mod)
                glb_path = hy_mod.generate_or_fetch_glb(prompt=prompt, image_path=image_path)
    except Exception:
        glb_path = None

    if glb_path is not None and glb_path.exists():
        return place_glb(
            glb_path=glb_path,
            name=name or f"HY3D_{glb_path.stem[:8]}",
            xy=xy,
            z_base=z_base,
            target_height=target_height,
            rot_z_deg=rot_z_deg,
            tint_color=tint_color,
            tint_strength=tint_strength,
        )

    # Graceful fallback to Poly Haven catalog (fast & zero-crash during GRPO rollouts)
    return place_asset(
        query_or_id=fallback_asset or prompt,
        name=name,
        xy=xy,
        z_base=z_base,
        target_height=target_height,
        rot_z_deg=rot_z_deg,
        tint_color=tint_color,
        tint_strength=tint_strength,
        fallback_fn=fallback_fn,
    )


def place_asset(
    query_or_id: str,
    name: Optional[str] = None,
    xy: tuple[float, float] = (0.0, 0.0),
    z_base: float = 0.0,
    target_height: Optional[float] = None,
    rot_z_deg: float = 0.0,
    tint_color: Optional[tuple[float, float, float]] = None,
    tint_strength: float = 0.65,
    resolution: str = "1k",
    fallback_fn: Optional[Callable[[], Any]] = None,
    **_extra: Any,
):
    """High-level semantic wrapper around `place_polyhaven_model` (e.g. `sl.place_asset('dining_chair', ...)`)."""
    return place_polyhaven_model(
        asset_id=query_or_id,
        name=name,
        xy=xy,
        z_base=z_base,
        target_height=target_height,
        rot_z_deg=rot_z_deg,
        tint_color=tint_color,
        tint_strength=tint_strength,
        resolution=resolution,
        fallback_fn=fallback_fn,
    )


def __getattr__(attr_name: str):
    """Graceful fallback for minor hallucinated `sl.add_*` helpers (e.g. `sl.add_granite_paver` -> `add_box`)."""
    if attr_name.startswith("add_"):
        def _generic_add(name: str = attr_name, xy: tuple[float, float] = (0.0, 0.0), size: tuple[float, float, float] = (1.0, 1.0, 0.2), z_base: float = 0.0, mat: Any = None, **kwargs: Any):
            if len(size) == 2:
                size = (float(size[0]), float(size[1]), float(kwargs.get("height", 0.12)))
            return add_box(name=name, xy=xy, size=size, z_base=z_base, mat=mat, bevel=float(kwargs.get("bevel", 0.008)))

        return _generic_add
    raise AttributeError(f"module 'scene_lib' has no attribute '{attr_name}'")
