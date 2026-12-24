"""High-level Blender 4.2 scene construction & Poly Haven CC0 asset library (`scene_lib`).

Designed for both:
  1. Offline / write-through SSD caching of CC0 Poly Haven HDRIs, PBR textures, and GLTF 3D models.
  2. Concise, physically grounded agent scripts inside headless Blender (`import scene_lib as sl`),
     where every primitive, furniture assembly, and imported 3D asset is guaranteed flush at `z_base`.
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

# Curated CC0 Poly Haven asset IDs (fast 1k downloads for RL rollouts, 4k optional for hero renders)
POLYHAVEN_HDRIS: tuple[str, ...] = (
    "studio_small_09",
    "brown_photostudio_02",
    "kloofendal_48d_partly_cloudy_puresky",
    "sunflowers_puresky",
    "photo_studio_loft_hall",
)

POLYHAVEN_TEXTURES: tuple[str, ...] = (
    "wood_floor_deck",
    "plastered_wall",
    "concrete_floor_02",
    "dark_wood",
    "limestone_wall",
    "fabric_pattern_07",
)

POLYHAVEN_MODELS: tuple[str, ...] = (
    "brass_vase_01",
    "mid_century_lounge_chair",
    "coffee_table_round_01",
    "wooden_table_02",
    "standing_picture_frame_01",
)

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


# ---------------------------------------------------------------------------
# Blender (`bpy`) High-Level Scene Builders (used inside headless Blender)
# ---------------------------------------------------------------------------


def set_hdri(
    asset_id: str = "studio_small_09",
    strength: float = 1.0,
    rotation_z_deg: float = 0.0,
    sun_energy: float = 2.8,
    sun_rot_deg: tuple[float, float, float] = (48.0, 14.0, 32.0),
    fallback_sky: tuple[float, float, float] = (0.46, 0.52, 0.62),
    resolution: str = "1k",
) -> None:
    """Configure World lighting with a CC0 Poly Haven HDRI (or clean sky fallback) + key directional sun."""
    import bpy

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
            hdr_path = fetch_polyhaven_hdri(asset_id=asset_id, resolution=resolution)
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
        so = bpy.data.objects.new("KeySun", sd)
        bpy.context.scene.collection.objects.link(so)
        so.rotation_euler = tuple(math.radians(a) for a in sun_rot_deg)


def set_camera(
    location: tuple[float, float, float] = (4.2, -4.4, 2.8),
    target: tuple[float, float, float] = (0.0, 0.0, 0.85),
    lens: float = 42.0,
    name: str = "SceneCam",
):
    """Create and aim the active scene camera."""
    import bpy
    from mathutils import Vector

    cd = bpy.data.cameras.new(name)
    cd.lens = lens
    co = bpy.data.objects.new(name, cd)
    bpy.context.scene.collection.objects.link(co)
    co.location = location
    co.rotation_euler = (Vector(target) - co.location).to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.camera = co
    return co


def pbr_mat(
    name: str,
    color: tuple[float, float, float] = (0.7, 0.7, 0.7),
    metallic: float = 0.0,
    roughness: float = 0.45,
    polyhaven_tex: Optional[str] = None,
    uv_scale: float = 2.0,
    resolution: str = "1k",
):
    """Create a Principled BSDF PBR material, optionally backed by CC0 Poly Haven image textures."""
    import bpy

    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness

    if polyhaven_tex and os.environ.get("BLENDER_OFFLINE", "0") != "1":
        try:
            maps = fetch_polyhaven_texture(polyhaven_tex, resolution=resolution)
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


def add_box(
    name: str,
    xy: tuple[float, float] = (0.0, 0.0),
    size: tuple[float, float, float] = (1.0, 1.0, 1.0),
    z_base: float = 0.0,
    rot_z_deg: float = 0.0,
    mat: Any = None,
):
    """Add a box whose bottom rests flush at `z_base`."""
    import bpy

    w, d, h = size
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(xy[0], xy[1], z_base + 0.5 * h), scale=(w, d, h))
    obj = bpy.context.active_object
    obj.name = name
    obj.rotation_euler = (0.0, 0.0, math.radians(rot_z_deg))
    _assign_mat(obj, mat)
    return obj


def add_cyl(
    name: str,
    xy: tuple[float, float] = (0.0, 0.0),
    radius: float = 0.4,
    height: float = 0.8,
    z_base: float = 0.0,
    vertices: int = 40,
    mat: Any = None,
):
    """Add a smooth cylinder whose bottom rests flush at `z_base`."""
    import bpy

    bpy.ops.mesh.primitive_cylinder_add(
        vertices=vertices, radius=radius, depth=height, location=(xy[0], xy[1], z_base + 0.5 * height)
    )
    obj = bpy.context.active_object
    obj.name = name
    _assign_mat(obj, mat)
    return obj


def add_sphere(
    name: str,
    xy: tuple[float, float] = (0.0, 0.0),
    radius: float = 0.25,
    z_base: float = 0.0,
    mat: Any = None,
):
    """Add a smooth UV sphere whose bottom rests flush at `z_base`."""
    import bpy

    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=40, ring_count=24, radius=radius, location=(xy[0], xy[1], z_base + radius)
    )
    obj = bpy.context.active_object
    obj.name = name
    bpy.ops.object.shade_smooth()
    _assign_mat(obj, mat)
    return obj


def add_floor(
    name: str = "RoomFloor",
    size: tuple[float, float] = (8.0, 8.0),
    mat: Any = None,
):
    """Add a ground floor slab whose top surface is flush at `Z = 0.0`."""
    return add_box(name=name, xy=(0.0, 0.0), size=(size[0], size[1], 0.10), z_base=-0.10, mat=mat)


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
    return add_box(name=name, xy=xy, size=(width, thickness, height), z_base=0.0, rot_z_deg=rot_z_deg, mat=mat)


def add_table(
    name: str = "DiningTable",
    xy: tuple[float, float] = (0.0, 0.0),
    size: tuple[float, float, float] = (1.5, 0.95, 0.78),
    top_thick: float = 0.06,
    leg_w: float = 0.07,
    top_mat: Any = None,
    leg_mat: Any = None,
) -> float:
    """Build a physically grounded 4-legged table resting on `Z=0` and return tabletop `z_top`."""
    w, d, h = size
    leg_h = max(0.1, h - top_thick)
    lm = leg_mat or top_mat
    dx = 0.5 * w - leg_w
    dy = 0.5 * d - leg_w
    for idx, (sx, sy) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1))):
        add_box(f"{name}_Leg{idx}", xy=(xy[0] + sx * dx, xy[1] + sy * dy), size=(leg_w, leg_w, leg_h), z_base=0.0, mat=lm)
    add_box(f"{name}_Top", xy=xy, size=(w, d, top_thick), z_base=leg_h, mat=top_mat)
    return h


def add_chair(
    name: str = "Chair",
    xy: tuple[float, float] = (-1.15, 0.0),
    rot_z_deg: float = 0.0,
    seat_mat: Any = None,
    leg_mat: Any = None,
) -> None:
    """Build a physically grounded chair (4 legs + seat + backrest) resting flush on `Z=0`."""
    rad = math.radians(rot_z_deg)
    ca, sa = math.cos(rad), math.sin(rad)

    def _rot(lx: float, ly: float) -> tuple[float, float]:
        return (xy[0] + lx * ca - ly * sa, xy[1] + lx * sa + ly * ca)

    lm = leg_mat or seat_mat
    for idx, (lx, ly) in enumerate(((-0.20, -0.20), (0.20, -0.20), (-0.20, 0.20), (0.20, 0.20))):
        add_box(f"{name}_Leg{idx}", xy=_rot(lx, ly), size=(0.05, 0.05, 0.44), z_base=0.0, rot_z_deg=rot_z_deg, mat=lm)
    add_box(f"{name}_Seat", xy=xy, size=(0.48, 0.48, 0.06), z_base=0.44, rot_z_deg=rot_z_deg, mat=seat_mat)
    add_box(f"{name}_Back", xy=_rot(0.0, 0.21), size=(0.48, 0.06, 0.42), z_base=0.50, rot_z_deg=rot_z_deg, mat=seat_mat)


def add_sofa(
    name: str = "Sofa",
    xy: tuple[float, float] = (0.0, 1.15),
    width: float = 2.2,
    depth: float = 0.85,
    seat_h: float = 0.44,
    back_h: float = 0.46,
    mat: Any = None,
) -> None:
    """Build a grounded sofa with seat, backrest, and left/right armrests."""
    add_box(f"{name}_Seat", xy=xy, size=(width, depth, seat_h), z_base=0.0, mat=mat)
    add_box(f"{name}_Back", xy=(xy[0], xy[1] + 0.5 * depth - 0.11), size=(width, 0.22, back_h), z_base=seat_h, mat=mat)
    arm_w = 0.18
    for side, sgn in (("L", -1.0), ("R", 1.0)):
        add_box(
            f"{name}_Arm{side}",
            xy=(xy[0] + sgn * (0.5 * width - 0.5 * arm_w), xy[1] - 0.11),
            size=(arm_w, depth - 0.22, 0.22),
            z_base=seat_h,
            mat=mat,
        )


def add_floor_lamp(
    name: str = "FloorLamp",
    xy: tuple[float, float] = (1.55, 1.15),
    height: float = 1.85,
    metal_mat: Any = None,
    shade_mat: Any = None,
) -> None:
    """Build a grounded standing floor lamp (base + pole + shade)."""
    add_cyl(f"{name}_Base", xy=xy, radius=0.22, height=0.06, z_base=0.0, mat=metal_mat)
    pole_h = max(0.5, height - 0.42)
    add_cyl(f"{name}_Pole", xy=xy, radius=0.035, height=pole_h, z_base=0.06, mat=metal_mat)
    add_cyl(f"{name}_Shade", xy=xy, radius=0.26, height=0.36, z_base=0.06 + pole_h, mat=shade_mat)


def add_arch(
    name: str = "Arch",
    xy: tuple[float, float] = (0.0, 0.45),
    span: float = 2.3,
    pillar_h: float = 2.2,
    pillar_r: float = 0.24,
    lintel_h: float = 0.36,
    mat: Any = None,
) -> None:
    """Build a grounded two-pillar architectural arch with overhead lintel."""
    half = 0.5 * span
    add_cyl(f"{name}_PillarL", xy=(xy[0] - half, xy[1]), radius=pillar_r, height=pillar_h, z_base=0.0, mat=mat)
    add_cyl(f"{name}_PillarR", xy=(xy[0] + half, xy[1]), radius=pillar_r, height=pillar_h, z_base=0.0, mat=mat)
    add_box(
        f"{name}_Lintel",
        xy=xy,
        size=(span + 2.0 * pillar_r + 0.18, pillar_r * 2.4, lintel_h),
        z_base=pillar_h,
        mat=mat,
    )


def place_polyhaven_model(
    asset_id: str,
    name: Optional[str] = None,
    xy: tuple[float, float] = (0.0, 0.0),
    z_base: float = 0.0,
    target_height: Optional[float] = None,
    rot_z_deg: float = 0.0,
    resolution: str = "1k",
    fallback_fn: Optional[Callable[[], Any]] = None,
):
    """Import a real CC0 Poly Haven GLTF 3D model, center at `xy`, scale to `target_height`, and ground at `z_base`."""
    import bpy
    from mathutils import Vector

    if os.environ.get("BLENDER_OFFLINE", "0") == "1":
        return fallback_fn() if callable(fallback_fn) else None

    try:
        gltf_path = fetch_polyhaven_model(asset_id=asset_id, resolution=resolution)
        before = set(bpy.context.scene.objects)
        bpy.ops.import_scene.gltf(filepath=str(gltf_path))
        new_objs = [o for o in bpy.context.scene.objects if o not in before]
        new_meshes = [o for o in new_objs if o.type == "MESH"]
        if not new_meshes:
            raise RuntimeError(f"Imported GLTF '{asset_id}' contained no meshes.")

        # Join multi-part imported meshes into one clean grounded mesh object so physics/BVH treats it as a unit
        bpy.ops.object.select_all(action="DESELECT")
        for m in new_meshes:
            m.select_set(True)
        bpy.context.view_layer.objects.active = new_meshes[0]
        if len(new_meshes) > 1:
            bpy.ops.object.join()
        obj = bpy.context.view_layer.objects.active
        # Remove any leftover empties from GLTF hierarchy
        for o in new_objs:
            if o != obj and o.name in bpy.data.objects:
                bpy.data.objects.remove(o, do_unlink=True)

        obj.name = name or f"PH_{asset_id}"
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
        bpy.context.view_layer.update()

        corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
        min_x = min(c.x for c in corners)
        max_x = max(c.x for c in corners)
        min_y = min(c.y for c in corners)
        max_y = max(c.y for c in corners)
        min_z = min(c.z for c in corners)
        max_z = max(c.z for c in corners)
        cur_h = max(max_z - min_z, 1e-4)

        scale_f = (target_height / cur_h) if target_height is not None else 1.0
        obj.scale = (scale_f, scale_f, scale_f)
        obj.rotation_euler = (0.0, 0.0, math.radians(rot_z_deg))
        bpy.context.view_layer.update()

        # Recompute world AABB after scaling & rotation and snap bottom flush to z_base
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
        return obj
    except Exception:
        if callable(fallback_fn):
            return fallback_fn()
        raise
