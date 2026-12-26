"""Headless Blender (`bpy`) execution sandbox, GPU Cycles OptiX renderer,
verifiable 3D physics + camera-occlusion checks, and write-through Poly Haven CC0 cache.

Works identically on Vast.ai headless Linux containers, WSL2 (`blender -b`, zero X11 required), and Windows.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import textwrap
from typing import Any, Optional
import urllib.request


DEFAULT_CACHE_DIR = Path(
    os.environ.get("BLENDER_ASSET_CACHE", Path.home() / ".cache" / "blender_rl_assets")
)


@dataclass
class BlenderSceneResult:
    ok: bool
    error: Optional[str] = None
    render_path: Optional[str] = None
    top_render_path: Optional[str] = None
    depth_render_path: Optional[str] = None
    mesh_count: int = 0
    material_count: int = 0
    light_count: int = 0
    has_world_lighting: bool = False
    object_names: list[str] = field(default_factory=list)
    material_names: list[str] = field(default_factory=list)
    floating_ratio: float = 1.0
    collision_pairs: int = 0
    camera_visible_ratio: float = 0.0
    camera_unoccluded_ratio: float = 0.0
    physics_reward: float = 0.0
    diagnostics: Optional[dict[str, Any]] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def find_blender_binary() -> str:
    """Locate `blender` CLI across Linux (`/usr/local/bin/blender`, `/opt/blender/blender`) and Windows installs."""
    env_bin = os.environ.get("BLENDER_BIN")
    if env_bin and Path(env_bin).exists():
        return env_bin
    which_bin = shutil.which("blender")
    if which_bin:
        return which_bin
    for unix_path in ("/usr/local/bin/blender", "/opt/blender/blender"):
        if Path(unix_path).exists():
            return unix_path
    if os.name == "nt":
        prog = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Blender Foundation"
        if prog.exists():
            candidates = sorted(prog.glob("Blender*/blender.exe"), reverse=True)
            if candidates:
                return str(candidates[0])
    raise FileNotFoundError(
        "Could not locate `blender` binary. Set BLENDER_BIN or run inside WSL2 / docker/Dockerfile.vast."
    )


def fetch_polyhaven_hdri(
    asset_id: str = "studio_small_09",
    resolution: str = "1k",
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> Path:
    """Write-through local SSD cache for CC0 Poly Haven HDRIs (`1k` for fast RL rollouts, `4k` for hero renders)."""
    dest_dir = cache_dir / "hdris" / resolution
    dest_dir.mkdir(parents=True, exist_ok=True)
    out_file = dest_dir / f"{asset_id}_{resolution}.hdr"
    if out_file.exists() and out_file.stat().st_size > 1024:
        return out_file

    meta_url = f"https://api.polyhaven.com/files/{asset_id}"
    req = urllib.request.Request(meta_url, headers={"User-Agent": "img2cad-rl/1.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    hdri_entry = (
        data.get("hdri", {}).get(resolution, {}).get("hdr")
        or data.get("hdri", {}).get(resolution, {}).get("exr")
    )
    if not hdri_entry or "url" not in hdri_entry:
        raise ValueError(f"Poly Haven HDRI '{asset_id}' not available at resolution '{resolution}'.")

    dl_req = urllib.request.Request(hdri_entry["url"], headers={"User-Agent": "img2cad-rl/1.0"})
    with urllib.request.urlopen(dl_req, timeout=60) as dl_resp:
        out_file.write_bytes(dl_resp.read())
    return out_file


_BLENDER_HARNESS_TEMPLATE = textwrap.dedent(
    """\
    import json
    import math
    from pathlib import Path
    import random
    import sys
    import traceback
    import bpy
    from bpy_extras.object_utils import world_to_camera_view
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    import bmesh

    REPO_ROOT = __REPO_ROOT__
    scene_lib = None
    if REPO_ROOT:
        _sl_path = Path(REPO_ROOT) / "blender_env" / "scene_lib.py"
        if _sl_path.exists():
            import importlib.util as _ilu
            _spec = _ilu.spec_from_file_location("scene_lib", str(_sl_path))
            if _spec and _spec.loader:
                scene_lib = _ilu.module_from_spec(_spec)
                sys.modules["scene_lib"] = scene_lib
                _spec.loader.exec_module(scene_lib)

    OUT_RENDER = Path(__RENDER_PATH__)
    OUT_TOP_RENDER = __TOP_RENDER_PATH__
    OUT_DEPTH_RENDER = __DEPTH_RENDER_PATH__
    OUT_JSON = Path(__JSON_PATH__)
    SAMPLES = int(__SAMPLES__)
    RES_PX = int(__RES_PX__)
    AUTO_LIGHT = bool(__AUTO_LIGHT__)
    USER_SCRIPT = Path(__USER_SCRIPT__)

    # Reset to clean empty scene
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene

    try:
        code = USER_SCRIPT.read_text(encoding="utf-8")
        ns = {"__builtins__": __builtins__, "bpy": bpy, "Vector": Vector, "math": math, "random": random}
        if scene_lib is not None:
            ns["scene_lib"] = scene_lib
            ns["sl"] = scene_lib
        exec(compile(code, "<blender_rl_agent>", "exec"), ns, ns)

        bpy.context.view_layer.update()
        meshes = [o for o in scene.objects if o.type == "MESH" and not o.hide_render]
        lights = [o for o in scene.objects if o.type == "LIGHT" and not o.hide_render]

        # Detect whether world background actually emits non-zero light
        has_world_lighting = False
        if scene.world is not None:
            if scene.world.use_nodes and scene.world.node_tree is not None:
                for node in scene.world.node_tree.nodes:
                    if node.type == "BACKGROUND":
                        strength = float(node.inputs["Strength"].default_value)
                        col = node.inputs["Color"].default_value
                        has_tex = node.inputs["Color"].is_linked
                        if strength > 0.02 and (has_tex or (col[0] + col[1] + col[2]) > 0.03):
                            has_world_lighting = True
            elif sum(scene.world.color[:3]) > 0.03:
                has_world_lighting = True

        # Configure headless Cycles with GPU (OptiX -> CUDA -> CPU fallback) — zero X11/OpenGL required!
        scene.render.engine = "CYCLES"
        prefs = bpy.context.preferences.addons["cycles"].preferences
        gpu_activated = False
        # Prefer CUDA before OPTIX: Blender 4.2 OPTIX JIT-stalls (~120s) on Blackwell RTX 5090 drivers, while CUDA renders in ~1.7s!
        for backend in ("CUDA", "OPTIX"):
            try:
                prefs.compute_device_type = backend
                prefs.get_devices()
                for dev in prefs.devices:
                    is_gpu = (dev.type == backend)
                    dev.use = is_gpu
                    if is_gpu:
                        gpu_activated = True
                if gpu_activated:
                    scene.cycles.device = "GPU"
                    break
            except Exception:
                continue
        if not gpu_activated:
            scene.cycles.device = "CPU"

        scene.cycles.samples = SAMPLES
        scene.cycles.use_denoising = True
        scene.cycles.max_bounces = 8
        scene.cycles.diffuse_bounces = 4
        scene.cycles.glossy_bounces = 4
        scene.cycles.transmission_bounces = 4
        scene.render.resolution_x = RES_PX
        scene.render.resolution_y = RES_PX
        scene.render.image_settings.file_format = "PNG"

        # Enable Blender 4.2 AgX filmic tone mapping for photorealistic highlight rolloff & contrast
        try:
            scene.view_settings.view_transform = "AgX"
            scene.view_settings.look = "AgX - Medium High Contrast"
            scene.view_settings.exposure = 0.0
        except Exception:
            pass

        # Auto-frame a camera to the scene's 3D bounding box if user script did not define one
        if scene.camera is None:
            if meshes:
                all_corners = [o.matrix_world @ Vector(c) for o in meshes for c in o.bound_box]
                min_v = Vector((min(p.x for p in all_corners), min(p.y for p in all_corners), min(p.z for p in all_corners)))
                max_v = Vector((max(p.x for p in all_corners), max(p.y for p in all_corners), max(p.z for p in all_corners)))
                center_v = 0.5 * (min_v + max_v)
                span = max((max_v - min_v).x, (max_v - min_v).y, (max_v - min_v).z, 0.5)
            else:
                center_v = Vector((0.0, 0.0, 0.5))
                span = 2.5
            dist = max(span * 1.85, 1.8)
            cam_data = bpy.data.cameras.new("RLAutoCam")
            cam_data.lens = 45
            cam_obj = bpy.data.objects.new("RLAutoCam", cam_data)
            scene.collection.objects.link(cam_obj)
            cam_obj.location = (
                center_v.x + 0.72 * dist,
                center_v.y - 0.78 * dist,
                center_v.z + 0.56 * dist,
            )
            direction = center_v - cam_obj.location
            cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
            scene.camera = cam_obj

        if AUTO_LIGHT and not lights and not has_world_lighting:
            if scene.world is None:
                world = bpy.data.worlds.new("RLAutoWorld")
                scene.world = world
                world.use_nodes = True
                bg = world.node_tree.nodes["Background"]
                bg.inputs["Color"].default_value = (0.44, 0.48, 0.55, 1.0)
                bg.inputs["Strength"].default_value = 0.85
                has_world_lighting = True
            sun_data = bpy.data.lights.new(name="RLAutoSun", type="SUN")
            sun_data.energy = 3.5
            sun_obj = bpy.data.objects.new(name="RLAutoSun", object_data=sun_data)
            scene.collection.objects.link(sun_obj)
            sun_obj.rotation_euler = (math.radians(48), math.radians(15), math.radians(35))
            lights.append(sun_obj)

        bpy.context.view_layer.update()
        depsgraph = bpy.context.evaluated_depsgraph_get()

        # 1. Verifiable 3D physics checks: world-space AABBs, BVH mesh intersections & gravity support
        bvh_trees = []
        aabbs = []
        centers = []
        is_structural = []
        floating_count = 0
        used_materials = set()

        for obj in meshes:
            for slot in obj.material_slots:
                if slot.material is not None:
                    used_materials.add(slot.material.name)

            bbox_world = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
            xs = [v.x for v in bbox_world]
            ys = [v.y for v in bbox_world]
            zs = [v.z for v in bbox_world]
            aabb = (min(xs), max(xs), min(ys), max(ys), min(zs), max(zs))
            aabbs.append(aabb)
            centers.append(
                Vector((0.5 * (aabb[0] + aabb[1]), 0.5 * (aabb[2] + aabb[3]), 0.5 * (aabb[4] + aabb[5])))
            )
            lname = obj.name.lower()
            is_structural.append(
                any(
                    tag in lname
                    for tag in (
                        "floor", "ground", "wall", "ceiling", "room", "baseboard", "rug",
                        "window", "art", "pendant", "chandelier", "curtain", "drape", "pane",
                        "colonnade", "conservatory", "shoji", "deck", "arch",
                        "roof", "eave", "rafter", "spandrel", "entablature", "villa",
                    )
                )
            )

            bm = bmesh.new()
            bm.from_object(obj, depsgraph)
            bm.transform(obj.matrix_world)
            bvh_trees.append(BVHTree.FromBMesh(bm))
            bm.free()

        # Gravity support: resting near Z=0 floor OR resting within 8cm of another object's top/side support
        for i, (x0, x1, y0, y1, z0, z1) in enumerate(aabbs):
            if is_structural[i]:
                continue
            supported = abs(z0) <= 0.06 or (z0 < 0.02 <= z1)
            if not supported:
                for j, (ox0, ox1, oy0, oy1, oz0, oz1) in enumerate(aabbs):
                    if i == j:
                        continue
                    xy_overlap = (min(x1, ox1) - max(x0, ox0) > 0.02) and (min(y1, oy1) - max(y0, oy0) > 0.02)
                    if xy_overlap and abs(z0 - oz1) <= 0.08:
                        supported = True
                        break
            if not supported:
                floating_count += 1

        # BVH triangle intersection check between distinct objects
        # Require >1.5cm 3D AABB penetration in X, Y, and Z first so flush surface/floor contact (0mm penetration) is never penalized
        collision_pairs = 0
        colliding_names = []
        eps = 0.015
        for i in range(len(bvh_trees)):
            ax0, ax1, ay0, ay1, az0, az1 = aabbs[i]
            for j in range(i + 1, len(bvh_trees)):
                if is_structural[i] and is_structural[j]:
                    continue
                # Skip internal sub-parts of the same compound furniture assembly (e.g. PlatformBed_Frame vs PlatformBed_Headboard)
                ni, nj = meshes[i].name, meshes[j].name
                if "_" in ni and "_" in nj and ni.split("_", 1)[0] == nj.split("_", 1)[0]:
                    continue
                # Furniture resting on a thin floor rug is physically valid
                if ("rug" in ni.lower()) or ("rug" in nj.lower()):
                    continue
                bx0, bx1, by0, by1, bz0, bz1 = aabbs[j]
                if (
                    (min(ax1, bx1) - max(ax0, bx0) <= eps)
                    or (min(ay1, by1) - max(ay0, by0) <= eps)
                    or (min(az1, bz1) - max(az0, bz0) <= eps)
                ):
                    continue
                overlaps = bvh_trees[i].overlap(bvh_trees[j])
                if len(overlaps) > 4:
                    collision_pairs += 1
                    if len(colliding_names) < 12:
                        colliding_names.append([ni, nj])

        # 2. Camera frustum & raycast line-of-sight visibility check (focusing on foreground props if present)
        cam_obj = scene.camera
        cam_origin = cam_obj.matrix_world.translation.copy()
        prop_indices = [idx for idx, s in enumerate(is_structural) if not s]
        eval_indices = prop_indices if prop_indices else list(range(len(meshes)))

        in_frustum_count = 0
        unoccluded_count = 0
        projected_boxes_2d = []
        for idx in eval_indices:
            obj = meshes[idx]
            x0, x1, y0, y1, z0, z1 = aabbs[idx]
            # Project all 8 world-space AABB corners into normalized [0, 1000] top-left screen coordinates
            proj_us = []
            proj_vs = []
            for cx_i in (x0, x1):
                for cy_i in (y0, y1):
                    for cz_i in (z0, z1):
                        c_ndc = world_to_camera_view(scene, cam_obj, Vector((cx_i, cy_i, cz_i)))
                        if c_ndc.z > 0.05:
                            proj_us.append(c_ndc.x * 1000.0)
                            proj_vs.append((1.0 - c_ndc.y) * 1000.0)
            if proj_us and proj_vs:
                bx1 = int(max(0.0, min(1000.0, min(proj_us))))
                by1 = int(max(0.0, min(1000.0, min(proj_vs))))
                bx2 = int(max(0.0, min(1000.0, max(proj_us))))
                by2 = int(max(0.0, min(1000.0, max(proj_vs))))
                if (bx2 - bx1) >= 8 and (by2 - by1) >= 8:
                    projected_boxes_2d.append(
                        {
                            "name": obj.name,
                            "bbox_2d": [bx1, by1, bx2, by2],
                            "xy": [round(0.5 * (x0 + x1), 3), round(0.5 * (y0 + y1), 3)],
                            "height_m": round(z1 - z0, 3),
                        }
                    )
            sample_pts = [
                centers[idx],
                Vector((0.5 * (x0 + x1), 0.5 * (y0 + y1), z0 + 0.75 * (z1 - z0))),
                Vector((x0 + 0.25 * (x1 - x0), y0 + 0.25 * (y1 - y0), 0.5 * (z0 + z1))),
                Vector((x0 + 0.75 * (x1 - x0), y0 + 0.75 * (y1 - y0), 0.5 * (z0 + z1))),
            ]
            pt_in_view = False
            pt_unoccluded = False
            for pt in sample_pts:
                ndc = world_to_camera_view(scene, cam_obj, pt)
                if 0.02 <= ndc.x <= 0.98 and 0.02 <= ndc.y <= 0.98 and ndc.z > 0.05:
                    pt_in_view = True
                    vec = pt - cam_origin
                    dist = vec.length
                    if dist > 1e-4:
                        hit, loc, _norm, _fidx, hit_obj, _mat = scene.ray_cast(
                            depsgraph, cam_origin, vec.normalized(), distance=dist + 0.05
                        )
                        hit_is_glass_or_border = (
                            hit
                            and hit_obj is not None
                            and any(wt in hit_obj.name.lower() for wt in ("windowpane", "windowplant", "pane"))
                        )
                        if (not hit) or hit_is_glass_or_border or (hit_obj == obj) or ((loc - pt).length <= 0.25 * max(x1 - x0, y1 - y0, z1 - z0, 0.2)):
                            pt_unoccluded = True
                            break
            if pt_in_view:
                in_frustum_count += 1
            if pt_unoccluded:
                unoccluded_count += 1

        n_eval = max(len(eval_indices), 1)
        cam_vis_ratio = (in_frustum_count / n_eval) if meshes else 0.0
        cam_unocc_ratio = (unoccluded_count / n_eval) if meshes else 0.0

        # Optional native Cycles Z-depth pass exported alongside primary RGB render (zero extra render passes)
        depth_out_file = None
        if OUT_DEPTH_RENDER:
            depth_p = Path(OUT_DEPTH_RENDER)
            depth_p.parent.mkdir(parents=True, exist_ok=True)
            scene.use_nodes = True
            scene.view_layers[0].use_pass_z = True
            tree = scene.node_tree
            tree.nodes.clear()
            rl_node = tree.nodes.new("CompositorNodeRLayers")
            comp_node = tree.nodes.new("CompositorNodeComposite")
            tree.links.new(rl_node.outputs["Image"], comp_node.inputs["Image"])
            norm_node = tree.nodes.new("CompositorNodeNormalize")
            fout_node = tree.nodes.new("CompositorNodeOutputFile")
            fout_node.base_path = str(depth_p.parent)
            fout_node.file_slots[0].path = depth_p.stem + "_"
            fout_node.format.file_format = "PNG"
            fout_node.format.color_mode = "BW"
            tree.links.new(rl_node.outputs["Depth"], norm_node.inputs[0])
            tree.links.new(norm_node.outputs[0], fout_node.inputs[0])
            depth_out_file = depth_p

        # Render primary camera view
        scene.render.filepath = str(OUT_RENDER)
        bpy.ops.render.render(write_still=True)

        if depth_out_file is not None:
            candidates = sorted(depth_out_file.parent.glob(f"{depth_out_file.stem}_*.png"))
            if candidates:
                candidates[-1].replace(depth_out_file)
            scene.use_nodes = False

        # Optional top-down orthographic layout render
        if OUT_TOP_RENDER:
            all_x = [c for ab in aabbs for c in (ab[0], ab[1])] or [-3.0, 3.0]
            all_y = [c for ab in aabbs for c in (ab[2], ab[3])] or [-3.0, 3.0]
            all_z = [c for ab in aabbs for c in (ab[4], ab[5])] or [0.0, 3.0]
            cx = 0.5 * (min(all_x) + max(all_x))
            cy = 0.5 * (min(all_y) + max(all_y))
            span = max(max(all_x) - min(all_x), max(all_y) - min(all_y), 2.5) * 1.25

            top_data = bpy.data.cameras.new("RLTopOrthoCam")
            top_data.type = "ORTHO"
            top_data.ortho_scale = span
            top_cam = bpy.data.objects.new("RLTopOrthoCam", top_data)
            scene.collection.objects.link(top_cam)
            top_cam.location = (cx, cy, max(all_z) + 5.0)
            top_cam.rotation_euler = (0.0, 0.0, 0.0)

            orig_cam = scene.camera
            hidden_ceilings = []
            for o in meshes:
                low_n = o.name.lower()
                if any(k in low_n for k in ("ceiling", "roof", "dome", "lintel")):
                    if not o.hide_render:
                        o.hide_render = True
                        hidden_ceilings.append(o)
            scene.camera = top_cam
            scene.render.filepath = str(OUT_TOP_RENDER)
            bpy.ops.render.render(write_still=True)
            for o in hidden_ceilings:
                o.hide_render = False
            scene.camera = orig_cam

        n_m = len(meshes)
        float_ratio = (floating_count / n_m) if n_m > 0 else 1.0
        r_nonempty = 1.0 if n_m >= 1 else 0.0
        r_support = 1.0 - float_ratio
        r_collision = math.exp(-0.65 * collision_pairs)
        physics_reward = 0.25 * r_nonempty + 0.35 * r_support + 0.40 * r_collision if n_m > 0 else 0.0

        OUT_JSON.write_text(
            json.dumps(
                {
                    "ok": True,
                    "mesh_count": n_m,
                    "material_count": len(used_materials),
                    "light_count": len(lights),
                    "has_world_lighting": has_world_lighting,
                    "object_names": [o.name for o in meshes],
                    "material_names": sorted(used_materials),
                    "floating_ratio": round(float_ratio, 4),
                    "collision_pairs": collision_pairs,
                    "colliding_object_pairs": colliding_names,
                    "projected_boxes_2d": projected_boxes_2d,
                    "camera_visible_ratio": round(cam_vis_ratio, 4),
                    "camera_unoccluded_ratio": round(cam_unocc_ratio, 4),
                    "physics_reward": round(physics_reward, 4),
                    "cycles_device": scene.cycles.device,
                }
            ),
            encoding="utf-8",
        )
    except Exception as exc:
        tb = "".join(traceback.format_exception_only(type(exc), exc)).strip()
        OUT_JSON.write_text(json.dumps({"ok": False, "error": tb}), encoding="utf-8")
        raise
    """
)


def execute_headless_blender(
    bpy_code: str,
    render_out_path: Optional[str | Path] = None,
    top_render_out_path: Optional[str | Path] = None,
    depth_render_out_path: Optional[str | Path] = None,
    samples: int = 16,
    resolution: int = 256,
    auto_light: bool = False,
    timeout_s: float = 60.0,
) -> BlenderSceneResult:
    """Execute a `bpy` scene script inside headless Blender (`-b`), render Cycles preview(s), and check 3D physics."""
    blender_bin = find_blender_binary()

    with tempfile.TemporaryDirectory(prefix="blender_rl_") as tmp:
        tmp_dir = Path(tmp)
        user_script = tmp_dir / "agent_scene.py"
        harness_script = tmp_dir / "harness.py"
        json_out = tmp_dir / "result.json"
        render_path = Path(render_out_path) if render_out_path else (tmp_dir / "preview.png")
        render_path.parent.mkdir(parents=True, exist_ok=True)

        top_str: Optional[str] = None
        if top_render_out_path is not None:
            top_p = Path(top_render_out_path)
            top_p.parent.mkdir(parents=True, exist_ok=True)
            top_str = str(top_p)

        depth_str: Optional[str] = None
        if depth_render_out_path is not None:
            depth_p = Path(depth_render_out_path)
            depth_p.parent.mkdir(parents=True, exist_ok=True)
            depth_str = str(depth_p)

        user_script.write_text(bpy_code, encoding="utf-8")
        repo_root = str(Path(__file__).resolve().parent.parent)
        harness = (
            _BLENDER_HARNESS_TEMPLATE.replace("__RENDER_PATH__", repr(str(render_path)))
            .replace("__TOP_RENDER_PATH__", repr(top_str))
            .replace("__DEPTH_RENDER_PATH__", repr(depth_str))
            .replace("__JSON_PATH__", repr(str(json_out)))
            .replace("__SAMPLES__", str(int(samples)))
            .replace("__RES_PX__", str(int(resolution)))
            .replace("__AUTO_LIGHT__", repr(bool(auto_light)))
            .replace("__USER_SCRIPT__", repr(str(user_script)))
            .replace("__REPO_ROOT__", repr(repo_root))
        )
        harness_script.write_text(harness, encoding="utf-8")

        try:
            proc = subprocess.run(
                [
                    blender_bin,
                    "--background",
                    "--factory-startup",
                    "--python-exit-code",
                    "1",
                    "--python",
                    str(harness_script),
                ],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return BlenderSceneResult(ok=False, error=f"Headless Blender timed out after {timeout_s:.1f}s.")

        if json_out.exists():
            payload = json.loads(json_out.read_text(encoding="utf-8"))
            if payload.get("ok"):
                saved_render = str(render_path) if render_out_path else None
                saved_depth = depth_str if (depth_str and Path(depth_str).exists()) else None
                return BlenderSceneResult(
                    ok=True,
                    render_path=saved_render,
                    top_render_path=top_str,
                    depth_render_path=saved_depth,
                    mesh_count=int(payload.get("mesh_count", 0)),
                    material_count=int(payload.get("material_count", 0)),
                    light_count=int(payload.get("light_count", 0)),
                    has_world_lighting=bool(payload.get("has_world_lighting", False)),
                    object_names=list(payload.get("object_names", [])),
                    material_names=list(payload.get("material_names", [])),
                    floating_ratio=float(payload.get("floating_ratio", 0.0)),
                    collision_pairs=int(payload.get("collision_pairs", 0)),
                    camera_visible_ratio=float(payload.get("camera_visible_ratio", 0.0)),
                    camera_unoccluded_ratio=float(payload.get("camera_unoccluded_ratio", 0.0)),
                    physics_reward=float(payload.get("physics_reward", 0.0)),
                    diagnostics=payload,
                )
            return BlenderSceneResult(ok=False, error=payload.get("error", "Blender script error."))

        stderr_tail = "\n".join((proc.stderr or proc.stdout or "").splitlines()[-12:])
        return BlenderSceneResult(ok=False, error=stderr_tail or f"Blender exited with code {proc.returncode}")


def render_hero_pass(
    bpy_code: str,
    render_out_path: str | Path,
    samples: int = 96,
    resolution: int = 1024,
    asset_res: str = "2k",
    auto_light: bool = False,
    timeout_s: float = 180.0,
) -> BlenderSceneResult:
    """Re-render a winning Blender script at hero quality (`1024px`, `96` Cycles samples, `2k` Poly Haven PBRs)."""
    prev_res = os.environ.get("BLENDER_ASSET_RES")
    os.environ["BLENDER_ASSET_RES"] = asset_res
    try:
        return execute_headless_blender(
            bpy_code=bpy_code,
            render_out_path=render_out_path,
            samples=samples,
            resolution=resolution,
            auto_light=auto_light,
            timeout_s=timeout_s,
        )
    finally:
        if prev_res is None:
            os.environ.pop("BLENDER_ASSET_RES", None)
        else:
            os.environ["BLENDER_ASSET_RES"] = prev_res
