"""Headless Blender (`bpy`) execution sandbox, GPU Cycles OptiX multi-view renderer,
verifiable 3D physics rewards (collision + floor-support checks), and write-through Poly Haven CC0 cache.

Works identically on Vast.ai headless Linux containers (`blender -b`, zero X11 required) and Windows.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import textwrap
from typing import Any, Optional
import urllib.request

from PIL import Image

DEFAULT_CACHE_DIR = Path(
    os.environ.get("BLENDER_ASSET_CACHE", Path.home() / ".cache" / "blender_rl_assets")
)


@dataclass
class BlenderSceneResult:
    ok: bool
    error: Optional[str] = None
    render_path: Optional[str] = None
    mesh_count: int = 0
    floating_ratio: float = 1.0
    collision_pairs: int = 0
    physics_reward: float = 0.0
    diagnostics: Optional[dict[str, Any]] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def find_blender_binary() -> str:
    """Locate `blender` CLI across Linux (`/usr/local/bin/blender`) and Windows installs."""
    env_bin = os.environ.get("BLENDER_BIN")
    if env_bin and Path(env_bin).exists():
        return env_bin
    which_bin = shutil.which("blender")
    if which_bin:
        return which_bin
    if os.name == "nt":
        prog = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Blender Foundation"
        if prog.exists():
            candidates = sorted(prog.glob("Blender*/blender.exe"), reverse=True)
            if candidates:
                return str(candidates[0])
    raise FileNotFoundError(
        "Could not locate `blender` binary. Set BLENDER_BIN or use docker/Dockerfile.vast."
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
    import traceback
    import bpy
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    import bmesh

    OUT_RENDER = Path(__RENDER_PATH__)
    OUT_JSON = Path(__JSON_PATH__)
    SAMPLES = int(__SAMPLES__)
    RES_PX = int(__RES_PX__)
    USER_SCRIPT = Path(__USER_SCRIPT__)

    # Reset to clean empty scene
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene

    try:
        code = USER_SCRIPT.read_text(encoding="utf-8")
        ns = {"__builtins__": __builtins__, "bpy": bpy, "Vector": Vector, "math": math}
        exec(compile(code, "<blender_rl_agent>", "exec"), ns, ns)

        bpy.context.view_layer.update()
        meshes = [o for o in scene.objects if o.type == "MESH" and not o.hide_render]

        # Configure headless Cycles with GPU (OptiX -> CUDA -> CPU fallback) — zero X11/OpenGL required!
        scene.render.engine = "CYCLES"
        prefs = bpy.context.preferences.addons["cycles"].preferences
        gpu_activated = False
        for backend in ("OPTIX", "CUDA"):
            try:
                prefs.compute_device_type = backend
                prefs.get_devices()
                for dev in prefs.devices:
                    dev.use = True
                    if dev.type in ("OPTIX", "CUDA"):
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
        scene.render.resolution_x = RES_PX
        scene.render.resolution_y = RES_PX
        scene.render.image_settings.file_format = "PNG"

        # Auto-frame a camera if user script did not define one
        if scene.camera is None:
            cam_data = bpy.data.cameras.new("RLAutoCam")
            cam_obj = bpy.data.objects.new("RLAutoCam", cam_data)
            scene.collection.objects.link(cam_obj)
            cam_obj.location = (6.0, -6.0, 4.5)
            direction = Vector((0.0, 0.0, 0.8)) - cam_obj.location
            cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
            scene.camera = cam_obj

        # Auto-add basic sun light if scene has neither lights nor world HDRI
        has_light = any(o.type == "LIGHT" for o in scene.objects)
        if not has_light and scene.world is None:
            sun_data = bpy.data.lights.new(name="RLAutoSun", type="SUN")
            sun_data.energy = 3.5
            sun_obj = bpy.data.objects.new(name="RLAutoSun", object_data=sun_data)
            scene.collection.objects.link(sun_obj)
            sun_obj.rotation_euler = (math.radians(48), math.radians(15), math.radians(35))

        # Verifiable 3D physics checks: BVH mesh intersections & floor/support contact
        depsgraph = bpy.context.evaluated_depsgraph_get()
        bvh_trees = []
        aabbs = []
        floating_count = 0

        for obj in meshes:
            bbox_world = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
            xs = [v.x for v in bbox_world]
            ys = [v.y for v in bbox_world]
            zs = [v.z for v in bbox_world]
            min_z = min(zs)
            aabbs.append((min(xs), max(xs), min(ys), max(ys), min_z, max(zs)))

            bm = bmesh.new()
            bm.from_object(obj, depsgraph)
            bm.transform(obj.matrix_world)
            bvh_trees.append(BVHTree.FromBMesh(bm))
            bm.free()

        # Check support: resting near Z=0 floor OR supported within 5cm of another object's top AABB
        for i, (x0, x1, y0, y1, z0, z1) in enumerate(aabbs):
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

        # Count intersecting object pairs via BVH overlap (shrunk slightly via AABB broadphase)
        collision_pairs = 0
        for i in range(len(bvh_trees)):
            for j in range(i + 1, len(bvh_trees)):
                overlaps = bvh_trees[i].overlap(bvh_trees[j])
                # Ignore tiny grazing contact (< 8 triangle pairs); penalize deep penetrations
                if len(overlaps) > 8:
                    collision_pairs += 1

        scene.render.filepath = str(OUT_RENDER)
        bpy.ops.render.render(write_still=True)

        n_m = len(meshes)
        float_ratio = (floating_count / n_m) if n_m > 0 else 1.0
        r_nonempty = 1.0 if n_m >= 1 else 0.0
        r_support = 1.0 - float_ratio
        r_collision = math.exp(-0.6 * collision_pairs)
        physics_reward = 0.25 * r_nonempty + 0.35 * r_support + 0.40 * r_collision if n_m > 0 else 0.0

        OUT_JSON.write_text(
            json.dumps(
                {
                    "ok": True,
                    "mesh_count": n_m,
                    "floating_ratio": round(float_ratio, 4),
                    "collision_pairs": collision_pairs,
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
    samples: int = 16,
    resolution: int = 256,
    timeout_s: float = 45.0,
) -> BlenderSceneResult:
    """Execute a `bpy` scene script inside headless Blender (`-b`), render Cycles preview, and score 3D physics."""
    blender_bin = find_blender_binary()

    with tempfile.TemporaryDirectory(prefix="blender_rl_") as tmp:
        tmp_dir = Path(tmp)
        user_script = tmp_dir / "agent_scene.py"
        harness_script = tmp_dir / "harness.py"
        json_out = tmp_dir / "result.json"
        render_path = Path(render_out_path) if render_out_path else (tmp_dir / "preview.png")
        render_path.parent.mkdir(parents=True, exist_ok=True)

        user_script.write_text(bpy_code, encoding="utf-8")
        harness = (
            _BLENDER_HARNESS_TEMPLATE.replace("__RENDER_PATH__", repr(str(render_path)))
            .replace("__JSON_PATH__", repr(str(json_out)))
            .replace("__SAMPLES__", str(int(samples)))
            .replace("__RES_PX__", str(int(resolution)))
            .replace("__USER_SCRIPT__", repr(str(user_script)))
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
                return BlenderSceneResult(
                    ok=True,
                    render_path=saved_render,
                    mesh_count=int(payload.get("mesh_count", 0)),
                    floating_ratio=float(payload.get("floating_ratio", 0.0)),
                    collision_pairs=int(payload.get("collision_pairs", 0)),
                    physics_reward=float(payload.get("physics_reward", 0.0)),
                    diagnostics=payload,
                )
            return BlenderSceneResult(ok=False, error=payload.get("error", "Blender script error."))

        stderr_tail = "\n".join((proc.stderr or proc.stdout or "").splitlines()[-12:])
        return BlenderSceneResult(ok=False, error=stderr_tail or f"Blender exited with code {proc.returncode}")
