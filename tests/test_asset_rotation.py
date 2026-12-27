"""Regression tests: imported glTF assets must actually rotate, and yaw calibration must recover known yaws.

The glTF importer leaves objects in QUATERNION mode, where Blender ignores `rotation_euler`. Yaw is therefore
measured from world-space vertices here, never read back from the rotation property.

Needs Blender (skipped if missing). Run from the repo root: python -m unittest tests.test_asset_rotation -v
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

try:
    from blender_env.headless_blender import find_blender_binary

    BLENDER = find_blender_binary()
except FileNotFoundError:
    BLENDER = None

PRELUDE = f"""
import json, math, sys
from pathlib import Path
import bpy
from mathutils import Matrix
sys.path.insert(0, {str(REPO / "blender_env")!r})
import scene_lib as sl
work = Path(sys.argv[-1])
glb = work / "chair.glb"
"""

LOADERS = PRELUDE + """
# Serve the local chair to the Poly Haven loader so the test needs no network.
sl.resolve_asset_id = lambda asset_id: asset_id
sl.fetch_polyhaven_model = lambda **kw: glb
loaders = {
    "place_glb": lambda yaw: sl.place_glb(glb, name="A", xy=(1.0, 2.0), target_height=1.0, rot_z_deg=yaw),
    "place_polyhaven_model": lambda yaw: sl.place_polyhaven_model("chair", name="B", xy=(1.0, 2.0), target_height=1.0, rot_z_deg=yaw),
    "_import_and_ground_glb": lambda yaw: sl._import_and_ground_glb(glb, name="C", xy=(1.0, 2.0), target_height=1.0, rot_z_deg=yaw),
}
def measure(obj):
    bpy.context.view_layer.update()
    vs = [obj.matrix_world @ v.co for v in obj.data.vertices]
    zmin, zmax = min(v.z for v in vs), max(v.z for v in vs)
    mean = lambda pts: (sum(p.x for p in pts) / len(pts), sum(p.y for p in pts) / len(pts))
    seat = mean([v for v in vs if v.z < zmin + 0.01])
    back = mean([v for v in vs if v.z > zmax - 0.01])
    # The chair back faces +Y at yaw 0.
    yaw = (math.degrees(math.atan2(back[1] - seat[1], back[0] - seat[0])) - 90.0) % 360.0
    center = [0.5 * (min(c) + max(c)) for c in zip(*[(v.x, v.y) for v in vs])]
    return {"yaw": yaw, "center": center, "z": [zmin, zmax]}
out = {n: {str(y): measure(f(float(y))) for y in (0, 37, 90, 180, 270)} for n, f in loaders.items()}
(work / "out.json").write_text(json.dumps(out))
"""

CROPS = PRELUDE + """
s = bpy.context.scene
s.render.engine, s.cycles.device, s.cycles.samples, s.cycles.use_denoising = "CYCLES", "CPU", 2, False
s.render.resolution_x = s.render.resolution_y = 128
s.render.film_transparent = True
s.render.image_settings.file_format, s.render.image_settings.color_mode = "PNG", "RGBA"
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o, do_unlink=True)
sl.set_hdri("studio_small_09", strength=1.15, sun_energy=2.5)
sl.set_camera(location=(0.0, -2.35, 1.05), target=(0.0, 0.0, 0.48), lens=42)
obj = sl.place_glb(glb, name="Ref", target_height=1.0)
# Rotate the vertices, not the object, so the reference does not depend on the code under test.
# The extra 12 deg keeps references from being pixel-identical to the candidates.
obj.data.transform(Matrix.Rotation(math.radians(12), 4, "Z"))
for yaw in (0, 90, 180, 270):
    s.render.filepath = str(work / f"crop_{yaw}.png")
    bpy.ops.render.render(write_still=True)
    obj.data.transform(Matrix.Rotation(math.radians(90), 4, "Z"))
"""


def _write_chair(path: Path) -> None:
    """Off-center chair with one arm and distinct part colors, so all four cardinal yaws look different."""
    import trimesh
    from trimesh.visual.material import PBRMaterial

    scene = trimesh.Scene()  # glTF is Y-up; -Z here becomes +Y in Blender
    for extents, center, color in (
        ((0.50, 0.45, 0.50), (1.35, 0.225, -0.80), (40, 90, 160, 255)),
        ((0.50, 0.50, 0.08), (1.35, 0.70, -1.01), (170, 60, 40, 255)),
        ((0.08, 0.25, 0.50), (1.56, 0.57, -0.80), (60, 150, 70, 255)),
    ):
        box = trimesh.creation.box(extents)
        box.apply_translation(center)
        box.visual = trimesh.visual.TextureVisuals(material=PBRMaterial(baseColorFactor=color, metallicFactor=0.0))
        scene.add_geometry(box)
    scene.export(str(path))


@unittest.skipIf(BLENDER is None, "Blender not installed")
class AssetRotationTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory(prefix="asset_rot_")
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        _write_chair(self.work / "chair.glb")

    def _blender(self, code: str) -> None:
        script = self.work / "script.py"
        script.write_text(code, encoding="utf-8")
        res = subprocess.run(
            [BLENDER, "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(script), "--", str(self.work)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(res.returncode, 0, res.stdout[-1500:] + res.stderr[-1500:])

    def test_loaders_apply_yaw(self) -> None:
        self._blender(LOADERS)
        for loader, by_yaw in json.loads((self.work / "out.json").read_text()).items():
            for want, got in by_yaw.items():
                with self.subTest(loader=loader, yaw=want):
                    err = abs((got["yaw"] - float(want) + 180.0) % 360.0 - 180.0)
                    self.assertLess(err, 0.5, f"measured yaw {got['yaw']:.1f}")
                    self.assertAlmostEqual(got["z"][0], 0.0, places=3)
                    self.assertAlmostEqual(got["z"][1], 1.0, places=3)
                    if float(want) % 90 == 0:
                        self.assertAlmostEqual(got["center"][0], 1.0, places=3)
                        self.assertAlmostEqual(got["center"][1], 2.0, places=3)
                    else:
                        # Non-90 rotations must spin around centered bounds pivot without orbiting (0,0,0).
                        self.assertAlmostEqual(got["center"][0], 1.0, delta=0.05)
                        self.assertAlmostEqual(got["center"][1], 2.0, delta=0.05)

    def test_post_placement_rotation_uses_centered_pivot(self) -> None:
        code = PRELUDE + """
obj = sl.place_glb(glb, name="PivotChair", xy=(1.5, -2.2), target_height=1.0, rot_z_deg=0.0)
sl._set_yaw_deg(obj, 53.0)
b = sl.bounds(obj)
cx = 0.5 * (b["min_x"] + b["max_x"])
cy = 0.5 * (b["min_y"] + b["max_y"])
(work / "pivot.json").write_text(json.dumps({"cx": cx, "cy": cy, "min_z": b["min_z"]}))
"""
        self._blender(code)
        piv = json.loads((self.work / "pivot.json").read_text())
        self.assertAlmostEqual(piv["cx"], 1.5, delta=0.05)
        self.assertAlmostEqual(piv["cy"], -2.2, delta=0.05)
        self.assertAlmostEqual(piv["min_z"], 0.0, places=3)

    def test_declarative_scene_graph_passes_primitive_rotations(self) -> None:
        from blender_env.scene_graph_tools import DeclarativeSceneGraph

        sg = DeclarativeSceneGraph()
        sg.auto_resolve_collisions = False
        kinds_specs = [
            ("TestBox", "box", [1.6, 0.4], 0.8, (-3.0, -2.0)),
            ("TestRug", "rug", [2.4, 0.8], 0.02, (3.0, -2.0)),
            ("TestBed", "bed", [1.75, 2.05], 0.50, (-3.0, 2.0)),
            ("TestIsland", "kitchen_island", [2.25, 0.95], 0.92, (3.0, 2.0)),
            ("TestArch", "arch", [2.2, 0.5], 2.2, (0.0, -3.0)),
            ("TestCab", "cabinet_wall", [3.6, 0.58], 2.38, (0.0, 2.2)),
            ("TestArt", "wall_art", [1.4, 0.05], 0.85, (0.0, 0.0)),
        ]
        for nm, kind, sz, th, xy in kinds_specs:
            sg.apply_upsert_object(
                {
                    "name": nm,
                    "kind": kind,
                    "xy": list(xy),
                    "size": sz,
                    "target_height_m": th,
                    "rot_z_deg": 90.0,
                }
            )
        compiled_90 = sg.compile_to_python()
        for nm, *_ in kinds_specs:
            self.assertIn("rot_z_deg=90.0", compiled_90)

        # Also compile yaw=0 and verify world AABB width/depth swap under 90-deg yaw in Blender!
        sg0 = DeclarativeSceneGraph()
        sg0.auto_resolve_collisions = False
        for nm, kind, sz, th, xy in kinds_specs:
            sg0.apply_upsert_object(
                {
                    "name": nm,
                    "kind": kind,
                    "xy": list(xy),
                    "size": sz,
                    "target_height_m": th,
                    "rot_z_deg": 0.0,
                }
            )
        (self.work / "s0.py").write_text(sg0.compile_to_python(), encoding="utf-8")
        (self.work / "s90.py").write_text(compiled_90, encoding="utf-8")

        probe = PRELUDE + """
def run_and_measure(script_path):
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    ns = {}
    exec(Path(script_path).read_text(encoding="utf-8"), ns)
    bpy.context.view_layer.update()
    res = {}
    for prefix in ("TestBox", "TestRug", "TestBed", "TestIsland", "TestArch", "TestCab", "TestArt"):
        parts = [o for o in bpy.context.scene.objects if o.type == "MESH" and (o.name == prefix or o.name.startswith(prefix + "_"))]
        bs = [sl.bounds(o) for o in parts]
        res[prefix] = {
            "w": max(b["max_x"] for b in bs) - min(b["min_x"] for b in bs),
            "d": max(b["max_y"] for b in bs) - min(b["min_y"] for b in bs),
        }
    return res

out = {"0": run_and_measure(work / "s0.py"), "90": run_and_measure(work / "s90.py")}
(work / "prim_rot.json").write_text(json.dumps(out))
"""
        self._blender(probe)
        pr = json.loads((self.work / "prim_rot.json").read_text())
        for prefix in ("TestBox", "TestRug", "TestBed", "TestIsland", "TestArch", "TestCab", "TestArt"):
            with self.subTest(kind=prefix):
                self.assertAlmostEqual(pr["0"][prefix]["w"], pr["90"][prefix]["d"], delta=0.05)
                self.assertAlmostEqual(pr["0"][prefix]["d"], pr["90"][prefix]["w"], delta=0.05)

    def test_calibration_recovers_known_yaws(self) -> None:
        from run_hunyuan_scene_eval import calibrate_glb_yaws_with_blender

        self._blender(CROPS)
        glbs = self.work / "glbs"
        glbs.mkdir()
        # A cache from before the fix must be ignored.
        (glbs / "_yaw_calibration.json").write_text(json.dumps({f"t{y}.glb": 0.0 for y in (0, 90, 180, 270)}))
        dets = {}
        for yaw in (0, 90, 180, 270):
            glb = glbs / f"t{yaw}.glb"
            shutil.copy(self.work / "chair.glb", glb)
            dets[str(yaw)] = [{"glb_path": str(glb), "crop_path": str(self.work / f"crop_{yaw}.png")}]
        # An unreadable asset must stay unset instead of being recorded as 0 deg.
        bad = glbs / "bad.glb"
        bad.write_bytes(b"not a glb")
        dets["bad"] = [{"glb_path": str(bad), "crop_path": str(self.work / "crop_0.png")}]

        out = calibrate_glb_yaws_with_blender(dets, glbs, use_cpu=True)

        self.assertNotIn("best_yaw_deg", out.pop("bad")[0])
        self.assertEqual({k: v[0].get("best_yaw_deg") for k, v in out.items()}, {"0": 0.0, "90": 90.0, "180": 180.0, "270": 270.0})


if __name__ == "__main__":
    unittest.main()
