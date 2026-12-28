"""Build, render and label one scene from a spec. Runs inside Blender:

    blender -b --factory-startup -P scene_gen/build.py -- SPEC.json OUT_DIR [--samples 48] [--save-blend] [--draft]

Writes `image.png`, `segments.png` (element index per pixel, 0 = background) and `labels.json` (what each element is and how
much of the picture it covers); `--draft` leaves the last two out, which is much faster in crowded scenes. Prints `REJECT <reason>` and writes no image if the view is not worth keeping.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix
from mathutils import Vector as V
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scene_gen.envs import ENVS  # noqa: E402
from scene_gen.scene import Scene  # noqa: E402


def look_through(cam_ob, width, height, step):
    """Cast one ray per `step` pixels; returns the element index and distance seen by each."""
    deps = bpy.context.evaluated_depsgraph_get()
    trees, verts, tris, owner, n, size = [], [], [], [], 0, 0

    def plant():  # several search trees: one for a crowded scene would need gigabytes at once
        nonlocal n, size
        if verts:
            trees.append((BVHTree.FromPolygons(np.concatenate(verts).tolist(), np.concatenate(tris).tolist(), all_triangles=True), np.concatenate(owner)))
        verts.clear(), tris.clear(), owner.clear()
        n = size = 0

    to_cam, ahead = Matrix.Translation(-cam_ob.location), cam_ob.rotation_euler.to_matrix() @ V((0, 0, -1))
    for o in bpy.context.scene.objects:  # own search trees: Scene.ray_cast slows down with every object
        if o.type not in ("MESH", "CURVE") or o.get("see_through"):
            continue
        if max((to_cam @ (o.matrix_world @ V(c))).dot(ahead) for c in o.bound_box) < 0:  # wholly behind the viewer
            continue
        ev = o.evaluated_get(deps)
        me = ev.to_mesh()
        me.calc_loop_triangles()
        co, tr = np.empty(len(me.vertices) * 3, np.float32), np.empty(len(me.loop_triangles) * 3, np.int32)
        me.vertices.foreach_get("co", co)
        me.loop_triangles.foreach_get("vertices", tr)
        m = np.array(o.matrix_world)
        verts.append(co.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3])
        tris.append(tr.reshape(-1, 3)[:: 1 + len(tr) // 180000] + n)  # a thinned-out sample is enough for dense trees
        owner.append(np.full(len(tris[-1]), o.get("segment", 0), np.uint8))
        n += len(verts[-1])
        ev.to_mesh_clear()
        size += len(tris[-1])
        if size > 1_000_000:
            plant()
    plant()
    f = cam_ob.data.lens / 36 * width
    rot, pos = cam_ob.rotation_euler.to_matrix(), cam_ob.location
    h, w = height // step, width // step
    seg, dist = np.zeros((h, w), np.uint8), np.full((h, w), np.inf, np.float32)
    for j in range(h):
        for i in range(w):
            d = rot @ V((((i + 0.5) * step - width / 2) / f, (height / 2 - (j + 0.5) * step) / f, -1)).normalized()
            for tree, names in trees:
                _, _, k, far = tree.ray_cast(pos, d)
                if k is not None and far < dist[j, i]:
                    seg[j, i], dist[j, i] = names[k], far
    if not np.isfinite(dist).any():
        raise RuntimeError("no ray hit anything: the view is empty or there was too little memory")
    return seg, dist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("spec")
    ap.add_argument("out")
    ap.add_argument("--samples", type=int, default=48)
    ap.add_argument("--save-blend", action="store_true")
    ap.add_argument("--draft", action="store_true")
    a = ap.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    out, t0 = Path(a.out).resolve(), time.time()
    spec = json.loads(Path(a.spec).read_text(encoding="utf-8"))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    w, h = spec["image"]
    r = bpy.context.scene.render
    r.resolution_x, r.resolution_y, r.resolution_percentage = w, h, 100
    b = Scene(spec)
    cam = b.build()
    bpy.context.view_layer.update()
    seg, dist = (np.zeros((h // 4, w // 4), np.uint8), np.full((h // 4, w // 4), np.inf, np.float32)) if a.draft else look_through(cam, w, h, 4)
    built = time.time() - t0
    share = {n: float((seg == i).mean()) for i, n in enumerate(b.names)}
    reason = ENVS[spec["env"]].reject(share, float((dist < 1.3).mean())) if spec["env"] in ENVS else ""  # recipes from photos are always kept
    if reason:
        print("REJECT", reason, flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    cy = sc.cycles
    cy.samples, cy.use_denoising, cy.adaptive_threshold, cy.sample_clamp_indirect, cy.seed = a.samples, True, 0.02, 6, spec["seed"]
    cy.max_bounces, cy.diffuse_bounces, cy.glossy_bounces, cy.transmission_bounces, cy.transparent_max_bounces = 12, 4, 4, 12, 32
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = kind
            prefs.get_devices()
            for d in prefs.devices:
                d.use = d.type == kind
            if any(d.use for d in prefs.devices):
                cy.device = "GPU"
                break
        except TypeError:
            pass
    sc.view_settings.view_transform = "AgX"
    for look in ("AgX - Medium High Contrast", "Medium High Contrast"):
        try:
            sc.view_settings.look = look
            break
        except TypeError:
            pass
    if a.save_blend:
        bpy.ops.wm.save_as_mainfile(filepath=str(out / "scene.blend"), compress=True)
    sc.render.filepath = str(out / "image.png")
    bpy.ops.render.render(write_still=True)
    if a.draft:
        print(f"DONE draft {time.time() - t0:.1f}s, {len(bpy.data.objects)} objects", flush=True)
        return
    labels = []
    for i, name in enumerate(b.names):
        ys, xs = np.where(seg == i)
        if i and len(xs):
            labels.append(dict(id=name, segment=i, share=round(float(len(xs) / seg.size), 4), bbox=[int(v) * 4 for v in (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)], nearest_m=round(float(dist[seg == i].min()), 2)))
    clear = {o.get("segment") for o in bpy.data.objects if o.get("see_through")}  # haze is not something to look for
    hidden = [n for i, n in enumerate(b.names) if i and i not in clear and not (seg == i).any()]
    (out / "labels.json").write_text(json.dumps(dict(visible=labels, hidden=hidden), indent=1), encoding="utf-8")
    im = bpy.data.images.new("segments", seg.shape[1], seg.shape[0], is_data=True)
    px = np.ones((*seg.shape, 4), np.float32)
    px[..., :3] = seg[::-1, :, None] / 255.0
    im.pixels.foreach_set(px.ravel())
    im.filepath_raw, im.file_format = str(out / "segments.png"), "PNG"
    im.save()
    print(f"DONE built {built:.1f}s total {time.time() - t0:.1f}s, {len(bpy.data.objects)} objects, {len(labels)} visible elements", flush=True)


main()
