"""Turn a scene spec into files Unreal can read. Runs inside Blender:

    blender -b --factory-startup -P scene_gen/unreal/export.py -- SPEC.json OUT_DIR [--size 2048]

Writes `meshes.glb` (every distinct mesh once, at the origin), `textures/*.png` (materials baked flat), `sky.hdr` and `level.json`
(where each mesh stands, materials, lights and camera; metres, Blender axes). scene_gen/unreal/build_level.py makes the level from them.

Procedural materials are baked on a square of TILE metres with matching edges, and the meshes get box-projected coordinates to suit;
pictures and models keep their own coordinates.
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from scene_gen.scene import Scene  # noqa: E402

TILE, OVERLAP = 2.0, 0.125  # metres; share of the tile used to hide its edges
MAPS = {"Base Color": "color", "Roughness": "rough", "Metallic": "metal"}


def clean(name):
    return re.sub(r"\W+", "_", name).strip("_")


def bsdf(mat):
    return next((x for x in mat.node_tree.nodes if x.type == "BSDF_PRINCIPLED"), None) if mat.use_nodes else None


def by_uv(mat):
    """Does the material look up its textures by the mesh's own coordinates?"""
    for x in mat.node_tree.nodes:
        if x.type == "UVMAP" or (x.type == "TEX_COORD" and x.outputs["UV"].is_linked) or (x.type == "TEX_IMAGE" and not x.inputs[0].is_linked):
            return True
    return False


class Baker:
    """Bakes single inputs of a material on a flat square, in a scene of its own."""

    def __init__(self, out, size):
        self.out, self.size = out, size
        self.home = bpy.context.scene
        self.sc = bpy.data.scenes.new("Bake")
        self.sc.world = bpy.data.worlds.new("Black")
        self.sc.render.engine = "CYCLES"
        cy = self.sc.cycles
        cy.samples, cy.use_denoising, cy.device = 8, False, "GPU"
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "OPTIX"
        prefs.get_devices()
        for d in prefs.devices:
            d.use = d.type == "OPTIX"
        self.sc.render.bake.margin = 0

    def square(self, width, uv_name):
        w = width / 2
        me = bpy.data.meshes.new("BakeSquare")
        me.from_pydata([(-w, -w, 0), (w, -w, 0), (w, w, 0), (-w, w, 0)], [], [(0, 1, 2, 3)])
        me.uv_layers.new(name=uv_name).data.foreach_set("uv", [0, 0, 1, 0, 1, 1, 0, 1])
        ob = bpy.data.objects.new("BakeSquare", me)
        self.sc.collection.objects.link(ob)
        return ob

    def run(self, mat, uv, socket, kind, name):
        """Bake `socket` (a name on the principled node) or the normals; returns the file name."""
        m = mat.copy()
        n, l = m.node_tree.nodes, m.node_tree.links
        b, o = bsdf(m), next(x for x in n if x.type == "OUTPUT_MATERIAL" and x.is_active_output)
        if socket == "Normal":
            l.new(b.outputs[0], o.inputs["Surface"])
        else:
            em, s = n.new("ShaderNodeEmission"), b.inputs[socket]
            l.new(s.links[0].from_socket, em.inputs["Color"])
            l.new(em.outputs[0], o.inputs["Surface"])
        res = self.size if uv else round(self.size * (1 + OVERLAP))
        im = bpy.data.images.new(name, res, res, float_buffer=False, is_data=kind != "color")
        tx = n.new("ShaderNodeTexImage")
        tx.image = im
        for x in n:
            x.select = False
        tx.select, n.active = True, tx
        uvs = next((x.uv_map for x in n if x.type == "UVMAP" and x.uv_map), "UVMap")
        ob = self.square(1.2 if uv else TILE * (1 + OVERLAP), uvs)
        ob.data.materials.append(m)
        bpy.context.window.scene = self.sc
        for x in self.sc.objects:
            x.select_set(x == ob)
        bpy.context.view_layer.objects.active = ob
        bpy.ops.object.bake(type="NORMAL" if socket == "Normal" else "EMIT")
        px = np.empty(res * res * 4, np.float32)
        im.pixels.foreach_get(px)
        px = px.reshape(res, res, 4)
        if not uv:
            px = self.wrap(self.wrap(px).transpose(1, 0, 2)).transpose(1, 0, 2)
        final = bpy.data.images.new(name + "_t", self.size, self.size, is_data=kind != "color")
        final.pixels.foreach_set(np.ascontiguousarray(px).ravel())
        final.filepath_raw, final.file_format = str(self.out / f"{name}.png"), "PNG"
        final.save()
        bpy.data.objects.remove(ob)
        for x in (im, final):
            bpy.data.images.remove(x)
        bpy.data.materials.remove(m)
        bpy.context.window.scene = self.home
        return f"{name}.png"

    def wrap(self, a):
        """Fade the surplus rows at the end into the first ones, so that the picture repeats without a seam."""
        k = a.shape[0] - self.size
        w = np.linspace(0, 1, k, dtype=np.float32)[:, None, None]
        out = a[: self.size].copy()
        out[:k] = w * a[:k] + (1 - w) * a[self.size :]
        return out


def describe(mat, q, baker):
    """Settings and baked files of one material; `q` is its entry in the spec, if it has one."""
    d, b = dict(kind=q.get("kind", "model"), uv=by_uv(mat)), bsdf(mat)
    if not b:
        return dict(d, color=[0.5] * 3, rough=0.5, metal=0.0)
    d["rough_spec"] = q.get("rough", 0.5)
    for socket, key in MAPS.items():
        s = b.inputs[socket]
        d[key] = list(s.default_value)[:3] if key == "color" else s.default_value
    d.update(coat=b.inputs["Coat Weight"].default_value, coat_rough=b.inputs["Coat Roughness"].default_value, specular=b.inputs["Specular IOR Level"].default_value, transmission=b.inputs["Transmission Weight"].default_value)
    e = b.inputs["Emission Color"]
    d["glow"] = (list(e.default_value)[:3], b.inputs["Emission Strength"].default_value)
    if d["kind"] in ("lampshade", "alabaster", "glow"):
        d["glow"] = (list(q["color"]), q.get("power", 3.0))
        return d
    if d["kind"] in ("clear_glass", "pane") or d["transmission"] > 0.5:
        d["glass"] = dict(color=q.get("color", d["color"]), frost=q.get("frost", 0.0), milky=q.get("milky", False))
        return d
    name = clean(mat.name)
    for socket, key in MAPS.items():
        if b.inputs[socket].is_linked:
            d[key + "_map"] = baker.run(mat, d["uv"], socket, key, f"T_{name}_{key}")
    if b.inputs["Normal"].is_linked:
        d["normal_map"] = baker.run(mat, d["uv"], "Normal", "normal", f"T_{name}_normal")
    return d


def box_uv(me, tiled):
    """Coordinates in tiles, seen along whichever axis each face looks down most; only on faces whose material repeats."""
    n = len(me.loops)
    old = np.zeros(n * 2, np.float32)
    if me.uv_layers:
        me.uv_layers.active.data.foreach_get("uv", old)
    while me.uv_layers:
        me.uv_layers.remove(me.uv_layers[0])
    co, li, no = np.empty(len(me.vertices) * 3, np.float32), np.empty(n, np.int32), np.empty(len(me.polygons) * 3, np.float32)
    count, slot = np.empty(len(me.polygons), np.int32), np.empty(len(me.polygons), np.int32)
    me.vertices.foreach_get("co", co)
    me.loops.foreach_get("vertex_index", li)
    me.polygons.foreach_get("normal", no)
    me.polygons.foreach_get("loop_total", count)
    me.polygons.foreach_get("material_index", slot)
    face = np.repeat(np.arange(len(count)), count)
    p, axis = co.reshape(-1, 3)[li], np.abs(no.reshape(-1, 3)).argmax(1)[face]
    pick = np.array([[1, 2], [0, 2], [0, 1]])[axis]
    uv = np.take_along_axis(p, pick, 1) / TILE
    keep = ~np.array(tiled)[np.minimum(slot, len(tiled) - 1)][face]
    uv[keep] = old.reshape(-1, 2)[keep]
    me.uv_layers.new(name="UVMap").data.foreach_set("uv", uv.astype(np.float32).ravel())


def write_sky(path, stops, power):
    """The sky of Scene.build_sky (colour by height only) as a panorama."""
    h, w = 256, 512
    z = np.sin(np.pi * (0.5 - (np.arange(h) + 0.5) / h))
    c = np.stack([np.interp(z, (0, 0.15, 0.5), [s[i] for s in stops]) for i in range(3)], 1) * power
    m, e = np.frexp(c.max(1))
    k = np.where(c.max(1) > 1e-9, m * 256 / np.maximum(c.max(1), 1e-9), 0)
    row = np.concatenate([(c * k[:, None]).clip(0, 255), (e + 128)[:, None]], 1).astype(np.uint8)
    path.write_bytes(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y %d +X %d\n" % (h, w) + np.repeat(row[:, None], w, 1).tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("spec")
    ap.add_argument("out")
    ap.add_argument("--size", type=int, default=2048)
    a = ap.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    out, t0 = Path(a.out).resolve(), time.time()
    (out / "textures").mkdir(parents=True, exist_ok=True)
    spec = json.loads(Path(a.spec).read_text(encoding="utf-8"))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = Scene(spec)
    cam = s.build()
    bpy.context.view_layer.update()
    print(f"built {time.time() - t0:.0f}s", flush=True)

    # meshes: one copy of each, and a list of where they stand
    deps, meshes, placed = bpy.context.evaluated_depsgraph_get(), {}, []
    for o in list(bpy.context.scene.objects):
        if o.type not in ("MESH", "CURVE", "FONT"):
            continue
        mods = tuple((m.type, getattr(m, "width", 0), getattr(m, "segments", 0), getattr(m, "levels", 0)) for m in o.modifiers)
        key = (o.data.name, mods, tuple(x.material.name if x.material else "" for x in o.material_slots))
        if key not in meshes:
            me = bpy.data.meshes.new_from_object(o.evaluated_get(deps), preserve_all_data_layers=True, depsgraph=deps)
            meshes[key] = (f"SM_{clean(o.data.name)}_{len(meshes):04d}", me) if me and me.polygons else None
        if meshes[key]:
            who = s.names[o.get("segment", 0)]
            placed.append(dict(mesh=meshes[key][0], element=who, name=clean(o.name), matrix=[list(r) for r in o.matrix_world], glass=bool(o.get("see_through"))))
    meshes = [v for v in meshes.values() if v]
    lights = []
    for o in bpy.context.scene.objects:
        if o.type == "LIGHT" and o.data.energy > 0:
            d = o.data
            lights.append(dict(name=clean(o.name), type=d.type, at=list(o.matrix_world.translation), toward=[-x for x in o.matrix_world.col[2][:3]], power=d.energy, color=list(d.color), size=d.size if d.type == "AREA" else d.shadow_soft_size if d.type == "POINT" else d.angle))

    mats = {m.name: m for _, me in meshes for m in me.materials if m}
    baker, info = Baker(out / "textures", a.size), {}
    for name, m in sorted(mats.items()):
        info[name] = dict(describe(m, s.library.get(name, {}), baker), asset=clean(name))
        print(f"material {name}: {info[name]['kind']}{' uv' if info[name]['uv'] else ''}, maps {[k for k in info[name] if k.endswith('_map')]}", flush=True)
    print(f"baked {time.time() - t0:.0f}s", flush=True)

    # a file of bare meshes with empty materials of the same names
    sc = bpy.data.scenes.new("Export")
    bare = {name: bpy.data.materials.new("x") for name in mats}
    for name, m in mats.items():
        m.name = "old_" + name
        bare[name].name = clean(name)
    back = {m.name: k for k, m in mats.items()}
    tris = 0
    for name, me in meshes:
        slots = [back[m.name] if m else None for m in me.materials]
        box_uv(me, [not (x and info[x]["uv"]) for x in slots] or [True])
        for i, x in enumerate(slots):
            me.materials[i] = bare[x] if x else None
        me.name = name
        sc.collection.objects.link(bpy.data.objects.new(name, me))
        tris += sum(len(p.vertices) - 2 for p in me.polygons)
    bpy.context.window.scene = sc
    bpy.ops.preferences.addon_enable(module="io_scene_gltf2")
    bpy.ops.export_scene.gltf(filepath=str(out / "meshes.glb"), export_format="GLB", use_active_scene=True, export_apply=False, export_animations=False, export_skins=False, export_morph=False, export_materials="EXPORT", export_image_format="NONE", export_vertex_color="NONE", export_extras=False)
    at = spec["atmosphere"]
    write_sky(out / "sky.hdr", at["sky"], at["sky_power"])
    level = dict(meshes=[n for n, _ in meshes], placed=placed, materials=info, lights=lights, finish=at.get("finish", {}), sky_seen=[x * at["sky_power"] for x in at["sky"][1]], image=spec["image"],
                 camera=dict(matrix=[list(r) for r in cam.matrix_world], lens_mm=cam.data.lens))
    (out / "level.json").write_text(json.dumps(level), encoding="utf-8")
    print(f"DONE {time.time() - t0:.0f}s: {len(meshes)} meshes, {tris} triangles, {len(placed)} placed, {len(lights)} lights, {len(info)} materials", flush=True)


main()
