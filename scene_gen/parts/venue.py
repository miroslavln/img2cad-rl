"""Outdoor bar furniture, decoration and planting: tables, stools, mirror ball, railings, pine, grass."""

import math

import bpy
from mathutils import Matrix

from scene_gen.parts.beach import blocks, place, umbrella
from scene_gen.scene import ASSETS, T, V, part


def lathe(name, profile, mat, matrix, col="Venue", n=40):
    """Turned shape from (radius, height) pairs."""
    v = [(r * math.cos(2 * math.pi * k / n), r * math.sin(2 * math.pi * k / n), z) for r, z in profile for k in range(n)]
    f = [(i * n + k, i * n + (k + 1) % n, (i + 1) * n + (k + 1) % n, (i + 1) * n + k) for i in range(len(profile) - 1) for k in range(n)]
    return T.add_mesh(name, v, f, mat, col, True, matrix)


@part
def block(sc, e):
    """Plain box for anything without a part of its own: counters, bins, boards, walls."""
    x, y, z = e["center"][0], e["center"][1], e.get("z", 0.0)
    if sc.library[e["material"]]["kind"] in ("wood", "timber"):  # grain has to follow the longest side
        sx, sy, sz = e["size"]
        return blocks("Block", [(-sx / 2, sx / 2, -sy / 2, sy / 2, 0, sz)], sc.mat(e["material"]), place((x, y), e["yaw"], sc.base(x, y) + z), "Venue", min(e.get("bevel", 0.01), min(e["size"]) / 3))
    T.box("Block", e["size"], V((x, y, sc.base(x, y) + z + e["size"][2] / 2)), sc.mat(e["material"]), "Venue", e.get("bevel", 0.01), e["yaw"])


@part
def table(sc, e):
    """`trestle` (timber, square legs) or `pedestal` (round top on a turned concrete foot), optionally with a parasol."""
    m, h, top = place(e["center"], e["yaw"], sc.base(*e["center"])), e["height"], sc.mat(e["material"])
    if e["style"] == "trestle":
        x, y = e["size"][0] / 2, e["size"][1] / 2
        n = max(2, round(2 * y / 0.13))
        slats = [(-x, x, -y + 2 * y * i / n + 0.003, -y + 2 * y * (i + 1) / n - 0.003, h - 0.045, h) for i in range(n)]
        legs = [(s * (x - 0.09) - 0.045, s * (x - 0.09) + 0.045, t * (y - 0.08) - 0.045, t * (y - 0.08) + 0.045, 0, h - 0.045) for s in (-1, 1) for t in (-1, 1)]
        apron = [(-x + 0.06, x - 0.06, t * (y - 0.08) - 0.02, t * (y - 0.08) + 0.02, h - 0.16, h - 0.045) for t in (-1, 1)] + [(s * (x - 0.09) - 0.02, s * (x - 0.09) + 0.02, -y + 0.1, y - 0.1, 0.12, 0.19) for s in (-1, 1)]
        blocks("TableTimber", slats + legs + apron, top, m, "Venue")
    else:
        lathe("TableFoot", [(0.0, 0.0), (0.25, 0.0), (0.255, 0.05), (0.21, 0.085), (0.13, 0.13), (0.095, 0.19), (0.1, 0.235), (0.125, 0.26), (0.125, 0.29), (0.07, 0.31), (0.04, 0.33), (0.036, h - 0.04)], sc.mat(e["foot_material"]), m)
        r = e["size"][0] / 2
        lathe("TableTop", [(0.0, h - 0.04), (r - 0.01, h - 0.04), (r, h - 0.03), (r, h - 0.01), (r - 0.01, h), (0.0, h)], top, m)
    if e.get("umbrella"):
        umbrella(sc, e["umbrella"], m.translation.copy())


def stool_mesh(sc, h, mat):
    """Slim square timber stool: slatted seat, straight legs, rungs at two heights; one mesh standing on the origin."""
    s, w = 0.155, 0.021
    seat = [(-s - 0.02, s + 0.02, -s - 0.02 + i * 0.1175, -s - 0.02 + i * 0.1175 + 0.115, h - 0.032, h) for i in range(3)]
    legs = [(a * (s - w) - w, a * (s - w) + w, b * (s - w) - w, b * (s - w) + w, 0, h - 0.032) for a in (-1, 1) for b in (-1, 1)]
    rungs = [(-s + w, s - w, b * (s - w) - 0.012, b * (s - w) + 0.012, z, z + 0.038) for b in (-1, 1) for z in (0.2, h - 0.095)] + [(a * (s - w) - 0.012, a * (s - w) + 0.012, -s + w, s - w, z, z + 0.038) for a in (-1, 1) for z in (0.27, h - 0.095)]
    before = set(bpy.data.objects)
    blocks("SlimStool", seat + legs + rungs, mat, Matrix(), "Venue", 0.004)
    made = [o for o in bpy.data.objects if o not in before]
    out = bpy.data.objects.new("SlimStool", bpy.data.meshes.new("SlimStool"))
    return Pieces(made, out)


class Pieces:
    """Several objects that are placed together, sharing their meshes."""

    def __init__(self, made, holder):
        self.parts = [(o.data, o.matrix_world.copy(), [(m.width, m.segments) for m in o.modifiers]) for o in made]
        for o in [*made, holder]:
            bpy.data.objects.remove(o)

    def put(self, m, col):
        for me, local, bevels in self.parts:
            o = bpy.data.objects.new(me.name, me)
            o.matrix_world = m @ local
            for w, k in bevels:
                b = o.modifiers.new("Bevel", "BEVEL")
                b.width, b.segments = w, k
            T.collection(col).objects.link(o)


@part
def bar_stool(sc, e):
    sc.once(("SlimStool", e["material"], e["height"]), lambda: stool_mesh(sc, e["height"], sc.mat(e["material"]))).put(place(e["center"], e["yaw"], sc.base(*e["center"])), "Venue")


@part
def mirror_ball(sc, e):
    """Ball of small flat mirrors; `at` is x, y and height above the ground."""
    x, y, h = e["at"]
    r, c, rows = e["radius"], V((x, y, sc.base(x, y) + h)), 36
    v, f = [], []
    for i in range(rows):
        a0, a1 = math.pi * i / rows, math.pi * (i + 1) / rows
        n = max(4, round(2 * rows * math.sin((a0 + a1) / 2)))
        for k in range(n):
            b0, b1 = 2 * math.pi * (k + 0.05) / n, 2 * math.pi * (k + 0.95) / n
            q = [V((math.sin(a) * math.cos(b), math.sin(a) * math.sin(b), math.cos(a))) * r for a, b in ((a0 + 0.006, b0), (a1 - 0.006, b0), (a1 - 0.006, b1), (a0 + 0.006, b1))]
            t = V([sc.rng.uniform(-1, 1) for _ in range(3)]) * r * 0.02
            f.append(tuple(range(len(v), len(v) + 4)))
            v += [q[0] + t, q[1], q[2] - t, q[3]]
    T.add_mesh("Mirrors", v, f, sc.plain("Mirror", (0.62, 0.64, 0.66), 0.05, 1.0), "Venue", matrix=Matrix.Translation(c))
    lathe("BallCore", [(r * 0.985 * math.sin(math.pi * i / 16), r * 0.985 * math.cos(math.pi * i / 16)) for i in range(17)], sc.dark, Matrix.Translation(c))
    T.cylinder("BallMotor", c + V((0, 0, r * 0.98)), c + V((0, 0, r + 0.09)), 0.045, sc.dark, "Venue", n=16)
    T.curve("BallHook", [c + V((0, 0, r + 0.08)), c + V((0, 0, r + e["hang"]))], 0.006, sc.dark, "Venue")


@part
def railing(sc, e):
    """Upright posts with rails along a path of x, y, z points (z above the ground, may slope)."""
    pts, mat, h = [V((x, y, sc.base(x, y) + z)) for x, y, z in e["path"]], sc.mat(e["material"]), e["height"]
    for a, b in zip(pts, pts[1:]):
        d = b - a
        n, turn = max(1, round(d.length / 1.5)), d.to_track_quat("X", "Z").to_matrix().to_4x4()
        for i in range(n + 1):
            blocks("RailPost", [(-0.04, 0.04, -0.04, 0.04, -0.1, h)], mat, Matrix.Translation(a.lerp(b, i / n)), "Venue")
        blocks("Rail", [(0, d.length, -0.025, 0.025, h * (k + 1) / e["rails"] - 0.09, h * (k + 1) / e["rails"]) for k in range(e["rails"])], mat, Matrix.Translation(a) @ turn, "Venue")


@part
def pine_tree(sc, e):
    """Long-needled pine: leaning trunk, upswept branches carrying tufts of needles."""
    rng, h, crown = sc.rng, e["height"], e["crown"]
    x, y = e["center"]
    base = V((x, y, sc.base(x, y) + e.get("z", 0.0)))
    bark, green = sc.mat(e["material"]), sc.mat(e["needles"])
    lean = V((math.cos(e["lean_dir"]), math.sin(e["lean_dir"]), 0)) * e["lean"] * h
    mid = lambda t: base + lean * t ** 1.3 + V((0.06 * math.sin(t * 7), 0.05 * math.sin(t * 5 + 1), h * 0.86 * t))

    def tube(points, r0, r1, k=9):
        v, n = [], len(points) - 1
        for i, p in enumerate(points):
            r = (r0 + (r1 - r0) * i / n) * rng.uniform(0.92, 1.08)
            v += [p + V((math.cos(2 * math.pi * j / k) * r, math.sin(2 * math.pi * j / k) * r, 0)) for j in range(k)]
        T.add_mesh("Branch", v, [(i * k + j, i * k + (j + 1) % k, (i + 1) * k + (j + 1) % k, (i + 1) * k + j) for i in range(n) for j in range(k)], bark, "Plants", True)

    tube([mid(i / 24) for i in range(25)], e["trunk"], e["trunk"] * 0.3)

    def tuft(seed):  # a shoot: long needles all along a slightly bent stem, folding forward towards the tip
        q, ln = [], 0.3
        for i in range(420):
            t, a = rng.random() ** 0.85, rng.uniform(0, 2 * math.pi)
            tilt = 1.25 - 0.75 * t + rng.uniform(-0.2, 0.2)
            r = V((math.cos(a), math.sin(a), 0))
            d = r * math.sin(tilt) + V((0, 0, math.cos(tilt)))
            o, s = V((0.05 * t * t, 0, ln * t)) + r * 0.004, r.cross(d).normalized() * 0.002
            end = o + d * rng.uniform(0.11, 0.17)
            q.append((o - s, o + s, end + V((0, 0, -0.012 * math.sin(tilt)))))
        ob = T.add_mesh("Tuft", [p for t in q for p in t], [(3 * i, 3 * i + 1, 3 * i + 2) for i in range(len(q))], green, "Plants")
        me = ob.data
        bpy.data.objects.remove(ob)
        return me

    tufts = sc.once(("Tuft", e["needles"]), lambda: [tuft(i) for i in range(5)])
    for i in range(e["branches"]):
        t = e["bare"] + (1 - e["bare"]) * (i + 0.5) / e["branches"]
        k = (t - e["bare"]) / (1 - e["bare"])
        reach = crown * (0.35 + 0.65 * math.sin(math.pi * min(1, 0.22 + 0.74 * k)) ** 0.8) * rng.uniform(0.75, 1.12)
        a, p = i * 2.39996 + rng.uniform(-0.4, 0.4), mid(t)
        out = V((math.cos(a), math.sin(a), 0))
        path = [p + out * reach * s + V((0, 0, reach * (0.18 * s + 0.55 * s * s * (0.5 + k)))) for s in (j / 7 for j in range(8))]
        tube(path, 0.03 * (1.3 - k), 0.007, 6)
        for _ in range(e["tufts"]):
            s = rng.uniform(0.3, 1.0)
            j = min(6, int(s * 7))
            q = path[j].lerp(path[j + 1], s * 7 - j) + V([rng.gauss(0, 0.11) for _ in range(3)]) * crown * 0.75
            d = (path[j + 1] - path[j]).normalized() * 0.9 + V((0, 0, 0.7)) + V([rng.uniform(-0.6, 0.6) for _ in range(3)])
            o = bpy.data.objects.new("Tuft", rng.choice(tufts))
            o.matrix_world = Matrix.Translation(q) @ d.to_track_quat("Z", "Y").to_matrix().to_4x4() @ Matrix.Rotation(rng.uniform(0, 6.28), 4, "Z") @ Matrix.Scale(rng.uniform(0.75, 1.25), 4)
            T.collection("Plants").objects.link(o)


@part
def grass_clump(sc, e):
    """Tuft of tall arching grass."""
    rng, (x, y) = sc.rng, e["center"]
    base, v, f = V((x, y, sc.base(x, y))), [], []
    for _ in range(e["blades"]):
        a, ln = rng.uniform(0, 2 * math.pi), e["height"] * rng.uniform(0.65, 1.2)
        out, side = V((math.cos(a), math.sin(a), 0)), V((-math.sin(a), math.cos(a), 0)) * rng.uniform(0.0016, 0.0034)
        p, tilt, bend = base + out * rng.uniform(0, e["radius"]), rng.uniform(0.05, 0.5), rng.uniform(0.4, 1.5)
        k = len(v)
        for i in range(8):
            t = i / 7
            c = p + out * ln * (tilt * t + 0.5 * bend * t ** 2.4) + V((0, 0, ln * (t - 0.42 * bend * t ** 2.6)))
            v += [c - side * (1 - t * 0.85), c + side * (1 - t * 0.85)]
        f += [(k + 2 * i, k + 2 * i + 1, k + 2 * i + 3, k + 2 * i + 2) for i in range(7)]
    T.add_mesh("Grass", v, f, sc.mat(e["material"]), "Plants")


@part
def parasol(sc, e):
    umbrella(sc, e["umbrella"], V((*e["center"], sc.base(*e["center"]))))


@part
def planter_box(sc, e):
    """Open timber box filled with soil."""
    x, y, h = e["size"][0] / 2, e["size"][1] / 2, e["size"][2]
    m, n = place(e["center"], e["yaw"], sc.base(*e["center"])), max(2, round(h / 0.15))
    boards = []
    for i in range(n):
        z = (h * i / n + 0.004, h * (i + 1) / n - 0.004)
        boards += [(-x, x, s * y - 0.02, s * y + 0.02, *z) for s in (-1, 1)] + [(s * x - 0.02, s * x + 0.02, -y, y, *z) for s in (-1, 1)]
    boards += [(s * x - 0.05, s * x + 0.05, t * y - 0.05, t * y + 0.05, 0, h + 0.03) for s in (-1, 1) for t in (-1, 1)]
    blocks("PlanterBoards", boards, sc.mat(e["material"]), m, "Venue")
    T.box("PlanterSoil", (2 * x - 0.05, 2 * y - 0.05, h - 0.06), V((0, 0, h / 2 - 0.03)), sc.plain("Soil", (0.02, 0.012, 0.008), 1.0), "Venue", 0, 0, 2, m)


def load_model(sc, name, pieces, tint):
    """Meshes of a downloaded glTF model as (mesh, matrix), standing on the origin; `pieces` keeps parts by name prefix, or by exact name if it ends in $."""
    path = ASSETS / name / f"{name}.gltf"
    if not path.exists():
        raise FileNotFoundError(f"missing model: run  python scripts/fetch_polyhaven_textures.py model/{name}")
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(path))
    bpy.context.view_layer.update()
    new = [o for o in bpy.data.objects if o not in before]
    keep = [o for o in new if o.type == "MESH" and (not pieces or any(o.name == p[:-1] if p.endswith("$") else o.name.startswith(p) for p in pieces))]
    if not keep:
        raise ValueError(f"no pieces {pieces} in {name}")
    pts = [o.matrix_world @ V(c) for o in keep for c in o.bound_box]
    mid = V(((min(p.x for p in pts) + max(p.x for p in pts)) / 2, (min(p.y for p in pts) + max(p.y for p in pts)) / 2, min(p.z for p in pts)))
    out = [(o.data, Matrix.Translation(-mid) @ o.matrix_world) for o in keep]
    if tint:
        for m in {m for me, _ in out for m in me.materials}:
            n, l = m.node_tree.nodes, m.node_tree.links
            for b in [x for x in n if x.type == "BSDF_PRINCIPLED" and x.inputs["Base Color"].is_linked]:
                src, mix = b.inputs["Base Color"].links[0].from_socket, n.new("ShaderNodeMixRGB")
                mix.blend_type, mix.inputs[0].default_value, mix.inputs[2].default_value = "MULTIPLY", 1.0, (*tint, 1)
                l.new(src, mix.inputs[1])
                l.new(mix.outputs[0], b.inputs["Base Color"])
    for o in new:
        bpy.data.objects.remove(o)
    return out


def put_model(sc, asset, matrix, pieces=None, tint=None, col="Venue"):
    for me, local in sc.once(("model", asset, str(pieces), str(tint)), lambda: load_model(sc, asset, pieces, tint)):
        o = bpy.data.objects.new(asset, me)
        o.matrix_world = matrix @ local
        T.collection(col).objects.link(o)


@part
def model(sc, e):
    """Downloaded model at `center` (and height `z`), `scale` per axis; repeats at every place in `at` if given."""
    for x, y, yaw in e.get("at") or [[*e["center"], e["yaw"]]]:
        m = Matrix.Translation((x, y, sc.base(x, y) + e.get("z", 0.0))) @ Matrix.Rotation(yaw, 4, "Z") @ Matrix.Diagonal((*e.get("scale", (1, 1, 1)), 1))
        put_model(sc, e["asset"], m, e.get("pieces"), e.get("tint"))
