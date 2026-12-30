"""Beach and terrace parts: shore, sea, deck, pool, canopies, sunbeds, palms, string lights, boats."""

import math

import bmesh
import bpy
from mathutils import Matrix, noise

from scene_gen.common import to_local
from scene_gen.parts.landscape import fan
from scene_gen.scene import MT, T, V, part


def shape(name, polys, mat, col="Beach", smooth=False, matrix=None, mats=None):
    """Mesh from separate polygons (lists of points); `mats` gives (materials, index per polygon)."""
    vs, fs = [], []
    for p in polys:
        fs.append(tuple(range(len(vs), len(vs) + len(p))))
        vs += p
    ob = T.add_mesh(name, vs, fs, mat, col, smooth, matrix)
    if mats:
        for m in mats[0][1:]:
            ob.data.materials.append(m)
        ob.data.polygons.foreach_set("material_index", mats[1])
    return ob


def blocks(name, items, mat, matrix, col="Beach", bevel=0.0):
    """Many boxes (x0, x1, y0, y1, z0, z1) in up to three meshes, one per main direction, with local x along the grain."""
    for axis in range(3):
        turn = Matrix([[float((c + axis) % 3 == r) for c in range(3)] for r in range(3)]).to_4x4()  # local x -> `axis`
        vs, fs = [], []
        for q in items:
            size = [q[1] - q[0], q[3] - q[2], q[5] - q[4]]
            if size.index(max(size)) != axis:
                continue
            k, r = len(vs), [q[2 * ((c + axis) % 3)] for c in range(3)]
            t = [q[2 * ((c + axis) % 3) + 1] for c in range(3)]
            vs += [(x, y, z) for x in (r[0], t[0]) for y in (r[1], t[1]) for z in (r[2], t[2])]
            fs += [tuple(k + i for i in f) for f in ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))]
        if vs:
            ob = T.add_mesh(name, vs, fs, mat, col, matrix=matrix @ turn)
            if bevel:
                b = ob.modifiers.new("Bevel", "BEVEL")
                b.width, b.segments, b.use_clamp_overlap = bevel, 2, True


def place(center, yaw, z):
    return Matrix.Translation((*center, z)) @ Matrix.Rotation(yaw, 4, "Z")


# ---------------------------------------------------------------- land and water
@part
def beach(sc, e):
    """Sand falling to the sea in direction `sea_azimuth`, `shore` metres from the origin, with far headlands."""
    a, level, sd = e["sea_azimuth"], e["level"], e["noise_seed"] * 1.37
    decks = [d for d in sc.spec["structure"] if d["type"] == "deck"]

    def inland(x, y):
        q = V((x + sd, y, 0))
        return e["shore"] - x * math.sin(a) - y * math.cos(a) + 2.0 * noise.noise(q / 24) + 0.6 * noise.noise(q / 7)

    def height(x, y):
        u, q = inland(x, y), V((x + sd, y, 3))
        if u < 0:
            z = max(level - 8, level + u * 0.075)
        else:
            z = level * (1 - min(1, u / 11)) ** 1.6 + min(1, u / 6) * (0.05 * noise.noise(q / 0.9) + e["bumps"] * noise.noise(q / 8))
        for h in e["headlands"]:
            (cx, cy), (rx, ry), s = h["center"], h["radius"], h["radius"][0] * 0.5
            d = math.hypot((x - cx) / rx, (y - cy) / ry)
            if d < 1.5:
                f = noise.fractal(V((x / s, y / s, h["height"])), 0.9, 2.1, 6)
                z = max(z, level + h["height"] * (max(0.0, 1 - (d + 0.18 * f) ** 2)) ** 0.8 * (1 + 0.35 * f))
        return z

    def carved(x, y):  # room for pools under the decks
        for d in decks:
            lx, ly = to_local(d["center"], d["yaw"], x, y)
            if abs(lx) < d["size"][0] / 2 - 0.35 and abs(ly) < d["size"][1] / 2 - 0.35:
                return min(-2.6, height(x, y))
        return height(x, y)

    sc.ground, sc.inland, sc.sea_level = height, inland, level
    vs, faces = fan(sc, 0.7, 1500, *((1100, 330, carved, math.pi) if e.get("around") else (420, 330, carved)))
    sand, hills = (sc.mat(m) for m in e["materials"])
    ob = T.add_mesh("Beach", vs, faces, sand, "Outside", smooth=True)
    ob.data.materials.append(hills)
    ob.data.polygons.foreach_set("material_index", [int(p.center.z > 1.5) for p in ob.data.polygons])
    ob.data.attributes.new("inland", "FLOAT", "POINT").data.foreach_set("value", [inland(x, y) for x, y, _ in vs])


@part
def sea(sc, e):
    a, amp = e["azimuth"], e["waves"]

    def height(x, y):
        d, r = x * math.sin(a) + y * math.cos(a), math.hypot(x, y)
        w = 1.4 * noise.noise(V((x / 17, y / 17, 1)))
        swell = math.sin(d * 0.75 + w) + 0.6 * math.sin(d * 1.3 + x * 0.3 + 2 * w) + 1.2 * noise.noise(V((x / 2.6, y / 2.6, 5)))
        return sc.sea_level + amp * swell * min(1, 70 / max(r, 1)) * min(1, max(0.12, -sc.inland(x, y) / 14))

    vs, faces = fan(sc, 2.0, 4500, *((1100, 330, height, math.pi) if e.get("around") else (420, 380, height)))
    far = [sc.inland(x, y) for x, y, _ in vs]
    ob = T.add_mesh("Sea", vs, [f for f in faces if min(far[k] for k in f) < 2.5], sc.mat(e["material"]), "Outside", smooth=True)
    ob.data.attributes.new("inland", "FLOAT", "POINT").data.foreach_set("value", far)


@part
def boat(sc, e):
    n, ln = 9, e["length"]
    m = place(e["center"], e["yaw"], sc.sea_level)
    white, w = sc.mat(e["material"]), lambda t: 0.17 * ln * math.sin(math.pi * (0.1 + 0.9 * t)) ** 0.7
    rows = [[V(((t - 0.5) * ln, s * w(t) * k, z * ln)) for s, k, z in ((-1, 1, 0.09), (-1, 0.6, -0.02), (1, 0.6, -0.02), (1, 1, 0.09))] for t in (i / n for i in range(n + 1))]
    hull = [[p[j], p[j + 1], q[j + 1], q[j]] for p, q in zip(rows, rows[1:]) for j in range(3)] + [[p[0], q[0], q[3], p[3]] for p, q in zip(rows, rows[1:])] + [rows[0]]
    shape("Hull", hull, white, "Outside", matrix=m)
    top = V((0.05 * ln, 0, 1.25 * ln))
    T.curve("Mast", [m @ V((0.05 * ln, 0, 0.05 * ln)), m @ top], ln * 0.008, sc.dark, "Outside", resolution=1)
    if e["sails"]:
        shape("Sail", [[V((0.03 * ln, 0, 0.18 * ln)), V((-0.42 * ln, 0.06 * ln, 0.18 * ln)), top], [V((0.48 * ln, 0, 0.12 * ln)), V((0.1 * ln, 0.05 * ln, 0.16 * ln)), top - V((0, 0, 0.12 * ln))]], white, "Outside", matrix=m)


# ---------------------------------------------------------------- terrace
@part
def deck(sc, e):
    (lx, ly), h, m = e["size"], e["height"], place(e["center"], e["yaw"], 0)
    sc.decks.append((lambda x, y: all(abs(q) < s / 2 for q, s in zip(to_local(e["center"], e["yaw"], x, y), e["size"])), h))
    holes = []
    for p in sc.spec["items"]:
        if p["type"] == "pool":
            cx, cy = to_local(e["center"], e["yaw"], *p["center"])
            if abs(cx) < lx / 2 and abs(cy) < ly / 2:
                holes.append((cx - p["size"][0] / 2, cx + p["size"][0] / 2, cy - p["size"][1] / 2, cy + p["size"][1] / 2))
    planks, w = [], e["plank"]
    n = int(ly / w)
    for i in range(n):
        y0, y1 = -ly / 2 + i * ly / n, -ly / 2 + (i + 1) * ly / n - 0.008
        spans = [(-lx / 2, lx / 2)]
        for a, b, c, d in holes:
            if y1 > c and y0 < d:
                spans = [s for q, r in spans for s in ((q, min(r, a)), (max(q, b), r)) if s[1] - s[0] > 0.02]
        for a, b in spans:  # boards of varied length, end to end
            while b - a > 0.02:
                c = b if b - a < 3.4 else a + sc.rng.uniform(1.8, 3.2)
                planks.append((a, c - 0.004, y0, y1, h - 0.035, h))
                a = c
    wood = sc.mat(e["material"])
    if sc.library[e["material"]]["kind"] == "boards":
        scanned_boards(sc, planks, wood, m)
    else:
        blocks("Planks", planks, wood, m)
    skirt = []
    for s in (-1, 1):
        for i in range(math.ceil((h + 0.6) / 0.16)):  # boards stacked down into the sand
            z = (h - 0.16 * (i + 1) + 0.006, h - 0.16 * i)
            skirt += [(-lx / 2, lx / 2, *sorted((s * ly / 2, s * (ly / 2 + 0.03))), *z), (*sorted((s * lx / 2, s * (lx / 2 + 0.03))), -ly / 2, ly / 2, *z)]
    side = sc.plain(f"{e['material']}_side", tuple(0.6 * c for c in sc.color(e["material"])), 0.9, 0.0, MT.grain(14, 0.4, 0.01)) if sc.library[e["material"]]["kind"] == "boards" else wood
    blocks("Skirt", skirt, side, m)
    if h > 0.3:  # steps towards the sea
        c, k = e["steps_at"] * lx, max(1, round(h / 0.17) - 1)
        blocks("Steps", [(c - 1.1, c + 1.1, ly / 2 + 0.3 * i, ly / 2 + 0.3 * (i + 1), -0.4, h - h / (k + 1) * (i + 1)) for i in range(k)], wood, m)


def scanned_boards(sc, planks, mat, matrix):
    """Deck boards that each show one random strip of the scanned planks, slightly uneven in height."""
    q, vs, fs, co = MT.BOARDS, [], [], []
    for x0, x1, y0, y1, z0, z1 in planks:
        k, shift, row, lift = len(vs), sc.rng.random(), sc.rng.randrange(q["count"]), [sc.rng.uniform(-0.004, 0.003) for _ in range(2)]
        flip = sc.rng.random() < 0.5
        for a, x in enumerate((x0, x1)):
            for b, y in enumerate((y0, y1)):
                for c, z in enumerate((z0, z1)):
                    vs.append((x, y, z + lift[a]))
                    co.append((shift + x / q["metres"], 1 - q["first"] - (row + 0.04 + 0.92 * (1 - b if flip else b)) / q["count"], 0.0))
        fs += [tuple(k + i for i in f) for f in ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))]
    ob = T.add_mesh("Planks", vs, fs, mat, "Beach", matrix=matrix)
    ob.data.attributes.new("board_co", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", [x for p in co for x in p])
    b = ob.modifiers.new("Bevel", "BEVEL")
    b.width, b.segments = 0.004, 2


@part
def pool(sc, e):
    (lx, ly), z = e["size"], sc.base(*e["center"])
    m, x, y, d, t = place(e["center"], e["yaw"], z), lx / 2, ly / 2, e["depth"], 0.3
    blocks("PoolTiles", [(-x, x, -y, y, -d - 0.1, -d), (-x - 0.1, -x, -y, y, -d, -0.02), (x, x + 0.1, -y, y, -d, -0.02), (-x, x, -y - 0.1, -y, -d, -0.02), (-x, x, y, y + 0.1, -d, -0.02)], sc.mat(e["tile"]), m)
    for q in ((-x - t, x + t, -y - t, -y), (-x - t, x + t, y, y + t), (-x - t, -x, -y, y), (x, x + t, -y, y)):
        T.box("Coping", (q[1] - q[0], q[3] - q[2], 0.07), V(((q[0] + q[1]) / 2, (q[2] + q[3]) / 2, 0.01)), sc.concrete, "Beach", 0.015, 0, 2, m)
    shape("PoolWater", [[V((-x, -y, -0.13)), V((x, -y, -0.13)), V((x, y, -0.13)), V((-x, y, -0.13))]], sc.mat(e["water"]), matrix=m)


def thatch(sc, name, sides, mat, density=110):
    """Straw roof in local coordinates. Each side is (eave left, eave right, ridge right, ridge left)."""
    polys = []
    for a, b, c, d in sides:
        polys.append([a, b, c, d] if (c - d).length > 1e-4 else [a, b, c])
        nrm, slope = (b - a).cross(d - a).normalized(), ((d + c) / 2 - (a + b) / 2).length
        for _ in range(int(((b - a).length + (c - d).length) / 2 * slope * density)):
            t, s = 1 - math.sqrt(sc.rng.random()) if (c - d).length < 1e-4 else sc.rng.random(), sc.rng.random()
            t = min(t, 0.97)
            top = a.lerp(d, t).lerp(b.lerp(c, t), s) + nrm * sc.rng.uniform(0.02, 0.07)
            down = ((a.lerp(b, s) - d.lerp(c, s)).normalized() + (b - a).normalized() * sc.rng.uniform(-0.12, 0.12)) * sc.rng.uniform(0.35, 0.6) - nrm * 0.02
            w = (b - a).normalized() * sc.rng.uniform(0.008, 0.02)
            polys.append([top - w, top + w, top + down + w * 0.5, top + down - w * 0.5])
    return shape(name, polys, mat)


@part
def canopy(sc, e):
    """Posts and beams with a roof: `slats`, `fabric`, `thatch` or `flat`."""
    (lx, ly), h, wood = e["size"], e["height"], sc.mat(e["material"])
    z = sc.base(*e["center"])
    m, p = place(e["center"], e["yaw"], z), 0.07
    xs = [-lx / 2 + lx * i / max(1, round(lx / 3.4)) for i in range(max(1, round(lx / 3.4)) + 1)]
    blocks("Posts", [(x - p, x + p, s * ly / 2 - p, s * ly / 2 + p, -0.6, h) for x in xs for s in (-1, 1)], wood, m)
    beams = [(-lx / 2 - 0.3, lx / 2 + 0.3, s * ly / 2 - 0.05, s * ly / 2 + 0.05, h - 0.2, h) for s in (-1, 1)]
    beams += [(x - 0.05, x + 0.05, -ly / 2 - 0.3, ly / 2 + 0.3, h, h + 0.16) for x in xs]
    blocks("Beams", beams, wood, m)
    kind, mat, o = e["roof"], sc.mat(e["roof_material"]), 0.5
    if kind == "slats":
        n = int(ly / 0.24)
        blocks("Slats", [(-lx / 2 - 0.3, lx / 2 + 0.3, -ly / 2 + ly * i / n - 0.025, -ly / 2 + ly * i / n + 0.025, h + 0.16, h + 0.26) for i in range(n + 1)], mat, m)
    elif kind == "flat":
        T.box("Roof", (lx + 1.0, ly + 1.0, 0.16), V((0, 0, h + 0.24)), mat, "Beach", 0.02, 0, 2, m)
    elif kind == "fabric":  # cloth hanging in waves between the cross beams
        nx, ny = 16 * (len(xs) - 1), 10
        g = [[V((-lx / 2 + lx * i / nx, -ly / 2 + ly * j / ny, h + 0.17 - 0.34 * abs(math.sin(math.pi * i / 16)) - 0.02 * math.sin(j * 2.1 + i))) for j in range(ny + 1)] for i in range(nx + 1)]
        w = ny + 1
        T.add_mesh("Cloth", [q for r in g for q in r], [(i * w + j, (i + 1) * w + j, (i + 1) * w + j + 1, i * w + j + 1) for i in range(nx) for j in range(ny)], mat, "Beach", True, m)
    else:
        x, y, rise = lx / 2 + o, ly / 2 + o, min(lx, ly) * 0.42
        k = max(0.0, x - y)
        ridge = [V((-k, 0, h + rise)), V((k, 0, h + rise))] if x > y else [V((0, 0, h + rise))] * 2
        q = [V((-x, -y, h)), V((x, -y, h)), V((x, y, h)), V((-x, y, h))]
        thatch(sc, "Thatch", [(q[0], q[1], ridge[1], ridge[0]), (q[1], q[2], ridge[1], ridge[1]), (q[2], q[3], ridge[0], ridge[1]), (q[3], q[0], ridge[0], ridge[0])], mat).matrix_world = m


def smooth(sc, name):
    """Plain painted version of a wood, for thin poles and frames where grain would only look like noise."""
    return sc.plain(f"{name}_smooth", sc.color(name), 0.5)


def market_parasol(sc, u, at):
    """Timber-ribbed canvas parasol: panels stretched between ribs with folds, stitched seams, a hanging edge and a vent cap."""
    r, h, n, nj, nt = u["radius"], u["height"], u.get("panels", 8), 26, 22
    cloth, wood = sc.mat(u["materials"][0]), smooth(sc, u["pole"])

    def build():
        import random

        rng = random.Random(str(u))
        rib = lambda i, t: V((math.cos(2 * math.pi * i / n) * r * t, math.sin(2 * math.pi * i / n) * r * t, h + 0.08 - u.get("drop", 0.3) * r * t ** 1.12))
        parts, seam_at = [], []

        def sheet(rows, seams, name):  # rows of points -> smooth mesh with the `seam` attribute
            w = len(rows[0])
            ob = T.add_mesh(name, [p for q in rows for p in q], [(i * w + j, (i + 1) * w + j, (i + 1) * w + j + 1, i * w + j + 1) for i in range(len(rows) - 1) for j in range(w - 1)], cloth, "Beach", True)
            ob.data.attributes.new("seam", "FLOAT", "POINT").data.foreach_set("value", [x for q in seams for x in q])
            parts.append(ob)

        def panel(i, j, t, seed, slack=1.0):
            p = rib(i, t).lerp(rib(i + 1, t), j)
            mid, side = math.sin(math.pi * j), min(j, 1 - j)
            pull = 1 - 0.012 * mid * t ** 3  # the free edge bows inwards between the rib tips
            z = -0.02 * r * mid * t ** 1.6 * slack
            z += 0.011 * t ** 2 * math.sin(j * 40 + seed + 4 * t) * math.exp(-9 * side)  # puckers along the stitching
            z += 0.012 * t * slack * noise.noise(V((j * 3.2, t * 2.4, seed))) + 0.012 * t ** 2 * noise.noise(V((j * 11, t * 2.0, seed + 9)))
            fan_ = math.atan2(1 - t, side + 0.02)  # tension folds that run from the rib tips
            z += 0.012 * math.sin(fan_ * 15 + seed) * math.exp(-((1 - t) ** 2 + side ** 2) * 14) * (1 - math.exp(-side * 18))
            return V((p.x * pull, p.y * pull, p.z + z))

        for i in range(n):
            seed = rng.uniform(0, 40)
            rows = [[panel(i, j / nj, 0.06 + 0.94 * k / nt, seed) for j in range(nj + 1)] for k in range(nt + 1)]
            dirt = [[max(math.exp(-min(j, nj - j) * 0.9), 0.8 * math.exp(-(nt - k) * 0.9), 0.25 * k / nt) for j in range(nj + 1)] for k in range(nt + 1)]
            sheet(rows, dirt, "ParasolPanel")
            hang, rows, dirt = u.get("valance", 0.165), [], []
            for k in range(7):  # hanging edge with loose vertical folds
                row = []
                for j in range(nj + 1):
                    p, s = panel(i, j / nj, 1.0, seed), k / 6
                    out = V((p.x, p.y, 0)).normalized()
                    wave = (0.003 * math.sin(j * 1.35 + seed) + 0.009 * noise.noise(V((j * 0.35, seed, 2)))) * s
                    row.append(p + out * (0.004 * min(1, 3 * s) + wave + 0.006 * s) + V((0, 0, 0.004 * (1 - s))) - V((0, 0, hang * s + 0.006 * s * noise.noise(V((j * 0.2, seed, 7))))))
                rows.append(row)
                dirt.append([0.75 if k == 6 else 0.5 if k == 0 else 0.25] * (nj + 1))
            sheet(rows, dirt, "ParasolValance")
            if u.get("vent", True):
                rows = [[panel(i, j / 10, 0.02 + 0.3 * k / 6, seed + 3, 0.5) + V((0, 0, 0.075 - 0.02 * k / 6)) for j in range(11)] for k in range(7)]
                rows.append([p + V((p.x * 0.02, p.y * 0.02, -0.06 - 0.008 * math.sin(j * 1.9 + seed))) for j, p in enumerate(rows[-1])])
                sheet(rows, [[0.7 if k >= 6 else 0.7 * math.exp(-min(j, 10 - j) * 1.2) for j in range(11)] for k in range(8)], "ParasolCap")
            a = [rib(i, t) for t in (0.04, 0.35, 0.7, 1.0)]
            parts.append(T.curve("ParasolSeam", [p + V((0, 0, 0.004)) for p in a], 0.0055, cloth, "Beach", resolution=1))
            parts.append(T.curve("ParasolRib", [p - V((0, 0, 0.022)) for p in a], 0.0125, wood, "Beach", resolution=1))
            parts.append(T.curve("ParasolStrut", [V((math.cos(2 * math.pi * i / n) * 0.05, math.sin(2 * math.pi * i / n) * 0.05, h - 0.42 * r - 0.05)), rib(i, 0.55) - V((0, 0, 0.03))], 0.01, wood, "Beach", resolution=1))
        up = lambda z: V((0, 0, z))
        parts.append(T.cylinder("ParasolHub", up(h - 0.42 * r - 0.11), up(h - 0.42 * r - 0.01), 0.055, wood, "Beach", n=16, bevel=0.008))
        parts.append(T.cylinder("ParasolCrown", up(h - 0.03), up(h + 0.05), 0.06, wood, "Beach", n=16, bevel=0.008))
        parts.append(T.cylinder("ParasolPole", up(-0.3), up(h + 0.08), 0.024, wood, "Beach", n=16))
        parts.append(T.cylinder("ParasolFinial", up(h + 0.12), up(h + 0.2), 0.02, wood, "Beach", n=12, bevel=0.008))
        return parts

    key = ("market", str(u))
    fresh = key not in sc.cache
    if fresh:
        made = build()
        bpy.context.view_layer.update()
        sc.cache[key] = [(o, o.matrix_world.copy()) for o in made]
    place_ = Matrix.Translation(at) @ Matrix.Rotation(u["turn"] if "turn" in u else sc.rng.uniform(0, 1), 4, "Z")
    for o, local in sc.cache[key]:
        if not fresh:
            c = o.copy()  # shares the mesh
            if "segment" in c:
                del c["segment"]
            T.collection("Beach").objects.link(c)
            o = c
        o.matrix_world = place_ @ local


def umbrella(sc, u, at):
    """Parasol from its settings; identical ones share a mesh."""
    r, h, mats = u["radius"], u["height"], [sc.mat(x) for x in u["materials"]]
    if u["kind"] == "market":
        return market_parasol(sc, u, at)
    key = ("umbrella", str(u), sc.rng.randrange(4) if u["kind"] == "thatch" else 0)  # four straw roofs, so neighbours differ
    if u["kind"] == "thatch":
        n = 12
        ring = [V((math.cos(2 * math.pi * i / n) * r, math.sin(2 * math.pi * i / n) * r, h - 0.32 * r)) for i in range(n)]
        make = lambda: thatch(sc, "ThatchTop", [(ring[i], ring[(i + 1) % n], V((0, 0, h + 0.15 * r)), V((0, 0, h + 0.15 * r))) for i in range(n)], mats[0], 260)
    else:
        def make():
            polys, idx, n, k = [], [], 8, 6
            def at_(i, j, t):  # panel i, across j/k, down t
                a = 2 * math.pi * (i + j / k) / n
                flat = math.cos(math.pi / n) / math.cos(2 * math.pi * (j / k - 0.5) / n)
                q = r * t * (1 + (flat - 1) * t)
                return V((math.cos(a) * q, math.sin(a) * q, h + 0.1 - u.get("drop", 0.42) * r * t ** 1.35 - 0.05 * t * math.sin(math.pi * j / k)))
            for i in range(n):
                for j in range(k):
                    for s in range(5):
                        polys.append([at_(i, j, s / 5), at_(i, j, (s + 1) / 5), at_(i, j + 1, (s + 1) / 5), at_(i, j + 1, s / 5)])
                    a, b = at_(i, j, 1), at_(i, j + 1, 1)
                    polys.append([a, a - V((0, 0, 0.16)), b - V((0, 0, 0.16)), b])
                    idx += [i % len(mats)] * 6
            if u.get("vent"):  # small raised cap over the opening at the top
                for i in range(n):
                    cap = [at_(i, j, t) + V((0, 0, 0.09)) for j, t in ((0, 0), (0, 0.26), (k, 0.26))]
                    polys += [cap, [cap[1], cap[1] - V((0, 0, 0.07)), cap[2] - V((0, 0, 0.07)), cap[2]]]
                    idx += [i % len(mats)] * 2
            return shape("ParasolTop", polys, mats[0], mats=(mats, idx))
    fresh = key not in sc.cache
    top = sc.once(key, make)
    if not fresh:
        top = bpy.data.objects.new(top.name, top.data)
        T.collection("Beach").objects.link(top)
    top.matrix_world = Matrix.Translation(at) @ Matrix.Rotation(sc.rng.uniform(0, 6.28), 4, "Z")
    if u["kind"] == "thatch":  # weathered by hand and wind: none stands quite straight or has quite the same height
        top.matrix_world = top.matrix_world @ Matrix.Rotation(sc.rng.gauss(0, 0.025), 4, "X") @ Matrix.Diagonal((sc.rng.uniform(0.94, 1.06), sc.rng.uniform(0.94, 1.06), sc.rng.uniform(0.985, 1.03), 1))
    T.cylinder("ParasolPole", at - V((0, 0, 0.3)), at + V((0, 0, h + 0.1)), 0.03, smooth(sc, u["pole"]), "Beach", n=14)


def lounger(sc, m, frame, cloth, towel=None, back=0.6):
    """Sunbed, feet towards local +y; `back` is the angle of the backrest."""
    put = lambda n, s, c, mt, b: T.box(n, s, V(c), mt, "Beach", b, 0, 3, m)
    for s in (-1, 1):
        put("BedRail", (0.05, 1.95, 0.08), (s * 0.33, 0, 0.27), frame, 0.008)
        for y in (-0.85, 0.85):
            put("BedLeg", (0.05, 0.05, 0.26), (s * 0.33, y, 0.12), frame, 0.005)
    put("BedSeat", (0.64, 1.25, 0.03), (0, 0.35, 0.3), frame, 0.004)
    put("BedCushion", (0.64, 1.25, 0.09), (0, 0.35, 0.36), cloth, 0.035)
    hinge = m @ Matrix.Translation((0, -0.28, 0.31)) @ Matrix.Rotation(-back, 4, "X")
    T.box("BackFrame", (0.64, 0.74, 0.03), V((0, -0.37, 0)), frame, "Beach", 0.004, 0, 2, hinge)
    T.box("BackCushion", (0.64, 0.74, 0.09), V((0, -0.37, 0.06)), cloth, "Beach", 0.035, 0, 3, hinge)
    T.box("HeadRoll", (0.5, 0.16, 0.1), V((0, -0.62, 0.14)), towel or cloth, "Beach", 0.045, 0, 4, hinge)
    if towel:
        put("Towel", (0.5, 0.62, 0.02), (0.03, 0.62, 0.413), towel, 0.008)


@part
def sunbeds(sc, e):
    """Grid of sunbed pairs, each pair with a parasol and a small table, looking along `facing`."""
    yaw = e["facing"] - math.pi / 2
    frame, cloth, towel = smooth(sc, e["frame"]), sc.mat(e["cushion"]), [sc.mat(x) for x in ([e["towel"]] if isinstance(e["towel"], str) else e["towel"])]
    for i in range(e["cols"]):
        for j in range(e["rows"]):
            c = place(e["center"], yaw, 0) @ V(((i - (e["cols"] - 1) / 2) * e["spacing"][0], (j - (e["rows"] - 1) / 2) * e["spacing"][1], 0))
            z = sc.base(c.x, c.y)
            m = place((c.x, c.y), yaw, z)
            for s in (-1, 1):
                turn = Matrix.Translation((s * 0.72, sc.rng.uniform(-0.18, 0.18), 0)) @ Matrix.Rotation(sc.rng.gauss(0, 0.07), 4, "Z")
                lounger(sc, m @ turn, frame, cloth, sc.rng.choice(towel) if sc.rng.random() < 0.5 else None, sc.rng.choice((0.04, 0.35, 0.6, 0.8, 1.0)))
            top = m @ V((0, -0.25, 0.4))
            T.cylinder("SideTable", top, top + V((0, 0, 0.03)), 0.2, frame, "Beach", n=24)
            umbrella(sc, e["umbrella"], m @ V((0, -0.55, 0)))


@part
def daybed(sc, e):
    """Four-poster beach bed with a cloth roof and gathered curtains."""
    m, s, h = place(e["center"], e["facing"] - math.pi / 2, sc.base(*e["center"])), e["size"] / 2, 2.15
    wood, cloth, soft = sc.mat(e["material"]), sc.mat(e["cloth"]), sc.mat(e["pillow"])
    p = 0.05
    blocks("BedFrame", [(x * s - p, x * s + p, y * s - p, y * s + p, -0.3, h) for x in (-1, 1) for y in (-1, 1)] + [(-s, s, -s, s, 0.22, 0.32)]
           + [(-s - p, s + p, y * s - p, y * s + p, h - 0.1, h) for y in (-1, 1)] + [(x * s - p, x * s + p, -s, s, h - 0.1, h) for x in (-1, 1)], wood, m)
    T.box("Mattress", (2 * s - 0.12, 2 * s - 0.12, 0.2), V((0, 0, 0.42)), cloth, "Beach", 0.07, 0, 4, m)
    for i in range(3):
        q = T.box("BedPillow", (0.52, 0.17, 0.42), V(((i - 1) * 0.58, -s + 0.3, 0.7)), soft if i == 1 else cloth, "Beach", 0.075, 0, 4, m)
        q.matrix_world = q.matrix_world @ Matrix.Rotation(-0.35, 4, "X")
    n = 12
    g = [V((-s + 2 * s * i / n, -s + 2 * s * j / n, h + 0.03 - 0.16 * math.sin(math.pi * i / n) * math.sin(math.pi * j / n))) for i in range(n + 1) for j in range(n + 1)]
    T.add_mesh("BedRoof", g, [(i * (n + 1) + j, (i + 1) * (n + 1) + j, (i + 1) * (n + 1) + j + 1, i * (n + 1) + j + 1) for i in range(n) for j in range(n)], cloth, "Beach", True, m)
    for x in (-1, 1):
        for y in (-1, 1) if e["curtains"] else ():
            k, rows, w = 26, 9, sc.rng.uniform(0.3, 0.45)
            v = []
            for r in range(rows + 1):
                t = r / rows  # tied in the middle
                pinch = 1 - 0.72 * math.exp(-(((t - 0.52) / 0.17) ** 2))
                v += [V((x * s + 0.05 * pinch * math.sin(i * 1.45 + x), y * (s - 0.04 - w * pinch * i / k), (h - 0.08) * (1 - t) + 0.08)) for i in range(k + 1)]
            T.add_mesh("Curtain", v, [(r * (k + 1) + i, r * (k + 1) + i + 1, (r + 1) * (k + 1) + i + 1, (r + 1) * (k + 1) + i) for r in range(rows) for i in range(k)], cloth, "Beach", True, m)


@part
def palm_tree(sc, e):
    x, y = e["center"]
    h, n, k, r0 = e["height"], 46, 12, 0.1 + 0.014 * e["height"]
    base = V((x, y, sc.base(x, y) - 0.15))
    lean = V((math.cos(e["lean_dir"]), math.sin(e["lean_dir"]), 0)) * e["lean"] * h
    mid = lambda t: base + lean * t ** 1.8 + V((0, 0, h * t))
    v = []
    for i in range(n + 1):
        t = i / n
        r = r0 * (1.0 - 0.45 * t + 0.6 * math.exp(-t * 22)) * (1.09 if i % 2 else 0.94)  # leaf scars
        v += [mid(t) + V((math.cos(2 * math.pi * j / k) * r, math.sin(2 * math.pi * j / k) * r, 0)) for j in range(k)]
    T.add_mesh("Trunk", v, [(i * k + j, i * k + (j + 1) % k, (i + 1) * k + (j + 1) % k, (i + 1) * k + j) for i in range(n) for j in range(k)], sc.mat(e["material"]), "Plants", smooth=True)
    meshes = sc.once("LeafMesh_palm", lambda: [T.leaf_mesh("palm", sc.mat("leaf"), i) for i in range(5)])
    top = mid(1.0)
    for i in range(e["fronds"]):  # old fronds hang down the outside, young ones stand up in the middle
        t = (i + 0.5) / e["fronds"]
        o = bpy.data.objects.new("Frond", sc.rng.choice(meshes))
        turn = Matrix.Rotation(i * 2.39996 + sc.rng.uniform(-0.3, 0.3), 4, "Z") @ Matrix.Rotation(0.95 - 1.55 * t + sc.rng.uniform(-0.15, 0.15), 4, "Y") @ Matrix.Rotation(sc.rng.uniform(-0.3, 0.3), 4, "X")
        o.matrix_world = Matrix.Translation(top) @ turn @ Matrix.Scale(e["crown"] * sc.rng.uniform(0.85, 1.15), 4)
        T.collection("Plants").objects.link(o)


@part
def string_lights(sc, e):
    """Bulbs on sagging wires between points given as x, y and height above the ground or deck."""
    pts = [V((x, y, sc.base(x, y) + h)) for x, y, h in e["points"]]
    names = e["material"] if isinstance(e["material"], list) else [e["material"]]
    bulbs = [sc.once(("BulbMesh", n), lambda n=n: bulb_mesh(sc.mat(n))) for n in names]
    for a, b in zip(pts, pts[1:]):
        n = max(6, int((b - a).length / e["spacing"]))
        q = [a.lerp(b, i / n) - V((0, 0, 4 * e["sag"] * (i / n) * (1 - i / n))) for i in range(n + 1)]
        T.curve("Wire", q, 0.008, sc.dark, "Lights", resolution=1)
        for i, c in enumerate(q[1:-1]):
            o = bpy.data.objects.new("Bulb", bulbs[i % len(bulbs)])
            o.location = c - V((0, 0, 0.06))
            T.collection("Lights").objects.link(o)
            if e.get("cast") and i % 3 == 0:  # after dark some of them light up what is near
                d = bpy.data.lights.new("BulbLight", "POINT")
                d.energy, d.color, d.shadow_soft_size = e["cast"], sc.color(names[i % len(names)]), 0.03
                q_ = bpy.data.objects.new("BulbLight", d)
                q_.location, q_.visible_camera, q_.visible_glossy = c - V((0, 0, 0.1)), False, False
                T.collection("Lights").objects.link(q_)
            T.cylinder("Socket", c + V((0, 0, 0.004)), c - V((0, 0, 0.035)), 0.013, sc.dark, "Lights", n=8)
    if e["poles"]:
        for p, (x, y, h) in zip(pts, e["points"]):
            T.cylinder("LightPole", p - V((0, 0, h + 0.4)), p + V((0, 0, 0.05)), 0.035, sc.dark, "Beach", n=12)


def bulb_mesh(mat):
    b, me = bmesh.new(), bpy.data.meshes.new("Bulb")
    bmesh.ops.create_icosphere(b, subdivisions=2, radius=0.024)
    b.to_mesh(me)
    b.free()
    me.materials.append(mat)
    return me
