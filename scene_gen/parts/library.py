"""Grand old library: tiers of iron balconies round a hall, clustered columns, stacks full of books, skylight, reading desks.

`library_hall` holds the measures; the other parts read them from it. Side bays run along y, the hall is centred on x = 0.
"""

import math
import random

import bmesh
import bpy
from mathutils import Matrix

from scene_gen.parts.beach import blocks, place, shape
from scene_gen.parts.club import outward, sweep
from scene_gen.parts.surroundings import copies
from scene_gen.parts.venue import Pieces, lathe
from scene_gen.scene import T, V, part

TAU, PI = 2 * math.pi, math.pi
COL = "Library"
MOVE = Matrix.Translation


def hall_of(sc):
    return next(e for e in sc.spec["structure"] if e["type"] == "library_hall")


def turn(a, axis="Z"):
    return Matrix.Rotation(a, 4, axis)


def upright(ob):
    """Turn the object's local x axis up without moving it, so that wood grain runs along a leg or post."""
    r = Matrix(((0, 1, 0, 0), (0, 0, 1, 0), (1, 0, 0, 0), (0, 0, 0, 1)))
    ob.data.transform(r.inverted())
    ob.matrix_world = ob.matrix_world @ r
    return ob


def group(make, wood=False):
    """Everything `make` creates, as one thing that can be put in many places. Wooden pieces stay apart, as each has its own grain."""
    before = set(bpy.data.objects)
    make()
    made = [o for o in bpy.data.objects if o not in before]
    if wood:
        bpy.context.view_layer.update()
        return Pieces(made, bpy.data.objects.new("Holder", None))
    return Baked(made)


class Baked:
    """Objects joined into one mesh with their modifiers applied, to be shown in many places."""

    def __init__(self, made):
        bpy.context.view_layer.update()
        view, bm, slots = bpy.context.evaluated_depsgraph_get(), bmesh.new(), []
        for o in made:
            me = bpy.data.meshes.new_from_object(o.evaluated_get(view), depsgraph=view)
            me.transform(o.matrix_world)
            if o.matrix_world.determinant() < 0:
                me.flip_normals()
            mats = [m for m in me.materials]
            for m in mats:
                if m not in slots:
                    slots.append(m)
            old = [slots.index(m) for m in mats] or [0]
            index = [old[min(p.material_index, len(old) - 1)] for p in me.polygons]
            me.materials.clear()
            for m in slots:
                me.materials.append(m)
            me.polygons.foreach_set("material_index", index)
            bm.from_mesh(me)
            bpy.data.meshes.remove(me)
        self.mesh = bpy.data.meshes.new(made[0].name)
        for m in slots:
            self.mesh.materials.append(m)
        bm.to_mesh(self.mesh)
        bm.free()
        for o in made:
            bpy.data.objects.remove(o)

    def put(self, m, col):
        o = bpy.data.objects.new(self.mesh.name, self.mesh)
        o.matrix_world = m
        T.collection(col).objects.link(o)


# ---------------------------------------------------------------- building blocks
def tubes(name, paths, mat, matrix=None, sides=5, flat=1.0):
    """Bars bent along curves in the local x-z plane, as one mesh. Each path is (points, radius); radius may be a list. `flat` scales the depth."""
    vs, fs = [], []
    for pts, r in paths:
        n0, n = len(vs), len(pts)
        for i, p in enumerate(pts):
            a, b = pts[max(i - 1, 0)], pts[min(i + 1, n - 1)]
            dx, dz = b[0] - a[0], b[1] - a[1]
            k = math.hypot(dx, dz) or 1.0
            q = r[i] if isinstance(r, (list, tuple)) else r
            y = p[2] if len(p) > 2 else 0.0
            for s in range(sides):
                t = TAU * s / sides
                vs.append((p[0] - dz / k * q * math.cos(t), y + q * flat * math.sin(t), p[1] + dx / k * q * math.cos(t)))
        fs += [(n0 + i * sides + s, n0 + (i + 1) * sides + s, n0 + (i + 1) * sides + (s + 1) % sides, n0 + i * sides + (s + 1) % sides) for i in range(n - 1) for s in range(sides)]
        fs += [tuple(n0 + s for s in range(sides)), tuple(n0 + (n - 1) * sides + s for s in reversed(range(sides)))]
    return T.add_mesh(name, vs, fs, mat, COL, True, matrix)


def spiral(cx, cz, r, start, turns, grow=0.18, n=26):
    """Scroll that starts at radius `r` and winds inwards."""
    return [(cx + r * (1 - (1 - grow) * i / n) * math.cos(start + TAU * turns * i / n), cz + r * (1 - (1 - grow) * i / n) * math.sin(start + TAU * turns * i / n)) for i in range(n + 1)]


def stack(name, profile, half, mat, matrix=None, bevel=0.004):
    """Square moulding: (extra width, height) pairs round a core of half-width `half` = (x, y)."""
    vs, n = [], len(profile)
    for o, z in profile:
        x, y = half[0] + o, half[1] + o
        vs += [(-x, -y, z), (x, -y, z), (x, y, z), (-x, y, z)]
    fs = [(4 * i + k, 4 * i + (k + 1) % 4, 4 * i + 4 + (k + 1) % 4, 4 * i + 4 + k) for i in range(n - 1) for k in range(4)] + [(3, 2, 1, 0), tuple(4 * n - 4 + k for k in range(4))]
    ob = T.add_mesh(name, vs, fs, mat, COL, False, matrix)
    if bevel:
        b = ob.modifiers.new("Bevel", "BEVEL")
        b.width, b.segments, b.use_clamp_overlap, b.limit_method, b.angle_limit = bevel, 2, True, "ANGLE", 0.5
    return ob


def acanthus(vs, fs, m, width, height, curl):
    """One carved leaf standing on the origin of `m`, bending out along local -y."""
    nu, nt, n0 = 8, 18, len(vs)
    for j in range(nt + 1):
        t = j / nt
        w = width * (0.62 + 0.5 * math.sin(PI * min(1, t * 1.05)) ** 0.8) * (1 - 0.75 * max(0, t - 0.72) / 0.28) * (0.8 + 0.2 * abs(math.cos(PI * 4.5 * t)))
        bend = curl * max(0.0, (t - 0.45) / 0.55) ** 2
        z = height * (t if t < 0.88 else 0.88 + 0.06 * math.sin((t - 0.88) / 0.12 * PI) - 0.5 * (t - 0.88))
        for i in range(nu + 1):
            u = 2 * i / nu - 1
            ridge = 0.016 * (1 - abs(u)) ** 1.5 + 0.007 * math.cos(u * PI * 3.0) * (1 - 0.5 * t)
            vs.append(m @ V((u * w * 0.5, -bend - ridge - 0.012, z - 0.03 * u * u * height)))
    fs += [(n0 + j * (nu + 1) + i, n0 + j * (nu + 1) + i + 1, n0 + (j + 1) * (nu + 1) + i + 1, n0 + (j + 1) * (nu + 1) + i) for j in range(nt) for i in range(nu)]


def leaves(name, places, mat, matrix=None):
    vs, fs = [], []
    for m, w, h, c in places:
        acanthus(vs, fs, m, w, h, c)
    ob = T.add_mesh(name, vs, fs, mat, COL, True, matrix)
    s = ob.modifiers.new("Thick", "SOLIDIFY")
    s.thickness, s.offset = 0.006, 1
    return ob


def rosette(r, petals=8):
    """Low relief flower facing local -y, as polygons."""
    out = []
    for k in range(petals):
        a = TAU * k / petals
        tip, l, rr = [V((math.cos(b) * q, y, math.sin(b) * q)) for b, q, y in ((a, r, -0.004), (a - PI / petals * 0.9, r * 0.62, -0.002), (a + PI / petals * 0.9, r * 0.62, -0.002))]
        mid = V((math.cos(a) * r * 0.6, -r * 0.3, math.sin(a) * r * 0.6))
        c = V((0, -0.002, 0))
        out += [[c, l, mid], [l, tip, mid], [tip, rr, mid], [rr, c, mid]]
    out += [[V((0, -r * 0.42, 0)), V((r * 0.24 * math.cos(TAU * k / 8), -r * 0.2, r * 0.24 * math.sin(TAU * k / 8))), V((r * 0.24 * math.cos(TAU * (k + 1) / 8), -r * 0.2, r * 0.24 * math.sin(TAU * (k + 1) / 8)))] for k in range(8)]
    return out


# ---------------------------------------------------------------- hall
def ring(half, y0, y1, r=0.6, n=8):
    """Closed plan path round the hall, counter-clockwise, with rounded corners."""
    out = [V((0, y0, 0))]
    for cx, cy, a in ((half - r, y0 + r, -PI / 2), (half - r, y1 - r, 0), (-half + r, y1 - r, PI / 2), (-half + r, y0 + r, PI)):
        out += [V((cx + r * math.cos(a + PI / 2 * i / n), cy + r * math.sin(a + PI / 2 * i / n), 0)) for i in range(n + 1)]
    return [*out, V((0, y0, 0))]


@part
def library_hall(sc, e):
    """Floor, gallery slabs with mouldings, outer walls, coved ceiling and skylight."""
    h, (y0, y1), deep = e["half"], e["y"], e["depth"]
    iron, gold, plaster = sc.mat(e["iron"]), sc.mat(e["gold"]), sc.mat(e["plaster"])
    top, out, tops = e["cornice"], h + deep, [*e["levels"][1:], e["cornice"]]
    path = ring(h, y0, y1)
    nrm = outward(path)
    # floor: white marble with inlays
    X, Y = out + 0.3, (y0 - 1.6, y1 + 1.6)
    T.add_mesh("Floor", [(-X, Y[0], 0), (X, Y[0], 0), (X, Y[1], 0), (-X, Y[1], 0)], [(0, 1, 2, 3)], sc.mat(e["floor"]), "Structure")
    inlay, q = [], e["inlay"]
    rect = lambda a, b, c, d: inlay.append([V((a, c, 0.0008)), V((b, c, 0.0008)), V((b, d, 0.0008)), V((a, d, 0.0008))])
    gem = lambda x, y, s, t=None: inlay.append([V((x - s, y, 0.0012)), V((x, y - (t or s), 0.0012)), V((x + s, y, 0.0012)), V((x, y + (t or s), 0.0012))])
    k = math.floor((y0 - q["start"]) / q["period"]) + 1
    while (y := q["start"] + q["period"] * k) + q["length"] < y1:
        for a, b in q["columns"]:
            rect(a, b, y, y + q["length"])
            rect(-b, -a, y, y + q["length"])
        mid = y - (q["period"] - q["length"]) / 2
        for x in (0, 1.85, -1.85):
            gem(x, mid, 0.2 if x == 0 else 0.13, 0.14 if x == 0 else 0.1)
        gem(0, y + q["length"] / 2, 0.1, 0.07)
        k += 1
    for x in q["lines"]:
        rect(x - 0.035, x + 0.035, y0, y1)
        rect(-x - 0.035, -x + 0.035, y0, y1)
    for i in range(int((y1 - y0) / 0.62)):
        for x in (3.95, 4.4, 5.6, 6.3, 7.0, 7.7, 8.4):
            for s in (-1, 1):
                gem(s * x, y0 + 0.62 * (i + 0.5 * (x in (4.4, 6.3, 7.7))), 0.075, 0.05)
    shape("FloorInlay", inlay, sc.mat(e["floor_dark"]), "Structure")
    # walls
    for s in (-1, 1):
        T.add_mesh("SideWall", [(s * out, Y[0], 0), (s * out, Y[1], 0), (s * out, Y[1], top), (s * out, Y[0], top)], [(0, 1, 2, 3)], plaster, "Structure")
    for y in Y:
        T.add_mesh("EndWall", [(-X, y, 0), (X, y, 0), (X, y, top + 0.6), (-X, y, top + 0.6)], [(0, 1, 2, 3)], plaster, "Structure")
    # galleries
    for i, z in enumerate(tops):
        last = z == top
        slab = [(-out, -h - 0.05, Y[0], Y[1], z - 0.24, z), (h + 0.05, out, Y[0], Y[1], z - 0.24, z), (-h, h, Y[0], y0 - 0.05, z - 0.24, z), (-h, h, y1 + 0.05, Y[1], z - 0.24, z)]
        blocks("Slab", slab, plaster, Matrix(), "Structure")
        for p in e["piers"]:  # beams across the bays
            blocks("BayBeam", [(s * (h + deep / 2) - deep / 2, s * (h + deep / 2) + deep / 2, p - 0.12, p + 0.12, z - 0.42, z - 0.23) for s in (-1, 1)], plaster, Matrix(), "Structure", 0.02)
        prof = [(0.2, -0.42), (0.03, -0.42), (0.03, -0.39), (0.0, -0.37), (0.0, -0.17), (-0.025, -0.16), (-0.03, -0.135), (-0.07, -0.1), (-0.085, -0.06), (-0.085, -0.03), (-0.07, -0.02), (-0.07, 0.0), (0.4, 0.0)]
        if last:
            prof = [(0.2, -0.6), (0.0, -0.6), (0.0, -0.35), (-0.04, -0.33), (-0.05, -0.28), (-0.12, -0.2), (-0.2, -0.16), (-0.22, -0.1), (-0.24, 0.0), (-0.24, 0.05), (0.0, 0.1), (0.0, 0.42)]
        sweep("Fascia", path, nrm, [(o, z + v) for o, v in prof], iron, "Structure")
        copies(sc, ("TrimUnit", i == 0), lambda i=i: trim_unit(sc, gold, i == 0), [m @ MOVE((0, 0, z - (0.62 if last else 0.42))) for m in units(e, 0.56, 0.0)], COL)
    ceiling(sc, e, top + 0.4)


def units(e, step, gap):
    """Frames along the balcony front: x along it, y away from the hall. `gap` leaves room for the columns; the unit is `step` wide, stretched to fit."""
    h, (y0, y1), r, out = e["half"], e["y"], 0.6, []
    for a, b in zip([y0 + r - gap, *e["piers"]], [*e["piers"], y1 - r + gap]):
        size = b - a - 2 * gap
        if size < 0.3:
            continue
        n = max(1, round(size / step))
        for i in range(n):
            y, m = a + gap + size * (i + 0.5) / n, Matrix.Diagonal((size / n / step, 1, 1, 1))
            out += [MOVE((h, y, 0)) @ turn(-PI / 2) @ m, MOVE((-h, y, 0)) @ turn(PI / 2) @ m]
    n = round((2 * h - 2 * r) / step)
    for i in range(n):
        x, m = (2 * h - 2 * r) * ((i + 0.5) / n - 0.5), Matrix.Diagonal(((2 * h - 2 * r) / n / step, 1, 1, 1))
        out += [MOVE((x, y1, 0)) @ m, MOVE((x, y0, 0)) @ turn(PI) @ m]
    for s in (-1, 1):  # rounded corners
        for i in range(2):
            t, m = PI / 4 * (i + 0.5), Matrix.Diagonal((r * PI / 4 / step, 1, 1, 1))
            out += [MOVE((s * (h - r + r * math.sin(t)), y1 - r + r * math.cos(t), 0)) @ turn(-s * t) @ m, MOVE((s * (h - r + r * math.sin(t)), y0 + r - r * math.cos(t), 0)) @ turn(PI + s * t) @ m]
    return out


def trim_unit(sc, gold, key):
    """0.56 m of gilt ornament: a meander on the lowest gallery, beads and small leaves above."""
    vs, items, w = [], [], 0.56
    if key:
        n, a = 5, w / 5
        for i in range(n):
            x, t = -w / 2 + a * i, 0.011
            for q in ((0, a, 0.075, 0.075 + t), (0, t, 0.075, 0.215), (0, a * 0.8, 0.215 - t, 0.215), (a * 0.8 - t, a * 0.8, 0.115, 0.215), (a * 0.32, a * 0.8, 0.115, 0.115 + t), (a * 0.32, a * 0.32 + t, 0.115, 0.17)):
                items.append((x + q[0], x + q[1], -0.009, 0.002, *q[2:]))
    else:
        for i in range(8):
            x = -w / 2 + w * (i + 0.5) / 8
            vs += [[p + V((x, 0, 0.15)) for p in f] for f in rosette(0.026, 6)]
    items += [(-w / 2, w / 2, -0.006, 0.002, 0.045, 0.055), (-w / 2, w / 2, -0.006, 0.002, 0.236, 0.246)]
    for i in range(14):  # beads
        x = -w / 2 + w * (i + 0.5) / 14
        ball = [V((x + 0.014 * math.cos(b) * math.cos(a), -0.075 - 0.014 * math.cos(b) * math.sin(a), 0.318 + 0.014 * math.sin(b))) for b in (-0.9, 0.0, 0.9) for a in (0.0, PI / 3, 2 * PI / 3, PI)]
        vs += [[ball[4 * j + c], ball[4 * j + c + 1], ball[4 * j + c + 5], ball[4 * j + c + 4]] for j in (0, 1) for c in range(3)]
    for a, b, c, d, z0, z1 in items:
        p = [V((x, y, z)) for x in (a, b) for y in (c, d) for z in (z0, z1)]
        vs += [[p[0], p[4], p[5], p[1]], [p[0], p[2], p[6], p[4]], [p[1], p[5], p[7], p[3]], [p[0], p[1], p[3], p[2]], [p[4], p[6], p[7], p[5]]]
    return shape("TrimUnit", vs, gold, COL)


def ceiling(sc, e, z):
    h, (y0, y1), s = e["half"], e["y"], e["skylight"]
    iron, gold, plaster, glass = sc.mat(e["iron"]), sc.mat(e["gold"]), sc.mat(e["cove"]), sc.mat(e["glass"])
    run, rise, n = h - s["half"], s["height"] - z, 14
    at = lambda t: (s["half"] + run * math.cos(t), z + rise * math.sin(t))
    loops = [(at(PI / 2 * i / n), 0.6 * (1 - i / n) + 0.02) for i in range(n + 1)]
    rows = [ring(x, y0 + h - x, y1 - h + x, r) for (x, _), r in loops]
    k = len(rows[0])
    vs = [(p.x, p.y, zz) for row, ((_, zz), _) in zip(rows, loops) for p in row]
    T.add_mesh("Cove", vs, [(i * k + j, i * k + j + 1, (i + 1) * k + j + 1, (i + 1) * k + j) for i in range(n) for j in range(k - 1)], plaster, "Structure", True)
    prof = [(x, zz) for x, zz in (at(PI / 2 * i / 20) for i in range(21))]
    ys = [p for p in e["piers"] if y0 + run * 0.6 < p < y1 - run * 0.6]
    vs, fs, studs = [], [], []
    for p in ys:  # ribs, and an arch on the cove between each two
        for side in (-1, 1):
            k = len(vs)
            for x, zz in prof:
                nx, nz = -(x - s["half"]) / run ** 2, -(zz - z) / rise ** 2
                ln = math.hypot(nx, nz)
                nx, nz = nx / ln, nz / ln
                vs += [(side * (x + nx * d), p + q, zz + nz * d) for q, d in ((-0.24, -0.03), (-0.24, 0.05), (-0.17, 0.05), (-0.17, 0.02), (0.17, 0.02), (0.17, 0.05), (0.24, 0.05), (0.24, -0.03))]
            fs += [(k + 8 * i + j, k + 8 * i + j + 1, k + 8 * i + j + 9, k + 8 * i + j + 8) for i in range(len(prof) - 1) for j in range(7)]
            for i in range(1, 9):
                t = PI / 2 * (i - 0.3) / 8.2
                x, zz = at(t)
                nx, nz = V((-math.cos(t) / run, -math.sin(t) / rise)).normalized()
                m = MOVE((side * (x + nx * 0.02), p, zz + nz * 0.02)) @ V((side * nx, 0, nz)).to_track_quat("-Y", "Z").to_matrix().to_4x4()
                studs += [[m @ q for q in f] for f in rosette(0.12, 10)]
        for q, r, m in ((0.21, 0.03, iron), (-0.21, 0.03, iron), (0.155, 0.014, gold), (-0.155, 0.014, gold)):
            for side in (-1, 1):
                tubes("Rib", [([(side * (x - 0.02), zz - 0.04) for x, zz in prof], r)], m, MOVE((0, p + q, 0)), 8)
    T.add_mesh("RibBand", vs, fs, iron, COL)
    shape("RibRosettes", studs, gold, COL)
    for a, b in zip(ys, ys[1:]):
        for side in (-1, 1):
            for grow, r, m in ((0.84, 0.07, iron), (0.72, 0.02, gold)):
                pts = []
                for i in range(33):
                    u = math.cos(PI * i / 32)
                    x, zz = at(1.25 * grow * math.sqrt(max(0, 1 - u * u)))
                    pts.append(V((side * (x - 0.012), (a + b) / 2 + u * (b - a) / 2 * grow, zz - 0.012)))
                T.curve("CoveArch", pts, r, m, COL, resolution=2)
    for y, f in ((y1, -1), (y0, 1)):  # blind lunettes on the end walls
        for x in (-3.3, 0.0, 3.3):
            arc = lambda r, d: [V((x + r * math.cos(PI * i / 28), y + f * d, z + 0.04 + r * math.sin(PI * i / 28))) for i in range(29)]
            hood = [*arc(1.25, 0.0), *arc(1.25, 0.62), *arc(0.98, 0.62), *arc(0.98, 0.4)]
            T.add_mesh("LunetteHood", hood, [(29 * j + i, 29 * j + i + 1, 29 * j + i + 30, 29 * j + i + 29) for j in range(3) for i in range(28)], plaster, COL)
            shape("LunettePanel", [arc(0.98, 0.4)], plaster, COL)
            for r, w, m in ((1.2, 0.045, iron), (1.03, 0.028, gold), (0.8, 0.016, gold), (0.3, 0.03, iron)):
                T.curve("Lunette", arc(r, 0.62 if r > 1 else 0.42), w, m, COL, resolution=2)
            tubes("LunetteFan", [([(x + q * math.cos(a), z + 0.04 + q * math.sin(a)) for q in (0.3, 0.8)], 0.014) for a in (PI * i / 8 for i in range(1, 8))], gold, MOVE((0, y + f * 0.42, 0)), 6)
    # skylight
    c, zt, ya, yb = s["half"], s["height"], y0 + run, y1 - run
    T.add_mesh("SkylightGlass", [(-c, ya, zt + 0.35), (-c, yb, zt + 0.35), (c, yb, zt + 0.35), (c, ya, zt + 0.35)], [(0, 1, 2, 3)], glass, "Lights")
    frame = ring(c, ya, yb, 0.03, 2)
    sweep("SkylightFrame", frame, outward(frame), [(0.05, zt - 0.1), (-0.1, zt - 0.1), (-0.1, zt - 0.03), (-0.06, zt), (-0.04, zt + 0.1), (0.0, zt + 0.12), (0.0, zt + 0.36)], iron, "Structure")
    rows = round((yb - ya) / s["panel"])
    xs, step = (-c, -c * 0.45, c * 0.45, c), (yb - ya) / rows
    beams = [(x - 0.16, x + 0.16, ya, yb) for x in xs[1:3]] + [(-c, c, ya + step * i - 0.16, ya + step * i + 0.16) for i in range(1, rows)]
    blocks("SkyBeam", [(*q, zt - 0.02, zt + 0.34) for q in beams], iron, Matrix(), "Structure", 0.02)
    blocks("SkyBeamTrim", [q for a, b, d, f in beams for q in (((a + 0.02, a + 0.06, d, f, zt - 0.035, zt), (b - 0.06, b - 0.02, d, f, zt - 0.035, zt)) if b - a < 0.4 else ((a, b, d + 0.02, d + 0.06, zt - 0.035, zt), (a, b, f - 0.06, f - 0.02, zt - 0.035, zt)))], gold, Matrix(), "Structure", 0.008)
    bars = []
    for i in range(rows):
        for a, b in zip(xs, xs[1:]):
            nx, ny = max(2, round((b - a) / 0.62)), max(2, round(step / 0.62))
            dx, dy, v = (b - a) / nx, step / ny, ya + step * i
            bars += [((a + dx * u, v), (a + dx * u, v + step), 0.026) for u in range(1, nx)] + [((a, v + dy * u), (b, v + dy * u), 0.026) for u in range(1, ny)]
            for u in range(nx):
                for w in range(ny):
                    o, g = V((a + dx * (u + 0.5), v + dy * (w + 0.5))), [V((dx / 2, 0)), V((0, dy / 2)), V((-dx / 2, 0)), V((0, -dy / 2))]
                    bars += [(o + g[j], o + g[(j + 1) % 4], 0.018) for j in range(4)]
    polys = []
    for a, b, r in bars:
        a, b = V(a), V(b)
        o = (b - a).normalized().yx * r
        o.x = -o.x
        polys.append([V((*(a - o), zt + 0.3)), V((*(b - o), zt + 0.3)), V((*(b + o), zt + 0.3)), V((*(a + o), zt + 0.3))])
    shape("Muntins", polys, sc.mat(e["muntin"]), "Structure")
    if s.get("light"):
        o = bpy.data.lights.new("SkyFill", "AREA")
        o.shape, o.size, o.size_y, o.energy, o.color = "RECTANGLE", 2 * c, yb - ya, s["light"], s["color"]
        ob = bpy.data.objects.new("SkyFill", o)
        ob.location, ob.visible_camera, ob.visible_glossy = (0, (ya + yb) / 2, zt - 0.15), False, False
        T.collection("Lights").objects.link(ob)


# ---------------------------------------------------------------- columns
def capital(iron, gold, z, r, square=False):
    """Bell with two rows of acanthus, corner scrolls and a square plate on top; 0.46 m high."""
    lathe("Bell", [(r, z), (r * 1.02, z + 0.2), (r * 1.18, z + 0.33), (r * 1.4, z + 0.38)], iron, MOVE((0, 0, 0)), COL, 32)
    lathe("Astragal", [(r, z - 0.03), (r + 0.025, z - 0.02), (r + 0.025, z), (r, z + 0.01)], iron, Matrix(), COL, 32)
    spots = []
    for row, (hh, w, c) in enumerate(((0.2, 0.135, 0.06), (0.32, 0.125, 0.085))):
        for i in range(8):
            a = TAU * (i + 0.5 * row) / 8
            spots.append((MOVE((r * math.cos(a), r * math.sin(a), z)) @ turn(a + PI / 2), w * r / 0.17, hh, c))
    leaves("Acanthus", spots, iron)
    for i in range(4):
        m = turn(PI / 4 + i * PI / 2) @ MOVE((r * 1.05, 0, z + 0.2))
        tubes("Volute", [([(0.0, 0.0), (0.03, 0.08)] + spiral(0.075, 0.115, 0.062, 2.4, -1.6, 0.12), [0.012 + 0.006 * min(1, j / 8) for j in range(29)])], iron, m, 7, 1.9)
    plate = r * 1.32
    stack("Abacus", [(0, z + 0.37), (0.02, z + 0.38), (0.02, z + 0.4), (0.045, z + 0.43), (0.045, z + 0.46)], (plate, plate), iron)
    shape("CapitalFlower", [[turn(i * PI / 2) @ (p + V((0, -plate - 0.03, z + 0.36))) for p in f] for i in range(4) for f in rosette(0.055)], gold, COL)


def fluted(iron, z0, z1, r0, r1, flutes=20):
    n, rows = flutes * 6, 12
    vs, fs = [], []
    for j in range(rows + 1):
        t = j / rows
        r, z = r0 + (r1 - r0) * t ** 1.6, z0 + (z1 - z0) * t
        for i in range(n):
            u = (i % 6) / 6
            cut = 0.0 if u < 0.17 else 0.017 * math.sin(PI * (u - 0.17) / 0.83) * (1 if 0 < j < rows else 0)
            vs.append(((r - cut) * math.cos(TAU * i / n), (r - cut) * math.sin(TAU * i / n), z))
    fs = [(j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for j in range(rows) for i in range(n)]
    ob = T.add_mesh("Shaft", vs, fs, iron, COL, True)
    m = ob.modifiers.new("Edges", "EDGE_SPLIT")
    m.split_angle = 0.5


def tall_pier(sc, iron, gold, top):
    """Ground order: panelled pedestal, square fluted shaft, capital and entablature block up to `top`."""
    stack("Pedestal", [(0.1, 0), (0.1, 0.2), (0.085, 0.22), (0.05, 0.27), (0.03, 0.29), (0.03, 0.32), (0, 0.34), (0, 0.93), (0.02, 0.95), (0.03, 0.99), (0.075, 1.04), (0.085, 1.1), (0.06, 1.12), (0.03, 1.16), (0.03, 1.3), (0.05, 1.32), (0.05, 1.37), (0.01, 1.4), (-0.012, 1.44)], (0.25, 0.25), iron)
    s, a, b = 0.235, 1.42, top - 1.16
    ribs = []
    for x in (-0.088, -0.029, 0.029, 0.088):
        ribs.append((x - 0.014, x + 0.014, a + 0.2, b - 0.12))
    for k in range(4):
        m = turn(k * PI / 2)
        raised = [(-s, -s + 0.065, -s, -s + 0.03, a, b), (s - 0.065, s, -s, -s + 0.03, a, b), (-s + 0.06, s - 0.06, -s, -s + 0.03, a, a + 0.15), (-s + 0.06, s - 0.06, -s, -s + 0.03, b - 0.09, b)]
        blocks("PierFace", raised + [(x0, x1, -s + 0.006, -s + 0.03, z0, z1) for x0, x1, z0, z1 in ribs], iron, m, COL, 0.006)
        # sunk panel with a shell medallion on the pedestal
        blocks("PanelFrame", [(-0.19, 0.19, -0.265, -0.24, 0.38, 0.42), (-0.19, 0.19, -0.265, -0.24, 0.85, 0.89), (-0.19, -0.15, -0.265, -0.24, 0.42, 0.85), (0.15, 0.19, -0.265, -0.24, 0.42, 0.85)], iron, m, COL, 0.008)
        shape("Medallion", [[m @ (p + V((0, -0.252, 0.635))) for p in f] for f in rosette(0.115, 12)], iron, COL)
        lathe("MedallionRim", [(0.12, 0), (0.125, 0.014), (0.14, 0.018), (0.152, 0.01), (0.155, 0)], iron, m @ MOVE((0, -0.249, 0.635)) @ turn(PI / 2, "X"), COL, 32)
        leaves("PierLeaf", [(m @ MOVE((0, -s + 0.02, 1.44)), 0.2, 0.34, 0.03)], iron)
    stack("PierCore", [(0, a - 0.02), (0, b + 0.02)], (s - 0.028, s - 0.028), iron, bevel=0)
    stack("PierNeck", [(0, b), (0.025, b + 0.02), (0.025, b + 0.05), (0, b + 0.06)], (s - 0.01, s - 0.01), iron)
    capital(iron, gold, b + 0.05, s * 0.93)
    block_over(iron, gold, b + 0.5, top)


def block_over(iron, gold, z0, z1):
    h = z1 - z0
    stack("Entablature", [(0, z0), (0, z0 + h * 0.22), (0.02, z0 + h * 0.24), (0.02, z0 + h * 0.3), (0, z0 + h * 0.33), (0, z0 + h * 0.62), (0.03, z0 + h * 0.66), (0.06, z0 + h * 0.76), (0.1, z0 + h * 0.86), (0.11, z0 + h)], (0.255, 0.255), iron)
    shape("EntablatureFlower", [[turn(k * PI / 2) @ (p + V((0, -0.257, z0 + h * 0.475))) for p in f] for k in range(4) for f in rosette(min(0.09, h * 0.13), 10)], gold, COL)


def round_column(sc, iron, gold, h):
    """Upper order, `h` high: square plinth, fluted round shaft, capital and block."""
    stack("Plinth", [(0.07, 0), (0.07, 0.12), (0.02, 0.17), (0, 0.19), (0, 0.55), (0.03, 0.58), (0.06, 0.64), (0.06, 0.68), (0.0, 0.7)], (0.23, 0.23), iron)
    lathe("Base", [(0.235, 0.7), (0.25, 0.725), (0.235, 0.755), (0.205, 0.765), (0.2, 0.785), (0.222, 0.805), (0.218, 0.83), (0.19, 0.84)], iron, Matrix(), COL, 40)
    fluted(iron, 0.84, h - 1.12, 0.188, 0.16)
    lathe("Band", [(0.19, 1.62), (0.207, 1.64), (0.207, 1.7), (0.19, 1.72)], iron, Matrix(), COL, 40)
    capital(iron, gold, h - 1.12, 0.165)
    block_over(iron, gold, h - 0.66, h)


def spandrel(iron, gold, span):
    """Flat arch between two columns: a pierced plate hanging from z = 0, with mouldings."""
    n, d, a, y = 40, 0.72, span / 2, 0.06
    arch = lambda u: -0.1 - d * (1 - math.sqrt(max(0.0, 1 - min(1, abs(u) ** 1.25) ** 2)))
    xs = [math.sin(PI / 2 * (2 * i / n - 1)) for i in range(n + 1)]
    vs = [(u * a, yy, z) for u in xs for yy in (-y, y) for z in (arch(u), 0.0)]
    fs = [f for i in range(n) for k in [4 * i] for f in ((k, k + 4, k + 5, k + 1), (k + 2, k + 3, k + 7, k + 6), (k, k + 2, k + 6, k + 4))]
    T.add_mesh("Spandrel", vs, fs, iron, COL)
    for s in (-1, 1):
        for side in (-1, 1):
            m = MOVE((s * (a - 0.3), side * y, -0.24)) @ turn(0 if side < 0 else PI)
            shape("ArchBoss", [[m @ p for p in f] for f in rosette(0.085, 10)], gold, COL)
    for yy in (-y, y):
        tubes("ArchEdge", [([(u * a, arch(u) + 0.02, yy) for u in xs], 0.024)], iron, None, 8)
        tubes("ArchBead", [([(u * a * 0.97, min(arch(u) + 0.085, -0.03), yy) for u in xs], 0.009)], gold, None, 6)
        for s in (-1, 1):
            tubes("ArchScroll", [([(s * q[0], *q[1:], yy) for q in spiral(a - 0.27, -0.21, 0.12, 0.6, 1.5)], [0.014 - 0.0003 * i for i in range(27)]), ([(s * q[0], *q[1:], yy) for q in spiral(a - 0.6, -0.105, 0.055, 3.0, -1.3)], 0.009)], iron, None, 6)


@part
def library_columns(sc, e):
    """Three orders of columns along both sides, flat arches between them and pilasters on the end walls."""
    q = hall_of(sc)
    iron, gold, lv = sc.mat(q["iron"]), sc.mat(q["gold"]), [*q["levels"], q["cornice"]]
    x, ys, (y0, y1) = e["x"], q["piers"], q["y"]
    base = group(lambda: tall_pier(sc, iron, gold, lv[2]))
    slim, thin = Matrix.Diagonal((0.7, 0.7, 1, 1)), Matrix.Diagonal((0.92, 0.92, 1, 1))
    foot = group(lambda: buttress(iron, lv[1] - 0.42))
    for y in ys:
        for s in (-1, 1):
            base.put(MOVE((s * x, y, 0)) @ turn(0 if s < 0 else PI) @ slim, COL)
            foot.put(MOVE((s * (x + 0.2), y, 0)) @ turn(0 if s > 0 else PI), COL)
    for a, b in ((2, 4), (4, 6)):
        up = group(lambda: round_column(sc, iron, gold, lv[b] - lv[a]))
        for y in ys:
            for s in (-1, 1):
                up.put(MOVE((s * x, y, lv[a])) @ turn(0 if s < 0 else PI) @ thin, COL)
    span = ys[1] - ys[0]
    arch = group(lambda: spandrel(iron, gold, span - 0.44))
    for z in (lv[2], lv[4], lv[6]):
        for a, b in zip(ys, ys[1:]):
            for s in (-1, 1):
                arch.put(MOVE((s * (q["half"] - 0.02), (a + b) / 2, z - 0.4)) @ turn(PI / 2), COL)
    flat = group(lambda: pilaster(iron, gold, lv[2] - lv[1] - 0.24))
    ground = group(lambda: pilaster(iron, gold, lv[1] - 0.24))
    for i, z in enumerate(lv[:-1]):
        for px in (-5.2, -1.735, 1.735, 5.2):
            for y, t in ((y1 + e["end_wall"] - 0.38, 0), (y0 - e["end_wall"] + 0.38, PI)):
                (flat if i else ground).put(MOVE((px, y, z)) @ turn(t), COL)


def buttress(iron, h):
    """Flat iron rib behind a ground pier (local +x) whose foot slopes out to the bookcase."""
    line = [(0, 0), (0.5, 0), (0.5, 0.22), (0.45, 0.28), (0.4, 0.42), (0.2, 1.75), (0.16, 1.95), (0.16, h), (0, h)]
    for name, t, k in (("Buttress", 0.075, 0.0), ("ButtressEdge", 0.1, 0.05)):
        pts = line if not k else [(0, 0), (0.53, 0), (0.53, 0.2), (0.0, 0.2)]
        polys = [[V((x, -t, z)) for x, z in pts], [V((x, t, z)) for x, z in pts][::-1]] + [[V((a[0], -t, a[1])), V((a[0], t, a[1])), V((b[0], t, b[1])), V((b[0], -t, b[1]))] for a, b in zip(pts, pts[1:] + pts[:1])]
        shape(name, polys, iron, COL)
    tubes("ButtressBead", [([(0.47, 0.25), (0.37, 0.42), (0.17, 1.75), (0.13, 1.95), (0.13, h)], 0.02)], iron, MOVE((0, -0.075, 0)), 8)
    tubes("ButtressBead", [([(0.47, 0.25), (0.37, 0.42), (0.17, 1.75), (0.13, 1.95), (0.13, h)], 0.02)], iron, MOVE((0, 0.075, 0)), 8)


def pilaster(iron, gold, h):
    """Flat post against a wall behind local +y."""
    stack("PilasterBase", [(0.03, 0), (0.03, 0.14), (0.01, 0.17), (0, 0.19), (0, h - 0.34), (0.02, h - 0.32), (0.02, h - 0.29), (0, h - 0.28)], (0.12, 0.05), iron)
    blocks("PilasterRibs", [(x - 0.012, x + 0.012, -0.058, -0.045, 0.35, h - 0.45) for x in (-0.07, -0.0233, 0.0233, 0.07)], iron, Matrix(), COL, 0.004)
    leaves("PilasterLeaf", [(MOVE((x, -0.045, h - 0.28)), 0.1, 0.18, 0.045) for x in (-0.075, 0.0, 0.075)], iron)
    stack("PilasterTop", [(0, h - 0.1), (0.05, h - 0.07), (0.06, h - 0.02), (0.06, h)], (0.12, 0.05), iron)


# ---------------------------------------------------------------- railings
def rail_unit(w):
    """Cast-iron panel: a palmette between scrolls, bands of lozenges above, posts at the ends."""
    paths, r = [], 0.0095
    for k in range(-4, 5):  # palmette
        a, size = k * 0.33, 0.36 - 0.022 * abs(k) ** 1.4
        side = []
        for s in (-1, 1):
            pts = []
            for i in range(9):
                t = i / 8
                wide = 0.024 * math.sin(PI * t ** 0.8) * s
                d = 0.05 + size * t
                pts.append((d * math.sin(a) + wide * math.cos(a), 0.2 + d * math.cos(a) - wide * math.sin(a)))
            side += pts if s < 0 else pts[::-1][1:]
        paths.append((side, 0.0085))
    for s in (-1, 1):
        flip = lambda pts: [(s * x, z) for x, z in pts]
        paths += [(flip([(0.0, 0.13), (0.06, 0.14)] + spiral(0.15, 0.2, 0.062, -1.9, 1.5)), r), (flip([(0.265, 0.16), (0.262, 0.26)] + spiral(0.205, 0.33, 0.05, 0.4, 1.4)), 0.009),
                  (flip([(0.268, 0.42), (0.262, 0.48)] + spiral(0.215, 0.555, 0.048, -0.7, -1.5)), 0.009), (flip([(0.0, 0.675), (0.07, 0.668)] + spiral(0.135, 0.61, 0.045, 1.5, -1.4)), 0.009), (flip([(w / 2, 0.1), (w / 2, 0.9)]), 0.015)]
        paths += [(flip([(0.125 + 0.03 * math.cos(TAU * j / 12), 0.515 + 0.03 * math.sin(TAU * j / 12)) for j in range(13)]), 0.007), (flip([(0.02, 0.655), (0.08, 0.6), (0.15, 0.54), (0.17, 0.47)]), 0.007), (flip([(0.02, 0.09), (0.1, 0.115), (0.2, 0.11), (0.27, 0.13)]), 0.008)]
    for i in range(4):  # lozenges
        x, d = -w / 2 + w * (i + 0.5) / 4, w / 8
        for s in (-1, 1):
            paths.append(([(x - d + 2 * d * j / 10, 0.765 + s * 0.045 * math.sin(PI * j / 10)) for j in range(11)], 0.008))
        paths.append(([(x + 0.017 * math.cos(TAU * j / 10), 0.765 + 0.017 * math.sin(TAU * j / 10)) for j in range(11)], 0.007))
    return paths


@part
def library_rails(sc, e):
    """Ornamental balcony railings on every gallery."""
    q, iron, gold, w = hall_of(sc), sc.mat(e["material"]), sc.mat(e["accent"]), 0.56
    panel, balls = (lambda: tubes("RailPanel", rail_unit(w), iron, None, 5, 1.2)), (lambda: shape("RailRosettes", [[p + V((x, -0.008, z)) for p in f] for x, z, r in ((0, 0.215, 0.03), (-w / 2, 0.42, 0.024), (-0.15, 0.2, 0.017), (0.15, 0.2, 0.017), (-0.205, 0.33, 0.014), (0.205, 0.33, 0.014), (0.215, 0.555, 0.014), (-0.215, 0.555, 0.014)) for f in rosette(r, 6)], gold, COL))
    path = ring(q["half"], *q["y"])
    nrm = outward(path)
    for z in q["levels"][1:]:
        ms = [m @ MOVE((0, 0.05, z)) for m in units(q, w, 0.2)]
        copies(sc, ("RailPanel",), panel, ms, COL)
        copies(sc, ("RailRosettes",), balls, ms, COL)
        for a, b, o in ((0.06, 0.085, 0.014), (0.695, 0.712, 0.012), (0.815, 0.832, 0.012)):
            sweep("RailBar", path, nrm, [(0.05 - o, z + a), (0.05 + o, z + a), (0.05 + o, z + b), (0.05 - o, z + b)], iron, COL, closed=True)
        sweep("HandRail", path, nrm, [(0.05 + 0.034 * math.cos(TAU * i / 12), z + 0.915 + 0.021 * math.sin(TAU * i / 12)) for i in range(12)], iron, COL, closed=True)


# ---------------------------------------------------------------- books
TONES = [(0.15, 0.055, 0.03), (0.1, 0.038, 0.025), (0.19, 0.09, 0.042), (0.3, 0.18, 0.085), (0.055, 0.028, 0.02), (0.2, 0.026, 0.02), (0.12, 0.018, 0.018), (0.026, 0.05, 0.034), (0.022, 0.034, 0.055), (0.04, 0.038, 0.036), (0.36, 0.28, 0.17), (0.018, 0.016, 0.016), (0.22, 0.12, 0.055), (0.08, 0.068, 0.04), (0.17, 0.15, 0.12)]
PAPER = (0.62, 0.5, 0.33)


class Books:
    """Collects many books in one mesh. Local frame: x along the shelf, spines towards -y, z up."""

    def __init__(self):
        self.v, self.f, self.tone, self.gilt, self.cloth = [], [], [], [], []

    def face(self, pts, tone, gilt=0.0, cloth=0.0):
        k = len(self.v)
        self.v += pts
        self.f.append(tuple(range(k, k + len(pts))))
        self.tone.append((*tone, 1.0))
        self.gilt.append(gilt)
        self.cloth.append(cloth)

    def book(self, m, t, d, h, tone, style, rng):
        """`style`: bands on the spine 0 none, 1 gilt lines, 2 raised bands with a title label, 3 paper label."""
        cloth, bulge, n = float(style in (0, 3)), min(0.012, t * 0.3), 6
        arc = [(t * i / n, 0.006 - bulge * math.sin(PI * i / n) ** 0.7) for i in range(n + 1)]
        dark = tuple(c * 0.55 for c in tone)
        strips = [[0.0, h, tone, 0.0, 0.0]]

        def cut(z0, z1, colour, gilt, lift=0.0):
            nonlocal strips
            out = []
            for a, b, *rest in strips:
                if b <= z0 or a >= z1:
                    out.append([a, b, *rest])
                    continue
                if a < z0:
                    out.append([a, z0, *rest])
                if b > z1:
                    out.append([z1, b, *rest])
            strips = [*out, [z0, z1, colour, gilt, lift]]
        if style in (1, 2):
            for z in (0.05, 0.95) if style == 1 else (0.04, 0.96):
                cut(h * z - 0.0012, h * z + 0.0012, tone, 1.0, 0.0003)
        if style == 2:
            label = rng.choice([(0.14, 0.014, 0.012), (0.012, 0.012, 0.012), (0.02, 0.04, 0.02), dark])
            cut(h * 0.66, h * 0.78, label, 0.0, 0.0004)
            for z in (0.69, 0.72, 0.75):
                cut(h * z - 0.0018, h * z + 0.0018, label, 0.8, 0.0006)
            for z in (0.16, 0.32, 0.48, 0.64, 0.8):
                cut(h * z - 0.0025, h * z + 0.0025, tone, 0.25, 0.002)
        elif style == 1:
            for z in (0.7, 0.735, 0.2):
                cut(h * z - 0.002, h * z + 0.002, tone, 1.0, 0.0003)
        elif style == 3:
            cut(h * 0.68, h * 0.82, (0.6, 0.52, 0.38), 0.0, 0.0004)
        if rng.random() < 0.3:  # shelf mark
            cut(h * 0.07, h * 0.07 + 0.022, (0.72, 0.68, 0.58), 0.0, 0.0005)
        for a, b, c, g, lift in strips:
            for (x0, p0), (x1, p1) in zip(arc, arc[1:]):
                self.face([m @ V((x0, p0 - lift, a)), m @ V((x1, p1 - lift, a)), m @ V((x1, p1 - lift, b)), m @ V((x0, p0 - lift, b))], c, g, cloth)
        k = 0.003
        for x0, x1 in ((0, k), (t - k, t)):  # boards
            p = [m @ V((x, y, z)) for x in (x0, x1) for y in (0.006, d) for z in (0, h)]
            for q in ((0, 1, 3, 2), (4, 6, 7, 5), (1, 5, 7, 3), (2, 3, 7, 6)):
                self.face([p[i] for i in q], tone, 0.0, cloth)
        p = [m @ V((x, y, z)) for x in (k, t - k) for y in (0.004, d - 0.005) for z in (0.003, h - 0.004)]
        for q in ((1, 5, 7, 3), (2, 3, 7, 6)):
            self.face([p[i] for i in q], PAPER)
        self.face([m @ V((x, y, h - 0.0005)) for x, y in [*arc, (t, 0.008), (0, 0.008)]], dark, 0.0, cloth)

    def done(self, name, mat):
        ob = T.add_mesh(name, self.v, self.f, mat, COL)
        for key, kind, data in (("tone", "FLOAT_COLOR", self.tone), ("gilt", "FLOAT", self.gilt), ("cloth", "FLOAT", self.cloth)):
            at = ob.data.attributes.new(key, kind, "FACE")
            at.data.foreach_set("color" if kind == "FLOAT_COLOR" else "value", [x for c in data for x in c] if kind == "FLOAT_COLOR" else data)
        return ob


def book_row(sc, mat, i, width, room):
    """One shelf of books, some of them matching sets; now and then the last ones lean over."""
    rng, b, x, left = random.Random(f"shelf{i}"), Books(), 0.0, 0
    end = width - (rng.uniform(0.06, 0.35) if rng.random() < 0.35 else 0.005)
    while True:
        if left <= 0:
            left = rng.choice((1, 1, 1, 2, 2, 3, 4, 6, 9)) if i % 3 else rng.choice((3, 8, 14, 22))
            h, d, t, tone, style = rng.uniform(0.66, 0.97) * room, rng.uniform(0.15, 0.21), rng.uniform(0.018, 0.052), rng.choice(TONES), rng.choice((0, 1, 1, 2, 2, 2, 3))
            tone, back = tuple(c * rng.uniform(0.75, 1.3) for c in tone), rng.uniform(0.0, 0.025)
        tt = t * rng.uniform(0.85, 1.15)
        if x + tt > end:
            break
        b.book(MOVE((x, back + rng.uniform(0, 0.006), 0)) @ turn(rng.gauss(0, 0.006)), tt, d, h * rng.uniform(0.985, 1.0), tuple(c * rng.uniform(0.85, 1.15) for c in tone), style, rng)
        x += tt + rng.uniform(0.0002, 0.0016)
        left -= 1
    if width - x > 0.12:  # leaning against the row
        t, h, lean = rng.uniform(0.02, 0.035), 0.75 * room, rng.uniform(0.12, 0.3)
        b.book(MOVE((x + h * math.sin(lean) + 0.002, 0.01, t * math.sin(lean) * 0)) @ turn(-lean, "Y"), t, 0.17, h, rng.choice(TONES), 2, rng)
    return b.done("BookRow", mat)


def case_frame(wood, width, height, shelves, depth):
    """Open bookcase, two bays wide, front at local y = 0 and back at +depth."""
    t, inner = 0.035, (width - 3 * 0.035) / 2
    ups = [(-width / 2 + (inner + t) * k, -width / 2 + (inner + t) * k + t, 0, depth, 0, height) for k in range(3)]
    step = (height - 0.16) / shelves
    boards = [(-width / 2 + t + (inner + t) * k, -width / 2 + t + (inner + t) * k + inner, 0.006, depth - 0.01, 0.1 + step * i, 0.124 + step * i) for k in range(2) for i in range(shelves)]
    blocks("Case", ups + boards + [(-width / 2 - 0.02, width / 2 + 0.02, -0.02, depth, height, height + 0.04), (-width / 2, width / 2, 0.02, depth, 0, 0.1)], wood, Matrix(), COL, 0.003)
    blocks("CaseBack", [(-width / 2, width / 2, depth - 0.012, depth, 0.1, height)], wood, Matrix(), COL)


@part
def library_stacks(sc, e):
    """Double-sided bookcases across the side bays, and cases on both end walls."""
    q, rng = hall_of(sc), sc.rng
    wood, mat, n, height = sc.mat(e["wood"]), sc.mat(e["books"]), e["shelves"], e["height"]
    width, depth, (y0, y1), mids = 3.6, 0.26, q["y"], [(a + b) / 2 for a, b in zip(q["piers"], q["piers"][1:])]
    gaps = lambda i: [(y, e["gap"][min(i, 1)]) for y in q["piers"]] + [(y, e["gap"][1] + 0.12) for y in mids if i]  # upstairs there is a case in the middle of every bay too
    inner, step = (width - 0.105) / 2, (height - 0.16) / n
    frame = group(lambda: case_frame(wood, width, height, n, depth), True)
    iron = sc.mat(q["iron"])
    for i, (z, z1) in enumerate(zip(q["levels"], [*q["levels"][1:], q["cornice"]])):  # painted end panels
        w, top = depth + 0.02, z1 - 0.42 if i else height + 0.04
        ends = [(y, q["half"] + g - 0.03) for y, g in gaps(i)]
        blocks("CaseEnd", [(s * x - 0.03, s * x + 0.03, y - w, y + w, z, z + top - (z if i else 0)) for y, x in ends for s in (-1, 1)], iron, Matrix(), COL, 0.006)
        blocks("CaseEndFrame", [(s * (x - 0.035) - 0.02, s * (x - 0.035) + 0.02, y + a, y + b, z + c, z + top - (z if i else 0) - 0.04 if d is None else z + d) for y, x in ends for s in (-1, 1) for a, b, c, d in ((-w, -w + 0.06, 0.16, None), (w - 0.06, w, 0.16, None), (-w - 0.015, w + 0.015, 0, 0.16))], iron, Matrix(), COL, 0.006)
    spots = []
    for i, z in enumerate(q["levels"]):
        for y, g in gaps(i):
            for s in (-1, 1):
                for t in (0, PI):
                    spots.append((MOVE((s * (q["half"] + g + width / 2), y, z)) @ turn(t) @ MOVE((0, -depth, 0)), i))
        if not i:  # cases along the outer walls of the ground bays
            for y in mids:
                for s in (-1, 1):
                    spots.append((MOVE((s * (q["half"] + q["depth"] - depth - 0.01), y, z)) @ turn(-s * PI / 2) @ Matrix.Diagonal((0.72, 1, 1, 1)), i))
        if i:
            for x in (-3.63, 0, 3.63):
                if i > 1 or x:
                    spots.append((MOVE((x, y1 + e["end_wall"] - depth, z)), i))
                spots.append((MOVE((x, y0 - e["end_wall"] + depth, z)) @ turn(PI), i))
    rows = {}
    for m, i in spots:
        frame.put(m, COL)
        kind = rng.randrange(e["kinds"])
        for bay in range(2):
            for k in range(n):
                kind = (kind + 1 + rng.randrange(e["kinds"] - 1)) % e["kinds"]
                rows.setdefault(kind, []).append(m @ MOVE((-width / 2 + 0.038 + (inner + 0.035) * bay, 0.02, 0.124 + step * k)))
    for kind, ms in rows.items():
        copies(sc, ("BookRow", kind), lambda kind=kind: book_row(sc, mat, kind, inner - 0.006, step - 0.024), ms, COL)


# ---------------------------------------------------------------- lamps
@part
def globe_lamps(sc, e):
    """Pairs of frosted globes on brass arms: on the ground piers and below every gallery of the end walls. Also the lamps in the bays."""
    q, brass, globe = hall_of(sc), sc.mat(e["brass"]), sc.mat(e["globe"])

    def build():
        tubes("LampArm", [([(s * x, z) for x, z in ((0, 0), (0.03, -0.035), (0.09, -0.045), (0.14, -0.02), (0.15, 0.03))], 0.009) for s in (-1, 1)], brass, MOVE((0, -0.2, 0)), 8)
        T.cylinder("LampStem", V((0, 0, 0)), V((0, -0.2, 0)), 0.011, brass, COL, n=12)
        lathe("LampPlate", [(0, 0.03), (0.03, 0.028), (0.05, 0.01), (0.06, 0)], brass, turn(PI / 2, "X"), COL, 28)
        for s in (-1, 1):
            m = MOVE((s * 0.15, -0.2, 0.1))
            lathe("LampCup", [(0.012, -0.08), (0.03, -0.075), (0.045, -0.06), (0.048, -0.05)], brass, m, COL, 24)
            lathe("Globe", [(0.083 * math.sin(PI * i / 16), -0.083 * math.cos(PI * i / 16)) for i in range(17)], globe, m, "Lights", 28)
    lamp = group(build)
    spots = [(MOVE((s * (e["x"] - 0.165), y, e["z"])) @ turn(s * -PI / 2), 1.0) for y in q["piers"] for s in (-1, 1)]
    for z in [*q["levels"][1:], q["cornice"]]:
        for x in (-1.735, 1.735):
            spots += [(MOVE((x, q["y"][1] + 0.02, z - 0.3)), 0.5), (MOVE((x, q["y"][0] - 0.02, z - 0.3)) @ turn(PI), 0.5)]
    for m, k in spots:
        lamp.put(m, COL)
        d = bpy.data.lights.new("GlobeLight", "POINT")
        d.energy, d.color, d.shadow_soft_size = e["power"] * k, e["color"], 0.1
        o = bpy.data.objects.new("GlobeLight", d)
        o.location, o.visible_glossy = m @ V((0, -0.34, 0.08)), False
        T.collection("Lights").objects.link(o)
    tops, x = [*q["levels"][1:], q["cornice"]], q["half"] + q["depth"] / 2
    for i, z in enumerate(tops):
        power = e["bays"][min(i, len(e["bays"]) - 1)]
        for a, b in zip(q["piers"], q["piers"][1:]):
            for s in (-1, 1):
                for dx, dy in ((-1.0, 0), (0.9, 0)) if i == 0 else ((-0.6, 0.82), (-0.6, -0.82)):
                    d = bpy.data.lights.new("BayLight", "POINT")
                    d.energy, d.color, d.shadow_soft_size = power / 2, e["color"] if i == 0 else e["upper"], 0.25
                    o = bpy.data.objects.new("BayLight", d)
                    o.location, o.visible_camera, o.visible_glossy = (s * (x + dx), (a + b) / 2 + dy, z - 0.8), False, False
                    T.collection("Lights").objects.link(o)
        for y in (q["y"][1] + 0.35, q["y"][0] - 0.35):
            for px in (-3.4, 0, 3.4):
                sc.lamp("EndLight", (px, y, z - 0.3), power * 0.35, e["color"], 0.5, (px, y + (0.8 if y > 0 else -0.8), z - 2.2))


# ---------------------------------------------------------------- furniture
def turned_leg(wood, x, y, h, r=0.05):
    prof = [(0.02, 0.05), (0.03, 0.06), (r * 0.62, 0.09), (r * 0.8, 0.13), (r * 0.55, 0.16), (r * 0.6, 0.18), (r * 0.95, 0.3), (r * 1.08, 0.42), (r * 0.85, 0.5), (r * 0.6, 0.53), (r * 1.0, 0.555), (r * 1.0, 0.575), (r * 0.7, 0.59)]
    k = (h - 0.05) / 0.75
    upright(lathe("DeskLeg", [(q, 0.05 + (z - 0.05) * k) for q, z in prof], wood, MOVE((x, y, 0)), COL, 28))
    blocks("DeskLegTop", [(x - r, x + r, y - r, y + r, 0.05 + 0.54 * k, h)], wood, Matrix(), COL, 0.005)


@part
def reading_desks(sc, e):
    """Long mahogany desks with a raised, spindled back; `at` lists (x, y, yaw). The raised side is local +y."""
    wood, brass, (w, d, h) = sc.mat(e["wood"]), sc.mat(e["brass"]), e["size"]

    def build():
        blocks("DeskTop", [(-w / 2, w / 2, -d / 2, d / 2, h - 0.04, h)], wood, Matrix(), COL, 0.012)
        blocks("DeskApron", [(-w / 2 + 0.06, w / 2 - 0.06, -d / 2 + 0.06, -d / 2 + 0.085, h - 0.19, h - 0.04), (-w / 2 + 0.06, w / 2 - 0.06, d / 2 - 0.085, d / 2 - 0.06, h - 0.19, h - 0.04), (-w / 2 + 0.06, -w / 2 + 0.085, -d / 2 + 0.06, d / 2 - 0.06, h - 0.19, h - 0.04), (w / 2 - 0.085, w / 2 - 0.06, -d / 2 + 0.06, d / 2 - 0.06, h - 0.19, h - 0.04)], wood, Matrix(), COL, 0.004)
        for x in (-w / 2 + 0.1, w / 2 - 0.1):
            for y in (-d / 2 + 0.1, d / 2 - 0.1):
                turned_leg(wood, x, y, h - 0.04)
                T.cylinder("Caster", V((x - 0.012, y, 0.026)), V((x + 0.012, y, 0.026)), 0.026, brass, COL, n=20)
        if e.get("plain"):
            return
        y0, y1, z = d / 2 - 0.36, d / 2 - 0.02, h + 0.2
        blocks("DeskBack", [(-w / 2 + 0.02, w / 2 - 0.02, y1 - 0.025, y1, h, z), (-w / 2 + 0.02, -w / 2 + 0.045, y0, y1, h, z), (w / 2 - 0.045, w / 2 - 0.02, y0, y1, h, z), (-w / 2, w / 2, y0 - 0.015, y1 + 0.015, z, z + 0.025), (-0.0125, 0.0125, y0, y1, h, z)], wood, Matrix(), COL, 0.004)
        blocks("DeskGalleryRail", [(-w / 2 + 0.02, w / 2 - 0.02, y1 - 0.02, y1 + 0.005, z + 0.115, z + 0.135), (-w / 2 + 0.0, -w / 2 + 0.03, y1 - 0.03, y1 + 0.01, z + 0.02, z + 0.16), (w / 2 - 0.03, w / 2, y1 - 0.03, y1 + 0.01, z + 0.02, z + 0.16)], wood, Matrix(), COL, 0.004)
        n = int(w / 0.055)
        sp = [MOVE((-w / 2 + 0.05 + (w - 0.1) * i / n, y1 - 0.008, z + 0.024)) for i in range(n + 1)]
        copies(sc, ("Spindle",), lambda: lathe("Spindle", [(0.006, 0), (0.008, 0.01), (0.005, 0.02), (0.0095, 0.045), (0.005, 0.07), (0.008, 0.08), (0.006, 0.093)], wood, Matrix(), COL, 10), sp, COL)
    desk = group(build, True)
    books, rng = sc.mat(e["books"]), sc.rng
    for x, y, yaw in e["at"]:
        m = place((x, y), yaw, 0)
        desk.put(m, COL)
        for _ in range(rng.choice((0, 1, 2))):  # a small pile
            px, py, a, z = rng.uniform(-w * 0.4, w * 0.35), rng.uniform(-d * 0.3, 0.0), rng.uniform(-0.5, 0.5), h
            b = Books()
            for _ in range(rng.randint(1, 3)):
                t = rng.uniform(0.025, 0.05)
                b.book(m @ MOVE((px, py, z + t)) @ turn(a + rng.uniform(-0.3, 0.3)) @ turn(PI / 2, "Y"), t, 0.19, 0.26, rng.choice(TONES), rng.choice((1, 2)), rng)
                z += t + 0.001
            b.done("DeskBooks", books)


@part
def library_chairs(sc, e):
    """Slat-back wooden chairs; `at` lists (x, y, facing)."""
    wood = sc.mat(e["wood"])

    def build():
        s, z = 0.22, 0.45
        outline = [(-s, -s), (s, -s), (s * 0.88, s), (-s * 0.88, s)]
        T.extrude_outline("ChairSeat", outline, z - 0.035, z, wood, COL, 0.012)
        rake = lambda zz: s - 0.02 + max(0, zz - z) * 0.2 + max(0, z - zz) * 0.08
        for x in (-s * 0.8, s * 0.8):
            pts = [V((x * (1 + 0.04 * i), rake(1.0 * i / 8), 1.0 * i / 8)) for i in range(9)]
            upright(T.curve("ChairPost", pts, 0.017, wood, COL, resolution=3))
            upright(lathe("ChairLeg", [(0.012, 0), (0.017, 0.05), (0.014, 0.08), (0.021, 0.26), (0.016, 0.34), (0.021, 0.36), (0.019, z - 0.03)], wood, MOVE((x * 1.05, -s + 0.045, 0)), COL, 16))
            T.cylinder("ChairSide", V((x * 1.03, -s + 0.045, 0.2)), V((x, rake(0.2), 0.2)), 0.009, wood, COL, n=10)
        for zz, a in ((0.15, -s + 0.045), (0.25, -s + 0.045), (0.2, rake(0.2))):
            T.cylinder("ChairStretcher", V((-s * 0.8, a, zz)), V((s * 0.8, a, zz)), 0.009, wood, COL, n=10)
        lean = lambda x0, x1, z0, z1, t: shape("ChairSlat", [[V((x0, rake(z0) - t, z0)), V((x1, rake(z0) - t, z0)), V((x1, rake(z1) - t, z1)), V((x0, rake(z1) - t, z1))], [V((x1, rake(z0) + t, z0)), V((x0, rake(z0) + t, z0)), V((x0, rake(z1) + t, z1)), V((x1, rake(z1) + t, z1))], [V((x0, rake(z0) + t, z0)), V((x0, rake(z0) - t, z0)), V((x0, rake(z1) - t, z1)), V((x0, rake(z1) + t, z1))], [V((x1, rake(z0) - t, z0)), V((x1, rake(z0) + t, z0)), V((x1, rake(z1) + t, z1)), V((x1, rake(z1) - t, z1))], [V((x0, rake(z1) - t, z1)), V((x1, rake(z1) - t, z1)), V((x1, rake(z1) + t, z1)), V((x0, rake(z1) + t, z1))]], wood, COL)
        lean(-0.195, 0.195, 0.88, 0.985, 0.011)
        lean(-0.18, 0.18, 0.55, 0.59, 0.009)
        for i in range(5):
            x = -0.135 + 0.0675 * i
            upright(lean(x - 0.015, x + 0.015, 0.585, 0.885, 0.005))
    chair = group(build, True)
    for x, y, a in e["at"]:
        chair.put(place((x, y), a + PI / 2, 0), COL)


@part
def end_door(sc, e):
    """Ground floor of the far wall: open door with daylight, framed pictures and low cabinets; blind arch above the door."""
    q = hall_of(sc)
    y, wood, iron, gold = q["y"][1] + e["end_wall"], sc.mat(e["wood"]), sc.mat(q["iron"]), sc.mat(q["gold"])
    m = MOVE((0, y, 0))
    blocks("DoorLight", [(-0.75, 0.75, 0.02, 0.04, 0.1, 1.95)], sc.mat(e["daylight"]), m, "Lights")
    blocks("DoorFrame", [(-1.0, -0.76, -0.08, 0.04, 0, 2.1), (0.76, 1.0, -0.08, 0.04, 0, 2.1), (-1.1, 1.1, -0.12, 0.04, 2.0, 2.24), (-0.76, 0.76, -0.02, 0.05, 1.5, 1.55), (-0.02, 0.02, -0.02, 0.05, 0.1, 1.95), (-0.76, 0.76, -0.02, 0.05, 0, 0.12)], iron, m, COL, 0.01)
    for s in (-1, 1):
        blocks("DoorLeaf", [(0, 0.72, -0.02, 0.02, 0.02, 1.95)], wood, m @ MOVE((s * 0.76, -0.06, 0)) @ turn(-PI / 2 + s * 0.25), COL, 0.006)
    for x, w, h, z in ((-4.3, 0.42, 0.55, 1.75), (-3.45, 0.62, 0.42, 1.85), (-2.6, 0.42, 0.55, 1.75), (2.6, 0.6, 0.45, 1.85), (3.5, 0.42, 0.55, 1.75), (4.3, 0.42, 0.55, 1.75)):
        blocks("PictureFrame", [(x - w / 2, x + w / 2, -0.04, 0, z - h / 2, z - h / 2 + 0.045), (x - w / 2, x + w / 2, -0.04, 0, z + h / 2 - 0.045, z + h / 2), (x - w / 2, x - w / 2 + 0.045, -0.04, 0, z - h / 2, z + h / 2), (x + w / 2 - 0.045, x + w / 2, -0.04, 0, z - h / 2, z + h / 2)], wood, m, COL, 0.006)
        blocks("PictureMat", [(x - w / 2 + 0.03, x + w / 2 - 0.03, -0.02, 0, z - h / 2 + 0.03, z + h / 2 - 0.03)], sc.mat(e["paper"]), m, COL)
        blocks("Picture", [(x - w * 0.28, x + w * 0.28, -0.022, 0, z - h * 0.26, z + h * 0.28)], sc.plain("OldPrint", (0.13, 0.11, 0.08), 0.6), m, COL)
    for x in (-3.4, 3.4):
        blocks("LowCabinet", [(x - 1.2, x + 1.2, -0.55, -0.05, 0.08, 0.98)], wood, m, COL, 0.008)
        blocks("LowCabinetTop", [(x - 1.25, x + 1.25, -0.6, -0.02, 0.98, 1.02)], wood, m, COL, 0.008)
        blocks("LowCabinetDoor", [(x - 1.15 + 0.58 * i, x - 1.15 + 0.58 * i + 0.54, -0.565, -0.54, 0.14, 0.92) for i in range(4)], wood, m, COL, 0.01)
    z = q["levels"][1]
    for r, w, k in ((1.15, 0.05, iron), (1.0, 0.018, gold), (0.42, 0.03, iron)):
        tubes("BlindArch", [([(r * math.cos(PI * i / 40), z + 0.85 + r * math.sin(PI * i / 40)) for i in range(41)], w)], k, MOVE((0, y - 0.03, 0)), 8)
    tubes("ArchFan", [([(0.42 * math.cos(a), z + 0.85 + 0.42 * math.sin(a)), (1.0 * math.cos(a), z + 0.85 + math.sin(a))], 0.012) for a in (PI * i / 9 for i in range(1, 9))], gold, MOVE((0, y - 0.02, 0)), 6)
