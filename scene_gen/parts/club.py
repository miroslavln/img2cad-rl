"""Big-room nightclub: ring chandelier, moving lights, balconies with LED bands, stage screens, haze and a crowd. Heights are absolute."""

import math
import random

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, noise

from scene_gen.parts.beach import blocks, place, shape
from scene_gen.parts.surroundings import GLASS, bottle, copies
from scene_gen.parts.venue import Pieces, lathe
from scene_gen.scene import T, V, part

TAU = 2 * math.pi


def smooth_path(points, step=0.25):
    """Catmull-Rom curve through plan points, sampled about every `step` metres."""
    p = [V((*q, 0)) for q in points]
    p = [2 * p[0] - p[1], *p, 2 * p[-1] - p[-2]]
    out = []
    for a, b, c, d in zip(p, p[1:], p[2:], p[3:]):
        n = max(2, int((c - b).length / step))
        for i in range(n):
            t = i / n
            out.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3))
    return [*out, p[-2]]


def outward(path):
    """Unit normals to the right of the walking direction."""
    out = []
    for i in range(len(path)):
        d = (path[min(i + 1, len(path) - 1)] - path[max(i - 1, 0)]).normalized()
        out.append(V((d.y, -d.x, 0)))
    return out


def room_behind(path, normals, deep):
    """How far each point may reach outward, at most `deep`, before it comes closer to another stretch of the path: sharp turns would fold over."""
    p, q = np.array([v.xy for v in path]), np.array([v.xy for v in normals])
    limit, free = np.full(len(p), 0.3), np.ones(len(p), bool)
    for d in np.arange(0.4, deep + 0.05, 0.1):
        free &= np.linalg.norm((p + q * d)[:, None] - p[None], axis=2).min(1) > d * 0.97 - 0.02
        limit[free] = min(d, deep)
    return limit


def sweep(name, path, normals, profile, mat, col="Structure", smooth=True, closed=False, limit=None):
    """Profile of (outward, height) pairs carried along a plan path; `limit` caps the outward reach at each point."""
    k = len(profile)
    v = [(*(p + n * min(o, r)).xy, z) for p, n, r in zip(path, normals, limit if limit is not None else [1e9] * len(path)) for o, z in profile]
    f = [(i * k + j, i * k + (j + 1) % k, (i + 1) * k + (j + 1) % k, (i + 1) * k + j) for i in range(len(path) - 1) for j in range(k if closed else k - 1)]
    ob = T.add_mesh(name, v, f, mat, col, smooth)
    if smooth:
        m = ob.modifiers.new("Edges", "EDGE_SPLIT")
        m.split_angle = math.radians(35)
    return ob


# ---------------------------------------------------------------- lights
def moving_head(sc):
    """Stage light in two pieces: base with yoke (turns), and the head (tilts about the origin). Hangs from z=0.42 above the axis."""
    def build():
        body, lens = sc.plain("LightBody", (0.028, 0.032, 0.045), 0.42, 0.2), sc.plain("LightLens", (0.03, 0.04, 0.06), 0.04, 0.5)

        def grab(make):
            before = set(bpy.data.objects)
            make()
            made = [o for o in bpy.data.objects if o not in before]
            return Pieces(made, bpy.data.objects.new("Holder", bpy.data.meshes.new("Holder")))

        def yoke():
            blocks("LightYoke", [(-0.2, 0.2, -0.15, 0.15, 0.3, 0.42), (-0.24, 0.24, -0.07, 0.07, 0.25, 0.3), (-0.245, -0.195, -0.065, 0.065, -0.07, 0.27), (0.195, 0.245, -0.065, 0.065, -0.07, 0.27)], body, Matrix(), "Lights", 0.018)

        def head():
            lathe("LightHead", [(0, 0.24), (0.1, 0.235), (0.15, 0.19), (0.165, 0.08), (0.165, 0.02), (0.158, 0.015), (0.158, -0.01), (0.165, -0.015), (0.16, -0.14), (0.135, -0.27), (0.13, -0.36), (0.118, -0.365), (0.115, -0.33)], body, Matrix(), "Lights", 28)
            lathe("LightLens", [(0, -0.35), (0.07, -0.345), (0.116, -0.33)], lens, Matrix(), "Lights", 24)
            blocks("LightFins", [(-0.172, 0.172, -0.05 + 0.1 * i - 0.004, -0.05 + 0.1 * i + 0.004, -0.12, 0.16) for i in range(2)] + [(-0.05, 0.05, -0.172, -0.15, -0.1, 0.1)], body, Matrix(), "Lights", 0.003)
        return grab(yoke), grab(head)
    return sc.once(("MovingHead",), build)


def hang_light(sc, at, pan, tilt, size=1.0, beam=None):
    """`at` is the ceiling point; `tilt` 0 points straight down."""
    yoke, head = moving_head(sc)
    m = Matrix.Translation(at) @ Matrix.Rotation(pan, 4, "Z") @ Matrix.Scale(size, 4) @ Matrix.Translation((0, 0, -0.42))
    yoke.put(m, "Lights")
    h = m @ Matrix.Rotation(tilt, 4, "X")
    head.put(h, "Lights")
    if beam:
        d = bpy.data.lights.new("Beam", "SPOT")
        d.energy, d.color, d.spot_size, d.spot_blend, d.shadow_soft_size = beam["power"], beam["color"], beam["angle"], 0.25, 0.05
        o = bpy.data.objects.new("Beam", d)
        o.matrix_world = Matrix.LocRotScale((h @ V((0, 0, -0.42))), h.to_quaternion(), None)
        T.collection("Lights").objects.link(o)


@part
def stage_lights(sc, e):
    """Moving lights hanging from the points `at`, turned towards `aim` or at random."""
    for p in e["at"]:
        p = V(p)
        pan, tilt = sc.rng.uniform(-3, 3), sc.rng.uniform(0, 0.8)
        if e.get("aim"):
            d = V(e["aim"]) - p
            pan, tilt = math.atan2(-d.x, d.y), math.atan2(d.xy.length, -d.z)
        blocks("LightBar", [(-0.35, 0.35, -0.03, 0.03, 0, 0.05)], sc.dark, Matrix.Translation(p), "Structure")
        hang_light(sc, p, pan, tilt, e["size"], e.get("beam"))


@part
def ring_chandelier(sc, e):
    """Concentric rings of bronze with LED dots underneath, studs on their rims and moving lights hanging below."""
    c, rng = V((*e["center"], e["z"])), sc.rng
    bronze, led, stud = sc.mat(e["material"]), sc.mat(e["led"]), sc.mat(e["stud"])
    m, dots, studs, frames = Matrix.Translation(c), [], [], []
    plate = sc.plain("RingPlate", (0.05, 0.045, 0.055), 0.35, 0.5)
    for i, q in enumerate(e["rings"]):
        a, b, z, h, flare = q["inner"], q["outer"], q.get("drop", 0.0), q["height"], q.get("flare", 0.12)
        lathe("RingRim", [(b - 0.05, z), (b, z - 0.015), (b + 0.03, z + 0.01), (b + flare * 0.55, z + h * 0.25), (b + flare, z + h * 0.62), (b + flare * 0.8, z + h * 0.92), (b + flare * 0.4, z + h), (a + 0.1, z + h), (a, z + h * 0.9), (a, z - 0.01), (a + 0.05, z)], bronze, m, "Chandelier", 200)
        lathe("RingPlate", [(a + 0.05, z), (b - 0.05, z)], plate, m, "Chandelier", 200)
        rows = max(24, round(TAU * b / e["pitch"]))
        k = max(2, round((b - a - 0.14) / 0.055))
        for r in range(rows):
            t, lean = TAU * r / rows, 0.25 * math.sin(4 * TAU * r / rows)
            if (r // 9) % 4 == 3 and i == 0:  # joints between the segments stay dark
                continue
            for j in range(k):
                s = a + 0.07 + (b - a - 0.14) * (j + 0.5) / k
                u = t + lean * (s - a) / b
                o, x, y = V((s * math.cos(u), s * math.sin(u), z - 0.006)), V((math.cos(u), math.sin(u), 0)) * 0.017, V((-math.sin(u), math.cos(u), 0)) * 0.010
                dots.append([o - x - y, o - x + y, o + x + y, o + x - y])
        n = max(12, round(TAU * b / q.get("studs", 0.85)))
        for r in range(n):  # diamond studs in staggered rows up the rim
            for row, f in enumerate((0.2, 0.5, 0.8) if i == 0 else (0.45,)):
                t = TAU * (r + (0, 0.34, 0.67)[row]) / n
                rad = b + flare * (0.45 + 0.7 * f if f < 0.6 else 0.97) + 0.02
                o, out = V((rad * math.cos(t), rad * math.sin(t), z + h * f)), V((math.cos(t), math.sin(t), -0.45)).normalized()
                side = V((-math.sin(t), math.cos(t), 0))
                up, size = out.cross(side), 0.042 if i == 0 else 0.028
                studs.append([o + out * 0.012 + side * size, o + out * 0.012 + up * size, o + out * 0.012 - side * size, o + out * 0.012 - up * size])
                frames.append([o + side * size * 1.6, o + up * size * 1.6, o - side * size * 1.6, o - up * size * 1.6])
    for name, polys, mat in (("RingDots", dots, led), ("RingStuds", studs, stud), ("RingStudFrames", frames, sc.dark)):
        shape(name, polys, mat, "Chandelier", matrix=m)
    for q in e["heads"]:
        for i in range(q["count"]):
            t = TAU * (i + q.get("shift", 0.0)) / q["count"] + rng.uniform(-0.03, 0.03)
            at = c + V((q["radius"] * math.cos(t), q["radius"] * math.sin(t), q.get("drop", 0.0)))
            hang_light(sc, at, t + math.pi / 2 + rng.uniform(-0.5, 0.5), rng.choice((0.0, 0.05, 0.1, 0.35, 0.75)) * rng.choice((-1, 1)), q.get("size", 1.0), q.get("beam"))
    for i in range(e["cables"]):
        t = TAU * (i + 0.5) / e["cables"]
        r = e["rings"][0]["outer"] * 0.93
        T.cylinder("RingCable", c + V((r * math.cos(t), r * math.sin(t), 0.3)), c + V((r * math.cos(t), r * math.sin(t), 9)), 0.012, sc.dark, "Chandelier", n=8)


def crystal(sc):
    return sc.plain("Crystal", (0.9, 0.93, 1.0), 0.03, 0.0, lambda n, l, b: (setattr(b.inputs["Transmission Weight"], "default_value", 0.85), setattr(b.inputs["IOR"], "default_value", 1.5)))


@part
def crystal_column(sc, e):
    """Hanging strings of cut glass."""
    c, rng = e["center"], sc.rng
    kinds = [lambda: lathe("Drop", [(0, -0.055), (0.03, -0.03), (0.034, 0), (0.03, 0.03), (0, 0.055)], crystal(sc), Matrix(), "Chandelier", 7), lambda: lathe("Bar", [(0, -0.13), (0.02, -0.12), (0.024, 0.12), (0, 0.13)], crystal(sc), Matrix(), "Chandelier", 6)]
    spots = [[], []]
    for i in range(e["strings"]):
        r, t = e["radius"] * math.sqrt(rng.uniform(0.25, 1)), rng.uniform(0, TAU)
        x, y, z = c[0] + r * math.cos(t), c[1] + r * math.sin(t), e["z"] + rng.uniform(0, 0.5)
        T.cylinder("CrystalWire", V((x, y, z)), V((x, y, e["top"])), 0.0025, sc.dark_steel, "Chandelier", n=5)
        while z < e["top"]:
            k = rng.random() < 0.35
            spots[k].append(Matrix.Translation((x, y, z)) @ Matrix.Rotation(rng.uniform(0, TAU), 4, "Z") @ Matrix.Scale(rng.uniform(0.8, 1.25), 4))
            z += 0.3 if k else 0.14
    for k in (0, 1):
        copies(sc, ("Crystal", k), kinds[k], spots[k], "Chandelier")
    sc.lamp("CrystalLight", (c[0], c[1], e["z"] - 0.3), e["glow"], (0.8, 0.88, 1), e["radius"], (c[0], c[1], e["top"]))


@part
def bulb_chandelier(sc, e):
    """Round dish of crystal strands with rings of bare bulbs."""
    c, r, gold = V((*e["center"], e["z"])), e["radius"], sc.mat(e["frame"])
    tiers = [(r, 0.0), (r * 0.7, -0.3)]
    bulbs = []
    for rad, z in tiers:
        T.curve("BulbRing", [c + V((rad * math.cos(TAU * i / 60), rad * math.sin(TAU * i / 60), z)) for i in range(60)], 0.022, gold, "Chandelier", cyclic=True)
        n = round(TAU * rad / 0.34)
        bulbs += [Matrix.Translation(c + V((rad * math.cos(TAU * i / n), rad * math.sin(TAU * i / n), z - 0.06))) for i in range(n)]
    strands = []
    for i in range(110):
        t = TAU * i / 110
        for j in range(16):
            s = j / 15
            q = r * (1 - s) ** 0.5
            strands.append(Matrix.Translation(c + V((q * math.cos(t), q * math.sin(t), -0.42 * s ** 0.8 - 0.02))) @ Matrix.Scale(0.42, 4))
    copies(sc, ("Crystal", 0), lambda: lathe("Drop", [(0, -0.055), (0.03, -0.03), (0.034, 0), (0.03, 0.03), (0, 0.055)], crystal(sc), Matrix(), "Chandelier", 7), strands, "Chandelier")
    copies(sc, ("ClubBulb", e["bulb"]), lambda: lathe("ClubBulb", [(0, -0.065), (0.04, -0.045), (0.048, 0), (0.025, 0.045), (0, 0.05)], sc.mat(e["bulb"]), Matrix(), "Lights", 12), bulbs, "Lights")
    T.cylinder("ChandelierRod", c, c + V((0, 0, e["rod"])), 0.03, gold, "Chandelier", n=12)
    d = bpy.data.lights.new("ChandelierGlow", "POINT")
    d.energy, d.color, d.shadow_soft_size = e["glow"], sc.color(e["bulb"]), r * 0.6
    o = bpy.data.objects.new("ChandelierGlow", d)
    o.location = c - V((0, 0, 0.6))
    T.collection("Lights").objects.link(o)


# ---------------------------------------------------------------- building
@part
def club_shell(sc, e):
    """Oval hall: floor, wall and a dark dome. `center`, `radius` (x, y)."""
    (cx, cy), (rx, ry), n = e["center"], e["radius"], 160
    m = Matrix.Translation((cx, cy, 0)) @ Matrix.Diagonal((rx, ry, 1, 1))
    lathe("HallFloor", [(0, e["floor"]), (1.05, e["floor"])], sc.mat(e["floor_material"]), m, "Structure", n)
    lathe("HallWall", [(1.0, e["floor"]), (1.0, e["wall_top"])], sc.mat(e["wall"]), m, "Structure", n)
    lathe("HallDome", [(math.cos(a), e["wall_top"] + e["dome"] * math.sin(a)) for a in (math.pi / 2 * i / 14 for i in range(15))], sc.mat(e["ceiling"]), m, "Structure", n)


@part
def balcony(sc, e):
    """Gallery along a plan path, on the right of the walking direction: slab, fascia with LED band, rail with glass.

    `led_z`, `parapet` and `rail` are heights above the gallery floor `z`; `floor` is the height of the hall's floor."""
    path = smooth_path(e["path"])
    nrm, z, deep = outward(path), e["z"], e["depth"]
    trim, clad, room = sc.mat(e["trim"]), sc.mat(e["fascia"]), room_behind(path, nrm, deep)
    lo, hi = (z + h for h in e["led_z"])
    sweep("BalconySlab", path, nrm, [(0.12, lo - 0.1), (0.12, z), (deep, z), (deep, z - 0.45), (0.9, z - 0.45), (0.6, lo - 0.75), (0.16, lo - 0.7)], clad, closed=True, limit=room)
    sweep("BalconyLed", path, nrm, [(0.0, lo), (-0.02, (lo + hi) / 2), (0.0, hi)], sc.mat(e["led"]), "Lights")
    sweep("LedTrim", path, nrm, [(0.12, hi + 0.07), (-0.07, hi + 0.07), (-0.07, hi), (0.02, hi)], trim)
    sweep("LedTrim", path, nrm, [(0.02, lo), (-0.07, lo), (-0.07, lo - 0.08), (0.16, lo - 0.1)], trim)
    top = z + e["parapet"]
    sweep("Parapet", path, nrm, [(-0.02, hi + 0.07), (0.03, top - 0.06), (-0.02, top - 0.05), (-0.02, top), (0.2, top), (0.2, z)], clad)
    glass = sc.plain("RailGlass", (0.8, 0.85, 0.95), 0.03, 0.0, lambda n, l, b: setattr(b.inputs["Alpha"], "default_value", 0.14))
    sweep("RailGlass", path, nrm, [(0.09, top), (0.09, z + e["rail"])], glass)
    sweep("HandRail", path, nrm, [(0.05, z + e["rail"]), (0.05, z + e["rail"] + 0.035), (0.14, z + e["rail"] + 0.035), (0.14, z + e["rail"])], trim, closed=True)
    # room below the gallery: back wall with a low warm strip
    sweep("UnderWall", path, nrm, [(deep * 0.72, z - 0.45), (deep * 0.72, e["floor"])], sc.mat(e["under"]), limit=room)
    sweep("UnderStrip", path, nrm, [(deep * 0.72 - 0.02, e["floor"] + 0.25), (deep * 0.72 - 0.02, e["floor"] + 0.31)], sc.mat(e["strip"]), "Lights", limit=room - 0.02)


@part
def soffit(sc, e):
    """Ceiling edge along a path carrying an LED band; `rise` closes the space above it, `depth` runs back over the gallery."""
    path = smooth_path(e["path"])
    nrm, (lo, hi), trim = outward(path), e["led_z"], sc.mat(e["trim"])
    if e.get("led"):
        sweep("SoffitLed", path, nrm, [(0, lo), (-0.02, (lo + hi) / 2), (0, hi)], sc.mat(e["led"]), "Lights")
    else:
        sweep("SoffitFace", path, nrm, [(0, lo), (0, hi)], sc.mat(e["material"]))
    sweep("SoffitTrim", path, nrm, [(0.0, hi), (-0.25, hi + 0.02), (-0.25, hi + 0.14), (0.1, hi + 0.2)], trim)
    sweep("SoffitTrim", path, nrm, [(0.0, lo), (-0.05, lo - 0.02), (-0.05, lo - 0.1), (0.1, lo - 0.1)], trim)
    sweep("SoffitUnder", path, nrm, [(0.1, lo - 0.1), (e["depth"], lo - 0.1)], sc.mat(e["material"]))
    sweep("SoffitCove", path, nrm, [(0.1, hi + 0.2), (0.35, hi + 0.9), (1.2, hi + 1.8), (e["depth"], hi + e["rise"])], sc.mat(e["material"]))


@part
def drum(sc, e):
    """Round ceiling piece over a gallery: fluted flaring drum, lip and a mirrored band."""
    m, r, z = Matrix.Translation((*e["center"], e["z"])), e["radius"], 0.0
    lathe("DrumMirror", [(r * 0.86, 0), (r * 0.86, 0.42)], sc.plain("SmokedMirror", (0.45, 0.42, 0.42), 0.12, 1.0), m, "Structure", 28)
    lathe("DrumLip", [(r * 0.84, 0), (r * 0.9, -0.05), (r * 0.9, 0.0), (r * 0.87, 0.0)], sc.mat(e["trim"]), m, "Structure", 96)
    lathe("DrumLip", [(r * 0.84, 0.42), (r, 0.42), (r * 1.03, 0.46), (r * 1.03, 0.52), (r, 0.56), (r * 0.95, 0.56)], sc.mat(e["trim"]), m, "Structure", 96)
    lathe("DrumBase", [(0, 0.0), (r * 0.86, 0.0)], sc.mat(e["ceiling"]), m, "Structure", 64)
    n, prof, vs, fs = 240, [(0.95, 0.56), (1.0, 0.7), (0.97, 0.95), (0.86, 1.2), (0.74, 1.4), (0.7, 1.6)], [], []
    for f, z in prof:
        vs += [(r * f * math.cos(TAU * k / n) * (1 + 0.022 * (k % 2)), r * f * math.sin(TAU * k / n) * (1 + 0.022 * (k % 2)), z) for k in range(n)]
    fs = [(i * n + k, i * n + (k + 1) % n, (i + 1) * n + (k + 1) % n, (i + 1) * n + k) for i in range(len(prof) - 1) for k in range(n)]
    T.add_mesh("DrumFlutes", vs, fs, sc.mat(e["material"]), "Structure", False, m)
    lathe("DrumNeck", [(r * 0.72, 1.58), (r * 0.72, e["top"])], sc.mat(e["ceiling"]), m, "Structure", 64)


@part
def column(sc, e):
    """Round column covered in small mirror chips."""
    r, (z0, z1), rng = e["radius"], e["z"], sc.rng
    lathe("ColumnCore", [(r, z0), (r, z1)], sc.dark, Matrix.Translation((*e["center"], 0)), "Structure", 40)
    n, k, chips = max(20, round(TAU * r / 0.045)), round((z1 - z0) / 0.05), []
    for j in range(k):
        for i in range(n):
            t, z = TAU * (i + 0.5 * (j % 2)) / n, z0 + (j + 0.5) * 0.05
            out = (V((math.cos(t), math.sin(t), 0)) + V([rng.uniform(-0.22, 0.22) for _ in range(3)])).normalized()
            a = out.cross(V((0, 0, 1))).normalized() * 0.02
            b, c = out.cross(a), V((*e["center"], z)) + V((math.cos(t), math.sin(t), 0)) * (r + 0.008)
            chips.append([c - a - b, c + a - b, c + a + b, c - a + b])
    shape("ColumnChips", chips, sc.mat(e["material"]), "Structure")


@part
def slat_wall(sc, e):
    """Curved panel of padded horizontal bands lit from above."""
    (w, h), m, n = e["size"], place(e["center"], e["yaw"], e["z"]), e["bands"]
    prof = []
    for i in range(n):
        prof += [(-0.16 * math.sin(math.pi * j / 10) ** 0.6 if 0 < j < 10 else 0.0, h * (i + j / 10) / n) for j in range(11)]
    v = [(x, o, z) for x in (-w / 2, w / 2) for o, z in prof]
    k = len(prof)
    T.add_mesh("SlatWall", v, [(j, k + j, k + j + 1, j + 1) for j in range(k - 1)], sc.mat(e["material"]), "Structure", True, m)
    blocks("SlatLines", [(-w / 2, w / 2, -0.03, 0.0, h * i / n - 0.012, h * i / n + 0.012) for i in range(1, n)], sc.mat(e["strip"]), m, "Lights")
    blocks("SlatFrame", [(-w / 2 - 0.08, -w / 2, -0.12, 0.05, 0, h), (w / 2, w / 2 + 0.08, -0.12, 0.05, 0, h), (-w / 2 - 0.08, w / 2 + 0.08, -0.14, 0.05, h, h + 0.08)], sc.mat(e["trim"]), m, "Structure", 0.01)
    if e["glow"]:
        sc.lamp("SlatGlow", m @ V((0, -1.3, h * 0.72)), e["glow"], e["glow_color"], w * 0.5, m @ V((0, 0, h * 0.5)))


# ---------------------------------------------------------------- stage and bar
@part
def stage_screens(sc, e):
    """Curved rows of LED screen with trusses and lights in front. Faces local -y."""
    m, led = place(e["center"], e["yaw"], e["z"]), sc.mat(e["led"])
    for i, w in enumerate(e["widths"]):
        z, h, n = -i * e["pitch"], e["pitch"] - e["gap"], 40
        pts = [(w * (k / n - 0.5), -e["bow"] * (1 - (2 * k / n - 1) ** 2) * -1) for k in range(n + 1)]
        v = [(x, y, zz) for x, y in pts for zz in (z - h, z)]
        T.add_mesh("Screen", v, [(2 * k, 2 * k + 2, 2 * k + 3, 2 * k + 1) for k in range(n)], led, "Lights", True, m)
        back = [(x * 1.01, y + 0.03, zz) for x, y in pts for zz in (z - h - e["gap"], z)]
        T.add_mesh("ScreenBack", back, [(2 * k, 2 * k + 2, 2 * k + 3, 2 * k + 1) for k in range(n)], sc.dark, "Structure", True, m)
    for q in e["lights"]:
        x, z, s = (*q, 1.0)[:3]
        p = m @ V((x, -0.5, z))
        blocks("LightBar", [(-0.35, 0.35, -0.03, 0.03, 0, 0.05)], sc.dark, Matrix.Translation(p), "Structure")
        hang_light(sc, p, sc.rng.uniform(-0.6, 0.6), sc.rng.uniform(-0.5, 0.5), s)


@part
def club_bar(sc, e):
    """Long back bar: lit bottle shelves, counter and rows of small hanging bulbs in front. Faces local -y."""
    w, m, rng = e["width"], place(e["center"], e["yaw"], e["z"]), sc.rng
    dark, wood, strip = sc.dark, sc.mat(e["material"]), sc.mat(e["strip"])
    blocks("BarBack", [(-w / 2, w / 2, 0.3, 0.4, 0, 3.1)], wood, m, "Structure")
    blocks("BarFront", [(-w / 2, w / 2, -1.6, -1.05, 0, 1.08)], wood, m, "Structure", 0.02)
    blocks("BarTop", [(-w / 2 - 0.05, w / 2 + 0.05, -1.72, -1.0, 1.08, 1.14)], sc.mat(e["top"]), m, "Structure", 0.01)
    blocks("BarStrip", [(-w / 2, w / 2, -1.66, -1.63, 1.03, 1.06)] + [(-w / 2 + 0.1, w / 2 - 0.1, 0.0, 0.02, z - 0.03, z - 0.005) for z in (1.3, 1.7, 2.1)], strip, m, "Lights")
    blocks("BarShelf", [(-w / 2, w / 2, 0.0, 0.3, z - 0.005, z + 0.02) for z in (1.3, 1.7, 2.1)], dark, m, "Structure")
    sc.lamp("BarGlow", m @ V((0, -1.0, 3.0)), e.get("glow", 250), (1.0, 0.68, 0.36), w * 0.5, m @ V((0, 0.2, 1.5)))
    spots = {t: [] for t in GLASS}
    for z in (1.32, 1.72, 2.12):
        x, tone = -w / 2 + 0.1, "amber"
        while x < w / 2 - 0.1:
            tone = rng.choice(list(GLASS)) if rng.random() < 0.3 else tone
            spots[tone].append(m @ Matrix.Translation((x, 0.12 + rng.uniform(-0.03, 0.04), z)) @ Matrix.Scale(rng.uniform(0.85, 1.1), 4))
            x += rng.uniform(0.085, 0.13)
    for t, ms in spots.items():
        copies(sc, ("ShelfBottle", t), lambda t=t: bottle(sc, t), ms, "Venue")
    globes = [m @ Matrix.Translation((-w / 2 + w * (i + 0.5 * (j % 2) + 0.25) / e["globes"], -2.2 - 0.3 * j + rng.uniform(-0.1, 0.1), 2.35 + 0.42 * j)) for j in range(3) for i in range(e["globes"])]
    copies(sc, ("BarGlobe", e["globe"]), lambda: lathe("BarGlobe", [(0.075 * math.sin(math.pi * a / 10), -0.075 * math.cos(math.pi * a / 10)) for a in range(11)], sc.mat(e["globe"]), Matrix(), "Lights", 16), globes, "Lights")


@part
def dj_booth(sc, e):
    """DJ desk with an LED front, players, mixer and laptop. The front faces local -y."""
    (w, d, h), m = e["size"], place(e["center"], e["yaw"], e["z"])
    blocks("BoothBody", [(-w / 2, w / 2, 0, d, 0, h - 0.06)], sc.dark, m, "Venue", 0.02)
    blocks("BoothTop", [(-w / 2 - 0.08, w / 2 + 0.08, -0.08, d + 0.05, h - 0.06, h)], sc.plain("BoothGloss", (0.01, 0.01, 0.012), 0.12), m, "Venue", 0.015)
    blocks("BoothLed", [(-w / 2 + 0.04, w / 2 - 0.04, -0.03, 0.0, 0.08, h - 0.16)], sc.mat(e["led"]), m, "Lights")
    gear, disc, lit = [], sc.plain("Platter", (0.03, 0.03, 0.035), 0.3, 0.6), []
    for i, x in enumerate((-0.95, -0.5, 0.5, 0.95)):
        gear.append((x - 0.19, x + 0.19, d * 0.3, d * 0.3 + 0.42, h, h + 0.11))
        lathe("Platter", [(0, 0.125), (0.13, 0.125), (0.14, 0.11)], disc, m @ Matrix.Translation((x, d * 0.3 + 0.17, h)), "Venue", 40)
        lit.append((x - 0.09, x + 0.09, d * 0.3 + 0.33, d * 0.3 + 0.41, h + 0.11, h + 0.113))
    gear.append((-0.18, 0.18, d * 0.3, d * 0.3 + 0.44, h, h + 0.1))
    blocks("DjGear", gear, sc.plain("GearBlack", (0.02, 0.02, 0.022), 0.45), m, "Venue", 0.01)
    blocks("GearScreens", lit, sc.mat(e["screen"]), m, "Lights")
    knobs = [m @ Matrix.Translation((-0.13 + 0.052 * i, d * 0.3 + 0.06 + 0.06 * j, h + 0.1)) for i in range(6) for j in range(6)]
    copies(sc, ("Knob",), lambda: lathe("Knob", [(0.01, 0), (0.009, 0.018), (0, 0.018)], sc.dark_steel, Matrix(), "Venue", 10), knobs, "Venue")


@part
def banquette(sc, e):
    """Curved leather booth round a small table, with a glowing strip under the seat; opens along `facing`."""
    m, r, a = place(e["center"], e["facing"] - math.pi / 2, e["z"]), e["radius"], e["sweep"] / 2
    n = 48
    path = [V((r * math.cos(t), r * math.sin(t), 0)) for t in (-math.pi / 2 - a + 2 * a * i / n for i in range(n + 1))]
    path = [(m @ p) for p in path]
    path = [V((p.x, p.y, 0)) for p in path]
    nrm, z, hide = outward(path), e["z"], sc.mat(e["material"])
    sweep("BoothSeat", path, nrm, [(-0.62, z + 0.12), (-0.66, z + 0.3), (-0.62, z + 0.43), (-0.5, z + 0.46), (-0.1, z + 0.44)], hide, "Furniture")
    sweep("BoothBack", path, nrm, [(-0.14, z + 0.4), (-0.17, z + 0.6), (-0.12, z + 0.64), (-0.15, z + 0.72), (-0.1, z + 0.86), (-0.02, z + 0.93), (0.07, z + 0.9), (0.1, z + 0.8), (0.1, z)], hide, "Furniture")
    sweep("BoothBase", path, nrm, [(-0.5, z), (-0.5, z + 0.13)], sc.dark, "Furniture")
    sweep("BoothStrip", path, nrm, [(-0.52, z + 0.07), (-0.52, z + 0.11)], sc.mat(e["strip"]), "Lights")
    for t in e["tables"]:
        q = m @ Matrix.Translation((t[0], t[1], 0))
        lathe("BoothTable", [(0, 0), (0.18, 0), (0.18, 0.02), (0.03, 0.03), (0.03, 0.52), (0.3, 0.52), (0.3, 0.55), (0, 0.55)], sc.plain("BoothGloss", (0.01, 0.01, 0.012), 0.12), q, "Furniture", 36)


@part
def haze(sc, e):
    """Thin fog filling the room, so light spreads and distant things fade."""
    (x0, x1), (y0, y1), (z0, z1) = e["x"], e["y"], e["z"]
    m = bpy.data.materials.new("ClubHaze")
    m.use_nodes = True
    n, l = m.node_tree.nodes, m.node_tree.links
    n.clear()
    out, vol = n.new("ShaderNodeOutputMaterial"), n.new("ShaderNodeVolumeScatter")
    vol.inputs["Color"].default_value, vol.inputs["Density"].default_value, vol.inputs["Anisotropy"].default_value = (*e["color"], 1), e["density"], 0.35
    l.new(vol.outputs[0], out.inputs["Volume"])
    ob = T.box("Haze", (x1 - x0, y1 - y0, z1 - z0), V(((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2)), m, "Structure", 0.0)
    ob = ob or bpy.data.objects["Haze"]
    ob["see_through"] = True


# ---------------------------------------------------------------- people
def capsule(vs, fs, a, b, r0, r1, flat=1.0, k=12):
    """Closed rounded limb from a to b; `flat` squeezes it front to back."""
    d, n0 = b - a, len(vs)
    q = d.to_track_quat("Z", "Y").to_matrix() if d.length > 1e-6 else Matrix.Identity(3)
    rings = [(-r0 * math.cos(t), r0 * math.sin(t)) for t in (0.0, 0.5, 1.0, 1.5)] + [(d.length + r1 * math.cos(t), r1 * math.sin(t)) for t in (1.5, 1.0, 0.5, 0.0)]
    for z, r in rings:
        for i in range(k):
            p = a + q @ V((max(r, 1e-4) * math.cos(TAU * i / k), max(r, 1e-4) * math.sin(TAU * i / k), z))
            vs.append(V((p.x, a.y + (p.y - a.y) * flat if flat != 1 else p.y, p.z)))
    fs += [(n0 + j * k + i, n0 + j * k + (i + 1) % k, n0 + (j + 1) * k + (i + 1) % k, n0 + (j + 1) * k + i) for j in range(len(rings) - 1) for i in range(k)]
    fs += [tuple(n0 + i for i in reversed(range(k))), tuple(n0 + (len(rings) - 1) * k + i for i in range(k))]


ARMS = {  # elbow and hand of the right arm; the left one is mirrored
    "down": ((0.25, -0.02, 1.13), (0.25, 0.1, 0.88)), "hip": ((0.33, -0.05, 1.17), (0.18, 0.06, 1.0)), "up": ((0.3, 0.06, 1.66), (0.22, 0.12, 1.93)), "wave": ((0.36, 0.05, 1.5), (0.42, 0.12, 1.77)),
    "phone": ((0.24, 0.17, 1.27), (0.13, 0.4, 1.5)), "drink": ((0.24, 0.06, 1.13), (0.16, 0.31, 1.19)), "clap": ((0.27, 0.14, 1.35), (0.05, 0.33, 1.5)),
}


def figure(i):
    """Body, clothes and hair of simple figure number `i`, looking along local +y: meant for a crowd seen from ten metres or more."""
    rng = random.Random(f"person{i}")
    dress, long_hair = i % 4 == 1, i % 2 == 1
    left, right = (rng.choices(list(ARMS), (9, 3, 0.7, 0.7, 2, 4, 1.2))[0] for _ in range(2))
    sway, slim = V((rng.uniform(-0.05, 0.05), rng.uniform(-0.03, 0.05), 0)), 0.88 if long_hair else 1.0
    lean = lambda x, y, z: V((x, y, z)) + sway * max(0, (z - 0.9) / 0.7)
    limbs = []  # (region, a, b, r0, r1, flat); regions: 0 top, 1 legs, 2 skin, 3 hair, 4 shoes
    step = rng.uniform(-0.06, 0.08)
    for s in (-1, 1):
        hip, knee, foot = V((s * 0.09 + sway.x * 0.2, 0, 0.92)), V((s * 0.105, 0.03 + s * step, 0.49)), V((s * 0.115, s * step * 1.3, 0.07))
        limbs += [(1 if not dress else 2, hip, knee, 0.088 * slim, 0.058, 1), (1 if not dress else 2, knee, foot, 0.056, 0.038, 1), (4, foot + V((0, -0.03, -0.03)), foot + V((s * 0.02, 0.14, -0.035)), 0.042, 0.032, 1)]
        e, h = ARMS[right if s > 0 else left]
        sh, e, h = lean(s * 0.185 * slim, 0, 1.42), lean(s * e[0] * slim, *e[1:]), lean(s * h[0] * slim, *h[1:])
        limbs += [(0 if not long_hair else 2, sh, e, 0.052 * slim, 0.041, 1), (2, e, h, 0.038, 0.027, 1), (2, h, h + (h - e).normalized() * 0.09, 0.034, 0.022, 1)]
        limbs += [(0, lean(s * 0.085, 0, 1.32), V((s * 0.05, 0, 1.02)) + sway * 0.2, 0.105 * slim, 0.085 * slim, 0.85), (0, lean(s * 0.13 * slim, 0, 1.4), lean(s * 0.03, 0, 1.44), 0.066 * slim, 0.066, 1)]
    limbs.append((1 if not dress else 0, V((-0.055, 0, 0.93)), V((0.055, 0, 0.93)), 0.118, 0.118, 0.9))
    if dress:
        limbs.append((0, V((0, 0, 0.98)), V((0, 0, 0.66)), 0.13, 0.17, 0.8))
    head = lean(0, 0.015, 1.63)
    limbs += [(2, lean(0, 0, 1.44), head, 0.052, 0.05, 1), (2, head + V((0, 0.012, -0.035)), head + V((0, 0.004, 0.045)), 0.072, 0.082, 1)]
    limbs.append((3, head + V((0, -0.018, 0.055)), head + V((0, -0.035, 0.02)), 0.092, 0.086, 1))
    if long_hair:
        limbs.append((3, head + V((0, -0.05, 0.02)), lean(0, -0.085, 1.36), 0.085, 0.07, 0.8))
    for s in (-1, 1):
        limbs.append((2, head + V((s * 0.078, 0.0, -0.01)), head + V((s * 0.082, -0.008, 0.02)), 0.014, 0.017, 1))
    limbs.append((2, head + V((0, 0.078, -0.022)), head + V((0, 0.074, 0.012)), 0.014, 0.009, 1))
    loose = {0: 0.012, 1: 0.01, 2: 0.0, 3: 0.004, 4: 0.006}  # cloth sits a little outside the body
    parts = []
    for region, grow in loose.items():
        vs, fs = [], []
        for _, a, b, r0, r1, flat in (q for q in limbs if q[0] == region):
            capsule(vs, fs, a, b, r0 + grow, r1 + grow, flat)
        ob = T.add_mesh("Part", vs, fs, None, "Crowd", True)
        r = ob.modifiers.new("Join", "REMESH")
        r.mode, r.voxel_size, r.use_smooth_shade = "VOXEL", 0.013, True
        s = ob.modifiers.new("Soften", "SMOOTH")
        s.factor, s.iterations = 0.5, 5
        d = ob.modifiers.new("Fewer", "DECIMATE")
        d.ratio = 0.4
        parts.append(ob)
    return parts


def people(sc, count):
    """Meshes of `count` different figures. All are evaluated together: every evaluation walks the whole scene."""
    def build():
        looks = [clothes(sc, name) for name in ("top", "legs", "skin", "hair", "shoes")]
        figures, out = [figure(i) for i in range(count)], []
        view = bpy.context.evaluated_depsgraph_get()
        for i, parts in enumerate(figures):
            me, bm = bpy.data.meshes.new("Person"), bmesh.new()
            for region, ob in enumerate(parts):
                piece = bpy.data.meshes.new_from_object(ob.evaluated_get(view))
                for v in piece.vertices:
                    p = v.co + V((i * 3.0, region, 0))
                    if region < 2:  # folds
                        v.co += v.normal * 0.011 * noise.noise(V((p.x * 13, p.y * 13, p.z * 5)))
                    elif region == 3:  # strands
                        v.co += v.normal * 0.012 * noise.noise(V((p.x * 55, p.y * 55, p.z * 5)))
                for m in looks:
                    piece.materials.append(m)
                piece.polygons.foreach_set("material_index", [region] * len(piece.polygons))
                bm.from_mesh(piece)
                bpy.data.meshes.remove(piece)
            for m in looks:
                me.materials.append(m)
            bm.to_mesh(me)
            bm.free()
            me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
            out.append(me)
        for ob in [o for parts in figures for o in parts]:
            me = ob.data
            bpy.data.objects.remove(ob)
            bpy.data.meshes.remove(me)
        return out
    return sc.once(("People", count), build)


LOOKS = {
    "top": ([(0.015, 0.015, 0.018), (0.03, 0.03, 0.035), (0.6, 0.58, 0.55), (0.05, 0.05, 0.07), (0.35, 0.05, 0.08), (0.02, 0.02, 0.02), (0.25, 0.28, 0.33), (0.7, 0.68, 0.66), (0.5, 0.25, 0.3), (0.04, 0.05, 0.1)], 0.8), "legs": ([(0.012, 0.012, 0.015), (0.03, 0.035, 0.06), (0.06, 0.07, 0.1), (0.02, 0.02, 0.02), (0.18, 0.15, 0.12)], 0.8),
    "skin": ([(0.5, 0.29, 0.2), (0.38, 0.2, 0.13), (0.2, 0.1, 0.06), (0.55, 0.34, 0.25), (0.09, 0.045, 0.03)], 0.5), "hair": ([(0.012, 0.009, 0.007), (0.03, 0.017, 0.01), (0.07, 0.04, 0.02), (0.01, 0.009, 0.009), (0.3, 0.19, 0.09)], 0.45), "shoes": ([(0.02, 0.02, 0.02), (0.5, 0.5, 0.5), (0.03, 0.02, 0.02)], 0.5),
}


def clothes(sc, name):
    colors, rough = LOOKS[name]

    def build(n, l, b):
        info, rp, shift = n.new("ShaderNodeObjectInfo"), n.new("ShaderNodeValToRGB"), n.new("ShaderNodeMath")
        shift.operation, shift.inputs[1].default_value = "MULTIPLY", 7.0 + 3.7 * len(name)
        wrap = n.new("ShaderNodeMath")
        wrap.operation = "FRACT"
        l.new(info.outputs["Random"], shift.inputs[0])
        l.new(shift.outputs[0], wrap.inputs[0])
        l.new(wrap.outputs[0], rp.inputs[0])
        rp.color_ramp.interpolation, e = "CONSTANT", rp.color_ramp.elements
        while len(e) < len(colors):
            e.new(0.5)
        for i, (x, c) in enumerate(zip(e, colors)):
            x.position, x.color = i / len(colors), (*c, 1)
        l.new(rp.outputs[0], b.inputs["Base Color"])
    return sc.plain(f"Crowd_{name}", colors[0], rough, 0.0, build)


@part
def crowd(sc, e):
    """People inside a polygon (or along a path `line` of some width), mostly looking at `look`."""
    rng, spots, tries = sc.rng, [], 0
    if e.get("line"):
        path = smooth_path(e["line"], 0.1)
        nrm = outward(path)
    else:
        poly = e["area"]
        xs, ys = [p[0] for p in poly], [p[1] for p in poly]
    inside = lambda x, y: sum((a[1] > y) != (b[1] > y) and x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0] for a, b in zip(poly, poly[1:] + poly[:1])) % 2
    keep_out = [(*k["center"], k["radius"]) if isinstance(k, dict) else k for k in e.get("keep_out", [])]
    while len(spots) < e["count"] and tries < e["count"] * 40:
        tries += 1
        if e.get("line"):
            i = rng.randrange(len(path))
            q = path[i] + nrm[i] * rng.uniform(*e["band"])
        else:
            q = V((rng.uniform(min(xs), max(xs)), rng.uniform(min(ys), max(ys)), 0))
            if not inside(q.x, q.y):
                continue
        if any(math.hypot(q.x - x, q.y - y) < r for x, y, r in keep_out) or noise.noise(q * 0.45) < rng.uniform(-0.9, 0.1) - 0.15:
            continue
        if all((q - p).length > e["gap"] for p in spots):
            spots.append(q)
    groups, kinds = {}, e.get("kinds", 16)
    figures = people(sc, kinds)
    for q in spots:
        yaw = math.atan2(e["look"][1] - q.y, e["look"][0] - q.x) - math.pi / 2 + rng.gauss(0, 0.5)
        s = rng.uniform(0.93, 1.06)
        groups.setdefault(rng.randrange(kinds), []).append(Matrix.Translation((q.x, q.y, e["z"])) @ Matrix.Rotation(yaw, 4, "Z") @ Matrix.Diagonal((s, s, s * rng.uniform(0.96, 1.04), 1)))
    for k, ms in groups.items():
        copies(sc, ("Person", k), lambda k=k: bpy.data.objects.new("Person", figures[k]), ms, "Crowd")
