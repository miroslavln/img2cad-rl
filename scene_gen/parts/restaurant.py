"""Belle-epoque dining room: gilt panelling with painted glass panels and old mirrors, painted ceiling, chandeliers, velvet and laid tables.

The pictures come from scene_gen/art.py (run `python -m scene_gen.art` once). Walls are described in their own frame: local x runs
along the wall, z up, and the room lies towards local -y.
"""

import math
import random

import bpy
from mathutils import Matrix

from scene_gen.parts.beach import blocks, place, shape
from scene_gen.parts.club import outward, sweep
from scene_gen.parts.library import MOVE, PI, TAU, group, leaves, rosette, spiral, tubes, turn, upright
from scene_gen.parts.surroundings import copies
from scene_gen.parts.venue import lathe, put_model
from scene_gen.scene import T, V, part

COL = "Restaurant"


def painted(name, x0, x1, z0, z1, y, mat, m, turns=(1, 1)):
    """Flat picture facing local -y; `turns` is how often the image repeats across and up."""
    ob = T.add_mesh(name, [(x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1)], [(0, 1, 2, 3)], mat, COL, False, m)
    uv = ob.data.uv_layers.new(name="UVMap")
    uv.data.foreach_set("uv", [0, 0, turns[0], 0, *turns, 0, turns[1]])
    return ob


def moulding(name, x0, x1, z0, z1, y, w, mat, m, depth=0.03):
    """Picture-frame moulding with mitred corners round an opening; `w` wide, proud of the wall by `depth`."""
    prof = [(0, 0), (0.0, 0.55), (0.12, 0.7), (0.22, 0.62), (0.34, 0.9), (0.55, 1.0), (0.72, 0.86), (0.8, 0.5), (0.92, 0.42), (1.0, 0.0)]
    vs, k = [], len(prof)
    for sx, sz in ((0, 0), (1, 0), (1, 1), (0, 1)):
        for o, d in prof:
            q = (1 - o) * w
            vs.append(((x0 - q) if sx == 0 else (x1 + q), y - d * depth, (z0 - q) if sz == 0 else (z1 + q)))
    fs = [(k * i + j, k * i + j + 1, k * ((i + 1) % 4) + j + 1, k * ((i + 1) % 4) + j) for i in range(4) for j in range(k - 1)]
    return T.add_mesh(name, vs, fs, mat, COL, False, m)


def beads(sc, mat, runs, r=0.007, step=0.02):
    """Rows of pearls along straight runs (a, b) in world space."""
    ms = []
    for a, b in runs:
        a, b = V(a), V(b)
        n = max(1, round((b - a).length / step))
        ms += [a.lerp(b, (i + 0.5) / n) for i in range(n)]
    vs, fs = [], []
    for c in ms:  # octahedron with a middle ring, smooth shaded
        k = len(vs)
        vs += [c + V((0, 0, r))] + [c + V((r * math.cos(TAU * i / 6), r * math.sin(TAU * i / 6), 0)) for i in range(6)] + [c - V((0, 0, r))]
        fs += [(k, k + 1 + i, k + 1 + (i + 1) % 6) for i in range(6)] + [(k + 7, k + 1 + (i + 1) % 6, k + 1 + i) for i in range(6)]
    return T.add_mesh("Beads", vs, fs, mat, COL, True)


def frame_all(sc, q, x0, x1, z0, z1, y, m, w=0.05):
    """Gilt moulding plus a string of pearls on it."""
    moulding("GiltFrame", x0, x1, z0, z1, y, w, sc.mat(q["gold"]), m)
    c, g = w * 0.42, y - 0.032
    p = [m @ V(v) for v in ((x0 - c, g, z0 - c), (x1 + c, g, z0 - c), (x1 + c, g, z1 + c), (x0 - c, g, z1 + c))]
    return [(p[i], p[(i + 1) % 4]) for i in range(4)]


@part
def dining_walls(sc, e):
    """Walls of the room. `runs` lists walls as {at, yaw, length, bays}; a bay is [x0, x1, kind, ...] with kind panel, mirror, window, door, open or wood."""
    gold, wood, mirror, dark = sc.mat(e["gold"]), sc.mat(e["wood"]), sc.mat(e["mirror"]), sc.mat(e["dado"])
    base, head, (fz0, fz1) = e["dado_height"], e["head"], e["frieze"]
    pearls = []
    for w in e["runs"]:
        m = MOVE((*w["at"], 0)) @ turn(w["yaw"])
        L = w["length"]
        solid = []
        for x0, x1, kind, *more in w["bays"]:
            if kind in ("panel", "mirror", "wood"):
                solid.append((x0, x1, 0, 0.12, 0, head))
                blocks("Dado", [(x0, x1, -0.03, 0.02, 0.0, base - 0.07)], dark, m, COL, 0.004)
                blocks("DadoRail", [(x0, x1, -0.055, 0.02, base - 0.07, base - 0.035), (x0, x1, -0.04, 0.02, 0.12, 0.14)], gold, m, COL, 0.006)
            if kind == "panel":
                painted("PaintedPanel", x0 + 0.06, x1 - 0.06, base + 0.05, head - 0.06, -0.012, sc.mat(more[0]), m)
                pearls += frame_all(sc, e, x0 + 0.06, x1 - 0.06, base + 0.05, head - 0.06, -0.004, m)
            elif kind == "mirror":
                lo = more[0] if more else base
                blocks("MirrorGlass", [(x0 + 0.04, x1 - 0.04, -0.012, -0.004, lo + 0.04, head - 0.05)], mirror, m, COL)
                pearls += frame_all(sc, e, x0 + 0.045, x1 - 0.045, lo + 0.045, head - 0.055, -0.004, m)
                if x1 - x0 > 1.6:  # large mirrors were made of two sheets
                    blocks("MirrorJoint", [(x0 + 0.04, x1 - 0.04, -0.0135, -0.012, lo + (head - lo) * 0.56, lo + (head - lo) * 0.56 + 0.004)], sc.dark, m, COL)
            elif kind == "door":  # glazed door with a small light above
                solid += [(x0, x1, 0.05, 0.12, 0, head)]
                blocks("DoorPost", [(x0, x0 + 0.1, -0.06, 0.06, 0, head), (x1 - 0.1, x1, -0.06, 0.06, 0, head), (x0 + 0.1, x1 - 0.1, -0.06, 0.06, 1.97, 2.06), (x0 + 0.1, x1 - 0.1, -0.06, 0.06, head - 0.12, head)], gold, m, COL, 0.012)
                a, b = x0 + 0.16, x1 - 0.16
                blocks("DoorLeaf", [(x0 + 0.1, x1 - 0.1, -0.03, 0.05, 0.02, base)], gold, m, COL, 0.01)
                blocks("DoorMirror", [(a, b, -0.032, -0.02, base + 0.06, 1.9), (a, b, -0.032, -0.02, 2.13, head - 0.19)], mirror, m, COL)
                for z0, z1 in ((base + 0.06, 1.9), (2.13, head - 0.19), (0.16, base - 0.1)):
                    pearls += frame_all(sc, e, a, b, z0, z1, -0.03, m)
                T.cylinder("DoorKnob", m @ V((b + 0.04, -0.03, 1.02)), m @ V((b + 0.04, -0.09, 1.02)), 0.022, sc.mat(e["brass"]), COL, n=20, bevel=0.006)
            elif kind == "window":
                window(sc, e, m, x0, x1, more[0] if more else 0.86, head)
            elif kind == "wood":
                blocks("WoodPanel", [(x0, x1, -0.02, 0.0, base, head)], dark, m, COL, 0.004)
        blocks("WallCore", solid, wood, m, COL)
        # above the openings: architrave, painted frieze with small portraits
        blocks("Architrave", [(0, L, -0.05, 0.12, head, fz0 - 0.02), (0, L, -0.075, 0.12, head + 0.05, head + 0.075)], wood, m, COL, 0.008)
        blocks("FriezeCore", [(0, L, -0.01, 0.12, fz0 - 0.02, e["ceiling"])], wood, m, COL)
        stops = sorted({0.0, L, *[x for b in w["bays"] if b[2] in ("panel", "door") for x in b[:2]]})
        for x0, x1 in zip(stops, stops[1:]):
            small = 0.12 < x1 - x0 < 0.6
            if x1 - x0 < 0.12:
                continue
            painted("Frieze", x0 + 0.03, x1 - 0.03, fz0 + 0.02, fz1 - 0.02, -0.02, sc.mat(e["medal"] if small else e["band"]), m, (1 if small else max(1, round((x1 - x0) / 1.4 * 2) / 2), 1))
            pearls += frame_all(sc, e, x0 + 0.035, x1 - 0.035, fz0 + 0.025, fz1 - 0.025, -0.014, m, 0.035)
    beads(sc, gold, pearls, 0.0062, 0.018)
    # cornice all round: ovolo, leaves, beads and a painted coving
    (rx0, rx1), (ry0, ry1), top = e["x"], e["y"], e["ceiling"]
    path = [V((x, y, 0)) for x, y in ((rx0, ry0), (rx1, ry0), (rx1, ry1), (rx0, ry1), (rx0, ry0))]
    z = fz1
    runs = []
    for a, b in zip(path, path[1:]):  # mitred: each side is a wall frame with the profile cut at 45 degrees
        d = (b - a)
        L, yaw = d.length, math.atan2(d.y, d.x)
        m = MOVE(b) @ turn(yaw + PI)
        prof = [(0.0, z - 0.01), (0.03, z), (0.045, z + 0.02), (0.05, z + 0.03), (0.075, z + 0.045), (0.085, z + 0.065), (0.09, z + 0.07), (0.12, z + 0.1), (0.135, z + 0.105), (0.135, z + 0.12)]
        vs = [(o if s == 0 else L - o, -o, zz) for o, zz in prof for s in (0, 1)]
        T.add_mesh("Cornice", vs, [(2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2) for i in range(len(prof) - 1)], gold, COL, False, m)
        cove = T.add_mesh("Coving", [(0.135, -0.135, z + 0.12), (L - 0.135, -0.135, z + 0.12), (L - 0.3, -0.3, top - 0.03), (0.3, -0.3, top - 0.03)], [(0, 1, 2, 3)], sc.mat(e["coving"]), COL, False, m)
        cove.data.uv_layers.new(name="UVMap").data.foreach_set("uv", [0, 0, L / 1.2, 0, L / 1.2, 1, 0, 1])
        T.add_mesh("CorniceTop", [(0.29, -0.29, top - 0.045), (L - 0.29, -0.29, top - 0.045), (L - 0.36, -0.36, top - 0.045), (0.36, -0.36, top - 0.045), (L - 0.38, -0.38, top), (0.38, -0.38, top), (0.27, -0.27, top - 0.02), (L - 0.27, -0.27, top - 0.02)], [(0, 1, 2, 3), (3, 2, 4, 5), (6, 7, 1, 0)], gold, COL, False, m)
        n = int(L / 0.075)
        copies(sc, ("CorniceLeaf",), lambda: leaves("CorniceLeaf", [(MOVE((0, 0, 0)), 0.07, 0.085, 0.03)], gold), [m @ MOVE((L * (i + 0.5) / n, -0.055, z + 0.02)) for i in range(n)], COL)
        n = int(L / 0.05)
        copies(sc, ("Dentil",), lambda: shape("Dentil", [[V((x, y, zz)) for x, y, zz in f] for f in box_faces(-0.014, 0.014, -0.03, 0.01, -0.018, 0.018)], gold, COL), [m @ MOVE((L * (i + 0.5) / n, -0.125, z + 0.085)) for i in range(n)], COL)
        runs.append((m @ V((0.33, -0.33, top - 0.05)), m @ V((L - 0.33, -0.33, top - 0.05))))
    beads(sc, gold, runs, 0.011, 0.03)


def box_faces(x0, x1, y0, y1, z0, z1):
    p = [(x, y, z) for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)]
    return [[p[i] for i in f] for f in ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))]


def window(sc, e, m, x0, x1, sill, head):
    """Tall shop window: dark frame, brass bar, frosted lower pane with an etched edge."""
    frame, brass = sc.mat(e["frame"]), sc.mat(e["brass"])
    blocks("WindowApron", [(x0, x1, -0.02, 0.12, 0, sill - 0.04)], sc.mat(e["dado"]), m, COL, 0.004)
    blocks("WindowSill", [(x0, x1, -0.07, 0.12, sill - 0.04, sill)], sc.mat(e["gold"]), m, COL, 0.01)
    mid = (x0 + x1) / 2
    split = [(mid - 0.02, mid + 0.02, 0.03, 0.08, sill, head)] if x1 - x0 > 1.3 else []
    blocks("WindowFrame", [(x0, x0 + 0.06, 0.0, 0.1, sill, head), (x1 - 0.06, x1, 0.0, 0.1, sill, head), (x0, x1, 0.0, 0.1, head - 0.07, head), (x0, x1, 0.0, 0.1, sill, sill + 0.05), (x0, x1, 0.02, 0.08, 1.98, 2.02), *split], frame, m, COL, 0.006)
    T.cylinder("WindowBar", m @ V((x0 + 0.05, 0.0, 1.56)), m @ V((x1 - 0.05, 0.0, 1.56)), 0.012, brass, COL, n=16)
    pane = lambda name, z0, z1, mat: T.add_mesh(name, [(x0 + 0.05, 0.05, z0), (x1 - 0.05, 0.05, z0), (x1 - 0.05, 0.05, z1), (x0 + 0.05, 0.05, z1)], [(0, 1, 2, 3)], mat, "Glass", False, m)
    # etched panes: frosted glass with a clear line running round inside the edge
    edges = [x0 + 0.06, mid - 0.02, mid + 0.02, x1 - 0.06] if split else [x0 + 0.06, x1 - 0.06]
    for a, b in zip(edges[::2], edges[1::2]):
        z0, z1, g, k = sill + 0.05, 1.55, 0.07, 0.085
        rects = [(a, b, z0, z0 + g), (a, b, z1 - g, z1), (a, a + g, z0 + g, z1 - g), (b - g, b, z0 + g, z1 - g), (a + k, b - k, z0 + k, z1 - k)]
        shape("FrostedPane", [[m @ V(p) for p in ((p0, 0.05, q0), (p1, 0.05, q0), (p1, 0.05, q1), (p0, 0.05, q1))] for p0, p1, q0, q1 in rects], sc.mat(e["frosted"]), "Glass")
    line = pane("EtchedLine", sill + 0.04, 1.56, sc.mat(e["pane"]))
    line["see_through"] = True
    line.data.transform(MOVE((0, 0.008, 0)))  # just behind the frosted sheets
    pane("ClearPane", 1.56, head - 0.05, sc.mat(e["pane"]))["see_through"] = True


@part
def painted_ceiling(sc, e):
    """Ceiling with the painted disc, a six-sided moulding, a rope circle and mirrors in the corners."""
    (x0, x1), (y0, y1), z, (cx, cy), s = e["x"], e["y"], e["height"], e["center"], e["size"] / 2
    gold, plain = sc.mat(e["gold"]), sc.mat(e["ground"])
    flat = lambda name, a, b, c, d, zz, mat, turns: T.add_mesh(name, [(a, c, zz), (a, d, zz), (b, d, zz), (b, c, zz)], [(0, 1, 2, 3)], mat, COL).data.uv_layers.new(name="UVMap").data.foreach_set("uv", [0, 0, 0, turns[1], *turns, turns[0], 0])
    for a, b, c, d in ((x0, cx - s, y0, y1), (cx + s, x1, y0, y1), (cx - s, cx + s, y0, cy - s), (cx - s, cx + s, cy + s, y1)):
        if b - a > 0.01 and d - c > 0.01:
            flat("CeilingField", a, b, c, d, z, plain, (max(1, round((b - a) / 1.2)), max(1, round((d - c) / 0.3))))
    T.add_mesh("CeilingBacking", [(x0 - 0.2, y0 - 0.2, z + 0.05), (x0 - 0.2, y1 + 0.2, z + 0.05), (x1 + 0.2, y1 + 0.2, z + 0.05), (x1 + 0.2, y0 - 0.2, z + 0.05)], [(0, 1, 2, 3)], sc.dark, COL)
    flat("CeilingPainting", cx - s, cx + s, cy - s, cy + s, z - 0.001, sc.mat(e["picture"]), (1, 1))
    k = e["size"] / 4.2
    ring = lambda r, n, a=0.0: [V((cx + r * math.cos(TAU * i / n + a), cy + r * math.sin(TAU * i / n + a), 0)) for i in range(n + 1)]
    prof = lambda w, d: [(-w, z), (-w, z - d * 0.5), (-w * 0.6, z - d * 0.6), (-w * 0.4, z - d), (w * 0.3, z - d), (w * 0.5, z - d * 0.55), (w, z - d * 0.4), (w, z)]
    for r, n, w, d in ((0.945 * k, 6, 0.055, 0.07), (2.085 * k, 120, 0.028, 0.04)):
        path = ring(r, n)
        nrm = [V((p.x - cx, p.y - cy, 0)) / r for p in path]
        sweep("CeilingMoulding", path, nrm, prof(w, d), gold, COL, n > 6)
    hexa = ring(0.91 * k, 6)
    beads(sc, gold, [((*a.xy, z - 0.055), (*b.xy, z - 0.055)) for a, b in zip(hexa, hexa[1:])], 0.013, 0.036)
    rope = ring(2.085 * k, 220)
    beads(sc, gold, [((*a.xy, z - 0.042), (*b.xy, z - 0.042)) for a, b in zip(rope, rope[1:])], 0.013, 0.08)
    c, border = 0.95 * k, []
    for sx in (-1, 1):  # triangular mirrors between the disc and the corners
        for sy in (-1, 1):
            t = [V((cx + sx * s, cy + sy * s, z - 0.012)), V((cx + sx * (s - c), cy + sy * s, z - 0.012)), V((cx + sx * s, cy + sy * (s - c), z - 0.012))]
            shape("CornerMirror", [t], sc.mat(e["mirror"]), COL)
            for a, b in zip(t, t[1:] + t[:1]):
                T.curve("CornerFrame", [a, b], 0.028, gold, COL, resolution=3)
                border.append((a - V((0, 0, 0.03)), b - V((0, 0, 0.03))))
    beads(sc, gold, border, 0.01, 0.03)


@part
def patterned_carpet(sc, e):
    (x0, x1), (y0, y1), t = e["x"], e["y"], e["tile"]
    ob = T.add_mesh("Carpet", [(x0, y0, 0), (x1, y0, 0), (x1, y1, 0), (x0, y1, 0)], [(0, 1, 2, 3)], sc.mat(e["material"]), COL)
    ob.data.uv_layers.new(name="UVMap").data.foreach_set("uv", [x0 / t, y0 / t, x1 / t, y0 / t, x1 / t, y1 / t, x0 / t, y1 / t])


# ---------------------------------------------------------------- lights
def chain(a, b, r, mat):
    """Links between two points, alternately turned."""
    a, b = V(a), V(b)
    n = max(2, round((b - a).length / 0.042))
    q = (b - a).to_track_quat("Z", "Y").to_matrix().to_4x4()
    vs, fs = [], []
    for i in range(n):
        m = MOVE(a.lerp(b, (i + 0.5) / n)) @ q @ turn(PI / 2 * (i % 2))
        k0, ln = len(vs), (b - a).length / n
        for j in range(12):
            t = TAU * j / 12
            c, o = V((0.011 * math.cos(t), 0, ln * 0.62 * math.sin(t))), V((math.cos(t), 0, math.sin(t)))
            vs += [m @ (c + o * r * math.cos(TAU * u / 5) + V((0, r * math.sin(TAU * u / 5), 0))) for u in range(5)]
        fs += [(k0 + 5 * j + u, k0 + 5 * j + (u + 1) % 5, k0 + 5 * ((j + 1) % 12) + (u + 1) % 5, k0 + 5 * ((j + 1) % 12) + u) for j in range(12) for u in range(5)]
    return T.add_mesh("Chain", vs, fs, mat, COL, True)


def shaded_candle(sc, e, at):
    """Drip pan, candle tube, glowing bulb and small tapered shade, standing on `at`."""
    m, brass = MOVE(at), sc.mat(e["brass"])
    lathe("DripPan", [(0.004, -0.016), (0.012, -0.012), (0.03, 0.0), (0.036, 0.007), (0.033, 0.008), (0.012, 0.004), (0.012, 0.018), (0.0, 0.018)], brass, m, COL, 28)
    lathe("CandleTube", [(0.0105, 0.012), (0.0105, 0.075), (0, 0.076)], sc.mat(e["wax"]), m, COL, 16)
    lathe("Bulb", [(0, 0.076), (0.009, 0.085), (0.012, 0.1), (0.006, 0.12), (0, 0.13)], sc.mat(e["bulb"]), m, "Lights", 16)
    lathe("Shade", [(0.05, 0.058), (0.036, 0.142), (0.0352, 0.142), (0.0492, 0.058)], sc.mat(e["shade"]), m, COL, 40)
    for z, r in ((0.058, 0.0503), (0.142, 0.0363)):
        lathe("ShadeTrim", [(r + 0.0008, z - 0.002), (r + 0.0008, z + 0.002), (r - 0.0008, z + 0.002)], brass, m, COL, 40)


def candle_light(e, at, power, r=0.035):
    d = bpy.data.lights.new("CandleLight", "POINT")
    d.energy, d.color, d.shadow_soft_size = power, e["color"], r
    o = bpy.data.objects.new("CandleLight", d)
    o.location, o.visible_camera, o.visible_glossy = at, False, False
    T.collection("Lights").objects.link(o)


@part
def alabaster_chandelier(sc, e):
    """Brass ring on chains with an alabaster bowl and shaded candles; `at` lists (x, y, ceiling, drop, radius, arms)."""
    brass, bowl = sc.mat(e["brass"]), sc.mat(e["bowl"])
    for x, y, top, drop, r, arms in e["at"]:
        def build(r=r, drop=drop, arms=arms):
            z, s = -drop, r / 0.46  # z = underside of the bowl
            b = 0.19 * s if r > 0.3 else 0.095
            lathe("AlabasterBowl", [(b * math.sin(PI / 2 * i / 14), z + b * 0.5 * (1 - math.cos(PI / 2 * i / 14))) for i in range(15)] + [(b * 0.97, z + b * 0.5), (0, z + b * 0.4)], bowl, Matrix(), "Lights", 56)
            lathe("BowlRim", [(b * 0.98, z + b * 0.47), (b * 1.05, z + b * 0.48), (b * 1.07, z + b * 0.56), (b * 1.02, z + b * 0.62), (b * 0.97, z + b * 0.6)], brass, Matrix(), COL, 56)
            hoop, hz = b * 1.45, z + b * 0.5 + 0.1 * (0.6 + 0.4 * s)
            for dz in (0.0, 0.035):
                lathe("Hoop", [(hoop + 0.006 * math.cos(TAU * i / 8), hz + dz + 0.006 * math.sin(TAU * i / 8)) for i in range(9)], brass, Matrix(), COL, 64)
            for i in range(arms):
                a = TAU * (i + 0.5) / arms
                m = turn(a)
                pts = [(b * 1.0, z + b * 0.55), (b * 1.3, z + b * 0.2 - 0.01), (r * 0.72, z + 0.02), (r * 0.93, z + 0.06), (r, z + 0.13), (r, z + 0.175)]
                tubes("ChandelierArm", [([(p.x, p.y) for p in catmull(pts)], 0.0065)], brass, m, 8)
                tubes("ArmScroll", [(spiral(b * 1.33, hz - 0.045, 0.04, 1.2, -1.4), 0.0045), (spiral(r * 0.72, z + 0.06, 0.026, -1.6, 1.3), 0.0035)], brass, m, 6)
                shaded_candle(sc, e, m @ V((r, 0, z + 0.19)))
            n = arms if r > 0.3 else 4
            crown = -0.24 if drop > 0.7 else -0.2
            for i in range(n):
                a = TAU * i / n
                chain((hoop * math.cos(a), hoop * math.sin(a), hz + 0.035), (0.035 * math.cos(a), 0.035 * math.sin(a), crown), 0.0026, brass)
            for i in range(4):
                a = TAU * (i + 0.5) / 4
                chain((b * math.cos(a), b * math.sin(a), z + b * 0.6), (0.012 * math.cos(a), 0.012 * math.sin(a), crown), 0.0022, brass)
            lathe("CeilingRose", [(0, -0.002), (0.055, -0.004), (0.06, -0.016), (0.045, -0.03), (0.02, -0.045), (0.018, -0.07), (0.028, -0.085), (0.034, -0.11), (0.022, -0.135), (0.011, -0.15), (0.011, crown + 0.05), (0.03, crown + 0.03), (0.042, crown + 0.01), (0.036, crown - 0.012), (0, crown - 0.02)], brass, Matrix(), COL, 32)
        lamp = sc.once(("chandelier", drop, r, arms), lambda: group(build))
        lamp.put(MOVE((x, y, top)), COL)
        for i in range(arms):
            a = TAU * (i + 0.5) / arms
            candle_light(e, (x + r * math.cos(a), y + r * math.sin(a), top - drop + 0.31), e["power"])
        candle_light(e, (x, y, top - drop - 0.09), e["power"] * (2.6 if r > 0.3 else 1.2), 0.1)


def catmull(pts, n=8):
    p = [V((*q, 0)) for q in pts]
    p = [2 * p[0] - p[1], *p, 2 * p[-1] - p[-2]]
    out = []
    for a, b, c, d in zip(p, p[1:], p[2:], p[3:]):
        out += [0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t**3) for t in (i / n for i in range(n))]
    return [*out, p[-2]]


@part
def mirror_sconces(sc, e):
    """Gilt arrow hung on a mirror with three shaded candles; `at` lists (x, y, yaw), the room lying towards local -y."""
    brass = sc.mat(e["brass"])

    def build():
        T.cylinder("ArrowShaft", V((0, -0.04, 1.62)), V((0, -0.04, e["top"])), 0.017, brass, COL, n=16)
        lathe("ArrowTip", [(0, 1.5), (0.02, 1.55), (0.008, 1.56), (0.02, 1.6), (0.03, 1.64), (0.018, 1.67)], brass, MOVE((0, -0.04, 0)), COL, 20)
        leaves("ArrowLeaf", [(MOVE((0, -0.045, z)) @ turn(a), 0.05, 0.14, 0.02) for z in (1.72, 2.1, e["top"] - 0.25) for a in (-1.2, 0, 1.2)], brass)
        shape("ArrowRosette", [[p + V((0, -0.06, 1.98)) for p in f] for f in rosette(0.045)], brass, COL)
        for i, a in enumerate((-1.15, 0.0, 1.15)):
            m = MOVE((0, -0.04, 1.62)) @ turn(a - PI / 2)
            tubes("SconceArm", [([(p.x, p.y) for p in catmull([(0, 0.02), (0.05, -0.05), (0.11, -0.055), (0.15, -0.01), (0.15, 0.03)])], 0.0065), (spiral(0.075, -0.015, 0.026, 0, 1.4), 0.004)], brass, m, 8)
            shaded_candle(sc, e, m @ V((0.15, 0, 0.045)))
    lamp = group(build)
    for x, y, yaw in e["at"]:
        m = MOVE((x, y, 0)) @ turn(yaw)
        lamp.put(m, COL)
        for a in (-1.15, 0.0, 1.15):
            candle_light(e, m @ MOVE((0, -0.04, 1.62)) @ turn(a - PI / 2) @ V((0.15, 0, 0.17)), e["power"])


# ---------------------------------------------------------------- velvet
def tufted(name, w, h, bulge, nx, nz, mat, m, edge=0.05):
    """Padded back facing local -y with deep buttons in a diamond grid."""
    cx, cz = 14 * nx, 14 * nz
    dot = [((i + 0.5 * (j % 2) + 0.5) / nx, (j + 0.5) / nz) for j in range(nz) for i in range(nx - j % 2)]

    def puff(u, v):
        x, z = u * w, v * h
        side = min(x, w - x, z, h - z)
        y = bulge * (1 - max(0.0, 1 - side / edge) ** 2.2) if side < edge else bulge
        for a, b in dot:
            dx, dz = (u - a) * nx, (v - b) * nz
            q = dx * dx + dz * dz
            y -= bulge * 0.62 * math.exp(-q * 26)
            for s in (-1, 1):  # folds run diagonally from button to button
                along, across = (dx * 2 + s * dz) / 2, (dx * 2 - s * dz) / 2
                if abs(along) < 0.55:
                    y -= bulge * 0.2 * math.exp(-(across * across) * 160) * max(0.0, 1 - (abs(along) / 0.55) ** 2)
        return y
    vs = [(w * (i / cx - 0.5), -puff(i / cx, j / cz), h * j / cz) for j in range(cz + 1) for i in range(cx + 1)]
    ob = T.add_mesh(name, vs, [(j * (cx + 1) + i, j * (cx + 1) + i + 1, (j + 1) * (cx + 1) + i + 1, (j + 1) * (cx + 1) + i) for j in range(cz) for i in range(cx)], mat, COL, True, m)
    for a, b in dot:
        lathe("Button", [(0, 0.006), (0.007, 0.004), (0.01, 0)], mat, m @ MOVE((w * (a - 0.5), -bulge * 0.4, h * b)) @ turn(PI / 2, "X"), COL, 14)
    return ob


def cushion(name, x0, x1, y0, y1, z0, z1, mat, m, r=0.045, crown=0.02):
    """Rounded upholstery block, slightly domed."""
    n, k, vs = 20, 14, []
    prof = [(-r * (1 - math.sin(PI / 2 * i / 5)), z0 + r * (1 - math.cos(PI / 2 * i / 5))) for i in range(6)]
    prof = [(-r, z0)] + [(-r + r * math.sin(PI / 2 * i / 6), z0 + r - r * math.cos(PI / 2 * i / 6)) for i in range(1, 7)] + [(-r + r * math.cos(PI / 2 * i / 6), z1 - r + r * math.sin(PI / 2 * i / 6)) for i in range(7)]
    ring = []
    cx, cy, hx, hy = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2
    for i in range(4 * k):
        side, t = divmod(i, k)
        t = 2 * t / k - 1
        x, y = [(t, -1), (1, t), (-t, 1), (-1, -t)][side]
        ring.append((x, y))
    c = 0.035
    corner = lambda x, y, o: (cx + max(-hx - o + c, min(hx + o - c, x * (hx + o))) + c * _unit(x, y, hx + o, hy + o, c)[0], cy + max(-hy - o + c, min(hy + o - c, y * (hy + o))) + c * _unit(x, y, hx + o, hy + o, c)[1])
    for o, z in prof:
        vs += [(*corner(x, y, o), z) for x, y in ring]
    m0, rows = len(ring), len(prof)
    for q in (0.92, 0.75, 0.5, 0.25):
        vs += [(cx + (a[0] - cx) * q, cy + (a[1] - cy) * q, z1 + crown * (1 - q * q) ** 0.7) for a in vs[m0 * (rows - 1): m0 * rows]]
    vs.append((cx, cy, z1 + crown))
    rows += 4
    fs = [(j * m0 + i, j * m0 + (i + 1) % m0, (j + 1) * m0 + (i + 1) % m0, (j + 1) * m0 + i) for j in range(rows - 1) for i in range(m0)]
    fs += [((rows - 1) * m0 + i, (rows - 1) * m0 + (i + 1) % m0, rows * m0) for i in range(m0)]
    return T.add_mesh(name, vs, fs, mat, COL, True, m)


def _unit(x, y, hx, hy, c):
    """Outward direction at a point of the rounded rectangle."""
    dx, dy = max(0.0, abs(x * hx) - (hx - c)), max(0.0, abs(y * hy) - (hy - c))
    q = math.hypot(dx, dy) or 1.0
    return math.copysign(dx / q, x), math.copysign(dy / q, y)


@part
def velvet_banquette(sc, e):
    """Bench with a buttoned back; `at` lists (x, y, yaw, length): the middle of the back's foot, sitters facing local -y."""
    velvet, wood, gold = sc.mat(e["velvet"]), sc.mat(e["wood"]), sc.mat(e["gold"])
    for x, y, yaw, w in e["at"]:
        m = MOVE((x, y, 0)) @ turn(yaw)
        blocks("BenchBase", [(-w / 2, w / 2, -0.5, 0.0, 0.0, 0.27)], wood, m, COL, 0.006)
        blocks("BenchLine", [(-w / 2 + 0.04, w / 2 - 0.04, -0.504, -0.498, 0.215, 0.223)], gold, m, COL)
        n = max(1, round(w / 1.25))
        for i in range(n):
            cushion("SeatCushion", -w / 2 + w * i / n + 0.004, -w / 2 + w * (i + 1) / n - 0.004, -0.53, -0.05, 0.27, 0.46, velvet, m, 0.05, 0.025)
        lean = m @ MOVE((0, -0.05, 0.44)) @ turn(-0.1, "X")
        tufted("BuffedBack", w, 0.48, 0.075, max(2, round(w / 0.24)), 3, velvet, lean)
        cushion("BackRoll", -w / 2, w / 2, -0.055, 0.1, 0.0, 0.52, velvet, m @ MOVE((0, 0.0, 0.42)) @ turn(-0.06, "X"), 0.03, 0.01)


@part
def lacquer_chairs(sc, e):
    """Black Directoire chairs with gilt lines and red velvet; `at` lists (x, y, yaw), sitters facing local -y."""
    black, gold, velvet = sc.mat(e["lacquer"]), sc.mat(e["gold"]), sc.mat(e["velvet"])

    def build():
        s, z = 0.225, 0.43
        blocks("ChairRail", [(-s, s, -s, -s + 0.028, z - 0.075, z), (-s, s, s - 0.028, s, z - 0.075, z), (-s, -s + 0.028, -s, s, z - 0.075, z), (s - 0.028, s, -s, s, z - 0.075, z)], black, Matrix(), COL, 0.004)
        blocks("ChairGilt", [(-s + 0.03, s - 0.03, -s - 0.0015, -s, zz, zz + 0.004) for zz in (z - 0.066, z - 0.014)], gold, Matrix(), COL)
        cushion("ChairSeat", -s + 0.004, s - 0.004, -s + 0.002, s - 0.01, z - 0.005, z + 0.065, velvet, Matrix(), 0.03, 0.025)
        rake = lambda q: s - 0.015 + 0.24 * max(0, q - z) ** 1.5 + 0.1 * max(0, z - q) ** 1.3 * 2
        for sx in (-1, 1):
            pts = [V((sx * (s - 0.016), rake(1.0 * i / 14), 1.0 * i / 14)) for i in range(15)]
            vs = [(p.x + a * 0.015, p.y + b * 0.017, p.z) for p in pts for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            T.add_mesh("ChairStile", vs, [(4 * i + j, 4 * i + (j + 1) % 4, 4 * i + 4 + (j + 1) % 4, 4 * i + 4 + j) for i in range(14) for j in range(4)] + [(0, 3, 2, 1), (56, 57, 58, 59)], black, COL)
            T.curve("StileGilt", [p + V((0, -0.0175, 0)) for p in pts[6:]], 0.0018, gold, COL, resolution=1)
            lathe("ChairLeg", [(0.011, 0), (0.013, 0.02), (0.012, 0.03), (0.02, z - 0.1), (0.024, z - 0.09), (0.024, z - 0.075)], black, MOVE((sx * (s - 0.02), -s + 0.02, 0)), COL, 24)
            lathe("LegGilt", [(0.0215, z - 0.115), (0.023, z - 0.11), (0.0215, z - 0.105)], gold, MOVE((sx * (s - 0.02), -s + 0.02, 0)), COL, 24)
        tilt = lambda z0: MOVE((0, rake(z0), z0)) @ turn(-math.atan(0.36 * (z0 - z) ** 0.5), "X")
        top = tilt(0.87)
        blocks("CrestRail", [(-s - 0.004, s + 0.004, -0.016, 0.014, 0, 0.13)], black, top, COL, 0.005)
        for side in (-0.0175, 0.0155):  # gilt border and lozenge on both sides
            lines = [(-s + 0.02, s - 0.02, zz, zz + 0.0035) for zz in (0.016, 0.11)] + [(x, x + 0.0035, 0.016, 0.1135) for x in (-s + 0.02, s - 0.0235)]
            blocks("CrestGilt", [(a, b, side - 0.0008, side + 0.0008, c, d) for a, b, c, d in lines], gold, top, COL)
            for a, b, k in ((0.13, 0.042, 0.0022), (0.06, 0.022, 0.0016)):
                p = [V((-a, side, 0.065)), V((0, side, 0.065 - b)), V((a, side, 0.065)), V((0, side, 0.065 + b)), V((-a, side, 0.065))]
                T.curve("CrestLozenge", [top @ q for q in p], k, gold, COL, resolution=1)
        cushion("ChairBack", -s + 0.034, s - 0.034, -0.035, 0.02, 0.0, 0.335, velvet, tilt(0.52), 0.016, 0.0)
        blocks("LowRail", [(-s + 0.03, s - 0.03, -0.012, 0.012, 0, 0.03)], black, tilt(0.485), COL, 0.003)
    chair = group(build)
    for x, y, a in e["at"]:
        chair.put(place((x, y), a, 0), COL)


# ---------------------------------------------------------------- tables
def drape(w, d, h, hang, seed):
    """Tablecloth settled by a short cloth simulation in a scene of its own; returns its points and faces, table centred on the origin."""
    main = bpy.context.window.scene if bpy.context.window else bpy.context.scene
    sim = bpy.data.scenes.new("ClothSim")
    step = 0.022
    nx, ny = round((w + 2 * hang) / step), round((d + 2 * hang) / step)
    rng = random.Random(seed)
    a = rng.uniform(-0.03, 0.03)
    vs = []
    for j in range(ny + 1):
        for i in range(nx + 1):
            x, y = (i / nx - 0.5) * (w + 2 * hang), (j / ny - 0.5) * (d + 2 * hang)
            vs.append((x * math.cos(a) - y * math.sin(a), x * math.sin(a) + y * math.cos(a), h + 0.012 + 0.002 * rng.random()))
    fs = [(j * (nx + 1) + i, j * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i) for j in range(ny) for i in range(nx)]
    me = bpy.data.meshes.new("ClothSim")
    me.from_pydata(vs, [], fs)
    cloth = bpy.data.objects.new("ClothSim", me)
    q = [(x, y, z) for x in (-w / 2, w / 2) for y in (-d / 2, d / 2) for z in (h - 0.35, h)]
    slab = bpy.data.meshes.new("ClothTable")
    slab.from_pydata(q, [], [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)])
    solid = bpy.data.objects.new("ClothTable", slab)
    for o in (solid, cloth):
        sim.collection.objects.link(o)
    b = solid.modifiers.new("Bevel", "BEVEL")
    b.width, b.segments = 0.012, 3
    solid.modifiers.new("Collision", "COLLISION")
    solid.collision.thickness_outer, solid.collision.cloth_friction = 0.004, 25
    c = cloth.modifiers.new("Cloth", "CLOTH")
    s = c.settings
    s.quality, s.mass, s.air_damping = 7, 0.35, 2.0
    s.tension_stiffness = s.compression_stiffness = 25
    s.shear_stiffness, s.bending_stiffness = 8, 0.08
    s.shrink_min = -0.012  # a little too much cloth, so that it ripples
    c.collision_settings.collision_quality, c.collision_settings.distance_min = 3, 0.004
    c.point_cache.frame_start, c.point_cache.frame_end = 1, 44
    sim.frame_start, sim.frame_end = 1, 44
    layer = sim.view_layers[0]
    for f in range(1, 45):
        sim.frame_set(f)
    deps = layer.depsgraph
    deps.update()
    ev = cloth.evaluated_get(deps)
    out = [tuple(v.co) for v in ev.data.vertices]
    bpy.data.scenes.remove(sim)
    for o in (cloth, solid):
        bpy.data.objects.remove(o)
    return out, fs


def wine_glass(sc, e, r, bowl, stem):
    """Thin-walled glass: foot, stem and tulip bowl."""
    z = stem
    outer = [(0, 0.0), (0.033, 0.0), (0.034, 0.0015), (0.015, 0.004), (0.005, 0.009), (0.0036, 0.02), (0.0034, z - 0.012), (0.006, z - 0.002)]
    cup = [(r * math.sin(PI * 0.62 * i / 14) ** 0.8 * (1 if i < 10 else 1 - 0.035 * (i - 9)), z + bowl * (i / 14) ** 1.25) for i in range(1, 15)]
    # rings close to the lip keep its rounding from bending the light in the rest of the bowl
    (q, zz), (p, y) = cup[-1], cup[-2]
    down = lambda t: (q + (p - q) * t, zz + (y - zz) * t)
    cup[-1:] = [down(0.05), down(0.015), (q, zz)]
    inner = [(max(0, q - 0.0006), zz + 0.0009 * (zz < z + bowl * 0.85)) for q, zz in cup[::-1]]
    return lathe("WineGlass", outer + cup + inner + [(0, z + 0.003)], sc.mat(e["glass"]), Matrix(), "Glass", 40)


def cutlery(kind, mat):
    """Fork, knife or spoon lying along local y, handle towards -y."""
    half = {"fork": [(0.0095, -0.1), (0.0085, -0.07), (0.004, -0.03), (0.0032, 0.03), (0.006, 0.045), (0.0118, 0.055), (0.0125, 0.07), (0.0115, 0.1)],
            "knife": [(0.009, -0.115), (0.0085, -0.08), (0.006, -0.02), (0.006, 0.0), (0.0095, 0.01), (0.0098, 0.07), (0.006, 0.1), (0.0015, 0.115)],
            "spoon": [(0.0095, -0.1), (0.0085, -0.07), (0.004, -0.03), (0.0032, 0.03), (0.008, 0.043), (0.018, 0.06), (0.02, 0.075), (0.016, 0.092), (0.004, 0.1)]}[kind]
    rise = lambda y: 0.003 + (0.012 * math.exp(-(((y - 0.035) / 0.03) ** 2)) if kind != "knife" else 0.0)
    vs, fs = [], []
    for w, y in half:
        for u in (-1, -0.5, 0, 0.5, 1):
            bowl = -0.006 * (1 - u * u) if kind == "spoon" and y > 0.045 else 0.0012 * (1 - u * u)
            vs.append((u * w, y, rise(y) + bowl))
    fs = [(5 * i + j, 5 * i + j + 1, 5 * i + 6 + j, 5 * i + 5 + j) for i in range(len(half) - 1) for j in range(4)]
    if kind == "fork":  # four tines
        fs = [f for f in fs if f[0] // 5 < len(half) - 2]
        for t in range(4):
            k, x = len(vs), -0.0105 + 0.007 * t
            for y in (0.068, 0.085, 0.104):
                q = 0.0019 if y < 0.1 else 0.0008
                vs += [(x - q, y, rise(y) + 0.0012), (x + q, y, rise(y) + 0.0012)]
            fs += [(k, k + 1, k + 3, k + 2), (k + 2, k + 3, k + 5, k + 4)]
    ob = T.add_mesh("Cutlery_" + kind, vs, fs, mat, COL, True)
    s = ob.modifiers.new("Thick", "SOLIDIFY")
    s.thickness, s.offset = 0.0016, 1
    return ob


def setting(sc, e, wine=False):
    """One cover: plate with a gilt rim, folded napkin, bread plate, cutlery and three glasses. The guest sits towards local -y."""
    china, rim, silver, linen = sc.mat(e["china"]), sc.mat(e["rim"]), sc.mat(e["silver"]), sc.mat(e["napkin"])

    def plate(r, x, y):
        m = MOVE((x, y, 0.002))
        lathe("Plate", [(0, 0.0), (r * 0.55, 0.0), (r * 0.6, 0.003), (r * 0.98, 0.017), (r, 0.019), (r * 0.98, 0.0205), (r * 0.7, 0.0085), (r * 0.6, 0.0055), (0, 0.005)], china, m, COL, 64)
        for q, z, w in ((0.955, 0.0202, 0.018), (0.8, 0.0133, 0.008)):
            lathe("PlateRim", [(r * (q - w), z - w * r * 0.24), (r * q, z), (r * (q + w * 0.6), z + w * r * 0.14)], rim, m, COL, 64)
    plate(0.15, 0, 0)
    plate(0.08, -0.27, 0.07)
    for i, (w, d) in enumerate(((0.19, 0.125), (0.186, 0.12), (0.18, 0.117))):
        cushion("Napkin", -w / 2, w / 2, -d / 2, d / 2, 0.012 + 0.0055 * i, 0.017 + 0.0055 * i, linen, turn(0.05), 0.0024, 0.0008)
    for kind, x in (("fork", -0.185), ("fork", -0.21), ("knife", 0.18), ("spoon", 0.21)):
        ob = cutlery(kind, silver)
        ob.matrix_world = MOVE((x, -0.01, 0.001)) @ turn(PI if kind == "x" else 0)
    knife = cutlery("knife", silver)
    knife.matrix_world = MOVE((-0.25, 0.07, 0.021)) @ Matrix.Scale(0.75, 4)
    for x, y, r, bowl, stem in ((0.11, 0.215, 0.044, 0.105, 0.095), (0.19, 0.18, 0.038, 0.09, 0.09), (0.04, 0.26, 0.034, 0.085, 0.085)):
        g = wine_glass(sc, e, r, bowl, stem)
        g.matrix_world = MOVE((x, y, 0.001))
        if wine and r > 0.04:  # a third full, just inside the glass
            side = [(r * 0.965 * math.sin(PI * 0.62 * i / 14) ** 0.8, stem + 0.0015 + bowl * (i / 14) ** 1.25) for i in range(1, 8)]
            lathe("RedWine", [(0, stem + 0.0015), *side, (0, side[-1][1])], sc.mat(e["wine"]), MOVE((x, y, 0.001)), COL, 40)


@part
def laid_tables(sc, e):
    """Tables with settled cloths; `at` lists (x, y, yaw, width, depth, covers) with covers a string of sides: s, n, e, w; `h` adds a card, `c` a candle."""
    cloth, h, col = sc.mat(e["cloth"]), e["height"], COL
    cover = sc.once("cover", lambda: group(lambda: setting(sc, e)))
    for x, y, yaw, w, d, covers in e["at"]:
        def fold(w=w, d=d):
            vs, fs = drape(w, d, h, e["hang"], round(w * 100) + round(d * 1000))
            ob = T.add_mesh("Tablecloth", vs, fs, cloth, COL, True)
            t = ob.modifiers.new("Smooth", "SUBSURF")
            t.levels = t.render_levels = 1
            return ob
        m = place((x, y), yaw, 0)
        key = ("Tablecloth", w, d)
        if key not in sc.cache:
            ob = fold()
            sc.cache[key] = ob.data
            bpy.data.objects.remove(ob)
        o = bpy.data.objects.new("Tablecloth", sc.cache[key])
        o.matrix_world = m @ turn(PI * sc.rng.randrange(2))
        T.collection(col).objects.link(o)
        t = o.modifiers.new("Smooth", "SUBSURF")
        t.levels = t.render_levels = 1
        lathe("TableFoot", [(0, 0), (0.24, 0), (0.24, 0.015), (0.05, 0.04), (0.035, 0.1), (0.035, h - 0.03)], sc.mat(e["iron"]), m, COL, 32)
        top = h + 0.006
        for c in covers:
            if c in "snew":
                a = {"s": 0, "e": PI / 2, "n": PI, "w": -PI / 2}[c]
                reach = (d if c in "sn" else w) / 2 - 0.19
                (sc.once("cover_wine", lambda: group(lambda: setting(sc, e, True))) if "r" in covers else cover).put(m @ turn(a + sc.rng.gauss(0, 0.015)) @ MOVE((0, -reach, top)), COL)
        if "h" in covers:  # menu card in a silver foot
            a = m @ MOVE((0.0, 0.0, top)) @ turn(sc.rng.uniform(-0.3, 0.3))
            blocks("MenuCard", [(-0.05, 0.05, -0.001, 0.001, 0.008, 0.155)], sc.mat(e["paper"]), a, COL)
            blocks("MenuPrint", [(-0.03, 0.03, -0.0014, -0.0009, 0.095, 0.13)] + [(-0.03, 0.03, -0.0014, -0.0009, 0.035 + 0.012 * i, 0.038 + 0.012 * i) for i in range(4)], sc.plain("CardInk", (0.12, 0.08, 0.06), 0.7), a, COL)
            blocks("MenuFoot", [(-0.055, 0.055, -0.014, 0.014, 0, 0.012)], sc.mat(e["silver"]), a, COL, 0.003)
        if "c" in covers:
            table_candle(sc, e, m @ (MOVE((0.06, 0.28, top)) @ turn(0.9) if "r" in covers else MOVE((0, 0, top)) @ turn(sc.rng.uniform(0, PI))))
        if "r" in covers:  # leave the view across the table free
            rose_vase(sc, e, m @ MOVE((-0.05, -0.28, top)))


def table_candle(sc, e, m):
    """Three-armed candlestick with burning candles."""
    put_model(sc, "brass_candleholders", m, ["brass_candleholder_02"], col=COL)
    for mat in bpy.data.materials:  # its flat flame cards give way to solid flames
        if "holders_flame" in mat.name and not mat.node_tree.nodes.get("NoFlame"):
            n, l = mat.node_tree.nodes, mat.node_tree.links
            clear = n.new("ShaderNodeBsdfTransparent")
            clear.name = "NoFlame"
            l.new(clear.outputs[0], next(x for x in n if x.type == "OUTPUT_MATERIAL").inputs["Surface"])
    drop = [(0, 0), (0.0028, 0.002), (0.0046, 0.007), (0.005, 0.011), (0.0042, 0.018), (0.0026, 0.026), (0.001, 0.034), (0, 0.038)]
    for x, z in ((-0.106, 0.360), (0.0, 0.378), (0.106, 0.360)):
        lathe("CandleFlame", drop, sc.mat(e["fire"]), m @ MOVE((x, 0, z)), "Lights", 16)
        candle_light(dict(color=[1.0, 0.55, 0.2]), m @ V((x, 0, z + 0.045)), e["flame"], 0.012)


def rose(sc, colour, m, r=0.032):
    """Open rose made of curled petals round a tight heart."""
    def make():
        vs, fs, rng = [], [], random.Random(4)
        for ring, (n, q, lift, lean) in enumerate(((3, 0.3, 1.05, 0.1), (4, 0.48, 1.0, 0.3), (5, 0.7, 0.86, 0.62), (6, 0.92, 0.62, 1.0))):
            for i in range(n):
                a, k = TAU * i / n + ring * 0.7 + rng.uniform(-0.1, 0.1), len(vs)
                for j in range(6):
                    t = j / 5
                    out = r * q * (0.25 + 0.75 * math.sin(t * PI / 2)) + r * 0.25 * lean * max(0, t - 0.7)
                    zz = r * 1.5 * lift * t - r * 0.5 * lean * max(0, t - 0.6) ** 1.2 * 2
                    for u in range(6):
                        s = (u / 5 - 0.5) * 2
                        w = (TAU / n) * 0.72 * math.sin(min(1, t * 1.5 + 0.2) * PI / 2)
                        b = a + s * w * (1 - 0.25 * max(0, t - 0.75) * 4 * abs(s))
                        g = out * (1 + 0.1 * s * s)
                        vs.append((g * math.cos(b), g * math.sin(b), zz - r * 0.12 * s * s * t))
                fs += [(k + 6 * j + u, k + 6 * j + u + 1, k + 6 * j + u + 7, k + 6 * j + u + 6) for j in range(5) for u in range(5)]
        ob = T.add_mesh("Rose", vs, fs, colour, COL, True)
        s = ob.modifiers.new("Thick", "SOLIDIFY")
        s.thickness = 0.0008
        return ob
    copies(sc, ("Rose", colour.name), make, [m], COL)


def rose_vase(sc, e, m):
    """Single red rose in a slim glass."""
    lathe("BudVase", [(0, 0), (0.024, 0), (0.026, 0.004), (0.02, 0.02), (0.011, 0.06), (0.009, 0.1), (0.0117, 0.127), (0.01195, 0.1295), (0.012, 0.13), (0.011, 0.13), (0.01095, 0.1295), (0.0107, 0.127), (0.008, 0.1), (0.009, 0.06), (0.017, 0.02), (0, 0.008)], sc.mat(e["glass"]), m, "Glass", 32)
    green = sc.plain("RoseStem", (0.05, 0.12, 0.035), 0.5)
    T.curve("RoseStem", [m @ V(p) for p in ((0, 0, 0.012), (0.002, 0, 0.08), (0.006, 0.0, 0.16), (0.014, 0, 0.2))], 0.0018, green, COL, resolution=2)
    shape("RoseLeaves", [[m @ V(p) for p in f] for f in (((0.006, 0, 0.15), (0.03, 0.012, 0.165), (0.052, 0.004, 0.16), (0.03, -0.01, 0.158)), ((0.005, 0, 0.14), (-0.018, 0.012, 0.157), (-0.04, 0.0, 0.15), (-0.018, -0.012, 0.148)))], green, COL)
    rose(sc, sc.mat(e["rose"]), m @ MOVE((0.014, 0, 0.198)) @ turn(0.25, "Y"))


# ---------------------------------------------------------------- service furniture
@part
def waiter_tables(sc, e):
    """Low black side tables with a white runner; `at` lists (x, y, width, depth)."""
    for x, y, w, d in e["at"]:
        m, h = MOVE((x, y, 0)), e["height"]
        legs = [(sx * (w / 2 - 0.03) - 0.02, sx * (w / 2 - 0.03) + 0.02, sy * (d / 2 - 0.03) - 0.02, sy * (d / 2 - 0.03) + 0.02, 0, h - 0.03) for sx in (-1, 1) for sy in (-1, 1)]
        blocks("SideTable", [(-w / 2, w / 2, -d / 2, d / 2, h - 0.03, h), (-w / 2 + 0.02, w / 2 - 0.02, -d / 2 + 0.02, d / 2 - 0.02, h - 0.12, h - 0.03), *legs], sc.mat(e["wood"]), m, COL, 0.004)
        blocks("SideRunner", [(-w / 2 + 0.14, w / 2 - 0.14, -d / 2 + 0.04, d / 2 - 0.04, h, h + 0.004)], sc.mat(e["cloth"]), m, COL, 0.0015)


@part
def marquetry_cabinet(sc, e):
    """Sideboard with a marble top, inlaid doors and gilt lines; `load` puts a champagne bucket or flowers on it. Front towards local -y."""
    wood, gold, m, (w, d, h) = sc.mat(e["wood"]), sc.mat(e["gold"]), place(e["center"], e["yaw"], 0), e["size"]
    blocks("CabinetBody", [(-w / 2, w / 2, -d / 2, d / 2, 0.06, h - 0.03), (-w / 2 + 0.03, w / 2 - 0.03, -d / 2 + 0.03, d / 2 - 0.03, 0, 0.06)], wood, m, COL, 0.006)
    blocks("CabinetTop", [(-w / 2 - 0.03, w / 2 + 0.03, -d / 2 - 0.03, d / 2 + 0.03, h - 0.03, h)], sc.mat(e["marble"]), m, COL, 0.01)
    n = max(1, round(w / 0.5))
    y = -d / 2
    for i in range(n):
        a, b = -w / 2 + w * i / n + 0.025, -w / 2 + w * (i + 1) / n - 0.025
        blocks("CabinetFront", [(a, b, y - 0.014, y, 0.09, h - 0.22), (a, b, y - 0.014, y, h - 0.19, h - 0.05)], wood, m, COL, 0.004)
        for z0, z1 in ((0.12, h - 0.25), (h - 0.17, h - 0.07)):
            blocks("InlayLine", [(a + 0.03, b - 0.03, y - 0.0155, y - 0.013, z0, z0 + 0.004), (a + 0.03, b - 0.03, y - 0.0155, y - 0.013, z1 - 0.004, z1), (a + 0.03, a + 0.034, y - 0.0155, y - 0.013, z0, z1), (b - 0.034, b - 0.03, y - 0.0155, y - 0.013, z0, z1)], gold, m, COL)
        c, zc = (a + b) / 2, (0.12 + h - 0.25) / 2
        inlay = [([(c + s * (p - 0.0), zc + t * q) for p, q in spiral(0.055, 0.05, 0.045, PI, -1.3)], 0.003) for s in (-1, 1) for t in (-1, 1)]
        tubes("InlayScroll", inlay, sc.mat(e["inlay"]), m @ MOVE((0, y - 0.0135, 0)), 5, 0.4)
        shape("InlayFlower", [[m @ (p + V((c, y - 0.0145, zc))) for p in f] for f in rosette(0.032, 8)], sc.mat(e["inlay"]), COL)
        T.cylinder("CabinetKnob", m @ V((c, y - 0.014, h - 0.12)), m @ V((c, y - 0.035, h - 0.12)), 0.011, gold, COL, n=16, bevel=0.004)
    top = m @ MOVE((0, 0, h))
    if e.get("load") == "champagne":
        silver, ice = sc.mat(e["silver"]), sc.mat(e["ice"])
        lathe("ChampagneBucket", [(0, 0.03), (0.09, 0.03), (0.125, 0.045), (0.15, 0.09), (0.162, 0.17), (0.172, 0.175), (0.174, 0.185), (0.166, 0.188), (0.155, 0.17), (0.143, 0.09), (0.11, 0.055), (0, 0.05)], silver, top, COL, 64)
        for i in range(10):
            a = TAU * i / 10
            tubes("BucketScroll", [(spiral(0.15, 0.03, 0.03, PI / 2, -1.2), 0.007)], silver, top @ turn(a), 7)
        rng = sc.rng
        for i in range(34):
            blocks("IceCube", [(-0.014, 0.014, -0.014, 0.014, -0.014, 0.014)], ice, top @ MOVE((rng.gauss(0, 0.055), rng.gauss(0, 0.055), 0.135 + rng.random() * 0.025)) @ turn(rng.random() * 3) @ turn(rng.random() * 3, "X"), COL, 0.003)
        for i, (px, py) in enumerate(((-0.07, 0.03), (0.02, 0.07), (0.075, -0.02), (-0.02, -0.06))):
            champagne(sc, e, top @ MOVE((px, py, 0.05)) @ turn(1.3 * i) @ turn(0.24, "X"), i)
        champagne(sc, e, top @ MOVE((-w / 2 + 0.06, 0.06, 0)), 5)
    elif e.get("load") == "flowers":
        for px, s in ((-w * 0.32, 1.0), (-w * 0.14, 0.92)):
            blossom_vase(sc, e, top @ MOVE((px, 0.02, 0)) @ Matrix.Scale(s, 4), round(px * 100))
        for i in range(12):
            blocks("MenuPile", [(-0.12, 0.12, -0.16, 0.16, 0.012 * i, 0.012 * i + 0.01)], sc.mat(e["cover"]), top @ MOVE((w * 0.3, 0, 0)) @ turn(PI / 2 + sc.rng.gauss(0, 0.02)), COL, 0.002)


def champagne(sc, e, m, i):
    """Bottle with foil neck and label."""
    glass = sc.plain("ChampagneGlass", (0.012, 0.03, 0.012), 0.06)
    foil = [sc.plain("FoilGold", (0.7, 0.48, 0.16), 0.3, 0.9), sc.plain("FoilRose", (0.6, 0.2, 0.2), 0.32, 0.9), sc.plain("FoilBlack", (0.03, 0.03, 0.035), 0.35, 0.5)][i % 3]
    lathe("ChampagneBottle", [(0, 0), (0.042, 0), (0.044, 0.006), (0.044, 0.15), (0.04, 0.18), (0.028, 0.215), (0.0165, 0.245)], glass, m, COL, 32)
    lathe("ChampagneFoil", [(0.0195, 0.225), (0.0168, 0.25), (0.0158, 0.285), (0.0185, 0.288), (0.0185, 0.296), (0.0155, 0.3), (0.0175, 0.312), (0.013, 0.323), (0, 0.325)], foil, m, COL, 28)
    vs = [(0.0445 * math.cos(a), 0.0445 * math.sin(a), z) for z in (0.05, 0.13) for a in (-PI / 2 - 0.9 + 1.8 * k / 12 for k in range(13))]
    T.add_mesh("BottleLabel", vs, [(k, k + 1, k + 14, k + 13) for k in range(12)], sc.mat(e["paper"]), COL, True, m)


def blossom_vase(sc, e, m, seed):
    """Dark metal vase with a brass band and arching cherry branches in full bloom."""
    rng, pts, stems = random.Random(seed), [], []
    lathe("BlossomVase", [(0, 0), (0.06, 0), (0.062, 0.005), (0.062, 0.27), (0.058, 0.27), (0.056, 0.02), (0, 0.015)], sc.plain("VaseSteel", (0.05, 0.047, 0.045), 0.35, 0.8), m, COL, 48)
    lathe("VaseBand", [(0.0625, 0.13), (0.0635, 0.132), (0.0635, 0.2), (0.0625, 0.202)], sc.mat(e["gold"]), m, COL, 48)
    for i in range(16):
        a, lean, L = rng.uniform(0, TAU), rng.uniform(0.15, 0.95), rng.uniform(0.32, 0.72)
        p, d, line = V((0.02 * math.cos(a), 0.02 * math.sin(a), 0.22)), V((math.cos(a) * lean, math.sin(a) * lean, 1)).normalized(), []
        for j in range(12):
            line.append(p.copy())
            d = (d + V((rng.gauss(0, 0.13), rng.gauss(0, 0.13), rng.gauss(-0.05, 0.08)))).normalized()
            p = p + d * L / 11
            if j > 2:
                pts += [p + V((rng.gauss(0, 0.022), rng.gauss(0, 0.022), rng.gauss(0, 0.018))) for _ in range(5)]
        stems.append(line)
    bark = sc.plain("CherryBark", (0.07, 0.04, 0.03), 0.8)
    for line in stems:
        T.curve("CherryBranch", [m @ q for q in line], 0.0028, bark, COL, resolution=2)

    def bloom():
        vs, fs, g = [], [], random.Random(2)
        for ring, (n, r, lift) in enumerate(((6, 0.019, 0.25), (6, 0.015, 0.7), (5, 0.009, 1.3))):
            for i in range(n):
                a, k = TAU * i / n + ring * 0.5 + g.uniform(-0.15, 0.15), len(vs)
                for t, w in ((0.1, 0.12), (0.55, 0.5), (0.9, 0.42), (1.0, 0.16)):
                    for u in (-1, 0, 1):
                        b = a + u * w
                        vs.append((r * t * math.cos(b), r * t * math.sin(b), r * (lift * t * t + 0.18 * u * u * t + g.uniform(-0.05, 0.05))))
                fs += [(k + 3 * j + u, k + 3 * j + u + 1, k + 3 * j + u + 4, k + 3 * j + u + 3) for j in range(3) for u in range(2)]
        return T.add_mesh("CherryBloom", vs, fs, sc.mat(e["blossom"]), COL, True)
    copies(sc, ("CherryBloom",), bloom, [m @ MOVE(q) @ turn(rng.uniform(0, TAU)) @ turn(rng.uniform(-1.4, 1.4), "X") @ Matrix.Scale(rng.uniform(0.8, 1.35), 4) for q in pts], COL)


def casement(sc, e, m, x0, x1, z0, z1):
    """Glazed window filling a hole in a wall along local x at y = 0: gilt surround, dark bars, frosted lower third."""
    bar, cut = sc.mat(e["wood"]), z0 + (z1 - z0) * 0.32
    moulding("CasementFrame", x0 + 0.02, x1 - 0.02, z0 + 0.02, z1 - 0.02, -0.004, 0.07, sc.mat(e["trim"]), m, 0.035)
    up = z0 + (z1 - z0) * 0.62
    blocks("CasementBars", [(x0, x0 + 0.035, 0, 0.05, z0, z1), (x1 - 0.035, x1, 0, 0.05, z0, z1), (x0, x1, 0, 0.05, z0, z0 + 0.04), (x0, x1, 0, 0.05, z1 - 0.04, z1), (x0, x1, 0.005, 0.045, cut - 0.012, cut + 0.012), (x0, x1, 0.005, 0.045, up - 0.014, up + 0.014)], bar, m, COL, 0.004)
    for name, a, b, mat in (("CasementFrosted", z0, cut, e["frosted"]), ("CasementPane", cut, z1, e["pane"])):
        ob = T.add_mesh(name, [(x0, 0.025, a), (x1, 0.025, a), (x1, 0.025, b), (x0, 0.025, b)], [(0, 1, 2, 3)], sc.mat(mat), "Glass", False, m)
        ob["see_through"] = mat == e["pane"]


@part
def painted_shopfront(sc, e):
    """Red shop across the lane: panelled pilasters, a lettered fascia, a cornice and pale stone above; local x along it, facing -y."""
    m, w = MOVE((*e["at"], 0)) @ turn(e["yaw"]), e["width"] / 2
    paint, gilt, stone, dark = (sc.mat(e[k]) for k in ("paint", "gold", "stone", "dark"))
    blocks("ShopWall", [(-w, w, 0.06, 0.2, 0, 2.75)], paint, m, COL)
    n = max(2, round(2 * w / 1.1))
    posts, panes, lines = [], [], []
    for i in range(n + 1):
        c = 2 * w * i / n - w
        posts += [(c - 0.13, c + 0.13, -0.03, 0.08, 0, 2.12), (c - 0.16, c + 0.16, -0.06, 0.08, 0, 0.28), (c - 0.16, c + 0.16, -0.06, 0.08, 2.0, 2.12)]
        moulding("ShopPanel", c - 0.075, c + 0.075, 0.42, 1.88, -0.03, 0.02, paint, m, 0.018)
        lines += [(c - 0.055, c + 0.055, -0.0345, -0.03, z, z + 0.008) for z in (0.46, 1.84)]
        if i < n:
            a, b = c + 0.13, c + 2 * w / n - 0.13
            posts += [(a, b, 0.0, 0.08, 0, 0.62), (a, b, 0.0, 0.08, 1.98, 2.12), (a, a + 0.05, 0.01, 0.08, 0.6, 2.0), (b - 0.05, b, 0.01, 0.08, 0.6, 2.0)]
            moulding("ShopPanel", a + 0.09, b - 0.09, 0.13, 0.52, 0.0, 0.025, paint, m, 0.02)
            panes.append((a, b, 0.045, 0.058, 0.62, 1.98))
    blocks("ShopPosts", posts + [(-w, w, -0.04, 0.08, 2.12, 2.6), (-w, w, -0.12, 0.08, 2.6, 2.66), (-w, w, -0.17, 0.08, 2.66, 2.75)], paint, m, COL, 0.008)
    blocks("ShopLines", lines + [(-w, w, -0.0445, -0.04, z, z + 0.012) for z in (2.16, 2.55)], gilt, m, COL)
    blocks("ShopPane", panes, dark, m, COL)
    blocks("ShopStone", [(-w - 1.5, w + 1.5, 0.05, 0.3, 2.75, 7.0), (-w - 1.5, w + 1.5, -0.08, 0.1, 3.1, 3.2)] + [(2 * w * i / n - w - 0.17, 2 * w * i / n - w + 0.17, -0.02, 0.1, 3.2, 6.6) for i in range(n + 1)], stone, m, COL, 0.02)
    for x in e["letters"]:
        cu = bpy.data.curves.new("ShopLetters", "FONT")
        cu.body, cu.size, cu.align_x, cu.shear, cu.extrude, cu.space_character = e["name"], 0.2, "CENTER", 0.25, 0.006, 1.12
        ob = bpy.data.objects.new("ShopLetters", cu)
        ob.matrix_world = m @ MOVE((x, -0.048, 2.28)) @ turn(PI / 2, "X")
        cu.materials.append(gilt)
        T.collection(COL).objects.link(ob)


@part
def service_alcove(sc, e):
    """Dark room seen through an opening in a wall frame: panelled back, balusters, a red curtain or a host's desk.

    `window` = [x0, x1, z0, z1] opens the back wall and `side_windows` = [[depth0, depth1], ...] the left one.
    """
    m, dark, w, d, h = MOVE((*e["at"], 0)) @ turn(e["yaw"]), sc.mat(e["wood"]), e["width"], e["depth"], e["height"]
    shell = [(w, w + 0.05, 0.12, d, 0, h), (0, w, 0.12, d, h, h + 0.05)]
    if e.get("window"):
        a, b, lo, hi = e["window"]
        shell += [(0, a, d, d + 0.05, 0, h), (b, w, d, d + 0.05, 0, h), (a, b, d, d + 0.05, 0, lo), (a, b, d, d + 0.05, hi, h)]
        panels = [(0.08, a - 0.12)]
        casement(sc, e, m @ MOVE((0, d, 0)), a, b, lo, hi)
    else:
        shell += [(0, w, d, d + 0.05, 0, h)]
        panels = [(w * i / 3 + 0.06, w * (i + 1) / 3 - 0.06) for i in range(3)]
    at, sides = 0.12, e.get("side_windows", [])
    for a, b in sides:
        shell += [(-0.05, 0, at, a, 0, h), (-0.05, 0, a, b, 0, 0.95), (-0.05, 0, a, b, 2.62, h)]
        casement(sc, e, m @ turn(PI / 2), a, b, 0.95, 2.62)  # local x runs into the depth, the room towards -y
        at = b
    shell.append((-0.05, 0, at, d, 0, h))
    blocks("AlcoveShell", shell, dark, m, COL)
    spots = [(p, q, d - 0.02, d, z0, z1) for p, q in panels for z0, z1 in ((0.15, 0.85), (1.0, 2.5))]
    blocks("AlcovePanels", spots, dark, m, COL, 0.012)
    if e.get("trim"):  # gilt fillets on the panels, a cornice, and a moulding round every window
        gilt = sc.mat(e["trim"])
        for p, q, _, y, z0, z1 in spots:
            moulding("AlcoveFillet", p + 0.05, q - 0.05, z0 + 0.05, z1 - 0.05, y - 0.018, 0.014, gilt, m, 0.01)
        blocks("AlcoveCornice", [(0, w, d - 0.07, d, h - 0.1, h - 0.06), (0, w, d - 0.04, d, h - 0.16, h - 0.14), (0, 0.07, 0.12, d, h - 0.1, h - 0.06), (0, 0.04, 0.12, d, h - 0.16, h - 0.14)], gilt, m, COL, 0.006)
    if e.get("stairs"):
        n = int(w / 0.13)
        sp = [m @ MOVE((w * (i + 0.5) / n, 0.7, 1.35)) for i in range(n)]
        copies(sc, ("Baluster",), lambda: lathe("Baluster", [(0.02, 0), (0.02, 0.06), (0.012, 0.08), (0.026, 0.2), (0.016, 0.42), (0.011, 0.5), (0.02, 0.53), (0.02, 0.6)], dark, Matrix(), COL, 16), sp, COL)
        blocks("StairRail", [(0, w, 0.65, 0.75, 1.95, 2.02), (0, w, 0.62, 0.78, 1.2, 1.35)], dark, m, COL, 0.012)
    if e.get("desk"):
        a, b = e["desk"]
        gold = sc.mat(e["ink"])
        blocks("HostDesk", [(a, b, -0.25, 0.35, 0, 1.68), (a - 0.03, b + 0.03, -0.3, 0.4, 1.68, 1.72), (a + 0.02, b - 0.02, -0.24, 0.34, 1.72, 1.94), (a - 0.03, b + 0.03, -0.3, 0.4, 1.94, 1.98)], dark, m, COL, 0.008)
        blocks("HostPanel", [(a + 0.05, b - 0.05, -0.265, -0.25, 0.12, 0.92)], dark, m, COL, 0.01)
        lines = [(a + 0.09, b - 0.09, -0.268, -0.264, z, z + 0.005) for z in (0.17, 0.87)] + [(x, x + 0.005, -0.268, -0.264, 0.17, 0.875) for x in (a + 0.09, b - 0.095)]
        blocks("HostInlay", lines + [(a + 0.04, b - 0.04, -0.243, -0.239, z, z + 0.006) for z in (1.75, 1.9)], gold, m, COL)
        painted("HostSign", a + 0.04, b - 0.04, 1.02, 1.64, -0.256, sc.mat(e["sign"]), m)
        moulding("HostSignFrame", a + 0.04, b - 0.04, 1.02, 1.64, -0.25, 0.028, gold, m, 0.022)
        lathe("HostRail", [(0.012, 0), (0.012, b - a + 0.04)], gold, m @ MOVE((a - 0.02, -0.28, 2.03)) @ turn(PI / 2, "Y"), COL, 16)
        for x in (a, (a + b) / 2, b):
            lathe("RailPost", [(0.016, 0), (0.008, 0.01), (0.008, 0.04), (0.018, 0.05)], gold, m @ MOVE((x, -0.28, 1.98)), COL, 14)
    if e.get("curtain"):
        a, b = e["curtain"]
        n, top = 120, e.get("curtain_top", h - 0.1)
        vs = [(a + (b - a) * i / n, 0.25 + (0.045 + 0.012 * math.sin(i * 0.21)) * math.sin(TAU * i / n * (b - a) / 0.11), z) for z in (0.02, top) for i in range(n + 1)]
        T.cylinder("CurtainRail", m @ V((a - 0.02, 0.25, top + 0.012)), m @ V((b + 0.02, 0.25, top + 0.012)), 0.011, sc.mat(e["ink"]), COL, n=14)
        T.add_mesh("Curtain", vs, [(i, i + 1, n + 2 + i, n + 1 + i) for i in range(n)], sc.mat(e["velvet"]), COL, True, m)


def shops(sc, e, m, L, b, bays):
    """Shopfronts at the back of the arcade: glazed fronts with a round-headed light, stone piers, ribs overhead and strings of bulbs."""
    wood, stone, lit = sc.mat(e["shade"]), sc.mat(e["stone"]), e.get("lamps")
    frame, dark, warm, piers, arch = [], [], [], [], []
    for i in range(bays):
        c = b * (i + 0.5) - L / 2
        a0, a1, r = c - 0.85, c + 0.85, 0.85
        frame += [(a0 - 0.08, a1 + 0.08, 2.46, 2.6, 0, 0.55), (a0 - 0.08, a0, 2.46, 2.6, 0.55, 2.1), (a1, a1 + 0.08, 2.46, 2.6, 0.55, 2.1), (a0 - 0.12, a1 + 0.12, 2.42, 2.6, 2.1, 2.3)]
        frame += [(x - 0.018, x + 0.018, 2.5, 2.58, 0.55, 2.1) for x in (c - 0.42, c, c + 0.42)] + [(a0, a1, 2.5, 2.58, 1.62, 1.66)]
        (warm if lit and i % 4 != 2 else dark).extend([[V((a0, 2.57, 0.55)), V((a1, 2.57, 0.55)), V((a1, 2.57, 2.1)), V((a0, 2.57, 2.1))], [V((c + r * math.cos(PI * k / 20), 2.57, 2.3 + r * math.sin(PI * k / 20))) for k in range(21)]])
        for r0, r1, y, to in ((r, r + 0.2, 2.44, piers), (r - 0.05, r, 2.5, arch)):  # stone arch and the wooden rim inside it
            for k in range(20):
                p = [V((c + q * math.cos(PI * t / 20), y, 2.3 + q * math.sin(PI * t / 20))) for q, t in ((r0, k), (r1, k), (r1, k + 1), (r0, k + 1))]
                to += [p[::-1], [p[1], p[2], p[2] + V((0, 0.2, 0)), p[1] + V((0, 0.2, 0))], [p[3], p[0], p[0] + V((0, 0.2, 0)), p[3] + V((0, 0.2, 0))]]
        for t in (0.25, 0.5, 0.75):
            q = V((math.cos(PI * t), 0, math.sin(PI * t)))
            tubes("ShopFan", [([(c, 2.3), (c + r * q.x, 2.3 + r * q.z)], 0.014)], wood, m @ MOVE((0, 2.54, 0)), 6)
    blocks("ShopFrame", frame, wood, m, COL, 0.008)
    for name, polys, mat in (("ShopGlass", dark, wood), ("ShopLit", warm, sc.mat(e["shoplight"]) if lit else wood), ("ShopArch", piers, stone), ("ShopRim", arch, wood)):
        if polys:
            shape(name, [[m @ p for p in f] for f in polys], mat, COL)
    ribs = [(b * i - L / 2 - 0.18, b * i - L / 2 + 0.18, 0.2, 2.6, 3.42, 3.7) for i in range(bays + 1)]
    blocks("ArcadeRibs", ribs + [(x0, x1, 2.4, 2.6, 0, 3.42) for x0, x1, *_ in ribs] + [(x0 - 0.05, x1 + 0.05, 2.35, 2.6, 3.0, 3.1) for x0, x1, *_ in ribs], stone, m, COL, 0.015)
    if lit:
        spots, wire = [], []
        for i in range(bays):
            sag = lambda t: V((b * (i + t) - L / 2, -0.42, 3.5 - 1.3 * t * (1 - t)))
            wire.append([m @ sag(k / 12) for k in range(13)])
            spots += [m @ MOVE(sag((k + 0.5) / 7) - V((0, 0, 0.05))) for k in range(7)]
        for w in wire:
            T.curve("BulbWire", w, 0.006, wood, COL, resolution=1)
        copies(sc, ("StringBulb",), lambda: lathe("StringBulb", [(0.034 * math.sin(PI * k / 8), -0.04 * math.cos(PI * k / 8)) for k in range(9)], sc.mat(e["globe"]), Matrix(), "Lights", 12), spots, "Lights")


@part
def arcade_street(sc, e):
    """What the windows look out on: a pale stone arcade with round columns, facades with tall windows, and paving."""
    stone, dark = sc.mat(e["stone"]), sc.mat(e["shade"])
    T.add_mesh("Paving", [(-30, -30, -0.12), (30, -30, -0.12), (30, 34, -0.12), (-30, 34, -0.12)], [(0, 1, 2, 3)], sc.mat(e["paving"]), COL)
    for x, y, yaw, bays in e["fronts"]:  # facade along local x, facing local -y
        m, b = MOVE((x, y, 0)) @ turn(yaw), 2.6
        L = bays * b
        cols, wall, recess, trim = [], [], [], []
        for i in range(bays + 1):
            cols.append(m @ MOVE((b * i - L / 2, 0, 0)))
        for i in range(bays):
            c = b * (i + 0.5) - L / 2
            for z0 in (5.0, 8.4):
                recess.append((c - 0.55, c + 0.55, 0.3, 0.34, z0, z0 + 2.2))
                wall += [(c - b / 2, c - 0.55, 0.0, 0.4, z0 - 0.6, z0 + 2.8), (c + 0.55, c + b / 2, 0, 0.4, z0 - 0.6, z0 + 2.8), (c - 0.55, c + 0.55, 0, 0.4, z0 - 0.6, z0), (c - 0.55, c + 0.55, 0, 0.4, z0 + 2.2, z0 + 2.8)]
                trim += [(c - 0.72, c + 0.72, -0.12, 0.05, z0 + 2.25, z0 + 2.42), (c - 0.02, c + 0.02, 0.26, 0.31, z0, z0 + 2.2)]
        copies(sc, ("ArcadeColumn",), lambda: lathe("ArcadeColumn", [(0.36, -0.12), (0.36, 0.1), (0.3, 0.16), (0.27, 0.22), (0.26, 1.4), (0.225, 3.35), (0.25, 3.4), (0.24, 3.45), (0.32, 3.55), (0.32, 3.68)], stone, Matrix(), COL, 32), cols, COL)
        blocks("ArcadeEntablature", [(-L / 2 - 0.4, L / 2 + 0.4, -0.35, 0.4, 3.68, 4.1), (-L / 2 - 0.5, L / 2 + 0.5, -0.5, 0.4, 4.1, 4.4), (-L / 2 - 0.5, L / 2 + 0.5, -0.45, 0.4, 11.2, 11.6)], stone, m, COL, 0.03)
        blocks("Facade", wall, stone, m, COL)
        blocks("FacadeTrim", trim, stone, m, COL, 0.02)
        blocks("FacadeWindow", recess, dark, m, COL)
        blocks("ArcadeBack", [(-L / 2, L / 2, 2.6, 2.7, 0, 3.8), (-L / 2, L / 2, 0.3, 2.7, 3.7, 3.8)], stone, m, COL)
        shops(sc, e, m, L, b, bays)
        if e.get("lamps"):
            for i in range(bays):
                p = m @ V((b * (i + 0.5) - L / 2, 1.2, 3.0))
                lathe("ArcadeLamp", [(0.14 * math.sin(PI * i / 16), -0.14 * math.cos(PI * i / 16)) for i in range(17)], sc.mat(e["globe"]), MOVE(p), "Lights", 32)
                candle_light(dict(color=[1.0, 0.62, 0.3]), p - V((0, 0, 0.25)), e["lamps"], 0.14)
