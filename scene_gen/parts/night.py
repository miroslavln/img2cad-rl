"""What a beach bar needs after dark: glowing lamps and a glazed gallery full of coloured lanterns."""

import math

import bpy
from mathutils import Matrix

from scene_gen.parts.beach import blocks, bulb_mesh, place
from scene_gen.scene import T, V, part


def point_light(sc, at, power, color, size=0.05):
    d = bpy.data.lights.new("Glow", "POINT")
    d.energy, d.color, d.shadow_soft_size = power, color, size
    o = bpy.data.objects.new("Glow", d)
    o.location, o.visible_camera, o.visible_glossy = at, False, False
    T.collection("Lights").objects.link(o)


def globe(sc, name, at, radius):
    o = bpy.data.objects.new("Globe", sc.once(("BulbMesh", name), lambda: bulb_mesh(sc.mat(name))))
    o.matrix_world = Matrix.Translation(at) @ Matrix.Scale(radius / 0.024, 4)
    T.collection("Lights").objects.link(o)


@part
def lamps(sc, e):
    """Round glowing lamps at x, y and height above the ground; each lights its surroundings with `power` watts."""
    for x, y, z in e["at"]:
        p = V((x, y, sc.base(x, y) + z))
        globe(sc, e["material"], p, e["radius"])
        point_light(sc, p - V((0, 0, e["radius"] + 0.03)), e["power"], sc.color(e["material"]), e["radius"])


@part
def lantern_gallery(sc, e):
    """Long white two-storey building with an open upper floor full of coloured lanterns. Its front faces local +y."""
    (lx, ly), (g, top), rng = e["size"], e["heights"], sc.rng
    m = place(e["center"], e["yaw"], sc.base(*e["center"]))
    x, y, roof = lx / 2, ly / 2, g + top
    white, inside = sc.mat(e["wall"]), sc.mat(e["inside"])
    put = lambda name, items, mat, bevel=0.01: blocks(name, items, mat, m, "Venue", bevel)
    n = max(2, round(lx / 2.6))
    xs = [-x + lx * i / n for i in range(n + 1)]
    put("GallerySlabs", [(-x - 0.2, x + 0.2, -y, y + 0.35, g - 0.15, g + 0.12), (-x - 0.4, x + 0.4, -y, y + 0.7, roof, roof + 0.22)], white)
    put("GalleryPosts", [(q - 0.11, q + 0.11, y - 0.2, y + 0.02, g, roof) for q in xs] + [(q - 0.16, q + 0.16, y - 0.3, y + 0.05, -0.4, g) for q in xs], white)
    put("GalleryParapet", [(-x, x, y - 0.06, y, g + 0.1, g + 0.5), (-x, x, y - 0.1, y + 0.04, g + 0.5, g + 0.56)], white)
    put("GalleryMullions", [(q + lx / n / 2 - 0.025, q + lx / n / 2 + 0.025, y - 0.08, y - 0.03, g + 0.5, roof) for q in xs[:-1]] + [(-x, x, y - 0.08, y - 0.03, roof - 0.55, roof - 0.5)], white, 0.002)
    put("GalleryBack", [(-x, x, -y, -y + 0.1, -0.4, roof), (-x, -x + 0.1, -y, y, -0.4, roof), (x - 0.1, x, -y, y, -0.4, roof)], inside)
    shut, lit = [], []  # ground floor: plain walls, lit openings and dark doorways in turn
    for i, q in enumerate(xs[:-1]):
        kind, a, b = i % 3, q + 0.16, q + lx / n - 0.16
        if kind == 0:
            shut.append((a, b, y - 0.2, y - 0.08, -0.4, g))
        elif kind == 1:  # louvres in front of a bright room
            shut += [(a, b, y - 0.2, y - 0.08, -0.4, 0.5), (a, b, y - 0.2, y - 0.08, g - 0.6, g)] + [(a, b, y - 0.15, y - 0.12, 0.5 + 0.13 * j, 0.55 + 0.13 * j) for j in range(int((g - 1.1) / 0.13))]
            lit.append((a, b, y - 0.3, y - 0.27, 0.5, g - 0.6))
        else:
            sc.lamp("GalleryRoom", m @ V(((a + b) / 2, 0, g - 0.4)), 25, sc.color(e["warm"]), 0.8, m @ V(((a + b) / 2, 0, 0)))
    put("GalleryWalls", shut, white, 0.003)
    put("GalleryLight", lit, sc.mat(e["window"]), 0)
    for i in range(e["lanterns"]):
        name = e["colors"][i % len(e["colors"])]
        p = m @ V((-x + lx * (i + rng.uniform(0.1, 0.9)) / e["lanterns"], rng.uniform(-y + 0.5, y - 0.35), roof - rng.uniform(0.35, 1.15)))
        r = rng.choice((0.05, 0.07, 0.07, 0.11))
        globe(sc, name, p, r)
        T.cylinder("LanternCord", p + V((0, 0, r)), V((p.x, p.y, (m @ V((0, 0, roof))).z)), 0.004, sc.dark, "Lights", n=5)
        if i % 3 == 0:
            point_light(sc, p - V((0, 0, r + 0.03)), e["power"], sc.color(name), r)
    for q in xs[:-1:2]:
        sc.lamp("GalleryLamp", m @ V((q + lx / n, 0, roof - 0.15)), e["glow"], sc.color(e["warm"]), 1.5, m @ V((q + lx / n, 0, 0)))
