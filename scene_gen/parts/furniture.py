"""Furniture and plants that fit any environment."""

import math

from mathutils import Matrix

from scene_gen.scene import MT, T, V, part


def leaves(sc, kind):
    return sc.once(f"LeafMesh_{kind}", lambda: [T.leaf_mesh(kind, sc.mat("leaf"), i) for i in range(5)])


@part
def bar(sc, e):
    w, m = e["width"], Matrix.Translation((*e["center"], sc.base(*e["center"]))) @ Matrix.Rotation(e["facing"] - math.pi / 2, 4, "Z")  # local +y faces the room
    at = lambda x, y, z: m @ V((x, y, z))
    wood = sc.plain("BarWood", (0.05, 0.028, 0.017), 0.42)
    put = lambda n, s, c, mt, b=0.0: T.box(n, s, V(c), mt, "Bar", b, 0, 3, m)
    high = 1.45 + 0.55 * e["shelves"]
    put("BarBack", (w, 0.08, high), (0, -0.42, high / 2), wood)
    put("BarTop", (w + 0.3, 0.8, 0.14), (0, -0.1, high + 0.07), sc.dark, 0.05)
    put("BarBase", (w, 0.55, 0.95), (0, -0.15, 0.475), sc.dark, 0.02)
    for x in (-1, 1):
        put("BarSide", (0.22, 0.65, high), (x * (w / 2 - 0.11), -0.1, high / 2), sc.dark, 0.02)
    for i in range(e["shelves"]):
        z = 1.4 + 0.52 * i
        put("Shelf", (w - 0.5, 0.34, 0.045), (0, -0.2, z), wood, 0.01)
        T.curve("ShelfLight", [at(-w / 2 + 0.28, -0.04, z - 0.04), at(w / 2 - 0.28, -0.04, z - 0.04)], 0.011, sc.mat(e["strip"], power=9.0), "Lights")
        for k in range(int((w - 0.7) / 0.17)):
            if sc.rng.random() < 0.8:
                h, p = sc.rng.uniform(0.2, 0.32), at(-w / 2 + 0.4 + k * 0.17, -0.2 + sc.rng.uniform(-0.05, 0.05), z + 0.022)
                T.cylinder("Bottle", p, p + T.UP * h * 0.68, 0.037, sc.glass, "Bar", n=12)
                T.cylinder("BottleNeck", p + T.UP * h * 0.66, p + T.UP * h, 0.014, sc.glass, "Bar", n=8)
    ends = [at(-w * 0.4, 1.25, 0), at(w * 0.4, 1.25, 0)]
    path = [(p.x, p.y) for p in ends]
    T.extrude_outline("Counter", T.rounded_path_outline(path, 0.32), m.translation.z + 0.05, m.translation.z + 1.02, sc.mat(e["front"]) if "front" in e else wood, "Bar", 0.02)
    T.extrude_outline("CounterTop", T.rounded_path_outline(path, 0.42), m.translation.z + 1.02, m.translation.z + 1.1, sc.dark, "Bar", 0.02)
    T.curve("CounterLight", [V((x, y, m.translation.z + 0.97)) for x, y in T.rounded_path_outline(path, 0.36)], 0.011, sc.mat(e["strip"], power=9.0), "Lights", cyclic=True)
    for i in range(e["stools"]):
        T.stool(at(((i + 0.5) / e["stools"] - 0.5) * w * 0.8, 2.0, 0), 0.78, sc.mat(e["upholstery"]), sc.dark)
    sc.lamp("BarLamp", at(0, 0.5, high - 0.05), 30, sc.color(e["strip"]), 0.8, at(0, 0.2, 0))


@part
def seating(sc, e):
    c, cloth = V((*e["center"], sc.base(*e["center"]))), sc.mat(e["upholstery"])
    soft = sc.plain("Pillow", (0.09, 0.075, 0.065), 0.85, 0.0, MT.grain(80, 0.2, 0.004))
    if e["rug"]:
        T.box("Rug", (4.0, 3.0, 0.02), c + T.UP * 0.01, sc.plain("Rug", (0.09, 0.05, 0.035), 1.0, 0.0, MT.grain(90, 0.5, 0.01)), "Furniture", 0.008, e["yaw"])
    for q in e["seats"]:
        T.lounge_seat(V((*q["center"], c.z)), q["facing"], q["seats"], cloth, sc.dark, q["pillows"], pillow_mat=soft)
    z = e["table_size"]
    if e["table"] == "box":
        T.box("TableTop", (z * 1.3, z * 0.75, 0.05), c + T.UP * 0.385, sc.dark, "Furniture", 0.012, e["yaw"])
        T.box("TableBase", (z, z * 0.45, 0.33), c + T.UP * 0.195, sc.dark, "Furniture", 0.01, e["yaw"])
    elif e["table"] == "round":
        T.cylinder("TableTop", c + T.UP * 0.4, c + T.UP * 0.45, z * 0.48, sc.dark, "Furniture", n=48, bevel=0.012)
        T.cylinder("TableLeg", c + T.UP * 0.02, c + T.UP * 0.4, z * 0.09, sc.dark, "Furniture")
        T.cylinder("TableFoot", c + T.UP * 0.005, c + T.UP * 0.035, z * 0.3, sc.dark, "Furniture", n=40)


@part
def planter(sc, e):
    half, z, path = e["half_width"], sc.base(*e["path"][1]), e["path"]
    h = z + e["height"]
    T.extrude_outline("Planter", T.rounded_path_outline(path, half), z - 0.05 if z else 0, h, sc.concrete)
    T.extrude_outline("Soil", T.rounded_path_outline(path, half - 0.08), h - 0.1, h + 0.012, sc.plain("Soil", (0.02, 0.012, 0.008), 1.0), bevel=0)
    pts = [V((*p, 0)) for p in path]
    length = sum((b - a).length for a, b in zip(pts, pts[1:]))
    n = max(3, int(length * half * 2 * e["density"]))
    for i in range(n):
        s = (i + sc.rng.random()) / n * (len(pts) - 1)
        k = min(int(s), len(pts) - 2)
        d = (pts[k + 1] - pts[k]).normalized()
        p = pts[k].lerp(pts[k + 1], s - k) + V((-d.y, d.x, 0)) * sc.rng.uniform(-1, 1) * max(0.05, half - 0.25) + T.UP * h
        T.plant(p, e["leaf_size"] * sc.rng.uniform(0.75, 1.25), leaves(sc, sc.rng.choice(e["plants"])), sc.rng.randint(9, 14), sc.rng)


@part
def potted_plant(sc, e):
    c = V((*e["center"], sc.base(*e["center"])))
    r = 0.2 + 0.08 * e["size"]
    T.cylinder("Pot", c, c + T.UP * r * 1.9, r, sc.concrete, "Furniture", n=48, bevel=0.04)
    T.plant(c + T.UP * r * 1.85, e["size"], leaves(sc, e["kind"]), e["leaves"], sc.rng, upright=0.6)
