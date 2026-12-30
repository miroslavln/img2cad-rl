"""What makes a place whole: a two-level beach house, trees and woods, promenade furniture, tableware and litter."""

import math

import bpy
from mathutils import Matrix, noise

from scene_gen.parts.beach import blocks, bulb_mesh, place, shape, umbrella
from scene_gen.parts.venue import lathe, put_model, stool_mesh
from scene_gen.scene import T, V, part

GLASS = {"green": (0.012, 0.05, 0.016), "brown": (0.045, 0.017, 0.006), "clear": (0.34, 0.37, 0.36), "red": (0.22, 0.012, 0.01), "amber": (0.42, 0.16, 0.02), "blue": (0.02, 0.09, 0.26)}


def copies(sc, key, make, matrices, col):
    """One mesh shown in many places."""
    def once():
        ob = make()
        me = ob.data
        bpy.data.objects.remove(ob)
        return me
    me = sc.once(key, once)
    for m in matrices:
        o = bpy.data.objects.new(str(key[0]), me)
        o.matrix_world = m
        T.collection(col).objects.link(o)


def bottle(sc, tone):
    r = 0.036
    return lathe("ShelfBottle", [(0, 0), (r, 0), (r, 0.17), (r * 0.75, 0.205), (0.014, 0.235), (0.013, 0.29), (0.016, 0.292), (0.016, 0.305), (0, 0.305)], sc.plain(f"Glass_{tone}", GLASS[tone], 0.07), Matrix(), "Venue", 14)


def rails(length, height, n):
    """Boxes of a timber railing along local x."""
    k = max(1, round(length / 1.45))
    return [(length * i / k - 0.035, length * i / k + 0.035, -0.035, 0.035, -0.25, height) for i in range(k + 1)] + [(0, length, 0.035, 0.06, height * (j + 0.8) / (n + 0.4) - 0.05, height * (j + 0.8) / (n + 0.4) + 0.05) for j in range(n)] + [(-0.04, length + 0.04, -0.07, 0.07, height, height + 0.035)]


def braced(sc, length, height, mat, m, fairy=None):
    """Railing with slanted struts between two rails; `fairy` is the material of tiny lights along its top."""
    k = max(1, round(length / 1.45))
    w = length / k
    blocks("BracedRail", [(-0.04, length + 0.04, -0.05, 0.05, height - 0.04, height + 0.03), (-0.04, length + 0.04, -0.035, 0.035, 0.04, 0.12)] + [(w * i - 0.035, w * i + 0.035, -0.035, 0.035, -0.25, height) for i in range(k + 1)], mat, m, "Venue", 0.004)
    for i in range(k):
        a, b = V((w * i, 0, 0.1 if i % 2 else height - 0.05)), V((w * (i + 1), 0, height - 0.05 if i % 2 else 0.1))
        blocks("Strut", [(0, (b - a).length, -0.028, 0.028, -0.038, 0.038)], mat, m @ Matrix.Translation(a) @ (b - a).to_track_quat("X", "Z").to_matrix().to_4x4(), "Venue", 0.004)
    if fairy:
        me = sc.once(("BulbMesh", fairy), lambda: bulb_mesh(sc.mat(fairy)))
        for i in range(int(length / 0.11)):
            o = bpy.data.objects.new("Fairy", me)
            o.matrix_world = m @ Matrix.Translation((0.11 * i, 0.06, height + 0.02 - 0.03 * math.sin(math.pi * (0.11 * i % w) / w))) @ Matrix.Scale(0.42, 4)
            T.collection("Lights").objects.link(o)


@part
def beach_house(sc, e):
    """Timber bar with a terrace on its roof. Local x runs along the front, which faces local +y."""
    (lx, ly), h, rng = e["size"], e["height"], sc.rng
    m = place(e["center"], e["yaw"], sc.base(*e["center"]))
    frame, clad, wood, x, y = sc.mat(e["frame"]), sc.mat(e["cladding"]), sc.mat(e["wood"]), lx / 2, ly / 2
    put = lambda name, items, mat, bevel=0.004: blocks(name, items, mat, m, "Venue", bevel)
    n = max(2, round(lx / 2.3))
    xs = [-x + lx * i / n for i in range(n + 1)]
    put("HousePosts", [(q - 0.06, q + 0.06, s * (y - 0.08) - 0.06, s * (y - 0.08) + 0.06, -0.5, h - 0.2) for q in xs for s in (-1, 1)], frame)
    put("HouseBeams", [(-x - 0.1, x + 0.1, s * (y - 0.08) - 0.05, s * (y - 0.08) + 0.05, h - 0.4, h - 0.2) for s in (-1, 1)], frame)
    put("Joists", [(-x + lx * (i + 0.5) / round(lx / 0.45) - 0.025, -x + lx * (i + 0.5) / round(lx / 0.45) + 0.025, -y, y + 0.25, h - 0.2, h - 0.04) for i in range(round(lx / 0.45))], wood)
    put("TerraceBoards", [(-x - 0.1, x + 0.1, -y + (ly + 0.3) * i / round(ly / 0.13), -y + (ly + 0.3) * (i + 1) / round(ly / 0.13) - 0.008, h - 0.04, h) for i in range(round(ly / 0.13))], wood)
    put("Fascia", [(-x - 0.12, x + 0.12, y + 0.25, y + 0.29, h - 0.24, h + 0.02), (-x - 0.14, -x - 0.1, -y, y + 0.25, h - 0.24, h + 0.02), (x + 0.1, x + 0.14, -y, y + 0.25, h - 0.24, h + 0.02)], frame)
    walls = []  # horizontal cladding: back and both ends
    for i in range(int((h - 0.4) / 0.145)):
        z0, z1 = i * 0.145, i * 0.145 + 0.139
        walls += [(-x, x, -y + 0.0, -y + 0.028, z0, z1), (-x - 0.028, -x, -y, y - 1.1, z0, z1), (x, x + 0.028, -y, y - 1.1, z0, z1)]
    put("Cladding", walls, clad)
    # counter of upright slats with a thick timber top
    c0, c1, cy = -x + 0.35, x - 1.5, y - 0.75
    k = round((c1 - c0) / 0.095)
    put("CounterSlats", [(c0 + (c1 - c0) * i / k, c0 + (c1 - c0) * i / k + 0.086, cy, cy + rng.uniform(0.02, 0.032), 0.06, 1.04) for i in range(k)], wood)
    put("CounterBody", [(c0, c1, cy - 0.5, cy - 0.005, 0.02, 1.04)], sc.dark, 0)
    put("CounterTop", [(c0 - 0.06, c1 + 0.06, cy - 0.56 + 0.17 * i, cy - 0.56 + 0.17 * i + 0.165, 1.04, 1.1) for i in range(4)], wood, 0.008)
    # shelves, bottles and fridges on the back wall
    tones, where, taps = list(GLASS), {t: [] for t in GLASS}, []
    split = c0 + (c1 - c0) * 0.62
    put("BackShelves", [(c0, split, -y + 0.03, -y + 0.3, z - 0.03, z) for z in (1.15, 1.52, 1.89)] + [(q - 0.015, q + 0.015, -y + 0.03, -y + 0.3, 0.9, 2.1) for q in (c0, (c0 + split) / 2, split)] + [(c0, split, -y + 0.03, -y + 0.6, 0.85, 0.9)], wood)
    for z in (1.15, 1.52, 1.89):
        q, tone = c0 + 0.08, rng.choice(tones)
        while q < split - 0.08:
            if rng.random() < 0.25:
                tone = rng.choice(tones)
            if rng.random() < 0.9:
                where[tone].append(m @ Matrix.Translation((q, -y + 0.16 + rng.uniform(-0.05, 0.06), z)) @ Matrix.Diagonal((1, 1, rng.uniform(0.75, 1.0), 1)))
            q += rng.uniform(0.078, 0.1)
    for q in range(3):
        f0 = split + 0.15 + q * 0.72
        if f0 + 0.68 > c1:
            break
        put("FridgeBody", [(f0, f0 + 0.68, -y + 0.05, -y + 0.6, 0.0, 1.95)], sc.dark_steel, 0.01)
        put("FridgeLight", [(f0 + 0.05, f0 + 0.63, -y + 0.6, -y + 0.605, 0.15, 1.7)], sc.plain("FridgeGlow", (0.75, 0.85, 0.9), 0.2, 0, lambda a, b, s: (setattr(s.inputs["Emission Color"], "default_value", (0.75, 0.88, 1, 1)), setattr(s.inputs["Emission Strength"], "default_value", 0.9))), 0)
        for z in (0.2, 0.55, 0.9, 1.25):
            put("FridgeShelf", [(f0 + 0.05, f0 + 0.63, -y + 0.605, -y + 0.68, z - 0.012, z)], sc.dark_steel, 0)
            tone = rng.choice(tones)
            where[tone] += [m @ Matrix.Translation((f0 + 0.09 + 0.075 * i, -y + 0.64, z)) @ Matrix.Scale(0.92, 4) for i in range(8)]
    for i in range(int((c1 - c0) / 0.9)):  # things left standing on the counter
        q = c0 + 0.4 + i * 0.9 + rng.uniform(-0.3, 0.3)
        where[rng.choice(tones)].append(m @ Matrix.Translation((q, cy - 0.35 + rng.uniform(-0.1, 0.25), 1.1)))
        taps.append((q + 0.25, cy - 0.3, 1.1))
    for tone, ms in where.items():
        copies(sc, ("ShelfBottle", tone), lambda tone=tone: bottle(sc, tone), ms, "Venue")
    put("Tills", [(a - 0.15, a + 0.15, b - 0.1, b + 0.05, z, z + rng.uniform(0.12, 0.3)) for a, b, z in taps[1::3]], sc.dark, 0.01)
    for i in range(max(2, round(lx / 2.6))):  # basket lamps under the terrace
        q = m @ V((c0 + (c1 - c0) * (i + 0.5) / max(2, round(lx / 2.6)), cy + 0.1, h - 0.75))
        shade = [(0.03, 0.2), (0.09, 0.17), (0.16, 0.08), (0.18, 0.0), (0.172, 0.0), (0.15, 0.08), (0.08, 0.16), (0.02, 0.19)]
        lathe("BasketLamp", shade, sc.mat(e["shade"]), Matrix.Translation(q), "Venue", 24)
        T.cylinder("LampCord", q + V((0, 0, 0.19)), q + V((0, 0, 0.6)), 0.005, sc.dark, "Venue", n=6)
        lathe("LampBulb", [(0, -0.01), (0.03, 0.02), (0.03, 0.05), (0, 0.09)], sc.mat(e["strip"], power=6.0), Matrix.Translation(q), "Lights", 12)
    sc.lamp("HouseLamp", m @ V((0, 0, h - 0.5)), e["glow"], sc.color(e["strip"]), min(lx, 4), m @ V((0, -y, 1)))
    seats = sc.once(("SlimStool", e["seat"], 0.76), lambda: stool_mesh(sc, 0.76, sc.mat(e["seat"])))
    for i in range(e["stools"]):
        seats.put(m @ place((c0 + 0.5 + i * (c1 - c0 - 1) / max(1, e["stools"] - 1) + rng.uniform(-0.1, 0.1), cy + 0.42 + rng.uniform(-0.05, 0.15)), rng.uniform(-0.4, 0.4), 0), "Venue")
    for q in e.get("props", []):  # models standing in or on the house, in its own coordinates
        put_model(sc, q["asset"], m @ Matrix.Translation(q["at"]) @ Matrix.Rotation(q.get("yaw", 0.0), 4, "Z") @ Matrix.Rotation(q.get("tilt", 0.0), 4, "X") @ Matrix.Scale(q.get("scale", 1.0), 4), q.get("pieces"), q.get("tint"))
    # terrace: railing, parasols, tables, outside stair
    front = m @ Matrix.Translation((-x - 0.1, y + 0.2, h))
    if e.get("braced"):
        braced(sc, lx + 0.2, 0.98, frame, front, e.get("fairy"))
    else:
        blocks("TerraceRailing", rails(lx + 0.2, 0.98, 3), frame, front, "Venue", 0.004)
    if e.get("flood"):  # coloured floodlights turned up at the railing
        k = round(lx / 1.6)
        for i in range(k):
            q = -x + lx * (i + 0.5) / k
            put("FloodBar", [(q - 0.12, q + 0.12, y + 0.42, y + 0.47, h - 0.1, h - 0.05)], sc.dark)
            sc.lamp("Flood", m @ V((q, y + 0.75, h - 0.1)), e["flood_power"], sc.color(e["flood"]), 0.5, m @ V((q, y + 0.15, h + 0.6)))
    if e.get("counter_glow"):  # strip of light under the edge of the counter top
        put("CounterGlow", [(c0, c1, cy + 0.075, cy + 0.095, 1.015, 1.036)], sc.mat(e["counter_glow"]), 0)
    for i, name in enumerate(e.get("shelf_glow") or []):  # lit panels behind the bottles
        w = (split - c0) / len(e["shelf_glow"])
        put("ShelfGlow", [(c0 + w * i + 0.02, c0 + w * (i + 1) - 0.02, -y + 0.029, -y + 0.034, z, z + 0.33) for z in (1.15, 1.52, 1.89)], sc.mat(name), 0)
        sc.lamp("ShelfLamp", m @ V((c0 + w * (i + 0.5), -y + 0.5, 2.25)), 14, sc.color(name), 1.2, m @ V((c0 + w * (i + 0.5), cy, 1.0)))
    for s in (-1, 1):
        blocks("TerraceRailing", rails(ly + 0.2, 0.98, 3), frame, m @ Matrix.Translation((s * (x + 0.08), -y, h)) @ Matrix.Rotation(math.pi / 2, 4, "Z"), "Venue", 0.004)
    for i in range(e["parasols"]):
        q = V((-x + lx * (i + 0.5) / e["parasols"], y - 1.5, h))
        umbrella(sc, e["umbrella"], m @ q)
        put("TerraceTable", [(q.x - 0.4, q.x + 0.4, q.y - 0.3 + 0.12 * j, q.y - 0.3 + 0.12 * j + 0.112, h + 0.72, h + 0.755) for j in range(5)] + [(q.x + a * 0.34 - 0.03, q.x + a * 0.34 + 0.03, q.y + b * 0.24 - 0.03, q.y + b * 0.24 + 0.03, h, h + 0.72) for a in (-1, 1) for b in (-1, 1)], frame)
    if e["stairs"]:
        k = round(h / 0.18)
        put("StairTreads", [(x + 0.15 + 0.26 * i, x + 0.43 + 0.26 * i, y - 1.2, y - 0.2, h - h * (i + 1) / k - 0.04, h - h * (i + 1) / k) for i in range(k)], wood)
        for w in (y - 1.2, y - 0.2):
            a, b = m @ V((x + 0.1, w, h - 0.12)), m @ V((x + 0.26 * k + 0.2, w, 0))
            d = b - a
            blocks("Stringer", [(0, d.length, -0.025, 0.025, -0.12, 0.12)], frame, Matrix.Translation(a) @ d.to_track_quat("X", "Z").to_matrix().to_4x4(), "Venue", 0.004)


@part
def counter(sc, e):
    """Free-standing stall: upright planks all round, slatted top, dark inside."""
    (lx, ly, h), rng, m = e["size"], sc.rng, place(e["center"], e["yaw"], sc.base(*e["center"]))
    x, y, wood = lx / 2, ly / 2, sc.mat(e["material"])
    blocks("StallBody", [(-x + 0.03, x - 0.03, -y + 0.03, y - 0.03, 0.02, h - 0.06)], sc.dark, m, "Venue")
    slats = []
    for i in range(round(lx / 0.1)):
        a, w = -x + 0.1 * i * lx / 0.1 / round(lx / 0.1), lx / round(lx / 0.1) - 0.007
        slats += [(a, a + w, s * y - 0.012, s * y + rng.uniform(0.01, 0.02), rng.uniform(0.02, 0.05), h - 0.05) for s in (-1, 1)]
    for i in range(round(ly / 0.1)):
        a, w = -y + i * ly / round(ly / 0.1), ly / round(ly / 0.1) - 0.007
        slats += [(s * x - 0.012, s * x + rng.uniform(0.01, 0.02), a, a + w, rng.uniform(0.02, 0.05), h - 0.05) for s in (-1, 1)]
    blocks("StallSlats", slats, wood, m, "Venue", 0.004)
    n = max(3, round((ly + 0.14) / 0.17))
    blocks("StallTop", [(-x - 0.08 - rng.uniform(0, 0.015), x + 0.08, -y - 0.07 + (ly + 0.14) * i / n, -y - 0.07 + (ly + 0.14) * (i + 1) / n - 0.006, h - 0.05, h) for i in range(n)], sc.mat(e["top"]), m, "Venue", 0.006)


# ---------------------------------------------------------------- trees
def crown_mesh(sc, seed, mat, bark, leaf=0.085, clumps=46, each=130):
    """Broad-leaved tree 1 m wide and high at scale 1 (scaled on placement): trunk, limbs and clumps of leaves."""
    import random

    rng, polys = random.Random(f"tree{seed}"), []
    centres = []
    while len(centres) < clumps:
        p = V([rng.gauss(0, 1) for _ in range(3)]).normalized() * rng.uniform(0.45, 1.0)
        if p.z > -0.55:
            centres.append(V((p.x * 0.48, p.y * 0.48, 0.64 + p.z * 0.36)))
    size = leaf / 4
    for c in centres:
        r = rng.uniform(0.09, 0.15)
        for _ in range(each):
            d = V([rng.gauss(0, 1) for _ in range(3)]).normalized()
            p, out = c + d * r * rng.uniform(0.55, 1.0) ** 0.5, (d + V((0, 0, 0.6)) + V([rng.uniform(-0.6, 0.6) for _ in range(3)])).normalized()
            a = out.orthogonal().normalized()
            b, q = out.cross(a), size * rng.uniform(0.7, 1.3)
            polys.append([p - a * q, p - b * q * 0.5, p + a * q, p + b * q * 0.5])
    ob = shape("TreeCrown", polys, mat, "Plants")
    n = len(polys)
    vs, fs = [], []
    def limb(a, b, r0, r1):
        t, k = (b - a).to_track_quat("Z", "Y").to_matrix(), len(vs)
        for j in range(5):
            q = a.lerp(b, j / 4) + V((rng.uniform(-1, 1), rng.uniform(-1, 1), 0)) * 0.012 * (0 < j < 4)
            vs.extend(q + t @ V((math.cos(i * math.pi / 3), math.sin(i * math.pi / 3), 0)) * (r0 + (r1 - r0) * j / 4) for i in range(6))
        fs.extend((k + j * 6 + i, k + j * 6 + (i + 1) % 6, k + (j + 1) * 6 + (i + 1) % 6, k + (j + 1) * 6 + i) for j in range(4) for i in range(6))
    fork = V((0, 0, 0.36))
    limb(V((0, 0, -0.06)), fork, 0.028, 0.02)
    for c in centres[::4]:
        limb(fork - V((0, 0, rng.uniform(0, 0.08))), c, 0.013, 0.003)
    trunk = T.add_mesh("TreeTrunk", vs, fs, bark, "Plants", True)
    with bpy.context.temp_override(active_object=ob, selected_editable_objects=[ob, trunk], selected_objects=[ob, trunk], object=ob):
        bpy.ops.object.join()
    ob.name = "Tree"
    return ob


def trees(sc, places, leaf, bark, col="Outside"):
    """`places` holds (x, y, height, width)."""
    for v in range(4):
        ms = [Matrix.Translation((x, y, sc.base(x, y))) @ Matrix.Rotation(sc.rng.uniform(0, 6.28), 4, "Z") @ Matrix.Diagonal((w, w, h, 1)) for x, y, h, w in places[v::4]]
        copies(sc, ("Tree", v, leaf, bark), lambda v=v: crown_mesh(sc, v, sc.mat(leaf), sc.mat(bark)), ms, col)


@part
def tree(sc, e):
    trees(sc, [(*e["center"], e["height"], e["width"])], e["leaves"], e["bark"], "Plants")


@part
def woods(sc, e):
    """Trees scattered over a rectangle, thinner at its edge."""
    (lx, ly), m, out, tries = e["size"], place(e["center"], e["yaw"], 0), [], 0
    while len(out) < e["count"] and tries < e["count"] * 30:
        tries += 1
        a, b = sc.rng.uniform(-1, 1), sc.rng.uniform(-1, 1)
        p = m @ V((a * lx / 2, b * ly / 2, 0))
        if max(abs(a), abs(b)) > sc.rng.uniform(0.75, 1.1) or any(math.hypot(p.x - q[0], p.y - q[1]) < e["height"] * 0.33 for q in out):
            continue
        h = e["height"] * sc.rng.uniform(0.6, 1.25)
        out.append((p.x, p.y, h, h * sc.rng.uniform(0.7, 1.05)))
    if not e.get("models"):
        return trees(sc, out, e["leaves"], e["bark"])
    for i, (x, y, h, _) in enumerate(out):  # downloaded trees or shrubs; `tall` is the natural height of each
        q = e["models"][i % len(e["models"])]
        put_model(sc, q["asset"], Matrix.Translation((x, y, sc.base(x, y) - 0.03)) @ Matrix.Rotation(sc.rng.uniform(0, 6.28), 4, "Z") @ Matrix.Scale(h / q["tall"], 4), q.get("pieces"), q.get("tint"), "Outside")


# ---------------------------------------------------------------- promenade
@part
def promenade(sc, e):
    """Paved walk with a low wall on its local +y side, lamp posts and benches."""
    (lx, ly), h = e["size"], e["height"]
    m, rng = place(e["center"], e["yaw"], sc.base(*e["center"])), sc.rng
    slabs = []
    for i in range(round(lx / 1.2)):
        for j in range(round(ly / 1.2)):
            z = h + rng.uniform(-0.004, 0.004)
            slabs.append((-lx / 2 + 1.2 * i, -lx / 2 + 1.2 * i + 1.19, -ly / 2 + 1.2 * j, -ly / 2 + 1.2 * j + 1.19, h - 1.5, z))
    blocks("Paving", slabs, sc.mat(e["paving"]), m, "Outside", 0)
    k = round(lx / 2.4)
    blocks("WalkWall", [(-lx / 2 + 2.4 * i, -lx / 2 + 2.4 * i + 2.39, ly / 2, ly / 2 + 0.35, -1.5, h + 0.42) for i in range(k)], sc.mat(e["wall"]), m, "Outside", 0.02)
    blocks("WalkCoping", [(-lx / 2 + 2.4 * i, -lx / 2 + 2.4 * i + 2.385, ly / 2 - 0.05, ly / 2 + 0.4, h + 0.42, h + 0.5) for i in range(k)], sc.concrete, m, "Outside", 0.012)
    for i in range(int(lx / 12)):
        p = m @ V((-lx / 2 + 6 + 12 * i, -ly / 2 + 0.5, h))
        if e.get("models"):
            put_model(sc, "street_lamp_01", Matrix.Translation(p) @ Matrix.Rotation(e["yaw"], 4, "Z"), None, None, "Outside")
            put_model(sc, "modular_street_seating", m @ Matrix.Translation((-lx / 2 + 9 + 12 * i, -ly / 2 + 0.7, h)), e["models"], None, "Outside")
            if i % 3 == 1:
                put_model(sc, "metal_trash_can", m @ Matrix.Translation((-lx / 2 + 7.2 + 12 * i, -ly / 2 + 0.6, h)), e["bins"], None, "Outside")
            continue
        T.cylinder("LampPost", p, p + V((0, 0, 4.2)), 0.05, sc.dark, "Outside", n=14)
        T.cylinder("LampFoot", p, p + V((0, 0, 0.5)), 0.085, sc.dark, "Outside", n=14, bevel=0.02)
        lathe("LampGlobe", [(0.16 * math.sin(math.pi * a / 12), 4.34 - 0.16 * math.cos(math.pi * a / 12)) for a in range(13)], sc.plain("LampGlass", (0.8, 0.8, 0.76), 0.25), Matrix.Translation(p), "Outside", 20)
        q = m @ Matrix.Translation((-lx / 2 + 9 + 12 * i, -ly / 2 + 0.6, h))
        blocks("BenchWood", [(-0.85, 0.85, 0.1 * j, 0.1 * j + 0.085, 0.42, 0.455) for j in range(5)] + [(-0.85, 0.85, -0.05, -0.015, 0.55 + 0.12 * j, 0.65 + 0.12 * j) for j in range(3)], sc.mat(e["bench"]), q, "Outside", 0.006)
        blocks("BenchIron", [(a - 0.025, a + 0.025, 0.02, 0.46, 0.38, 0.42) for a in (-0.65, 0.65)] + [(a - 0.025, a + 0.025, b, b + 0.05, 0, 0.9 if b < 0 else 0.4) for a in (-0.65, 0.65) for b in (-0.02 - 0.05, 0.4)], sc.dark, q, "Outside", 0.004)


# ---------------------------------------------------------------- small things
def clear_glass(sc):
    def build(n, l, b):
        b.inputs["Alpha"].default_value = 0.16  # thin walls: mostly see-through with highlights, without the dark edges of solid glass
    return sc.plain("DrinkGlass", (0.96, 0.98, 0.98), 0.02, 0.0, build)


@part
def tableware(sc, e):
    """Drinks, bottles, a menu, an ashtray and napkins scattered on table tops `height` above the floor."""
    rng = sc.rng
    for x, y in e["at"]:
        z, used = sc.base(x, y) + e["height"], []
        for i in range(rng.randint(3, 6)):
            for _ in range(20):
                a, r = rng.uniform(0, 6.28), e["spread"] * math.sqrt(rng.random())
                p = V((x + r * math.cos(a), y + r * math.sin(a), z))
                if all((p - q).length > 0.12 for q in used):
                    break
            used.append(p)
            m = Matrix.Translation(p) @ Matrix.Rotation(rng.uniform(0, 6.28), 4, "Z")
            kind = rng.choice(("glass", "glass", "beer", "bottle", "menu", "ashtray", "napkins")) if i else "glass"
            if kind in ("glass", "beer"):
                h, r0, r1 = (0.15, 0.028, 0.036) if kind == "glass" else (0.17, 0.031, 0.04)
                lathe("DrinkGlass", [(0, 0), (r0, 0), (r1, h), (r1 - 0.002, h), (r0 - 0.001, 0.01), (0, 0.01)], clear_glass(sc), m, "Venue", 20)
                f = rng.uniform(0.25, 0.85)
                lathe("Drink", [(0, 0.012), (r0 - 0.002, 0.012), (r0 + (r1 - r0) * f - 0.003, h * f), (0, h * f)], sc.plain(*(("Beer", (0.62, 0.3, 0.04), 0.1) if kind == "beer" else ("Juice", (0.75, 0.2, 0.02), 0.12))), m, "Venue", 20)
                if kind == "beer":
                    lathe("Froth", [(0, h * f), (r0 + (r1 - r0) * f - 0.003, h * f), (r1 - 0.004, h * f + 0.016), (0, h * f + 0.02)], sc.plain("Froth", (0.85, 0.82, 0.72), 0.8), m, "Venue", 20)
                elif rng.random() < 0.6:
                    T.cylinder("Straw", m @ V((-0.01, 0, 0.02)), m @ V((0.045, 0.01, 0.21)), 0.003, sc.plain("DrinkStraw", (0.7, 0.68, 0.6), 0.5), "Venue", n=8)
            elif kind == "bottle":
                copies(sc, ("ShelfBottle", "green"), lambda: bottle(sc, "green"), [m @ Matrix.Scale(0.82, 4)], "Venue")
            elif kind == "menu":
                blocks("Menu", [(-0.075, 0.075, -0.11, 0.11, 0.001, 0.007)], sc.plain("MenuCard", (0.05, 0.035, 0.025), 0.6), m, "Venue", 0.001)
            elif kind == "ashtray":
                lathe("Ashtray", [(0, 0.008), (0.035, 0.008), (0.045, 0.03), (0.053, 0.03), (0.048, 0), (0, 0)], sc.plain("Tin", (0.4, 0.4, 0.4), 0.3, 0.8), m, "Venue", 24)
            else:
                blocks("NapkinBox", [(-0.06, 0.06, -0.04, 0.04, 0, 0.09)], sc.mat(e["wood"]), m, "Venue", 0.003)
                blocks("Napkins", [(-0.05, 0.05, -0.012 + 0.006 * j, -0.008 + 0.006 * j, 0.05, 0.12) for j in range(4)], sc.plain("Paper", (0.8, 0.79, 0.76), 0.9), m, "Venue", 0)


@part
def litter(sc, e):
    """Dry leaves, needles, straws and pebbles lying about."""
    rng, dry, stones, (lx, ly), m = sc.rng, [], [], e["size"], place(e["center"], e["yaw"], 0)
    for _ in range(e["count"]):
        p = m @ V((rng.uniform(-0.5, 0.5) * lx, rng.uniform(-0.5, 0.5) * ly, 0))
        if noise.noise(V((p.x * 0.8, p.y * 0.8, 3))) < rng.uniform(-0.3, 0.35):  # lies in drifts
            continue
        z, a, kind = sc.base(p.x, p.y) + 0.004, rng.uniform(0, 6.28), rng.random()
        d, s = V((math.cos(a), math.sin(a), 0)), V((-math.sin(a), math.cos(a), 0))
        c = V((p.x, p.y, z))
        if kind < 0.3:  # leaf, curled
            q = rng.uniform(0.012, 0.03)
            dry += [[c - d * q, c - s * q * 0.5 + V((0, 0, q * 0.4)), c + d * q + V((0, 0, q * rng.uniform(0, 0.6)))], [c - d * q, c + d * q + V((0, 0, q * 0.3)), c + s * q * 0.5 + V((0, 0, q * 0.4))]]
        elif kind < 0.85:  # needle or straw
            q, w = rng.uniform(0.03, 0.09), rng.uniform(0.0008, 0.0016)
            dry.append([c - d * q - s * w, c - d * q + s * w, c + d * q + s * w + V((0, 0, 0.004)), c + d * q - s * w + V((0, 0, 0.004))])
        else:
            q = rng.uniform(0.004, 0.012)
            ring = [c + (d * math.cos(t) + s * math.sin(t) * 0.8) * q for t in (0, 1.05, 2.1, 3.14, 4.2, 5.24)]
            stones += [[ring[i], ring[(i + 1) % 6], c + V((0, 0, q * 0.7))] for i in range(6)]
    for name, polys, mat in (("DryLitter", dry, sc.mat(e["material"])), ("Pebbles", stones, sc.plain("Pebble", (0.32, 0.29, 0.25), 0.8))):
        if polys:
            shape(name, polys, mat, "Venue")
