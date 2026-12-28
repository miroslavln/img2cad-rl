"""Ground and far scenery."""

import math

from mathutils import noise

from scene_gen.parts.interior import arch
from scene_gen.scene import T, V, part


def fan(sc, r0, ratio_to, nu, nv, height, half=0.95):
    """Grid of points spreading out from the viewer, so detail is even across the picture; returns vertices and faces."""
    cam = sc.spec["camera"]
    (x0, y0, _), yaw = cam["position"], cam["yaw"]
    grow, vs = ratio_to / r0, []
    for j in range(nv + 1):
        r = r0 * grow ** (j / nv)
        for i in range(nu + 1):
            a = yaw - half + 2 * half * i / nu
            x, y = x0 + r * math.sin(a), y0 + r * math.cos(a)
            vs.append((x, y, height(x, y)))
    w = nu + 1
    return vs, [(j * w + i, j * w + i + 1, (j + 1) * w + i + 1, (j + 1) * w + i) for j in range(nv) for i in range(nu)]


@part
def desert(sc, e):
    """Sand with dunes and distant mesas. Later parts can ask `sc.ground(x, y)` for its height."""
    g, sd = e["ground"], e["rock_seed"] * 1.37
    def height(x, y):
        q = V((x + sd * 7, y, 0))
        r = math.hypot(x, y)
        ph = (q.x * 0.028 + q.y * 0.034 + 0.9 * noise.noise(q / 38)) % 1.0
        z = g + e["dunes"] * (ph / 0.74 if ph < 0.74 else (1 - ph) / 0.26) ** 1.4 * (0.6 + 0.5 * noise.noise(q / 55)) * max(0.25, 1 - r / 260) + 0.4 * noise.noise(q / 14)
        for m in e["mesas"]:
            (cx, cy), (rx, ry), h = m["center"], m["radius"], m["height"]
            d = math.hypot((x - cx) / rx, (y - cy) / ry)
            if d < 1.9:
                s = rx * 0.45
                w = d + 0.2 * noise.fractal(V((x / s, y / s, h)), 1.0, 2.1, 5)
                k = min(1, max(0, (1.12 - w) / 0.34))
                k = (math.floor(k * 4) + min(1, (k * 4 % 1) * 2.2)) / 4 if k < 1 else 1
                z = max(z, g + h * (k * 0.72 + min(1, max(0, (1.65 - w) / 1.0)) * 0.28) * (1 + 0.16 * noise.fractal(V((x / s, y / s, 7)), 0.8, 2, 4)))
        return z

    sc.ground, sc.ground_level, sc.rock_seed = height, g, sd
    clip = arch(sc, 1.0) if sc.tunnel else None
    near = max(sc.tunnel["window"]["left"][1], sc.tunnel["window"]["right"][1]) + 1.5 if clip else 1.0
    vs, faces = fan(sc, near * 0.8, 1120, 420, 260, height)
    if clip:  # nothing of the terrain inside the room
        beyond = lambda k: (V(vs[k]) - clip.l).dot(clip.normal) < -0.6
        faces = [f for f in faces if beyond(f[0]) and beyond(f[2])]
    cliff, sand = (sc.mat(m) for m in e["materials"])
    ob = T.add_mesh("Terrain", vs, faces, cliff, "Outside", smooth=True)
    ob.data.materials.append(sand)
    ob.data.polygons.foreach_set("material_index", [int(p.normal.z > 0.8 and p.center.z < g + 10) for p in ob.data.polygons])


@part
def rock_tower(sc, e):
    (x, y), (rx, ry), base = e["center"], e["radius"], sc.ground_level - 0.9
    seed = sc.rock_seed + sum(1 for q in sc.spec["items"][: sc.spec["items"].index(e)] if q["type"] == "rock_tower")
    high, c = e["height"] + 0.9, V((x, y, 0))

    def surface(s, t):
        a, h = 2 * math.pi * s, min(1, t / 0.8)
        k = (1 - e["lean"] * h) * (1 if t < 0.8 else 1 - (t - 0.8) / 0.2)
        wob = 1 + 0.22 * noise.noise(V((math.cos(a) * 1.3, math.sin(a) * 1.3, seed)))
        crown = 0.12 * high * noise.noise(V((math.cos(a) * k * 2.2, math.sin(a) * k * 2.2, seed + 4)))
        return V((x + math.cos(a) * rx * k * wob, y + math.sin(a) * ry * k * wob, base + (high + crown) * h ** 0.9))

    out = lambda p: ((V((p.x, p.y, 0)) - c).normalized() + V((0, 0, 0.25 if p.z < base + high - 0.6 else 1.0))).normalized()
    m = sc.mat(e["material"])
    T.rock_sheet("Butte", surface, 120, 70, m, out, min(1.2, 0.3 + rx * 0.2), 1.1 + rx * 0.35, seed, col="Outside", strata=0.55)


@part
def dome(sc, e):
    x, y, r, n, shell = *e["center"], e["radius"], 32, sc.mat(e["material"])
    z = sc.ground(x, y) - 0.4
    prof = [(r * math.cos(a), r * math.sin(a)) for a in (i * math.pi / 2 / 9 for i in range(10))]
    v = [(x + p * math.cos(2 * math.pi * k / n), y + p * math.sin(2 * math.pi * k / n), z + h) for p, h in prof for k in range(n)]
    T.add_mesh("Dome", v, [(i * n + k, i * n + (k + 1) % n, (i + 1) * n + (k + 1) % n, (i + 1) * n + k) for i in range(9) for k in range(n)], shell, "Outside", smooth=True)
    for i in (0, 3, 6):
        T.curve("DomeRib", [V(q) for q in v[i * n : (i + 1) * n]], r * 0.012, sc.dark, "Outside", cyclic=True, resolution=1)
