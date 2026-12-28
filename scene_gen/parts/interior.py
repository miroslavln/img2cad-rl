"""Parts of an arched room: walls, ribs, window, floor, pipes and cables."""

import math

from scene_gen.scene import T, V, part
from scene_gen.common import lerp
from scene_gen.tunnel import arch_at, wall_point


def arch(sc, s):
    a = arch_at(sc.tunnel, s)
    return T.Arch(a["left"], a["right"], a["apex"], a["spring"])


def wall(sc, e, s, h, inset=None):
    return V(wall_point(sc.tunnel, e["side"], s, h, e["inset"] if inset is None else inset))


def rib_section(sh):
    d = sh["rib_depth"]
    return [(-0.05, -d / 2), (0.45, -d / 2), (0.45, d / 2), (0.18, d / 2), (0.18, d / 3), (0.05, d / 3), (0.05, d / 2), (-0.05, d / 2)][::-1]


@part
def tunnel(sc, e):
    sh = sc.tunnel = e
    nu, nv = (210, 230) if sh["wall"] == "rock" else (60, 120)
    rows = [arch(sc, i / nu) for i in range(nu + 1)]
    grow = 0.42 if sh["wall"] == "rock" else 0.12
    ribs = [*sh["ribs"], 1.0]
    surface = lambda s, t: rows[round(s * nu)].point(t, grow)

    def inward(p):
        d = V((0, p.y, 3.0)) - p
        d.z *= min(1.0, max(0.0, p.z) / 2.5)
        return d.normalized()

    taper = (lambda s, t: min(1.0, 0.12 + min(abs(s - r) for r in ribs) / 0.05)) if sh["wall"] == "rock" else None
    amp, scale = (sh["relief"], sh["rock_scale"]) if sh["wall"] == "rock" else (0.0, 2.0)
    T.rock_sheet("Wall", surface, nu, nv, sc.mat(e["material"]), inward, amp, scale, (sc.spec["seed"] * 0.731) % 50, taper=taper)
    for i, s in enumerate(sh["ribs"]):
        sc.element(f"{e['id']}_rib{i}", lambda s=s: T.rib(arch(sc, s), rib_section(sh), sc.dark_steel, bolt_mat=sc.bolt, bolts=40, bolt_at=(0.32, sh["rib_depth"] / 2)))


@part
def window(sc, e):
    sh, w, m = sc.tunnel, arch(sc, 1.0), e
    T.rib(w, rib_section(sh), sc.dark_steel, bolt_mat=sc.bolt, bolts=48, bolt_at=(0.32, sh["rib_depth"] / 2))
    T.rib(w, [(-0.16, -0.1), (-0.16, 0.05), (0.0, 0.05), (0.0, -0.1)], sc.dark)
    half, c = (w.r - w.l).length / 2, (w.l + w.r) / 2

    def top(x):  # height of the opening at distance x from its centre line
        return w.spring + (w.apex - w.spring) * math.sqrt(max(0.0, 1 - (x / half) ** 2))

    for f in m["vertical"]:
        x = (2 * f - 1) * half
        bend = lambda k: x * (1 + m["curve"] * math.sin(math.pi * k))
        T.curve("Mullion", [c + w.dir * bend(k / 10) + T.UP * top(x) * k / 10 for k in range(11)], 0.055, sc.dark, "Structure")
    for f in m["horizontal"]:
        z = f * w.apex
        r = half * math.sqrt(max(0.0, 1 - (max(0, z - w.spring) / (w.apex - w.spring)) ** 2))
        T.curve("Mullion", [c + w.dir * r * k / 10 + T.UP * (z + m["curve"] * 2 * (1 - (k / 10) ** 2)) for k in range(-10, 11)], 0.055, sc.dark, "Structure")
    if e["sill"] > 0.05:
        ends = [w.l + w.normal * 0.2, w.r + w.normal * 0.2]
        T.extrude_outline("Sill", T.rounded_path_outline([(p.x, p.y) for p in ends], 0.32), 0, e["sill"], sc.concrete, "Structure")


@part
def floor(sc, e):
    m = sc.mat(e["material"])
    a, b = arch(sc, 0), arch(sc, 1)
    out = 1.2  # reaches under the rock
    poly = [a.r + a.dir * out, b.r + b.dir * out, b.l - b.dir * out, a.l - a.dir * out]
    holes = [e for e in sc.spec["items"] if e["type"] == "floor_rings" and e["step"] > 0]
    if not holes:
        T.add_mesh("Floor", poly, [(0, 1, 2, 3)], m, "Structure")
        return
    c, r, n = V((*holes[0]["center"], 0)), holes[0]["radius"], 180

    def reach(d):  # distance from the ring centre to the floor's edge in direction d
        best = 1e9
        for p, q in zip(poly, poly[1:] + poly[:1]):
            e = q - p
            den = d.x * e.y - d.y * e.x
            if abs(den) > 1e-9:
                t = ((p.x - c.x) * e.y - (p.y - c.y) * e.x) / den
                k = ((p.x - c.x) * d.y - (p.y - c.y) * d.x) / den
                if t > 0 and -1e-6 <= k <= 1 + 1e-6:
                    best = min(best, t)
        return best

    # include the corners so the outline is exact
    angles = sorted([2 * math.pi * i / n for i in range(n)] + [math.atan2(p.y - c.y, p.x - c.x) % (2 * math.pi) for p in poly])
    dirs = [V((math.cos(t), math.sin(t), 0)) for t in angles]
    k = len(dirs)
    T.add_mesh("Floor", [c + d * r for d in dirs] + [c + d * reach(d) for d in dirs], [(k + i, k + (i + 1) % k, (i + 1) % k, i) for i in range(k)], m, "Structure")


@part
def floor_rings(sc, e):
    c, n = V((*e["center"], 0)), 160
    ring = [V((math.cos(2 * math.pi * i / n), math.sin(2 * math.pi * i / n), 0)) for i in range(n)]
    radii = [e["radius"] * (1 - 0.17 * i) for i in range(e["rings"])]
    floor = sc.mat(e["floor"])
    for i, r in enumerate(radii):
        z = -e["step"] * (i + 1)
        if e["step"] > 0:
            inner = radii[i + 1] if i + 1 < len(radii) else 0.0
            v = [c + d * r + T.UP * (z + e["step"]) for d in ring] + [c + d * r + T.UP * z for d in ring] + [c + d * inner + T.UP * z for d in ring]
            f = [(k * n + j, k * n + (j + 1) % n, (k + 1) * n + (j + 1) % n, (k + 1) * n + j) for k in (0, 1) for j in range(n)]
            T.add_mesh("Step", v, f, floor, "Structure")
        T.curve("RingLight", [c + d * (r + 0.004) + T.UP * (z + e["step"] + 0.003) for d in ring], 0.012, sc.mat(e["strip"], power=3.0), "Lights", cyclic=True, resolution=2)


@part
def pipe_run(sc, e):
    n = 6
    pts = [wall(sc, e, lerp(*e["s"], i / n), lerp(*e["h"], i / n)) for i in range(n + 1)]
    into = [wall(sc, e, e["s"][k], e["h"][k], -0.6) for k in (0, 1)]  # both ends turn into the wall
    T.pipe([into[0], *pts, into[1]], e["radius"], sc.mat(e["paint"]), sc.bolt, flanges=[0.08 + 0.84 * f for f in e["flanges"]])


@part
def pipe_riser(sc, e):
    foot = wall(sc, e, e["s"], 0.0)
    top = V((foot.x, foot.y, e["h"]))
    pts = [foot, top]
    if e["turn"]:
        end = wall(sc, e, e["s"] + e["turn"], e["h"])
        pts += [end, wall(sc, e, e["s"] + e["turn"], e["h"], -0.6)]
    else:
        pts.append(wall(sc, e, e["s"], e["h"], -0.6))
    paint = sc.mat(e["paint"])
    T.pipe(pts, e["radius"], paint, sc.bolt, flanges=[0.02, *e["flanges"]])
    if e["valve"]:
        room = (V((0, foot.y, 0)) - V((foot.x, foot.y, 0))).normalized()
        r = max(0.13, e["radius"] * 1.25)
        T.valve(foot + T.UP * 1.35, room + V((0, -0.35, 0)), e["radius"], r, e["radius"] + r * 1.1, paint, sc.mat("valve_red"))


@part
def pipe_loop(sc, e):
    a, b = (wall(sc, e, s, 0.0) for s in e["s"])
    up = T.UP * e["h"]
    paint = sc.mat(e["paint"])
    T.pipe([a, a + up, b + up, b], e["radius"], paint, sc.bolt, flanges=(0.02, 0.98))
    if e["valve"]:
        r = max(0.14, e["radius"] * 1.15)
        T.valve((a + b) / 2 + up, T.UP, e["radius"], r, e["radius"] + r * 1.4, paint, sc.mat("valve_red"))


@part
def cables(sc, e):
    pts = [wall(sc, e, lerp(*e["s"], i / 3), lerp(*e["h"], i / 3)) for i in range(4)]
    ms = [sc.plain("CableBlack", (0.015, 0.014, 0.013), 0.75), sc.plain("CableGrey", (0.045, 0.04, 0.036), 0.8)]
    k = e["clamps"]
    T.cable_bundle(pts, e["count"], e["spread"], e["radius"], ms, sag=e["sag"], seed=sc.spec["seed"], clamps=[(i + 1) / (k + 1) for i in range(k)], clamp_mat=sc.bolt)
