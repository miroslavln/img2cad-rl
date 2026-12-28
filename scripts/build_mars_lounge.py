"""Rebuild the Mars lounge concept image as an editable Blender scene, using `blender_env/structure_tools.py`.

    blender -b --factory-startup -P scripts/build_mars_lounge.py -- --out outputs/mars_lounge [--samples 64] [--scale 50]

Positions are pixel traces of the 2000x1116 image turned into 3D with an estimated camera (24 mm, 3.6 m high).
First run: python scripts/fetch_polyhaven_textures.py rock_face_03 rusty_metal_02 sand_03 concrete_floor_02
"""

import argparse
import importlib.util
import math
import os
import random
import sys
import time
from pathlib import Path

import bpy
from mathutils import Vector, noise

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("structure_tools", ROOT / "blender_env" / "structure_tools.py")
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="outputs/mars_lounge")
ap.add_argument("--samples", type=int, default=64)
ap.add_argument("--scale", type=int, default=50)
ap.add_argument("--view", default="photo", choices=["photo", "side"])
ap.add_argument("--no-save", action="store_true")
args = ap.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])
out = Path(args.out).resolve()
out.mkdir(parents=True, exist_ok=True)
t0 = time.time()
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
rng = random.Random(7)
V = Vector
cam = T.PhotoCamera(2000, 1116, 1333.0, 3.6, 510.0)
cam_ob = cam.create()


# ================================================================ materials
def material(name, color, rough=0.5, metal=0.0, build=None, haze=0.0):
    """Principled material; `build(nodes, links, bsdf)` adds texture; `haze` is the distance over which it fades into dust."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    n, l = m.node_tree.nodes, m.node_tree.links
    b = next(x for x in n if x.type == "BSDF_PRINCIPLED")
    o = next(x for x in n if x.type == "OUTPUT_MATERIAL")
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    if build:
        build(n, l, b)
    if haze:
        cd, em, mix = n.new("ShaderNodeCameraData"), n.new("ShaderNodeEmission"), n.new("ShaderNodeMixShader")
        k = n.new("ShaderNodeMath")
        k.operation, k.inputs[1].default_value = "MULTIPLY", -1 / haze
        e = n.new("ShaderNodeMath")
        e.operation, e.inputs[0].default_value = "POWER", math.e
        s = n.new("ShaderNodeMath")
        s.operation, s.inputs[0].default_value = "SUBTRACT", 1.0
        geo, sep, low = n.new("ShaderNodeNewGeometry"), n.new("ShaderNodeSeparateXYZ"), n.new("ShaderNodeMapRange")
        dust, dn, thick = n.new("ShaderNodeTexNoise"), n.new("ShaderNodeMapRange"), n.new("ShaderNodeMath")
        dust.inputs["Scale"].default_value, dust.inputs["Detail"].default_value = 0.012, 6
        low.interpolation_type = "SMOOTHSTEP"  # dust hangs in the low ground
        for key, val in (("From Min", -5.0), ("From Max", 22.0), ("To Min", 1.0), ("To Max", 0.0)):
            low.inputs[key].default_value = val
        for key, val in (("From Min", 0.35), ("From Max", 0.7), ("To Min", 0.55), ("To Max", 2.6)):
            dn.inputs[key].default_value = val
        l.new(geo.outputs["Position"], sep.inputs[0])
        l.new(sep.outputs["Z"], low.inputs[0])
        l.new(geo.outputs["Position"], dust.inputs["Vector"])
        l.new(dust.outputs[0], dn.inputs[0])
        thick.operation = "MULTIPLY_ADD"
        l.new(low.outputs[0], thick.inputs[0])
        l.new(dn.outputs[0], thick.inputs[1])
        thick.inputs[2].default_value = 0.62
        dist = n.new("ShaderNodeMath")
        dist.operation = "MULTIPLY"
        l.new(cd.outputs["View Distance"], dist.inputs[0])
        l.new(thick.outputs[0], dist.inputs[1])
        l.new(dist.outputs[0], k.inputs[0])
        l.new(k.outputs[0], e.inputs[1])
        l.new(e.outputs[0], s.inputs[1])
        em.inputs["Color"].default_value, em.inputs["Strength"].default_value = (0.9, 0.47, 0.165, 1), 1.05
        l.new(s.outputs[0], mix.inputs[0])
        l.new(b.outputs[0], mix.inputs[1])
        l.new(em.outputs[0], mix.inputs[2])
        l.new(mix.outputs[0], o.inputs["Surface"])
    return m


def noise_ramp(n, l, scale, stops, detail=8.0, rough=0.6, coord="Object", stretch=(1, 1, 1)):
    tc, mp = n.new("ShaderNodeTexCoord"), n.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = stretch
    tx, rp = n.new("ShaderNodeTexNoise"), n.new("ShaderNodeValToRGB")
    tx.inputs["Scale"].default_value, tx.inputs["Detail"].default_value, tx.inputs["Roughness"].default_value = scale, detail, rough
    l.new(tc.outputs[coord], mp.inputs[0])
    l.new(mp.outputs[0], tx.inputs["Vector"])
    l.new(tx.outputs["Fac"] if "Fac" in tx.outputs else tx.outputs[0], rp.inputs[0])
    e = rp.color_ramp.elements
    while len(e) < len(stops):
        e.new(0.5)
    for x, (p, c) in zip(e, stops):
        x.position, x.color = p, (*c, 1)
    return rp, tx


def bump(n, l, b, height, strength, dist):
    x = n.new("ShaderNodeBump")
    x.inputs["Strength"].default_value, x.inputs["Distance"].default_value = strength, dist
    l.new(height, x.inputs["Height"])
    l.new(x.outputs[0], b.inputs["Normal"])


TEX = Path(os.environ.get("BLENDER_ASSET_CACHE", Path.home() / ".cache" / "blender_rl_assets")) / "textures"


def scan(n, l, name, tile, kind="diff"):
    """Scanned texture projected from all sides, one repeat every `tile` metres; returns its colour socket."""
    tc, mp, im = n.new("ShaderNodeTexCoord"), n.new("ShaderNodeMapping"), n.new("ShaderNodeTexImage")
    mp.inputs["Scale"].default_value = (1 / tile,) * 3
    im.image = bpy.data.images.load(str(TEX / name / f"{kind}_2k.jpg"), check_existing=True)
    if kind != "diff":
        im.image.colorspace_settings.name = "Non-Color"
    im.projection, im.projection_blend = "BOX", 0.3
    l.new(tc.outputs["Object"], mp.inputs[0])
    l.new(mp.outputs[0], im.inputs[0])
    return im.outputs["Color"]


def times(n, l, a, b, kind="MULTIPLY", fac=1.0):
    """Mix two colours; either may be a socket or a plain colour."""
    m = n.new("ShaderNodeMixRGB")
    m.blend_type, m.inputs[0].default_value = kind, fac
    for i, x in ((1, a), (2, b)):
        if isinstance(x, tuple):
            m.inputs[i].default_value = (*x, 1)
        else:
            l.new(x, m.inputs[i])
    return m.outputs[0]


def scanned(name, tile, tint, depth, strength=1.0, after=None):
    def build(n, l, b):
        c = times(n, l, scan(n, l, name, tile), tint)
        l.new(after(n, l, c) if after else c, b.inputs["Base Color"])
        l.new(scan(n, l, name, tile, "rough"), b.inputs["Roughness"])
        bump(n, l, b, scan(n, l, name, tile, "disp"), strength, depth)
    return build


def rock_look(tint, tile, cracks=True):
    def shade(n, l, c):
        patch, _ = noise_ramp(n, l, 0.45, [(0.3, (0.5, 0.42, 0.4)), (0.52, (0.95, 0.92, 0.9)), (0.72, (1.4, 1.3, 1.2))], 9, 0.65)
        c = times(n, l, c, patch.outputs[0])
        if cracks:  # darkest where `rock_sheet` marked the geometry as a crack
            at, rp = n.new("ShaderNodeAttribute"), n.new("ShaderNodeValToRGB")
            at.attribute_name = "exposure"
            e = rp.color_ramp.elements
            e[0].position, e[0].color, e[1].position, e[1].color = 0.15, (0.12, 0.1, 0.1, 1), 0.75, (1, 1, 1, 1)
            l.new(at.outputs["Fac"], rp.inputs[0])
            c = times(n, l, c, rp.outputs[0])
        return c
    return scanned("rock_face_03", tile, tint, 0.16, 1.0, shade)


def worn(paint, rust, tile=1.1):
    """Scanned chipped metal: its rust is far more saturated than its white paint, which gives the mask for recolouring."""
    def build(n, l, b):
        raw = scan(n, l, "rusty_metal_02", tile)
        hsv, mask, bw = n.new("ShaderNodeSeparateColor"), n.new("ShaderNodeMapRange"), n.new("ShaderNodeRGBToBW")
        hsv.mode = "HSV"
        l.new(raw, hsv.inputs[0])
        l.new(hsv.outputs[1], mask.inputs[0])
        mask.inputs["From Min"].default_value, mask.inputs["From Max"].default_value = 0.62, 0.95
        l.new(raw, bw.inputs[0])
        grime, _ = noise_ramp(n, l, 1.1, [(0.3, (0.35, 0.3, 0.27)), (0.62, (1, 1, 1))], 10, 0.7)
        m = n.new("ShaderNodeMixRGB")
        l.new(mask.outputs[0], m.inputs[0])
        l.new(times(n, l, times(n, l, bw.outputs[0], tuple(c * 1.9 for c in paint)), grime.outputs[0]), m.inputs[1])
        l.new(times(n, l, raw, tuple(c * 2.2 for c in rust)), m.inputs[2])
        l.new(m.outputs[0], b.inputs["Base Color"])
        rr = n.new("ShaderNodeMapRange")
        rr.inputs["To Min"].default_value, rr.inputs["To Max"].default_value = 0.42, 0.88
        l.new(mask.outputs[0], rr.inputs[0])
        l.new(rr.outputs[0], b.inputs["Roughness"])
        bump(n, l, b, scan(n, l, "rusty_metal_02", tile, "disp"), 0.5, 0.012)
    return build


def terrazzo(n, l, b):
    tc, vo, rp = n.new("ShaderNodeTexCoord"), n.new("ShaderNodeTexVoronoi"), n.new("ShaderNodeValToRGB")
    vo.inputs["Scale"].default_value = 26
    l.new(tc.outputs["Object"], vo.inputs["Vector"])
    e = rp.color_ramp.elements
    e[0].position, e[0].color, e[1].position, e[1].color = 0.14, (0.3, 0.24, 0.19, 1), 0.2, (0.036, 0.033, 0.032, 1)
    l.new(vo.outputs["Distance"], rp.inputs[0])
    br = n.new("ShaderNodeTexBrick")  # large slabs with thin joints
    br.offset = 0.0
    for k, x in (("Scale", 1.0), ("Mortar Size", 0.006), ("Brick Width", 3.0), ("Row Height", 3.0)):
        br.inputs[k].default_value = x
    br.inputs["Color1"].default_value = br.inputs["Color2"].default_value = (1, 1, 1, 1)
    br.inputs["Mortar"].default_value = (0.1, 0.1, 0.1, 1)
    mp = n.new("ShaderNodeMapping")
    mp.inputs["Rotation"].default_value = (0, 0, 0.5)
    l.new(tc.outputs["Object"], mp.inputs[0])
    l.new(mp.outputs[0], br.inputs["Vector"])
    mx = n.new("ShaderNodeMixRGB")
    mx.blend_type, mx.inputs[0].default_value = "MULTIPLY", 1.0
    l.new(rp.outputs[0], mx.inputs[1])
    l.new(br.outputs["Color"], mx.inputs[2])
    l.new(mx.outputs[0], b.inputs["Base Color"])
    r, _ = noise_ramp(n, l, 0.8, [(0.3, (0.13,) * 3), (0.75, (0.34,) * 3)], 6)
    l.new(r.outputs[0], b.inputs["Roughness"])


def grain(scale, strength, dist):
    def build(n, l, b):
        _, tx = noise_ramp(n, l, scale, [(0, (0, 0, 0)), (1, (1, 1, 1))], 8, 0.6)
        bump(n, l, b, tx.outputs[0], strength, dist)
    return build


def leafy(n, l, b):
    info, rp = n.new("ShaderNodeObjectInfo"), n.new("ShaderNodeValToRGB")
    e = rp.color_ramp.elements
    e[0].color, e[1].color = (0.014, 0.05, 0.013, 1), (0.07, 0.15, 0.032, 1)
    l.new(info.outputs["Random"], rp.inputs[0])
    l.new(rp.outputs[0], b.inputs["Base Color"])
    b.inputs["Transmission Weight"].default_value = 0.0
    b.inputs["Subsurface Weight"].default_value = 0.0


def glow(name, color, strength):
    def build(n, l, b):
        b.inputs["Emission Color"].default_value, b.inputs["Emission Strength"].default_value = (*color, 1), strength
    return material(name, color, build=build)


M = dict(
    rock=material("CaveRock", (0.3, 0.12, 0.06), 0.92, build=rock_look((0.66, 0.45, 0.44), 2.6)),
    cliff=material("MarsCliff", (0.4, 0.17, 0.08), 0.95, build=rock_look((2.0, 1.32, 0.95), 28, cracks=False), haze=800),
    sand=material("MarsSand", (0.5, 0.22, 0.085), 0.95, build=scanned("sand_03", 7.0, (3.3, 1.9, 1.15), 0.22), haze=800),
    butte=material("MarsButte", (0.4, 0.17, 0.08), 0.95, build=rock_look((1.35, 0.9, 0.72), 5.0), haze=700),
    yellow=material("YellowPaint", (0.6, 0.27, 0.03), build=worn((0.5, 0.27, 0.03), (0.13, 0.075, 0.08))),
    brown=material("RustyPipe", (0.2, 0.1, 0.05), 0.6, build=worn((0.075, 0.05, 0.035), (0.17, 0.1, 0.09))),
    redwheel=material("RedWheel", (0.3, 0.05, 0.03), build=worn((0.42, 0.045, 0.025), (0.13, 0.05, 0.05), 0.5)),
    bolt=material("Bolts", (0.12, 0.08, 0.05), 0.5, 0.8),
    steel=material("RibSteel", (0.06, 0.054, 0.05), 0.4, 0.6, build=grain(3, 0.12, 0.02)),
    dark=material("DarkMetal", (0.025, 0.023, 0.022), 0.38, 0.8),
    cable=material("CableBlack", (0.015, 0.014, 0.013), 0.75),
    cable2=material("CableGrey", (0.045, 0.04, 0.036), 0.8),
    cable3=material("CableOchre", (0.11, 0.062, 0.025), 0.55),
    floor=material("Terrazzo", (0.02, 0.02, 0.02), 0.2, build=terrazzo),
    concrete=material("Concrete", (0.095, 0.083, 0.074), 0.7, build=scanned("concrete_floor_02", 2.0, (0.52, 0.54, 0.66), 0.012, 0.6)),
    soil=material("Soil", (0.02, 0.012, 0.008), 1.0),
    leather=material("BlackLeather", (0.017, 0.015, 0.014), 0.38, build=grain(60, 0.12, 0.004)),
    pillow=material("PillowGrey", (0.055, 0.045, 0.04), 0.8, build=grain(80, 0.2, 0.004)),
    rug=material("Rug", (0.09, 0.04, 0.022), 1.0, build=grain(90, 0.5, 0.01)),
    leaf=material("Leaf", (0.04, 0.12, 0.02), 0.36, build=leafy),
    pot=material("PotStone", (0.3, 0.27, 0.24), 0.6),
    wood=material("BarWood", (0.05, 0.028, 0.017), 0.42),
    bottle=material("Bottle", (0.03, 0.017, 0.008), 0.08),
    dome=material("DomeShell", (0.62, 0.52, 0.43), 0.4, haze=330),
    solar=material("SolarPanel", (0.05, 0.07, 0.11), 0.2, 0.3, haze=330),
    strip=glow("FloorStrip", (1.0, 0.66, 0.34), 3.0),
    barglow=glow("BarStrip", (1.0, 0.4, 0.1), 14.0),
    hud=glow("WindowDisplay", (1.0, 0.9, 0.75), 0.9),
)

# ================================================================ room shell: two arches traced from the image
window = T.Arch((-2.7, 21.7), (9.0, 14.2), 9.1, 2.0)
near = T.Arch((-7.5, 20.1), (7.9, 10.2), 10.8, 1.5)
back = T.Arch((-6.9, -3.0), (6.9, -5.0), 9.5, 1.5)
def inside(p):
    """Direction into the room; level near the floor so the rock never lifts off it."""
    d = V((p.x * 0.15 + 0.3, p.y, 3.0)) - p
    d.z *= min(1.0, max(0.0, p.z) / 2.5)
    return d.normalized()





def between(a, b, ga=0.0, gb=0.0):
    """Surface from arch `a` to arch `b`, pushed outwards by `ga`/`gb` so the ribs stand proud of the rock."""
    return lambda s, t: a.point(t, ga).lerp(b.point(t, gb), s)


bulge = between(back, near, 0.1, 0.42)
edge = lambda d: min(1.0, 0.12 + d / 0.1)  # relief fades out next to a rib so rock and steel meet without gaps
T.rock_sheet("CaveRockLeft", lambda s, t: bulge(s, t * 0.52), 470, 300, M["rock"], inside, 0.95, 2.7, 3.1, taper=lambda s, t: edge(1 - s))
T.rock_sheet("CaveRockRight", lambda s, t: bulge(s, 0.52 + t * 0.48), 90, 70, M["rock"], inside, 0.6, 2.3, 9.4, taper=lambda s, t: edge(1 - s))
skylight = lambda s, t: not (0.27 < t < 0.47 and 0.15 < s < 0.9)
T.rock_sheet("RockBetweenRibs", between(near, window, 0.42, 0.42), 90, 380, M["rock"], inside, 0.6, 1.9, 5.2, keep=skylight, taper=lambda s, t: edge(min(s, 1 - s) * 0.6))

section = [(-0.05, -0.3), (0.42, -0.3), (0.42, 0.42), (0.16, 0.42), (0.16, 0.3), (0.05, 0.3), (0.05, 0.42), (-0.05, 0.42)]
section = section[::-1]
# rock seen through the skylight
def boulder(name, c, r, seed, mat):
    c, r = V(c), V(r)
    d = lambda s, t: V((math.sin(math.pi * t) * math.cos(2 * math.pi * s), math.sin(math.pi * t) * math.sin(2 * math.pi * s), math.cos(math.pi * t)))
    T.rock_sheet(name, lambda s, t: c + V(a * b for a, b in zip(d(s, t), r)), 190, 130, mat, lambda p: (p - c).normalized(), 1.1, 2.8, seed)


boulder("OutcropAbove", cam.at_depth(905, 30, 27), (2.7, 2.5, 3.0), 2.0, M["rock"])
boulder("OutcropLeft", cam.at_depth(740, 90, 25), (2.6, 2.5, 3.2), 6.0, M["rock"])
T.rib(near, section, M["steel"], bolt_mat=M["bolt"], bolts=46, bolt_at=(0.3, 0.42))
T.rib(window, [(g * 1.15, d * 0.8) for g, d in section], M["steel"], bolt_mat=M["bolt"], bolts=60, bolt_at=(0.32, 0.34))
T.rib(window, [(-0.16, -0.1), (-0.16, 0.05), (0.0, 0.05), (0.0, -0.1)], M["dark"])
for t in (0.25, 0.48):  # beams joining the two ribs around the skylight
    a, b = near.point(t, 0.15), window.point(t, 0.15)
    T.pipe([a, b], 0.16, M["steel"], M["bolt"], "Structure", flanges=(0.05, 0.95))

on_win = lambda u, v: cam.on_plane(u, v, window.l, window.normal)
for line in (
    [(1097, 150), (1086, 240), (1083, 320), (1085, 500), (1090, 704)],
    [(1478, 100), (1525, 180), (1560, 262), (1580, 400), (1586, 560), (1580, 758)],
    [(918, 312), (1085, 315), (1330, 302), (1560, 272), (1712, 236)],
):
    T.curve("Mullion", [on_win(*p) for p in line], 0.06, M["dark"], "Structure", smooth=True)
sill = [window.l + window.dir * s + window.normal * 0.15 for s in (-0.2, 14.1)]
T.extrude_outline("WindowSill", T.rounded_path_outline([(p.x, p.y) for p in sill], 0.45), 0, 0.5, M["concrete"], "Structure")

# small read-outs floating on the glass
for u, v, rows, w in ((1105, 335, 7, 24), (1112, 640, 7, 20), (1505, 300, 4, 45), (1598, 300, 7, 60), (1478, 690, 4, 60), (1610, 680, 6, 45)):
    for i in range(rows):
        a = u + rng.randint(0, 8)
        p = [on_win(a, v + i * 7) + window.normal * 0.04, on_win(a + w * rng.uniform(0.3, 1), v + i * 7) + window.normal * 0.04]
        T.curve("Readout", p, 0.006, M["hud"], "Structure", resolution=1)

# ================================================================ floor with sunken, lit rings
C, radii = V((0.1, 11.25, 0)), (2.62, 2.2, 1.8)
N = 160
ring = [(math.cos(2 * math.pi * i / N), math.sin(2 * math.pi * i / N)) for i in range(N)]
def reach(x, y):  # the floor ends at the window line
    toward = -(V((x, y, 0)).dot(window.normal))
    return min(26.0, (C - window.l).dot(window.normal) / toward if toward > 1e-3 else 26.0)


far = [(C.x + x * reach(x, y), C.y + y * reach(x, y), 0) for x, y in ring]
v = [(C.x + x * radii[0], C.y + y * radii[0], 0) for x, y in ring] + far
T.add_mesh("Floor", v, [(i, (i + 1) % N, N + (i + 1) % N, N + i)[::-1] for i in range(N)], M["floor"], "Structure")
for k, r in enumerate(radii):
    z, r2 = -0.13 * (k + 1), radii[k + 1] if k + 1 < len(radii) else 0.0
    v = [(C.x + x * r, C.y + y * r, z + 0.13) for x, y in ring] + [(C.x + x * r, C.y + y * r, z) for x, y in ring] + [(C.x + x * r2, C.y + y * r2, z) for x, y in ring]
    f = [(i, (i + 1) % N, N + (i + 1) % N, N + i) for i in range(N)] + [(N + i, N + (i + 1) % N, 2 * N + (i + 1) % N, 2 * N + i) for i in range(N)]
    T.add_mesh("Step", v, f, M["floor"], "Structure")
    T.curve("StepLight", [C + V((x * (r + 0.005), y * (r + 0.005), z + 0.128)) for x, y in ring], 0.009, M["strip"], "Lights", cyclic=True, resolution=2)

# ================================================================ pipes, valves and cables on the left wall
P, Y, B = cam.at_depth, M["yellow"], M["bolt"]
T.pipe([P(122, 330, 9.0), P(126, 700, 9.0), P(150, 1012, 9.0)], 0.2, Y, B, elbow=0.1, flanges=(0.02, 0.36, 0.47, 0.98))
T.pipe([P(-60, 1090, 8.0), P(110, 1050, 8.4), P(205, 1000, 9.4)], 0.13, Y, B, flanges=(0.55, 0.96))
T.pipe([P(212, 985, 9.6), P(196, 640, 9.6), P(188, 402, 9.6), P(300, 412, 10.8), P(466, 432, 13.5)], 0.125, Y, B, flanges=(0.18, 0.4, 0.75, 0.98))
T.pipe([P(-120, 262, 7.4), P(20, 285, 8.2), P(235, 335, 10.0), P(428, 377, 12.0)], 0.27, Y, B, elbow=0.1, flanges=(0.25, 0.62))
T.pipe([P(342, 945, 11.2), P(338, 800, 11.2), P(425, 795, 12.0), P(520, 775, 12.8), P(521, 858, 12.8)], 0.27, Y, B, flanges=(0.03, 0.5, 0.97))
T.pipe([P(392, 925, 11.9), P(392, 880, 11.9), P(440, 862, 12.4), P(484, 842, 13.0), P(484, 868, 13.0)], 0.12, Y, B, flanges=(0.06, 0.95))
T.valve(P(424, 790, 12.0), V((0, 0, 1)), 0.27, 0.32, 0.72, Y, M["redwheel"])
T.pipe([P(120, 622, 9.0), P(212, 622, 9.4)], 0.17, Y, B, flanges=(0.3, 0.75))
T.valve(P(196, 620, 9.3), V((0.75, -0.65, 0)), 0.2, 0.2, 0.42, M["brown"], M["redwheel"])
T.valve(P(130, 1050, 8.3), V((0.2, -0.45, 0.9)), 0.13, 0.17, 0.3, M["brown"], M["redwheel"])
T.pipe([P(620, 262, 18.0), P(720, 290, 18.6), P(850, 318, 19.4)], 0.27, Y, B, elbow=0.1, flanges=(0.35, 0.55, 0.8))
T.pipe([P(545, 432, 18.3), P(790, 455, 20.0)], 0.17, Y, B, flanges=(0.3, 0.6, 0.97))
T.pipe([P(370, 455, 12.6), P(470, 480, 14.5)], 0.13, M["brown"], B, flanges=(0.3, 0.9))
T.pipe([P(700, 140, 17.6), P(880, 215, 19.0)], 0.2, M["steel"], B, flanges=(0.1, 0.5, 0.95))

mix, K = [M["cable"], M["cable"], M["cable2"]], M["brown"]
T.cable_bundle([P(-60, 100, 6.8), P(200, 190, 9.0), P(480, 285, 13.0)], 7, 0.62, 0.042, mix + [M["cable3"]], sag=0.12, seed=1, clamps=(0.35, 0.7), clamp_mat=K)
T.cable_bundle([P(-60, 170, 7.0), P(200, 240, 9.2), P(480, 335, 13.2)], 5, 0.4, 0.04, mix + [M["cable3"]], sag=0.1, seed=2, clamps=(0.35, 0.7), clamp_mat=K)
T.cable_bundle([P(90, -30, 7.6), P(300, 60, 9.5), P(575, 125, 14.5)], 6, 0.5, 0.04, mix, sag=0.55, seed=3, clamps=(0.5,), clamp_mat=K)
T.cable_bundle([P(575, 370, 18.0), P(805, 378, 20.0)], 7, 0.3, 0.032, mix, sag=0.85, seed=4)
T.cable_bundle([P(540, 488, 18.0), P(790, 490, 20.2)], 6, 0.42, 0.045, [M["cable2"], M["steel"]], sag=0.02, seed=5, clamps=(0.3, 0.75), clamp_mat=K)
T.cable_bundle([P(660, 175, 17.4), P(870, 262, 19.3)], 6, 0.5, 0.045, mix, sag=0.08, seed=6, clamps=(0.4,), clamp_mat=K)
for u in (231, 243, 256):
    T.cable_bundle([P(u, 300, 9.9), P(u + 2, 640, 9.9), P(u + 5, 985, 9.9)], 1, 0.0, 0.026, mix, seed=u)
# right edge and ceiling
R = M["brown"]
T.pipe([P(1985, -80, 6.6), P(1880, 60, 8.0), P(1740, 212, 10.6)], 0.27, R, B, elbow=0.1, flanges=(0.45, 0.72))
T.pipe([P(2010, 250, 7.2), P(1948, 330, 8.0), P(1948, 760, 8.0), P(1975, 1130, 8.0)], 0.25, R, B, elbow=1.0, flanges=(0.2, 0.52, 0.8))
T.pipe([P(1893, 250, 9.6), P(1893, 640, 9.6), P(1885, 900, 9.6)], 0.13, R, B, elbow=0.1, flanges=(0.05, 0.4, 0.75))
T.cable_bundle([P(1610, -60, 9.0), P(1700, 90, 10.0), P(1765, 210, 10.8)], 7, 0.55, 0.04, mix, sag=0.1, seed=8, clamps=(0.5,), clamp_mat=K)

# ================================================================ bar
g = lambda u, w, z=0.0: cam.on_floor(u, w, z)
bx = lambda n, s, c, m, b=0.0: T.box(n, s, V(c), M[m], "Bar", b, yaw)
yaw = -0.1
bc = V((-4.75, 21.0, 0))
rot = lambda x, y, z: bc + V((x * math.cos(yaw) - y * math.sin(yaw), x * math.sin(yaw) + y * math.cos(yaw), z))
bx("BarBack", (3.7, 0.08, 3.0), rot(0, 0.35, 1.5), "wood")
bx("BarTop", (4.1, 0.85, 0.16), rot(0.05, 0, 3.08), "dark", 0.07)
bx("BarBase", (3.7, 0.6, 0.95), rot(0, 0.05, 0.48), "dark", 0.02)
bx("BarSideL", (0.32, 0.7, 3.0), rot(-1.75, 0, 1.5), "dark", 0.03)
bx("BarSideR", (0.32, 0.7, 3.0), rot(1.75, 0, 1.5), "dark", 0.03)
for z in (1.5, 2.15, 2.75):
    if z < 2.6:
        bx("Shelf", (3.2, 0.36, 0.05), rot(0, 0.15, z), "wood", 0.01)
        for i in range(17):
            if rng.random() < 0.85:
                h, p = rng.uniform(0.2, 0.33), rot(-1.4 + i * 0.17, 0.12 + rng.uniform(-0.05, 0.05), z + 0.025)
                T.cylinder("Bottle", p, p + T.UP * h * 0.68, 0.038, M["bottle"], "Bar", n=14, bevel=0.012)
                T.cylinder("BottleNeck", p + T.UP * h * 0.66, p + T.UP * h, 0.014, M["bottle"], "Bar", n=10)
    T.curve("ShelfLight", [rot(-1.55, 0.28, z - 0.05), rot(1.55, 0.28, z - 0.05)], 0.014, M["barglow"], "Lights")
counter = [g(664, 752), g(720, 745), g(790, 728)]
cp = [(p.x, p.y) for p in counter]
T.extrude_outline("BarCounter", T.rounded_path_outline(cp, 0.36), 0.05, 1.02, M["wood"], "Bar", 0.02)
T.extrude_outline("BarCounterTop", T.rounded_path_outline(cp, 0.47), 1.02, 1.1, M["dark"], "Bar", 0.025)
for z, r in ((0.98, 0.4), (0.05, 0.39)):
    T.curve("CounterLight", [V((x, y, z)) for x, y in T.rounded_path_outline(cp, r)], 0.012, M["barglow"], "Lights", cyclic=True)
for u, w in ((728, 752), (770, 740), (806, 728)):
    T.stool(g(u, w), 0.78, M["leather"], M["dark"])
for u in (676, 684, 798):
    p = g(u, 742, 1.1)
    T.cylinder("Bottle", p, p + T.UP * 0.24, 0.04, M["bottle"], "Bar", n=14, bevel=0.01)

# ================================================================ seating
L, D = M["leather"], M["dark"]
face = lambda a, b: math.atan2(b[1] - a[1], b[0] - a[0])


def seat(u, w, look, n=1, pillows=0, **k):
    c, q = g(u, w), g(*look)
    T.lounge_seat(c, face(c, q), n, L, D, pillows, pillow_mat=M["pillow"], **k)


def flat(name, center, size, z0, z1, mat, a, bevel=0.01):
    T.box(name, (*size, z1 - z0), V((center.x, center.y, (z0 + z1) / 2)), mat, "Furniture", bevel, a)


def table(c, size, a):
    flat("TableTop", c, size, 0.36, 0.41, D, a, 0.012)
    flat("TableBase", c, (size[0] * 0.75, size[1] * 0.6), 0.03, 0.36, D, a)
    for i in range(3):
        p = c + V((0.15 * i - 0.2, 0.08 * (i % 2), 0.41))
        T.cylinder("TableItem", p, p + T.UP * (0.08 + 0.05 * i), 0.035, M["bottle"], "Furniture", n=16)


a1 = -0.45
flat("Rug", g(1130, 806), (4.6, 3.6), 0, 0.02, M["rug"], a1)
seat(955, 772, (1060, 800), 3, 2)
seat(1010, 842, (1050, 780))
seat(1132, 826, (1060, 768), 2)
seat(1188, 780, (1060, 786))
table(g(1050, 790), (1.7, 0.85), a1)
flat("Rug", g(1540, 850), (4.2, 3.2), 0, 0.02, M["rug"], a1)
seat(1385, 806, (1530, 850))
seat(1345, 836, (1530, 850))
seat(1712, 868, (1530, 850), 3, 2)
table(g(1530, 846), (1.4, 0.8), a1)
# foreground seats, partly cut off by the frame
T.lounge_seat(V((-4.05, 7.9, 0)), math.radians(25), 1, L, D, 1, pillow_mat=L, scale=1.22)
T.lounge_seat(V((-2.0, 6.55, 0)), math.radians(70), 1, L, D, scale=1.15)
T.lounge_seat(V((5.0, 7.7, 0)), math.radians(150), 2, L, D, 2, pillow_mat=L, scale=1.22)
T.lounge_seat(V((2.95, 6.3, 0)), math.radians(105), 1, L, D, scale=1.15)

# ================================================================ planters and plants
broad = [T.leaf_mesh("broad", M["leaf"], i) for i in range(6)]
palm = [T.leaf_mesh("palm", M["leaf"], i) for i in range(4)]
fern = [T.leaf_mesh("fern", M["leaf"], i) for i in range(4)]


def planter(path, half, h, count, size, kinds):
    T.extrude_outline("Planter", T.rounded_path_outline(path, half), 0, h, M["concrete"])
    T.extrude_outline("Soil", T.rounded_path_outline(path, half - 0.09), h - 0.1, h + 0.012, M["soil"], bevel=0)
    pts = [V((*p, 0)) for p in path]
    for i in range(count):
        s = (i + rng.random()) / count * (len(pts) - 1)
        k = min(int(s), len(pts) - 2)
        a, b = pts[k], pts[k + 1]
        d = (b - a).normalized()
        p = a.lerp(b, s - k) + V((-d.y, d.x, 0)) * rng.uniform(-1, 1) * (half - 0.25) + T.UP * h
        T.plant(p, size * rng.uniform(0.75, 1.25), rng.choice(kinds), rng.randint(9, 15), rng)


planter([(-2.35, 14.3), (-1.7, 13.75), (-0.95, 13.65)], 0.78, 0.9, 19, 0.82, [broad, broad, fern, palm])
planter([(2.75, 11.0), (4.2, 10.55), (5.9, 9.9), (7.2, 9.2)], 0.85, 0.72, 44, 0.88, [broad, broad, palm, palm, fern])
planter([(-2.5, 19.0), (-1.4, 18.9)], 0.45, 0.75, 9, 0.75, [broad, fern])
pot = g(543, 800)
T.cylinder("Pot", pot, pot + T.UP * 0.62, 0.3, M["pot"], "Furniture", bevel=0.06)
T.plant(pot + T.UP * 0.6, 1.25, broad, 20, rng, upright=0.55)
for u, w, s in ((438, 800, 2.5), (482, 790, 2.0), (398, 830, 2.0)):
    T.plant(g(u, w), s, palm, 15, rng, upright=0.85)
for x, y in ((7.9, 10.6), (7.3, 8.9)):
    T.plant(V((x, y, 0.5)), 1.5, palm, 13, rng, upright=0.6)

# ================================================================ Mars outside
mesas = [  # x, y, radius x, radius y, height above plain, edge roughness
    (-6, 43, 9, 9, 2.2, 0.5), (2, 46, 6, 5, 1.8, 0.5), (38, 64, 10, 8, 1.2, 0.5), (27, 41, 6, 5, 0.8, 0.5), (-30, 640, 130, 90, 74, 0.4), (75, 660, 62, 50, 66, 0.45), (170, 900, 130, 60, 46, 0.5),
    (330, 640, 85, 70, 66, 0.4), (420, 900, 160, 80, 60, 0.5), (0, 1100, 330, 60, 60, 0.5), (560, 760, 120, 80, 75, 0.4),
]


def ground(x, y):
    q = V((x, y, 0))
    far_k = min(1, y / 120)
    ph = (x * 0.028 + y * 0.034 + 0.9 * noise.noise(q / 38)) % 1.0  # dunes: long windward side, short slip face
    z = -4.8 + 3.6 * (ph / 0.74 if ph < 0.74 else (1 - ph) / 0.26) ** 1.4 * (0.6 + 0.5 * noise.noise(q / 55)) * (1 - 0.5 * far_k) + 0.5 * noise.noise(q / 14)
    if 34 < y < 125:  # the big sunlit dune: gentle on the sun side, steep on the other, along a winding crest
        d = x - (19 + 0.15 * (y - 34) + 3.6 * math.sin((y - 34) / 13))
        side = 1 - d / 19 if d > 0 else 1 + d / 6.5
        z = max(z, -5.2 + 3.5 * max(0, side) ** 1.25 * min(1, (y - 34) / 14, (125 - y) / 40))
    if 125 < y < 200:  # levelled ground under the base
        z = z + (-4.4 - z) * min(1, (y - 125) / 15, (200 - y) / 15)
    z += 5 * max(0, noise.noise(q / 170)) * min(1, max(0, y - 160) / 200)
    for cx, cy, rx, ry, h, rough in mesas:
        d = math.hypot((x - cx) / rx, (y - cy) / ry)
        if d < 1.9:
            s = max(1.6, rx * 0.45)
            w = d + rough * 0.42 * noise.fractal(V((x / s, y / s, h)), 1.0, 2.1, 5)
            k = min(1, max(0, (1.12 - w) / 0.34))
            k = (math.floor(k * 4) + min(1, (k * 4 % 1) * 2.2)) / 4 if k < 1 else 1  # rock ledges
            step = k * 0.72 + min(1, max(0, (1.65 - w) / 1.0)) * 0.28  # cliff on a talus slope
            z = max(z, -4.3 + h * step * (1 + 0.16 * noise.fractal(V((x / s, y / s, 7)), 0.8, 2, 4)))
    return z


nu, nv, vs = 620, 430, []
for j in range(nv + 1):
    y = 24.5 * (1300 / 24.5) ** (j / nv)
    for i in range(nu + 1):
        x = y * (-0.42 + 1.32 * i / nu)
        vs.append((x, y, ground(x, y)))
w = nu + 1
terrain = T.add_mesh("MarsTerrain", vs, [(j * w + i, j * w + i + 1, (j + 1) * w + i + 1, (j + 1) * w + i) for j in range(nv) for i in range(nu)], M["cliff"], "Outside", smooth=True)
terrain.data.materials.append(M["sand"])  # level ground is sand, steep ground is rock
terrain.data.polygons.foreach_set("material_index", [int(p.normal.z > 0.8 and p.center.z < 6) for p in terrain.data.polygons])


def butte(x, y, rx, ry, top, seed, amp=1.0, scale=2.4, lean=0.16, nu=230, nv=110):
    """Layered free-standing rock: steep sides with ledges, closed top; `top` is the absolute height."""
    base = -5.2
    c = V((x, y, 0))

    def surface(s, t):
        a = 2 * math.pi * s
        h = min(1, t / 0.8)
        k = (1 - lean * h) * (1 if t < 0.8 else 1 - (t - 0.8) / 0.2)
        wob = 1 + 0.22 * noise.noise(V((math.cos(a) * 1.3, math.sin(a) * 1.3, seed)))
        crown = 0.12 * (top - base) * noise.noise(V((math.cos(a) * k * 2.2, math.sin(a) * k * 2.2, seed + 4)))
        return V((x + math.cos(a) * rx * k * wob, y + math.sin(a) * ry * k * wob, base + (top - base + crown) * h ** 0.9))

    out_dir = lambda p: ((V((p.x, p.y, 0)) - c).normalized() + V((0, 0, 0.25 if p.z < top - 0.6 else 1.0))).normalized()
    T.rock_sheet("Butte", surface, nu, nv, M["butte"], out_dir, amp, scale, seed, col="Outside", strata=0.55)


for spec_ in (
    (-7.0, 41, 6.2, 5.5, 7.4, 1.0, 1.3, 3.0), (-3.0, 38.5, 2.9, 2.6, 4.6, 2.0), (-0.4, 43, 2.7, 2.6, 5.4, 3.0), (1.6, 41, 1.7, 1.6, 1.6, 4.0, 0.7, 1.7),
    (4.35, 45, 1.25, 1.3, 4.4, 5.0, 0.7, 1.7, 0.45), (5.9, 44, 1.8, 1.6, -0.6, 6.0, 0.7, 1.6), (7.6, 42, 1.8, 1.3, -2.0, 7.0, 0.6, 1.4),
    (39, 66, 8.5, 5.0, -0.9, 8.0, 1.1, 2.6), (33, 58, 6.0, 3.5, -2.0, 9.0, 0.9, 2.2), (27, 42, 5.0, 3.0, -2.6, 10.0, 0.7, 1.8), (17, 36, 1.5, 1.2, -3.6, 11.0, 0.5, 1.0),
):
    butte(*spec_)


def dome(x, y, r, col="Outside"):
    z = max(ground(x, y), -4.2)
    prof = [(r * math.cos(a), r * 1.0 * math.sin(a)) for a in (i * math.pi / 2 / 10 for i in range(11))]
    n = 36
    v = [(x + p * math.cos(2 * math.pi * k / n), y + p * math.sin(2 * math.pi * k / n), z + h) for p, h in prof for k in range(n)]
    f = [(i * n + k, i * n + (k + 1) % n, (i + 1) * n + (k + 1) % n, (i + 1) * n + k) for i in range(10) for k in range(n)]
    T.add_mesh("Dome", v, f, M["dome"], col, smooth=True)
    for i in (0, 3, 6):
        T.curve("DomeRib", [V(q) for q in v[i * n : (i + 1) * n]], r * 0.012, M["dark"], col, cyclic=True, resolution=1)


for u, yy, r in ((1328, 172, 4.6), (1368, 165, 4.3), (1472, 160, 6.6), (1592, 158, 6.6), (1658, 150, 5.0), (1712, 158, 4.4)):
    dome((u - 1000) / 1333 * yy, yy, r)
for a, b in (((1430, 158), (1500, 157)), ((1510, 159), (1640, 155))):
    p, q = (V(((u - 1000) / 1333 * y, y, ground((u - 1000) / 1333 * y, y) + 1.2)) for u, y in (a, b))
    T.cylinder("Tunnel", p, q, 1.3, M["dome"], "Outside")
for i in range(6):
    x, y = 48.5 + i * 1.9, 176
    T.box("SolarPanel", (1.7, 0.1, 3.4), V((x, y, ground(x, y) + 5.2)), M["solar"], "Outside")
mx, my = (1514 - 1000) / 1333 * 152, 152
T.cylinder("Mast", V((mx, my, -5)), V((mx, my, 6.6)), 0.12, M["dark"], "Outside", n=8)
for u, y in ((1360, 118), (1472, 104)):
    x = (u - 1000) / 1333 * y
    z = ground(x, y)
    T.box("Rover", (2.7, 1.6, 1.1), V((x, y, z + 1.3)), M["solar"], "Outside", 0.25)
    for sx in (-1, 0, 1):
        T.cylinder("RoverWheel", V((x + sx, y - 1.0, z + 0.45)), V((x + sx, y - 0.7, z + 0.45)), 0.45, M["dark"], "Outside", n=18)

# ================================================================ light
world = bpy.data.worlds.new("MarsSky")
scene.world = world
world.use_nodes = True
n, l = world.node_tree.nodes, world.node_tree.links
bg = next(x for x in n if x.type == "BACKGROUND")
tc, sep, rp = n.new("ShaderNodeTexCoord"), n.new("ShaderNodeSeparateXYZ"), n.new("ShaderNodeValToRGB")
nz, add = n.new("ShaderNodeTexNoise"), n.new("ShaderNodeMath")
mp = n.new("ShaderNodeMapping")
mp.inputs["Scale"].default_value = (1.2, 1.2, 7)
l.new(tc.outputs["Generated"], mp.inputs[0])
l.new(mp.outputs[0], nz.inputs["Vector"])
nz.inputs["Scale"].default_value, nz.inputs["Detail"].default_value = 1.6, 7
l.new(tc.outputs["Generated"], sep.inputs[0])
add.operation, add.inputs[1].default_value, add.inputs[2].default_value = "MULTIPLY_ADD", 0.16, -0.08
l.new(nz.outputs[0], add.inputs[0])
sm = n.new("ShaderNodeMath")
l.new(add.outputs[0], sm.inputs[0])
l.new(sep.outputs["Z"], sm.inputs[1])
l.new(sm.outputs[0], rp.inputs[0])
e = rp.color_ramp.elements
e[0].position, e[0].color = 0.0, (1.0, 0.56, 0.2, 1)
e[1].position, e[1].color = 0.42, (0.52, 0.34, 0.19, 1)
m = e.new(0.13)
m.color = (1.0, 0.63, 0.28, 1)
l.new(rp.outputs[0], bg.inputs[0])
bg.inputs[1].default_value = 1.15


def light(kind, name, loc, energy, color, size=1.0, target=None, angle=None):
    d = bpy.data.lights.new(name, kind)
    d.energy, d.color = energy, color
    if kind == "AREA":
        d.size = size
    if kind == "SUN":
        d.angle = math.radians(angle or 2)
    if kind == "POINT":
        d.shadow_soft_size = size
    o = bpy.data.objects.new(name, d)
    o.location = loc
    if target is not None:
        o.rotation_euler = (V(target) - V(loc)).to_track_quat("-Z", "Y").to_euler()
    T.collection("Lights").objects.link(o)
    return o


light("SUN", "MarsSun", (75, 30, 24), 7.0, (1.0, 0.66, 0.34), target=(0, 45, 0), angle=1.5)
light("AREA", "WindowFill", (3.2, 17.8, 4.4), 950, (1.0, 0.66, 0.36), 7, (-3, 8, 0.5))
light("AREA", "LeftWallKey", (-1.2, 12.5, 4.3), 330, (1.0, 0.68, 0.42), 1.4, (-6.8, 9.6, 1.9))
light("AREA", "RoomFill", (0.5, 3, 7.5), 210, (1.0, 0.74, 0.52), 4, (0.5, 13, 0))
light("AREA", "PlanterKey", (5.0, 9.0, 6.8), 120, (1.0, 0.78, 0.55), 1.5, (4.6, 11, 0.8))
light("AREA", "PalmKey", (-4.6, 12.5, 5.0), 90, (1.0, 0.75, 0.5), 1.0, (-7.0, 16.0, 1.0))
light("AREA", "BarLight", rot(0, -0.1, 2.85), 45, (1.0, 0.5, 0.2), 1.6, rot(0, 0.2, 0))
light("POINT", "BetweenRibs", (-3.6, 17.2, 5.0), 170, (1.0, 0.6, 0.32), 0.4)
for o in bpy.data.collections["Lights"].objects:
    if o.type == "LIGHT":
        o.visible_camera = False

# ================================================================ render
scene.render.engine = "CYCLES"
scene.render.resolution_x, scene.render.resolution_y, scene.render.resolution_percentage = 2000, 1116, args.scale
cy = scene.cycles
cy.samples, cy.use_denoising, cy.adaptive_threshold = args.samples, True, 0.02
cy.max_bounces, cy.diffuse_bounces, cy.glossy_bounces = 8, 4, 4
cy.sample_clamp_indirect = 6
prefs = bpy.context.preferences.addons["cycles"].preferences
for kind in ("OPTIX", "CUDA"):
    try:
        prefs.compute_device_type = kind
        prefs.get_devices()
        for d in prefs.devices:
            d.use = d.type == kind
        if any(d.use for d in prefs.devices):
            cy.device = "GPU"
            break
    except TypeError:
        pass
scene.view_settings.view_transform = "AgX"
for look in ("AgX - Medium High Contrast", "Medium High Contrast"):
    try:
        scene.view_settings.look = look
        break
    except TypeError:
        pass
print(f"BUILT {len(bpy.data.objects)} objects in {time.time() - t0:.1f}s on {cy.device}", flush=True)
if not args.no_save:
    bpy.ops.wm.save_as_mainfile(filepath=str(out / "mars_lounge.blend"), compress=True)
if args.view == "side":
    cam_ob.location = (4.5, 7.5, 2.6)
    cam_ob.rotation_euler = (V((-3.0, 17, 2.2)) - cam_ob.location).to_track_quat("-Z", "Y").to_euler()
scene.render.filepath = str(out / f"render_{args.view}.png")
t1 = time.time()
bpy.ops.render.render(write_still=True)
print(f"RENDERED in {time.time() - t1:.1f}s", flush=True)
