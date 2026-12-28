"""Procedural and scanned (Poly Haven) materials shared by the scene scripts. Runs inside Blender only."""

from __future__ import annotations

import math
import os
from pathlib import Path

import bpy


def material(name, color, rough=0.5, metal=0.0, build=None, haze=0.0, haze_color=(0.9, 0.47, 0.165), haze_strength=1.05, dust_amount=1.0, dust_top=22.0):
    """Principled material; `build(nodes, links, bsdf)` adds texture; `haze` is the distance over which it fades into dust,
    which lies thicker below `dust_top` metres."""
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
        for key, val in (("From Min", -5.0), ("From Max", dust_top), ("To Min", 1.0), ("To Max", 0.0)):
            low.inputs[key].default_value = val
        for key, val in (("From Min", 0.35), ("From Max", 0.7), ("To Min", 0.55 * dust_amount), ("To Max", 2.6 * dust_amount)):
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
        em.inputs["Color"].default_value, em.inputs["Strength"].default_value = (*haze_color, 1), haze_strength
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


def picture(name, kind):
    """File of a downloaded texture, whichever resolution is there."""
    return str(next(p for p in (TEX / name / f"{kind}_{r}.jpg" for r in ("2k", "4k")) if p.exists() or p.name.endswith("4k.jpg")))


def scan(n, l, name, tile, kind="diff"):
    """Scanned texture projected from all sides, one repeat every `tile` metres; returns its colour socket."""
    tc, mp, im = n.new("ShaderNodeTexCoord"), n.new("ShaderNodeMapping"), n.new("ShaderNodeTexImage")
    mp.inputs["Scale"].default_value = (1 / tile,) * 3
    im.image = bpy.data.images.load(picture(name, kind), check_existing=True)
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


def attribute(n, name):
    at = n.new("ShaderNodeAttribute")
    at.attribute_name = name
    return at.outputs["Fac"]


def remap(n, l, x, a, b, c=0.0, d=1.0):
    """Clamped linear map of [a, b] to [c, d]."""
    m = n.new("ShaderNodeMapRange")
    for k, v in (("From Min", a), ("From Max", b), ("To Min", c), ("To Max", d)):
        m.inputs[k].default_value = v
    l.new(x, m.inputs[0])
    return m.outputs[0]


def blend(n, l, fac, a, b):
    m = n.new("ShaderNodeMixRGB")
    l.new(fac, m.inputs[0])
    for i, x in ((1, a), (2, b)):
        if isinstance(x, tuple):
            m.inputs[i].default_value = (*x, 1)
        else:
            l.new(x, m.inputs[i])
    return m.outputs[0]


def shore_distance(n, l, wobble, scale):
    """Metres inland from the waterline (mesh attribute `inland`) with a ragged edge."""
    _, tx = noise_ramp(n, l, scale, [(0, (0, 0, 0)), (1, (1, 1, 1))], 6, 0.6)
    m = n.new("ShaderNodeMath")
    m.operation = "MULTIPLY_ADD"
    l.new(tx.outputs[0], m.inputs[0])
    m.inputs[1].default_value = wobble
    l.new(attribute(n, "inland"), m.inputs[2])
    return m.outputs[0]


def beach_sand(tint, trampled=0.0):
    """Rippled sand that turns dark and shiny where the sea has just been; `trampled` adds footprints."""
    def build(n, l, b):
        scanned("sand_03", 3.2, tint, 0.09)(n, l, b)
        if trampled:
            tc, vo = n.new("ShaderNodeTexCoord"), n.new("ShaderNodeTexVoronoi")
            vo.feature, vo.inputs["Scale"].default_value = "SMOOTH_F1", 3.1
            wob, _ = noise_ramp(n, l, 2.4, [(0, (0, 0, 0)), (1, (1, 1, 1))], 4, 0.6)
            l.new(times(n, l, tc.outputs["Object"], wob.outputs[0], "ADD", 0.5), vo.inputs["Vector"])
            pits = remap(n, l, vo.outputs["Distance"], 0.05, 0.5)
            mix = n.new("ShaderNodeBump")
            mix.inputs["Strength"].default_value, mix.inputs["Distance"].default_value = trampled, 0.09
            l.new(pits, mix.inputs["Height"])
            l.new(b.inputs["Normal"].links[0].from_socket, mix.inputs["Normal"])
            l.new(mix.outputs[0], b.inputs["Normal"])
            c = b.inputs["Base Color"].links[0].from_socket
            patches, _ = noise_ramp(n, l, 0.35, [(0.35, (0.8, 0.79, 0.78)), (0.65, (1.12, 1.11, 1.08))], 8, 0.65)
            l.new(times(n, l, c, patches.outputs[0]), b.inputs["Base Color"])
        dry, rough = b.inputs["Base Color"].links[0].from_socket, b.inputs["Roughness"].links[0].from_socket
        wet = remap(n, l, shore_distance(n, l, 2.5, 0.5), 2.2, 5.0, 1.0, 0.0)
        l.new(blend(n, l, wet, dry, times(n, l, dry, (0.36, 0.33, 0.32))), b.inputs["Base Color"])
        l.new(blend(n, l, wet, rough, (0.16,) * 3), b.inputs["Roughness"])
    return build


def sea(shallow, deep, foam_amount):
    """Water that deepens in colour away from the shore, clear at the very edge, with foam lines along the beach."""
    def build(n, l, b):
        raw = attribute(n, "inland")
        c = blend(n, l, remap(n, l, raw, -45, -2, 1, 0), shallow, deep)
        lines, rp = shore_distance(n, l, 5.0, 0.35), n.new("ShaderNodeValToRGB")
        l.new(remap(n, l, lines, -14, 4), rp.inputs[0])
        stops = [(0.3, 0), (0.36, 0.75), (0.4, 0), (0.6, 0), (0.67, 0.9), (0.72, 0), (0.84, 0), (0.9, 1)]
        e = rp.color_ramp.elements
        while len(e) < len(stops):
            e.new(0.5)
        for x, (p, v) in zip(e, stops):
            x.position, x.color = p, (v, v, v, 1)
        lace, _ = noise_ramp(n, l, 2.6, [(0.42, (0, 0, 0)), (0.6, (1, 1, 1))], 9, 0.7)
        foam = times(n, l, times(n, l, rp.outputs[0], lace.outputs[0]), (foam_amount,) * 3)
        l.new(blend(n, l, foam, c, (0.85, 0.87, 0.87)), b.inputs["Base Color"])
        l.new(blend(n, l, foam, (0.05,) * 3, (0.7,) * 3), b.inputs["Roughness"])
        l.new(blend(n, l, foam, blend(n, l, remap(n, l, raw, -7, 0.5, 0, 1), (1, 1, 1), (0.25,) * 3), (1, 1, 1)), b.inputs["Alpha"])
        b.inputs["IOR"].default_value = 1.2  # below water's 1.33: far waves lean towards the viewer and mirror less sky than a flat sheet
        _, tx = noise_ramp(n, l, 1.3, [(0, (0, 0, 0)), (1, (1, 1, 1))], 7, 0.62)
        bump(n, l, b, tx.outputs[0], 0.55, 0.12)
    return build


def pool_water(n, l, b):
    b.inputs["Alpha"].default_value, b.inputs["IOR"].default_value = 0.3, 1.33
    _, tx = noise_ramp(n, l, 2.2, [(0, (0, 0, 0)), (1, (1, 1, 1))], 3, 0.5)
    bump(n, l, b, tx.outputs[0], 0.35, 0.05)


def pool_tile(color):
    def build(n, l, b):
        tc, br = n.new("ShaderNodeTexCoord"), n.new("ShaderNodeTexBrick")
        br.offset = 0.0
        for k, x in (("Scale", 1.0), ("Mortar Size", 0.006), ("Brick Width", 0.12), ("Row Height", 0.12)):
            br.inputs[k].default_value = x
        for k, f in (("Color1", 0.8), ("Color2", 1.15), ("Mortar", 1.9)):
            br.inputs[k].default_value = (*(min(1, c * f) for c in color), 1)
        l.new(tc.outputs["Object"], br.inputs["Vector"])
        l.new(br.outputs["Color"], b.inputs["Base Color"])
    return build


def islands(n, l, low, high):
    """Grey value that differs between the separate pieces of one mesh (planks, straws)."""
    return remap(n, l, n.new("ShaderNodeNewGeometry").outputs["Random Per Island"], 0, 1, low, high)


def wood(color, wear=0.0, stretch=(1.2, 22, 22)):
    """Weathered timber with grain along the object's x axis and a different tone for every plank; `wear` adds stains and sand."""
    def build(n, l, b):
        g, tx = noise_ramp(n, l, 1.6, [(0.3, tuple(c * 0.55 for c in color)), (0.55, color), (0.75, tuple(min(1, c * 1.4) for c in color))], 8, 0.65, stretch=stretch)
        c = times(n, l, g.outputs[0], islands(n, l, 0.65, 1.25))
        if wear:
            dirt, _ = noise_ramp(n, l, 0.9, [(0.32, (0.45, 0.42, 0.38)), (0.52, (0.95, 0.95, 0.95)), (0.7, (1.25, 1.2, 1.1))], 12, 0.75)
            c = times(n, l, c, dirt.outputs[0], fac=wear)
            cracks, _ = noise_ramp(n, l, 3.0, [(0.36, (0.3, 0.27, 0.24)), (0.43, (1, 1, 1))], 10, 0.7, stretch=(0.5, 26, 26))
            c = times(n, l, c, cracks.outputs[0], fac=wear)
        l.new(c, b.inputs["Base Color"])
        bump(n, l, b, tx.outputs[0], 0.3 + 0.4 * wear, 0.006)
    return build


def timber(name, tile, tint, wear=0.5, sideways=False, relief=0.7, shine=1.0):
    """Scanned planks as single pieces of timber: grain along the object's x axis, every piece cut from another spot of the scan.

    `sideways` is for scans whose grain runs across the picture; `shine` multiplies the roughness."""
    def build(n, l, b):
        tc, sep, xy, mp, geo, shift = (n.new(k) for k in ("ShaderNodeTexCoord", "ShaderNodeSeparateXYZ", "ShaderNodeCombineXYZ", "ShaderNodeMapping", "ShaderNodeNewGeometry", "ShaderNodeVectorMath"))
        l.new(tc.outputs["Object"], sep.inputs[0])
        l.new(times(n, l, sep.outputs["Y"], sep.outputs["Z"], "ADD"), xy.inputs[int(sideways)])  # flat faces change in only one of the two
        l.new(sep.outputs["X"], xy.inputs[int(not sideways)])
        shift.operation, shift.inputs[1].default_value = "MULTIPLY", (7.31, 13.7, 0)
        l.new(geo.outputs["Random Per Island"], shift.inputs[0])
        mp.inputs["Scale"].default_value = (1 / tile,) * 3
        l.new(xy.outputs[0], mp.inputs["Vector"])
        l.new(shift.outputs[0], mp.inputs["Location"])

        def tex(kind):
            im = n.new("ShaderNodeTexImage")
            im.image = bpy.data.images.load(picture(name, kind), check_existing=True)
            if kind != "diff":
                im.image.colorspace_settings.name = "Non-Color"
            l.new(mp.outputs[0], im.inputs[0])
            return im.outputs["Color"]

        c = times(n, l, times(n, l, tex("diff"), tint), islands(n, l, 0.72, 1.22))
        dirt, _ = noise_ramp(n, l, 1.1, [(0.32, (0.5, 0.47, 0.43)), (0.52, (0.97, 0.97, 0.97)), (0.7, (1.2, 1.17, 1.1))], 12, 0.75)
        l.new(times(n, l, c, dirt.outputs[0], fac=wear), b.inputs["Base Color"])
        l.new(times(n, l, tex("rough"), (shine,) * 3), b.inputs["Roughness"])
        bump(n, l, b, tex("disp"), relief, 0.004)
    return build


def creases(n, l, reach):
    """1 on open surfaces, falling to 0 in corners and carving."""
    ao, rp = n.new("ShaderNodeAmbientOcclusion"), n.new("ShaderNodeMapRange")
    ao.samples, ao.inputs["Distance"].default_value = 8, reach
    l.new(ao.outputs["AO"], rp.inputs[0])
    rp.inputs["From Min"].default_value, rp.inputs["From Max"].default_value = 0.35, 0.85
    return rp.outputs[0]


def aged_paint(color, dirt, reach=0.05, texture=None):
    """Old paint on cast iron or plaster: dirt gathers in the carving, with faint stains and brush marks."""
    def build(n, l, b):
        stain, _ = noise_ramp(n, l, 1.7, [(0.3, (0.68, 0.64, 0.57)), (0.5, (0.96, 0.95, 0.93)), (0.75, (1.14, 1.13, 1.12))], 12, 0.74)
        fine, tx = noise_ramp(n, l, 38, [(0.3, (0.84, 0.82, 0.79)), (0.6, (1.05, 1.05, 1.05))], 6, 0.6)
        c = times(n, l, times(n, l, color, stain.outputs[0]), fine.outputs[0])
        m = n.new("ShaderNodeMixRGB")
        l.new(creases(n, l, reach), m.inputs[0])
        l.new(times(n, l, c, dirt), m.inputs[1])
        l.new(c, m.inputs[2])
        l.new(m.outputs[0], b.inputs["Base Color"])
        bump(n, l, b, scan(n, l, texture, 1.4, "disp") if texture else tx.outputs[0], 0.35, 0.004)
    return build


def gilding(color, dirt, reach=0.03, shine=1.0):
    """Old gold leaf: bright metal, burnished here and matt there, finely crumpled, with brown dirt left in the carving."""
    def build(n, l, b):
        tone, _ = noise_ramp(n, l, 3.5, [(0.3, (0.62, 0.56, 0.45)), (0.5, (0.95, 0.93, 0.9)), (0.7, (1, 1, 1))], 10, 0.7)
        burnish, _ = noise_ramp(n, l, 9, [(0.35, (0.14,) * 3), (0.55, (0.24,) * 3), (0.72, (0.46,) * 3)], 8, 0.65)
        _, leaf = noise_ramp(n, l, 160, [(0, (0, 0, 0)), (1, (1, 1, 1))], 3, 0.55)
        open_, m = creases(n, l, reach), n.new("ShaderNodeMixRGB")
        l.new(open_, m.inputs[0])
        m.inputs[1].default_value = (*dirt, 1)
        l.new(times(n, l, color, tone.outputs[0]), m.inputs[2])
        l.new(m.outputs[0], b.inputs["Base Color"])
        l.new(burnish.outputs[0], b.inputs["Roughness"])
        metal = n.new("ShaderNodeMapRange")
        metal.inputs["To Min"].default_value, metal.inputs["To Max"].default_value = 0.4 * shine, shine
        l.new(open_, metal.inputs[0])
        l.new(metal.outputs[0], b.inputs["Metallic"])
        bump(n, l, b, leaf.outputs[0], 0.25, 0.0006)
    return build


def marble(color, vein, slab):
    """Polished slabs of `slab` metres with soft veins; every slab is cut from another block."""
    def build(n, l, b):
        tc, sc, fl, wn = n.new("ShaderNodeTexCoord"), n.new("ShaderNodeVectorMath"), n.new("ShaderNodeVectorMath"), n.new("ShaderNodeTexWhiteNoise")
        sc.operation, sc.inputs[3].default_value, fl.operation, wn.noise_dimensions = "SCALE", 1 / slab, "FLOOR", "2D"
        l.new(tc.outputs["Object"], sc.inputs[0])
        l.new(sc.outputs[0], fl.inputs[0])
        l.new(fl.outputs[0], wn.inputs[0])
        off = n.new("ShaderNodeVectorMath")
        off.operation, off.inputs[1].default_value = "MULTIPLY_ADD", (17, 23, 11)
        l.new(wn.outputs["Color"], off.inputs[0])
        l.new(tc.outputs["Object"], off.inputs[2])

        def veins(scale, warp, width):
            tx = n.new("ShaderNodeTexNoise")
            for k, x in (("Scale", scale), ("Detail", 9), ("Roughness", 0.58), ("Distortion", warp)):
                tx.inputs[k].default_value = x
            l.new(off.outputs[0], tx.inputs["Vector"])
            d, r = n.new("ShaderNodeMath"), n.new("ShaderNodeMapRange")
            d.operation, d.inputs[1].default_value = "SUBTRACT", 0.5
            a = n.new("ShaderNodeMath")
            a.operation = "ABSOLUTE"
            l.new(tx.outputs[0], d.inputs[0])
            l.new(d.outputs[0], a.inputs[0])
            l.new(a.outputs[0], r.inputs[0])
            r.inputs["From Max"].default_value, r.interpolation_type = width, "SMOOTHSTEP"
            return r.outputs[0]
        m1, m2 = n.new("ShaderNodeMixRGB"), n.new("ShaderNodeMixRGB")
        l.new(veins(1.6, 1.2, 0.035), m1.inputs[0])
        m1.inputs[1].default_value, m1.inputs[2].default_value = (*(0.55 * v + 0.45 * c for v, c in zip(vein, color)), 1), (*color, 1)
        l.new(veins(0.7, 0.8, 0.2), m2.inputs[0])
        m2.inputs[1].default_value = (*(0.3 * v + 0.7 * c for v, c in zip(vein, color)), 1)
        l.new(m1.outputs[0], m2.inputs[2])
        shade = n.new("ShaderNodeMapRange")
        l.new(wn.outputs["Value"], shade.inputs[0])
        shade.inputs["To Min"].default_value, shade.inputs["To Max"].default_value = 0.86, 1.05
        br = n.new("ShaderNodeTexBrick")  # joints
        br.offset = 0.0
        for k, x in (("Scale", 1.0), ("Mortar Size", 0.0016), ("Mortar Smooth", 0.2), ("Brick Width", slab), ("Row Height", slab)):
            br.inputs[k].default_value = x
        br.inputs["Color1"].default_value = br.inputs["Color2"].default_value = (1, 1, 1, 1)
        br.inputs["Mortar"].default_value = (0.35, 0.32, 0.28, 1)
        l.new(tc.outputs["Object"], br.inputs["Vector"])
        worn_, _ = noise_ramp(n, l, 0.9, [(0.3, (0.88, 0.86, 0.83)), (0.65, (1, 1, 1))], 8, 0.65)
        l.new(times(n, l, times(n, l, times(n, l, m2.outputs[0], shade.outputs[0]), br.outputs["Color"]), worn_.outputs[0]), b.inputs["Base Color"])
        r, _ = noise_ramp(n, l, 1.3, [(0.3, (0.08,) * 3), (0.7, (0.26,) * 3)], 9, 0.7)
        l.new(r.outputs[0], b.inputs["Roughness"])
    return build


def artwork(name, coat=0.6, relief=None, tint=None):
    """Picture painted by scene_gen/art.py, mapped by UV, under varnish or glass (`coat`)."""
    def build(n, l, b):
        path = TEX.parent / "art" / f"{name}.jpg"
        if not path.exists():
            raise FileNotFoundError("missing picture: run  python -m scene_gen.art")
        im, uv = n.new("ShaderNodeTexImage"), n.new("ShaderNodeUVMap")
        im.image = bpy.data.images.load(str(path), check_existing=True)
        l.new(uv.outputs[0], im.inputs[0])
        l.new(times(n, l, im.outputs["Color"], tint) if tint else im.outputs["Color"], b.inputs["Base Color"])
        b.inputs["Coat Weight"].default_value, b.inputs["Coat Roughness"].default_value = coat, 0.06
        if relief:
            bump(n, l, b, scan(n, l, relief, 0.5, "disp"), 0.7, 0.004)
            b.inputs["Specular IOR Level"].default_value = 0.1  # wool: no grey veil over the colours at low angles
    return build


def old_mirror(n, l, b):
    """Silvered glass, slightly wavy, with dark foxing here and there."""
    spots, _ = noise_ramp(n, l, 2.2, [(0.62, (1, 1, 1)), (0.7, (0.5, 0.47, 0.42)), (0.76, (0.1, 0.09, 0.08))], 12, 0.8)
    l.new(times(n, l, spots.outputs[0], (0.86, 0.85, 0.8)), b.inputs["Base Color"])
    r, tx = noise_ramp(n, l, 1.3, [(0.5, (0.015,) * 3), (0.85, (0.2,) * 3)], 8, 0.7)
    l.new(r.outputs[0], b.inputs["Roughness"])
    b.inputs["Metallic"].default_value = 1.0


def velvet(color):
    """Pile that is dark face-on and bright at grazing angles, with brushed patches."""
    def build(n, l, b):
        nap, _ = noise_ramp(n, l, 5, [(0.32, (0.55, 0.5, 0.5)), (0.55, (1, 1, 1)), (0.75, (1.5, 1.4, 1.35))], 6, 0.6)
        bw, k = n.new("ShaderNodeRGBToBW"), n.new("ShaderNodeMapRange")
        l.new(scan(n, l, "velour_velvet", 0.35), bw.inputs[0])
        l.new(bw.outputs[0], k.inputs[0])
        k.inputs["From Max"].default_value, k.inputs["To Min"].default_value, k.inputs["To Max"].default_value = 0.4, 0.6, 1.3
        l.new(times(n, l, times(n, l, color, nap.outputs[0]), k.outputs[0]), b.inputs["Base Color"])
        b.inputs["Sheen Weight"].default_value, b.inputs["Sheen Roughness"].default_value = 0.9, 0.35
        b.inputs["Sheen Tint"].default_value = (*(min(1, c * 3 + 0.12) for c in color), 1)
        bump(n, l, b, scan(n, l, "velour_velvet", 0.35, "disp"), 0.5, 0.002)
    return build


def damask(color):
    """Pressed linen: the woven flowers are smoother than the ground, folds from the ironing press cross it, and it is never quite flat."""
    def math_node(n, l, kind, a, b=0.0):
        x = n.new("ShaderNodeMath")
        x.operation = kind
        for i, v in enumerate((a, b)):
            if isinstance(v, (int, float)):
                x.inputs[i].default_value = v
            else:
                l.new(v, x.inputs[i])
        return x.outputs[0]

    def build(n, l, b):
        bw, r, gloss = n.new("ShaderNodeRGBToBW"), n.new("ShaderNodeMapRange"), n.new("ShaderNodeMapRange")
        l.new(scan(n, l, "floral_jacquard", 0.45), bw.inputs[0])
        for x, lo, hi in ((r, 0.8, 1.05), (gloss, 0.85, 0.42)):
            l.new(bw.outputs[0], x.inputs[0])
            x.inputs["From Max"].default_value, x.inputs["To Min"].default_value, x.inputs["To Max"].default_value = 0.25, lo, hi
        l.new(times(n, l, color, r.outputs[0]), b.inputs["Base Color"])
        l.new(gloss.outputs[0], b.inputs["Roughness"])
        b.inputs["Sheen Weight"].default_value = 0.2
        b.inputs["Subsurface Weight"].default_value, b.inputs["Subsurface Scale"].default_value = 0.12, 0.01
        tc, sep = n.new("ShaderNodeTexCoord"), n.new("ShaderNodeSeparateXYZ")
        l.new(tc.outputs["Object"], sep.inputs[0])
        ridge = []
        for axis in ("X", "Y"):  # sharp folds every 24 cm
            d = math_node(n, l, "PINGPONG", sep.outputs[axis], 0.12)
            ridge.append(math_node(n, l, "EXPONENT", math_node(n, l, "MULTIPLY", d, -260.0)))
        rumple, _ = noise_ramp(n, l, 5.5, [(0.3, (0, 0, 0)), (0.7, (1, 1, 1))], 3, 0.5)
        soft = n.new("ShaderNodeRGBToBW")
        l.new(rumple.outputs[0], soft.inputs[0])
        height = math_node(n, l, "ADD", math_node(n, l, "MULTIPLY", math_node(n, l, "ADD", *ridge), 0.3), soft.outputs[0])
        bump(n, l, b, scan(n, l, "floral_jacquard", 0.45, "disp"), 0.5, 0.002)
        weave = b.inputs["Normal"].links[0].from_node
        x = n.new("ShaderNodeBump")
        x.inputs["Strength"].default_value, x.inputs["Distance"].default_value = 0.7, 0.006
        l.new(height, x.inputs["Height"])
        l.new(x.outputs[0], weave.inputs["Normal"])
    return build


def see_through(color, frost=0.0):
    """Clear or frosted glass that lets light pass to what is behind, without slow caustics."""
    def build(n, l, b):
        o = next(x for x in n if x.type == "OUTPUT_MATERIAL")
        b.inputs["Transmission Weight"].default_value, b.inputs["IOR"].default_value, b.inputs["Roughness"].default_value = 1.0, 1.45, frost
        b.inputs["Base Color"].default_value = (*color, 1)
        path, clear, mix, both = n.new("ShaderNodeLightPath"), n.new("ShaderNodeBsdfTransparent"), n.new("ShaderNodeMixShader"), n.new("ShaderNodeMath")
        both.operation = "MAXIMUM"
        l.new(path.outputs["Is Shadow Ray"], both.inputs[0])
        l.new(path.outputs["Is Diffuse Ray"], both.inputs[1])
        clear.inputs[0].default_value = (*(0.97 * c for c in color), 1)
        l.new(both.outputs[0], mix.inputs[0])
        l.new(b.outputs[0], mix.inputs[1])
        l.new(clear.outputs[0], mix.inputs[2])
        l.new(mix.outputs[0], o.inputs["Surface"])
    return build


def pane(color, frost, index=1.45, milky=False):
    """Single sheet of window glass: a faint reflection over a clear or blurred view, or (`milky`) over plain white light."""
    def build(n, l, b):
        o = next(x for x in n if x.type == "OUTPUT_MATERIAL")
        mix, clear, fr = n.new("ShaderNodeMixShader"), n.new("ShaderNodeBsdfTranslucent" if milky else "ShaderNodeBsdfRefraction" if frost else "ShaderNodeBsdfTransparent"), n.new("ShaderNodeFresnel")
        clear.inputs["Color"].default_value = (*color, 1)
        if frost and not milky:  # lights behind it melt into soft patches
            clear.inputs["Roughness"].default_value, clear.inputs["IOR"].default_value = frost, 1.12
        b.inputs["Metallic"].default_value, b.inputs["Roughness"].default_value, b.inputs["Base Color"].default_value = 1.0, 0.35 if frost else 0.0, (1, 1, 1, 1)
        geo, ior = n.new("ShaderNodeNewGeometry"), n.new("ShaderNodeMapRange")  # the same reflection from both sides of the sheet
        ior.inputs["To Min"].default_value, ior.inputs["To Max"].default_value = index, 1 / index
        l.new(geo.outputs["Backfacing"], ior.inputs[0])
        l.new(ior.outputs[0], fr.inputs["IOR"])
        l.new(fr.outputs[0], mix.inputs[0])
        l.new(clear.outputs[0], mix.inputs[1])
        l.new(b.outputs[0], mix.inputs[2])
        l.new(mix.outputs[0], o.inputs["Surface"])
    return build


def lampshade(color, power):
    """Lit parchment: brighter near the bulb, seen from outside."""
    def build(n, l, b):
        tc, sep, r = n.new("ShaderNodeTexCoord"), n.new("ShaderNodeSeparateXYZ"), n.new("ShaderNodeLayerWeight")
        k = n.new("ShaderNodeMapRange")
        r.inputs[0].default_value = 0.4
        l.new(r.outputs["Facing"], k.inputs[0])
        k.inputs["To Min"].default_value, k.inputs["To Max"].default_value = power, power * 0.45
        b.inputs["Emission Color"].default_value = (*color, 1)
        l.new(k.outputs[0], b.inputs["Emission Strength"])
    return build


def alabaster(color, power):
    """Lit stone bowl: amber, cloudy, with a hot spot over each of the three bulbs inside. Daylight hardly changes its colour."""
    def build(n, l, b):
        tc, glow = n.new("ShaderNodeTexCoord"), None
        for i in range(3):
            d, k = n.new("ShaderNodeVectorMath"), n.new("ShaderNodeMapRange")
            d.operation = "DISTANCE"
            d.inputs[1].default_value = (0.5 + 0.3 * math.cos(2.1 * i + 0.5), 0.5 + 0.3 * math.sin(2.1 * i + 0.5), 0.45)
            l.new(tc.outputs["Generated"], d.inputs[0])
            l.new(d.outputs["Value"], k.inputs[0])
            k.interpolation_type = "SMOOTHERSTEP"
            for x, v in (("From Min", 0.0), ("From Max", 0.6), ("To Min", 1.0), ("To Max", 0.0)):
                k.inputs[x].default_value = v
            if glow:
                s = n.new("ShaderNodeMath")
                l.new(glow, s.inputs[0])
                l.new(k.outputs[0], s.inputs[1])
                glow = s.outputs[0]
            else:
                glow = k.outputs[0]
        cloud, _ = noise_ramp(n, l, 16, [(0.3, (0.7, 0.62, 0.5)), (0.6, (1, 1, 1))], 6, 0.6)
        level = n.new("ShaderNodeMath")
        level.operation, level.inputs[1].default_value, level.inputs[2].default_value = "MULTIPLY_ADD", power * 0.6, power * 0.5
        l.new(glow, level.inputs[0])
        l.new(times(n, l, color, cloud.outputs[0]), b.inputs["Emission Color"])
        l.new(level.outputs[0], b.inputs["Emission Strength"])
        b.inputs["Base Color"].default_value = (color[0] * 0.12, color[1] * 0.1, color[2] * 0.05, 1)
    return build


def bindings(n, l, b):
    """Leather and cloth book covers; reads the face attributes `tone`, `gilt` and `cloth` of the book meshes."""
    tone, info, hsv = n.new("ShaderNodeAttribute"), n.new("ShaderNodeObjectInfo"), n.new("ShaderNodeHueSaturation")
    tone.attribute_name = "tone"
    vary, light = n.new("ShaderNodeMapRange"), n.new("ShaderNodeMapRange")
    for x, lo, hi in ((vary, 0.485, 0.515), (light, 0.75, 1.35)):
        l.new(info.outputs["Random"], x.inputs[0])
        x.inputs["To Min"].default_value, x.inputs["To Max"].default_value = lo, hi
    l.new(vary.outputs[0], hsv.inputs["Hue"])
    l.new(light.outputs[0], hsv.inputs["Value"])
    l.new(tone.outputs["Color"], hsv.inputs["Color"])
    mix, grey, cloth, gilt = n.new("ShaderNodeMixRGB"), [], attribute(n, "cloth"), attribute(n, "gilt")
    for name, tile, gain in (("brown_leather", 0.5, 6.0), ("book_pattern", 0.35, 5.0)):
        bw = n.new("ShaderNodeRGBToBW")
        l.new(scan(n, l, name, tile), bw.inputs[0])
        k = n.new("ShaderNodeMath")
        k.operation, k.inputs[1].default_value = "MULTIPLY_ADD", gain
        k.inputs[2].default_value = 0.35
        l.new(bw.outputs[0], k.inputs[0])
        grey.append(k.outputs[0])
    l.new(cloth, mix.inputs[0])
    l.new(grey[0], mix.inputs[1])
    l.new(grey[1], mix.inputs[2])
    rubbed, _ = noise_ramp(n, l, 14, [(0.35, (0.7, 0.68, 0.66)), (0.6, (1, 1, 1)), (0.78, (1.5, 1.4, 1.25))], 8, 0.7)
    c, g = times(n, l, times(n, l, hsv.outputs[0], mix.outputs[0]), rubbed.outputs[0]), n.new("ShaderNodeMixRGB")
    l.new(gilt, g.inputs[0])
    l.new(c, g.inputs[1])
    g.inputs[2].default_value = (0.75, 0.5, 0.2, 1)
    l.new(g.outputs[0], b.inputs["Base Color"])
    l.new(gilt, b.inputs["Metallic"])
    r = n.new("ShaderNodeMapRange")
    l.new(cloth, r.inputs[0])
    r.inputs["To Min"].default_value, r.inputs["To Max"].default_value = 0.42, 0.8
    l.new(r.outputs[0], b.inputs["Roughness"])
    bump(n, l, b, mix.outputs[0], 0.25, 0.002)


def hammered(scale):
    """Metal with a small dimpled pattern."""
    def build(n, l, b):
        tc, vo = n.new("ShaderNodeTexCoord"), n.new("ShaderNodeTexVoronoi")
        vo.feature, vo.inputs["Scale"].default_value = "SMOOTH_F1", scale
        l.new(tc.outputs["Object"], vo.inputs["Vector"])
        bump(n, l, b, vo.outputs["Distance"], 0.8, 0.012)
    return build


def straw(color):
    def build(n, l, b):
        l.new(times(n, l, color, islands(n, l, 0.4, 1.4)), b.inputs["Base Color"])
    return build


def scrub(color):
    """Bushes and dry earth on far hills."""
    def build(n, l, b):
        r, tx = noise_ramp(n, l, 0.05, [(0.38, tuple(c * 0.5 for c in color)), (0.5, color), (0.64, (0.3, 0.23, 0.14))], 12, 0.72)
        l.new(r.outputs[0], b.inputs["Base Color"])
        bump(n, l, b, tx.outputs[0], 1.0, 6.0)
    return build


def cloudy(n, l, sky, amount, color):
    """Lay soft clouds over a world colour; returns the new colour socket."""
    tc, sep = n.new("ShaderNodeTexCoord"), n.new("ShaderNodeSeparateXYZ")
    l.new(tc.outputs["Generated"], sep.inputs[0])
    up = n.new("ShaderNodeMath")
    up.operation, up.inputs[1].default_value = "ADD", 0.16
    l.new(sep.outputs["Z"], up.inputs[0])
    flat = n.new("ShaderNodeVectorMath")  # project onto a flat layer so clouds shrink towards the horizon
    flat.operation = "DIVIDE"
    l.new(tc.outputs["Generated"], flat.inputs[0])
    l.new(up.outputs[0], flat.inputs[1])
    tx = n.new("ShaderNodeTexNoise")
    tx.inputs["Scale"].default_value, tx.inputs["Detail"].default_value, tx.inputs["Roughness"].default_value, tx.inputs["Distortion"].default_value = 1.1, 10, 0.6, 0.35
    l.new(flat.outputs[0], tx.inputs["Vector"])
    thick = remap(n, l, tx.outputs[0], 0.66 - 0.3 * amount, 0.86 - 0.22 * amount)
    fade = remap(n, l, sep.outputs["Z"], 0.0, 0.12)
    return blend(n, l, times(n, l, times(n, l, thick, fade), (0.85,) * 3), sky, color)


def grey(n, l, colour):
    x = n.new("ShaderNodeRGBToBW")
    l.new(colour, x.inputs[0])
    return x.outputs[0]


def canvas(color):
    """Sun-bleached woven cloth: scanned weave, stains, dirt along the seams (mesh attribute `seam`), light glowing through."""
    def build(n, l, b):
        dirt, _ = noise_ramp(n, l, 1.7, [(0.28, (0.62, 0.58, 0.5)), (0.5, (0.95, 0.94, 0.92)), (0.75, (1.06, 1.06, 1.05))], 10, 0.72)
        weave = remap(n, l, grey(n, l, scan(n, l, "rough_linen", 0.27, "disp")), 0.3, 0.7, 0.82, 1.08)
        c = times(n, l, times(n, l, color, dirt.outputs[0]), weave)
        c = times(n, l, c, blend(n, l, attribute(n, "seam"), (1, 1, 1), (0.66, 0.6, 0.5)))
        l.new(c, b.inputs["Base Color"])
        bump(n, l, b, scan(n, l, "rough_linen", 0.27, "disp"), 0.4, 0.002)
        out = next(x for x in n if x.type == "OUTPUT_MATERIAL")
        through, mix = n.new("ShaderNodeBsdfTranslucent"), n.new("ShaderNodeMixShader")
        l.new(c, through.inputs["Color"])
        mix.inputs[0].default_value = 0.4
        l.new(b.outputs[0], mix.inputs[1])
        l.new(through.outputs[0], mix.inputs[2])
        l.new(mix.outputs[0], out.inputs["Surface"])
    return build


BOARDS = dict(texture="weathered_brown_planks", count=13, first=163 / 4096, metres=1.8)  # where the scan's boards lie


def boards(color, fade):
    """Scanned weathered boards placed by the mesh attribute `board_co`; `fade` 0..1 moves the scan's browns to `color`."""
    def build(n, l, b):
        at = n.new("ShaderNodeAttribute")
        at.attribute_name = "board_co"

        def tex(kind):
            im = n.new("ShaderNodeTexImage")
            im.image = bpy.data.images.load(str(TEX / BOARDS["texture"] / f"{kind}_4k.jpg"), check_existing=True)
            if kind != "diff":
                im.image.colorspace_settings.name = "Non-Color"
            l.new(at.outputs["Vector"], im.inputs[0])
            return im.outputs["Color"]

        raw = tex("diff")
        light = remap(n, l, grey(n, l, raw), 0.01, 0.17, 0.32, 1.35)
        mixed = n.new("ShaderNodeMixRGB")
        mixed.inputs[0].default_value = fade
        l.new(times(n, l, raw, (3.0, 2.8, 2.5)), mixed.inputs[1])
        l.new(times(n, l, light, color), mixed.inputs[2])
        c = mixed.outputs[0]
        c = times(n, l, c, islands(n, l, 0.8, 1.18))
        sand, _ = noise_ramp(n, l, 0.8, [(0.45, (0, 0, 0)), (0.72, (1, 1, 1))], 11, 0.72)  # drifts of trodden-in sand
        c = blend(n, l, times(n, l, sand.outputs[0], (0.5,) * 3), c, tuple(1.15 * q for q in color))
        l.new(c, b.inputs["Base Color"])
        l.new(tex("rough"), b.inputs["Roughness"])
        bump(n, l, b, tex("disp"), 0.7, 0.006)
    return build


def blades(color):
    """Needles or grass: tone differs from blade to blade."""
    def build(n, l, b):
        c = times(n, l, color, islands(n, l, 0.45, 1.6))
        l.new(c, b.inputs["Base Color"])
        b.inputs["Roughness"].default_value = 0.65
        out = next(x for x in n if x.type == "OUTPUT_MATERIAL")
        through, mix = n.new("ShaderNodeBsdfTranslucent"), n.new("ShaderNodeMixShader")
        l.new(c, through.inputs["Color"])
        mix.inputs[0].default_value = 0.45
        l.new(b.outputs[0], mix.inputs[1])
        l.new(through.outputs[0], mix.inputs[2])
        l.new(mix.outputs[0], out.inputs["Surface"])
    return build
