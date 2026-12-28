"""Recipe for a photo of the restaurant Le Grand Vefour, Paris: python -m scene_gen.recipes.vefour OUT.json [night]

Photo: "Paris Palais Royal Restaurant Grand Vefour 1" by Zairon, Wikimedia Commons, CC BY-SA 4.0. Measured at 1600 x 1191 px: a 14 mm
lens on Micro Four Thirds gives the focal length, table edges meet at (790, 615), and tables 0.75 m high set the scale. The paintings
are new designs in the same style (scene_gen/art.py). `night` gives the same room by candlelight, for a dinner for two.
"""

import math
import sys
from pathlib import Path

from scene_gen.art import ensure
from scene_gen.common import r3, used_materials
from scene_gen.spec import dumps

W, H, FOCAL, VP, EYE = 1600, 1191, 1309, (790, 615), 1.55
X, Y, Q = (-3.16, 1.97), (-0.15, 8.2), math.pi / 2


def make_spec(night: bool = False) -> dict:
    skin = dict(gold="gold", wood="gilt_wood", mirror="mirror", dado="lacquer", brass="brass", frame="lacquer", frosted="frosted", pane="pane", medal="medal", band="frieze", coving="coving")
    runs = [
        dict(at=[X[0], Y[1]], yaw=0.0, length=5.13, bays=[[0, 0.28, "wood"], [0.28, 2.22, "open"], [2.22, 3.0, "mirror"], [3.0, 3.95, "door"], [3.95, 5.0, "mirror"], [5.0, 5.13, "wood"]]),
        dict(at=[X[1], Y[1]], yaw=-Q, length=8.35, bays=[[0, 1.2, "mirror"], [1.2, 2.45, "mirror"], [2.45, 3.0, "panel", "panel_3"], [3.0, 4.8, "open"], [4.8, 5.32, "panel", "panel_1"], [5.32, 7.4, "mirror"], [7.4, 7.95, "panel", "panel_4"], [7.95, 8.35, "wood"]]),
        dict(at=[X[1], 5.2], yaw=0.0, length=0.47, bays=[[0, 0.47, "panel", "panel_0"]]),
        dict(at=[X[0], Y[0]], yaw=Q, length=8.35, bays=[[0, 0.25, "wood"], [0.25, 2.1, "window"], [2.1, 2.65, "panel", "panel_2"], [2.65, 4.95, "window"], [4.95, 5.5, "panel", "panel_5"], [5.5, 7.65, "window"], [7.65, 8.2, "panel", "panel_1"], [8.2, 8.35, "wood"]]),
        dict(at=[X[1], Y[0]], yaw=2 * Q, length=5.13, bays=[[0, 0.3, "wood"], [0.3, 2.3, "window"], [2.3, 2.83, "panel", "panel_0"], [2.83, 4.83, "window"], [4.83, 5.13, "wood"]]),
    ]
    structure = [
        dict(type="dining_walls", runs=runs, x=X, y=Y, dado_height=0.84, head=2.78, frieze=[2.95, 3.16], ceiling=3.36, **skin),
        dict(type="painted_ceiling", x=X, y=Y, height=3.36, center=[-0.7, 4.5], size=4.2, gold="gold", ground="ceiling_field", picture="ceiling", mirror="mirror"),
        dict(type="patterned_carpet", x=[X[0], 4.4], y=[Y[0], 10.7], tile=1.2, material="carpet"),
        dict(type="service_alcove", at=[X[1], 5.2], yaw=-Q, width=1.8, depth=2.2, height=2.78, stairs=True, wood="lacquer"),
        dict(type="service_alcove", at=[X[0] + 0.28, Y[1]], yaw=0.0, width=1.94, depth=2.4, height=2.78, desk=[0.1, 0.92], curtain=[0.93, 1.13], curtain_top=1.72, window=[0.98, 1.66, 1.0, 2.62], side_windows=[[0.3, 0.72], [1.35, 1.98]], wood="umber", trim="gold", sign="sign", ink="gilt_line", velvet="velvet", frosted="frosted", pane="pane"),
        dict(type="painted_shopfront", at=[-1.6, 13.4], yaw=0.0, width=5.5, name="Fleurs", letters=[-0.42, 1.4, -2.0], paint="red_paint", gold="gilt_line", stone="stone", dark="shop"),
        dict(type="arcade_street", fronts=[[-9.5, 13.0, Q, 15], [0.0, -9.0, 2 * Q, 9]], stone="stone", shade="shop", paving="paving", globe="globe", shoplight="shoplight", lamps=26 if night else 0),
    ]
    if not night:
        structure += [dict(type="tree", center=[x, y], height=h, width=w, leaves="leaves", bark="bark") for x, y, h, w in ((-6.4, 9.0, 4.6, 3.4), (-6.0, 13.5, 5.2, 3.8), (-6.8, 4.6, 4.8, 3.2), (-1.6, -5.2, 4.6, 3.4), (2.4, -5.6, 5.0, 3.6))]
    warm = [1.0, 0.68, 0.38] if night else [1.0, 0.68, 0.3]
    lights = dict(brass="brass", wax="wax", bulb="bulb", shade="shade", color=warm)
    p = 15.0 if night else 4.5
    date = "wen"[:2] + "cr"  # the table for two: covers on both sides, candles and a rose
    tables = [[0.77, 1.62, 0.0, 0.72, 0.72, "weh"], [0.76, 2.83, 0.0, 0.72, 0.72, date if night else "weh"], [0.78, 4.87, 0.0, 0.72, 0.72, "weh"], [0.78, 5.72, 0.0, 0.72, 0.72, "we"], [0.72, 7.25, 0.0, 0.72, 0.72, "weh"],
              [-0.83, 2.78, 0.03, 0.66, 0.66, "n"], [-0.6, 4.5, 0.0, 0.66, 0.66, "n"], [-0.45, 7.2, 0.0, 1.05, 0.72, ""],
              [-1.95, 2.75, 0.0, 0.72, 0.72, "wh"], [-1.98, 3.95, 0.0, 0.72, 0.72, "wh"], [-1.95, 6.1, 0.0, 0.72, 0.72, "wh"], [-1.95, 7.05, 0.0, 0.72, 0.72, "wh"]]
    if night:
        tables = [[*t[:5], t[5].replace("h", "") + "c"] if i != 1 else t for i, t in enumerate(tables)]
    chairs = [[0.11, 1.5, Q], [0.1, 2.76, Q + 0.05], [0.1, 4.68, Q], [0.12, 5.18, Q - 0.04], [0.11, 5.75, Q], [0.06, 7.2, Q], [-0.5, 1.66, 2 * Q + 0.05], [-1.29, 3.95, -Q], [-1.27, 6.1, -Q - 0.05]]
    items = [
        dict(type="laid_tables", at=tables, height=0.745, hang=0.42, flame=1.1, cloth="linen", iron="lacquer", china="china", rim="rim", silver="silver", napkin="linen", glass="glass", wine="wine", fire="fire", paper="paper", rose="rose", brass="brass"),
        dict(type="lacquer_chairs", at=chairs, lacquer="lacquer", gold="gilt_line", velvet="velvet"),
        dict(type="waiter_tables", at=[[-0.86, 3.42, 0.62, 0.42], [-0.62, 5.15, 0.6, 0.4]], height=0.72, wood="lacquer", cloth="linen"),
        dict(type="velvet_banquette", at=[[1.78, 6.475, -Q, 3.35], [1.66, 2.35, -Q, 3.0], [-2.95, 3.0, Q, 5.0], [-2.95, 6.9, Q, 2.5], [-2.35, 5.05, 2 * Q, 0.95]], velvet="velvet", wood="lacquer", gold="gilt_line"),
        dict(type="alabaster_chandelier", at=[[-0.7, 4.5, 3.36, 1.17, 0.46, 8], [-1.98, 6.45, 3.36, 0.92, 0.23, 4], [0.74, 6.45, 3.36, 0.92, 0.23, 4], [-1.98, 2.0, 3.36, 0.92, 0.23, 4], [-1.87, 9.5, 2.78, 0.56, 0.23, 4]], bowl="bowl", power=p, **lights),
        dict(type="mirror_sconces", at=[[X[1] - 0.02, 7.0, -Q], [X[1] - 0.02, 1.85, -Q]], top=2.72, power=p, **lights),
        dict(type="marquetry_cabinet", center=[1.93, 4.5], yaw=0.0, size=[0.5, 0.42, 0.92], load="champagne", wood="mahogany", gold="gilt_line", marble="red_marble", inlay="inlay", silver="silver", ice="glass", paper="paper", cover="cover"),
        dict(type="marquetry_cabinet", center=[-0.45, 7.94], yaw=0.0, size=[1.0, 0.4, 0.9], load="flowers", wood="mahogany", gold="gilt_line", marble="red_marble", inlay="inlay", silver="silver", ice="glass", paper="paper", cover="cover", blossom="blossom"),
    ]
    art = lambda name, **k: dict(kind="art", picture=name, color=(0.5, 0.45, 0.35), rough=0.45, **k)
    glowing = 1.6 if night else 1.0
    materials = {
        **{f"panel_{i}": art(f"panel_{i}", coat=1.0) for i in range(6)}, "frieze": art("frieze", coat=0.8), "medal": art("medal", coat=0.8), "sign": art("sign", coat=0.5, tint=(0.75, 0.66, 0.52) if night else (0.95, 0.94, 0.88)), "ceiling": art("ceiling", coat=0.7, tint=(0.46, 0.27, 0.13) if night else (0.33, 0.17, 0.08)), "ceiling_field": art("scrollwork", coat=0.5), "coving": art("scrollwork", coat=0.2),
        "carpet": dict(kind="art", picture="carpet", tint=(0.8, 0.8, 0.8) if night else (1.5, 1.5, 1.5), color=(0.05, 0.05, 0.07), rough=0.95, coat=0.0, relief="dirty_carpet"),
        "gold": dict(kind="gilding", color=(1.0, 0.74, 0.34) if night else (1.0, 0.66, 0.2), dirt=(0.16, 0.075, 0.02), rough=0.25, metal=0.65 if night else 1.0, reach=0.03), "gilt_line": dict(kind="plain", color=(0.78, 0.52, 0.18), rough=0.3, metal=1.0), "gilt_wood": dict(kind="aged_paint", color=(0.24, 0.12, 0.045), dirt=(0.3, 0.2, 0.12), rough=0.4, metal=0.25, reach=0.05),
        "lacquer": dict(kind="plain", color=(0.012, 0.011, 0.012), rough=0.16), "mahogany": dict(kind="timber", texture="walnut_veneer_02", tile=0.8, tint=(0.13, 0.04, 0.02), color=(0.08, 0.025, 0.015), wear=0.3, sideways=True, relief=0.1, shine=0.45), "inlay": dict(kind="plain", color=(0.4, 0.2, 0.07), rough=0.3),
        "red_paint": dict(kind="plain", color=(0.34, 0.006, 0.012), rough=0.3), "umber": dict(kind="plain", color=(0.035, 0.018, 0.01), rough=0.3),
        "red_marble": dict(kind="marble", color=(0.2, 0.075, 0.055), vein=(0.42, 0.33, 0.28), slab=3.0), "velvet": dict(kind="velvet", color=(0.13, 0.004, 0.01) if night else (0.1, 0.002, 0.006), rough=0.9), "linen": dict(kind="damask", color=(0.8, 0.79, 0.77), rough=0.75),
        "mirror": dict(kind="old_mirror", color=(0.8, 0.8, 0.76), rough=0.02), "frosted": dict(kind="pane", color=(0.95, 0.9, 0.8) if night else (0.9, 0.9, 0.84), frost=0.45, milky=not night), "pane": dict(kind="pane", color=(0.93, 0.95, 0.94)), "glass": dict(kind="clear_glass", color=(1.0, 1.0, 1.0)),
        "china": dict(kind="plain", color=(0.82, 0.81, 0.77), rough=0.08), "rim": dict(kind="plain", color=(0.55, 0.42, 0.14), rough=0.25, metal=0.9), "silver": dict(kind="plain", color=(0.86, 0.84, 0.8), rough=0.14, metal=1.0), "paper": dict(kind="plain", color=(0.8, 0.78, 0.72), rough=0.6), "cover": dict(kind="plain", color=(0.16, 0.02, 0.05), rough=0.5),
        "brass": dict(kind="plain", color=(0.95, 0.58, 0.18), rough=0.15, metal=1.0), "wax": dict(kind="glow", color=(1.0, 0.62, 0.28) if night else (1.0, 0.6, 0.03), power=2.5 if night else 1.1), "bulb": dict(kind="glow", color=(1.0, 0.7, 0.36), power=22.0), "shade": dict(kind="lampshade", color=(1.0, 0.5, 0.12) if night else (1.0, 0.7, 0.1), power=0.75 * glowing if night else 0.28, rough=0.8), "bowl": dict(kind="alabaster", color=(1.0, 0.45, 0.0) if night else (1.0, 0.47, 0.0), power=0.75, rough=0.4),
        "blossom": dict(kind="plain", color=(0.62, 0.25, 0.42), rough=0.7), "rose": dict(kind="plain", color=(0.42, 0.008, 0.02), rough=0.55), "stone": dict(kind="scan", texture="plastered_wall_04", color=(0.6, 0.56, 0.48), tint=(0.95, 0.88, 0.74) if night else (0.85, 0.77, 0.62), tile=2.5, depth=0.01, strength=0.5), "shop": dict(kind="plain", color=(0.05, 0.045, 0.04), rough=0.15), "paving": dict(kind="scan", texture="concrete_floor_02", color=(0.4, 0.4, 0.4), tint=(0.9, 0.86, 0.78) if night else (0.4, 0.38, 0.34), tile=3.0, depth=0.01),
        "wine": dict(kind="plain", color=(0.09, 0.002, 0.008), rough=0.03), "leaves": dict(kind="blades", color=(0.12, 0.2, 0.05) if night else (0.2, 0.34, 0.05)), "bark": dict(kind="plain", color=(0.1, 0.07, 0.05), rough=0.9),
        "shoplight": dict(kind="glow", color=(1.0, 0.47, 0.14), power=0.55), "fire": dict(kind="glow", color=(1.0, 0.5, 0.13), power=16.0), "globe": dict(kind="glow", color=(1.0, 0.7, 0.36), power=12.0),
    }
    if night:
        sky, light = [(0.03, 0.045, 0.11), (0.02, 0.035, 0.1), (0.008, 0.015, 0.05)], 0.6
    else:
        sky, light = [(0.95, 0.95, 0.93), (0.9, 0.92, 0.94), (0.7, 0.8, 0.95)], 13.0
    # daylight (or the arcade's evening glow) entering by the five windows
    glow, tone = (4, (1.0, 0.72, 0.45)) if night else (88, (0.78, 0.89, 1.0))
    # by day it falls steeply, strongest from the street side, so the tables shine and the ceiling stays dark
    back, down, wide = (0.3, 1.75, 1.6) if night else (0.6, -0.4, 1.3)
    lamps = [dict(name="WindowLight", at=[X[0] + back, y, 1.9], power=glow * (1 if night else 0.55), color=tone, size=wide, target=[0.4, y, down]) for y in (1.0, 3.65, 6.4)] + [dict(name="WindowLight", at=[x, Y[0] + back, 1.95], power=glow, color=tone, size=wide, target=[x, 4.5, down]) for x in (0.67, -1.86)]
    if night:  # a street lamp on the shop across the lane
        lamps.append(dict(name="LaneLight", at=[-2.4, 11.6, 3.1], power=60, color=(1.0, 0.72, 0.42), size=0.4, target=[-2.0, 13.4, 1.9]))
    finish = dict(fstop=5.6, focus=1.3, bloom=0.3, vignette=0.3) if night else dict(fstop=8.0, focus=4.0, bloom=0.15, vignette=0.15)
    atmosphere = dict(sky=sky, sky_power=light, clouds=0.0, haze=(0.0, 0.0, 0.0), haze_distance=1000, dust=0.0, dust_top=0, sun=dict(azimuth=-1.0, elevation=0.9, power=0.0, color=(1.0, 0.95, 0.88), angle=0.02), lamps=lamps, finish=finish)
    for group in (structure, items):
        for i, e in enumerate(group):
            e["id"] = f"{e['type']}_{i:02d}"
    camera = dict(position=[0.0, 0.0, EYE], yaw=(W / 2 - VP[0]) / FOCAL, pitch=(VP[1] - H / 2) / FOCAL, lens_mm=FOCAL / W * 36)
    if night:  # seated on the banquette's side, looking across the candles at the empty chair and the room behind it
        camera = dict(position=[1.46, 2.72, 1.24], yaw=-1.24, pitch=-0.1, lens_mm=19.0)
    return r3(dict(version=2, env="photo", seed=1, attempt=0, image=[W, H] if not night else [1600, 900], camera=camera, materials=used_materials(materials, structure, items), structure=structure, items=items, atmosphere=atmosphere))


if __name__ == "__main__":
    ensure()
    Path(sys.argv[1]).write_text(dumps(make_spec("night" in sys.argv[2:])), encoding="utf-8")
