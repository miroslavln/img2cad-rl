"""Recipe for a photo of the main room of Omnia Nightclub, Las Vegas: python -m scene_gen.recipes.omnia OUT.json [show]

`show` replaces the white light of the photo with blue beams.
Photo: "Omnia Las Vegas 2025 - 3" by InvadingInvader, Wikimedia Commons, CC BY 4.0. Positions were measured in it at 1280 x 960 px.
The focal length comes from the phone's 24 mm lens, the horizon from heads on the far galleries, which stand as high as the viewer.
z = 0 is the gallery floor the viewer stands on; the dance floor lies below it.
"""

import math
import sys
from pathlib import Path

from scene_gen.common import r3, used_materials
from scene_gen.spec import dumps

W, H, FOCAL, HORIZON, EYE, FLOOR = 1280, 960, 887, 630, 1.64, -4.2
PITCH = math.atan((HORIZON - H / 2) / FOCAL)


def ray(u, v):
    x, up = (u - W / 2) / FOCAL, (H / 2 - v) / FOCAL
    return x, math.cos(PITCH) - up * math.sin(PITCH), math.sin(PITCH) + up * math.cos(PITCH)


def on(u, v, z):
    """Plan position seen at pixel (u, v) if it is at height z."""
    x, y, up = ray(u, v)
    t = (z - EYE) / up
    return [x * t, y * t]


def at(u, d, v=480):
    """Plan position in photo column u at distance d."""
    x, y, _ = ray(u, v)
    return [x / y * d, d]


def height(v, d):
    """Height seen in photo row v at distance d."""
    _, y, up = ray(640, v)
    return EYE + up / y * d


def make_spec(show: bool = False) -> dict:
    led = (-1.05, -0.35)  # LED band of the galleries: bottom, top
    left = [on(u, v, led[1]) for u, v in ((594, 694), (501, 703), (406, 714), (298, 731), (190, 754), (100, 766), (0, 777))]
    right = [on(u, v, led[1]) for u, v in ((1239, 774), (1144, 750), (1124, 738), (1002, 716), (920, 707), (839, 701))]
    gallery = [[left[0][0] - 9, left[0][1] + 3.4], [left[0][0] - 2.2, left[0][1] + 2.2], *left, [-10.4, 9], [-9.4, 5.2], [-6.5, 2.6], [-3, 1.75], [0, 1.5], [3, 1.75], [6.8, 2.8], [9.3, 5.4], [10.2, 8.5], *right, [right[-1][0] + 2.2, right[-1][1] + 2.2], [right[-1][0] + 8, right[-1][1] + 3.4]]
    halo = [on(u, v, 4.55) for u, v in ((1127, 515), (980, 517), (840, 519), (698, 521), (540, 528), (420, 531), (322, 533))]
    ring_c, ring_z = [-0.2, 10.2], EYE + 3.0
    beam = dict(power=60000, color=[0.12, 0.3, 1.0], angle=0.075) if show else None
    items = [
        dict(type="ring_chandelier", center=ring_c, z=ring_z, pitch=0.085, cables=8, material="bronze", led="led_dots", stud="led_stud",
             rings=[dict(inner=4.2, outer=4.9, height=0.5, flare=0.36, studs=0.62), dict(inner=3.42, outer=3.84, height=0.42, drop=-0.08, studs=0.75), dict(inner=2.72, outer=3.1, height=0.42, drop=-0.14, studs=0.75), dict(inner=2.05, outer=2.4, height=0.42, drop=-0.2, studs=0.75), dict(inner=1.3, outer=1.72, height=0.42, drop=-0.26, studs=0.75)],
             heads=[dict(radius=4.56, count=26, size=1.0, beam=beam), dict(radius=1.5, count=12, size=0.95, drop=-0.28, shift=0.4, beam=beam)]),
        dict(type="crystal_column", center=ring_c, radius=1.05, z=ring_z + 0.75, top=12.0, strings=110, glow=2600),
        # round ceiling pieces with bulb chandeliers over the galleries
        dict(type="drum", center=at(172, 14.5), radius=2.75, z=3.35, top=5.6, material="flutes", trim="bronze_dark", ceiling="ceiling"), dict(type="bulb_chandelier", center=at(143, 13.6), z=height(545, 13.6), radius=1.3, rod=0.8, frame="gold", bulb="bulb", glow=420),
        dict(type="drum", center=at(1245, 14.0), radius=2.75, z=3.4, top=5.6, material="flutes", trim="bronze_dark", ceiling="ceiling"), dict(type="bulb_chandelier", center=at(1262, 13.2), z=height(528, 13.2), radius=1.25, rod=0.8, frame="gold", bulb="bulb", glow=420),
        dict(type="drum", center=[7.95, 8.6], radius=2.5, z=4.95, top=4.0, material="flutes", trim="bronze_dark", ceiling="ceiling"), dict(type="drum", center=[-8.5, 8.6], radius=2.5, z=4.6, top=4.0, material="flutes", trim="bronze_dark", ceiling="ceiling"),
        dict(type="drum", center=at(455, 29.5), radius=3.6, z=3.0, top=1.7, material="flutes", trim="bronze_dark", ceiling="ceiling"), dict(type="drum", center=at(985, 28.5), radius=3.8, z=3.0, top=1.7, material="flutes", trim="bronze_dark", ceiling="ceiling"),
        # far galleries: gold panels and mirrored columns
        dict(type="slat_wall", center=at(470, 30.5), yaw=0.12, z=0.15, size=[4.6, 3.1], bands=9, material="gold_pad", strip="strip_gold", trim="bronze_dark", glow=260, glow_color=[1.0, 0.7, 0.36]),
        dict(type="slat_wall", center=at(1018, 29.5), yaw=-0.12, z=0.15, size=[5.6, 3.1], bands=9, material="gold_pad", strip="strip_gold", trim="bronze_dark", glow=320, glow_color=[1.0, 0.7, 0.36]),
        *[dict(type="column", center=at(u, d), radius=0.42, z=[0.0, 3.4], material="chips") for u, d in ((447, 28.8), (918, 28.0), (75, 17.5), (1275, 17))],
        # stage end
        dict(type="stage_screens", center=at(709, 37), yaw=0.0, z=height(584, 37), pitch=0.92, gap=0.13, bow=1.6, widths=[15.4, 15.4, 14.6, 12.6, 8.0], led="led_white", lights=[[x, 0.25, 1.0] for x in (-3.9, -2.6, -1.3, 0, 1.3, 2.6, 3.9)] + [[x, -0.75, 0.9] for x in (-5.6, -2.2, 1.7, 5.6)] + [[x, -2.75, 0.9] for x in (-3.2, 3.2)]),
        dict(type="club_bar", center=at(716, 35.5), yaw=0.0, z=FLOOR + 0.6, width=11.5, globes=11, material="bronze_dark", top="gloss", strip="strip_gold", globe="bulb_soft"),
        dict(type="dj_booth", center=at(778, 17.4), yaw=0.03, z=FLOOR + 0.45, size=[3.5, 1.1, 1.05], led="led_white", screen="screen"),
        dict(type="block", center=at(778, 18.6), yaw=0.03, size=[5.2, 3.6, 0.45], z=FLOOR, material="gloss", bevel=0.03),
        *[dict(type="banquette", center=[x, y], facing=f, z=FLOOR, radius=1.7, sweep=3.6, material="leather", strip="strip_gold", tables=[[-0.45, 0.2], [0.45, 0.2]]) for x, y, f in ((-6.6, 12.5, 0.4), (-6.4, 17.0, 0.2), (-5.4, 21.5, 0.0), (8.6, 13.0, 2.8), (8.9, 17.4, 3.0), (8.4, 21.8, 3.1), (-1.6, 25.5, -1.57), (6.4, 26.0, -1.57))],
        # people
        dict(type="crowd", area=[[-6, 9], [7.5, 9], [8, 16], [-5.5, 16]], z=FLOOR, count=120, gap=0.5, look=at(778, 18), keep_out=[[*at(775, 15.6), 1.5], [-6.6, 12.5, 2.0], [8.6, 13, 2.0]]),
        dict(type="crowd", area=[[-5, 16], [9, 16], [8.6, 33], [-4.4, 33]], z=FLOOR, count=430, gap=0.45, look=at(778, 17), keep_out=[[*at(778, 18.5), 2.9], [-6.4, 17, 2.0], [-5.4, 21.5, 2.0], [8.9, 17.4, 2.0], [8.4, 21.8, 2.0], [-1.6, 25.5, 1.8], [6.4, 26, 1.8]]),
        dict(type="crowd", area=[[*at(720, 18.7)], [*at(850, 18.7)], [*at(850, 20.2)], [*at(720, 20.2)]], z=FLOOR + 0.45, count=7, gap=0.6, look=[2.0, 5.0]),
        dict(type="crowd", line=left[2:], band=[0.5, 3.6], z=0.0, count=80, gap=0.45, look=[1.0, 15.0]), dict(type="crowd", line=right[:-2], band=[0.5, 3.4], z=0.0, count=66, gap=0.45, look=[1.0, 15.0]), dict(type="crowd", line=left[:3], band=[0.5, 2.5], z=0.0, count=8, gap=0.6, look=[2.0, 17.0]), dict(type="crowd", line=right[-3:], band=[0.5, 2.5], z=0.0, count=6, gap=0.6, look=[2.0, 17.0]),
    ]
    structure = [
        dict(type="club_shell", center=[1.6, 17.0], radius=[17.5, 23.5], floor=FLOOR, wall_top=7.0, dome=6.0, floor_material="gloss_floor", wall="wall", ceiling="ceiling"),
        dict(type="balcony", path=gallery, z=0.0, depth=6.5, led_z=led, parapet=0.62, rail=1.08, floor=FLOOR, led="led_band", fascia="fascia", trim="bronze_dark", under="wall", strip="strip_dim"),
        dict(type="soffit", path=halo, led_z=[3.65, 4.55], depth=9.0, rise=2.2, led="led_band", material="ceiling_blue", trim="bronze_dark"),
        *[dict(type="haze", x=[-17, 20], y=[-7, 42], z=z, density=d, color=[0.66, 0.6, 1.0]) for z, d in (([FLOOR, -0.6], 0.026), ([-0.59, 2.6], 0.013), ([2.61, 13], 0.006))],
    ]
    materials = {
        "bronze": dict(kind="hammered", color=(0.2, 0.13, 0.1), rough=0.4, metal=0.85, scale=42.0), "bronze_dark": dict(kind="plain", color=(0.05, 0.036, 0.03), rough=0.3, metal=0.6), "gold": dict(kind="plain", color=(0.75, 0.5, 0.22), rough=0.25, metal=1.0),
        "flutes": dict(kind="wood", color=(0.34, 0.16, 0.08), rough=0.45), "ceiling": dict(kind="plain", color=(0.007, 0.006, 0.009), rough=0.7), "ceiling_blue": dict(kind="plain", color=(0.09, 0.1, 0.16), rough=0.6), "wall": dict(kind="hammered", color=(0.05, 0.04, 0.035), rough=0.5, metal=0.3, scale=7.0),
        "fascia": dict(kind="plain", color=(0.07, 0.05, 0.05), rough=0.35, metal=0.3), "gold_pad": dict(kind="leather", color=(0.55, 0.36, 0.17), rough=0.4), "chips": dict(kind="plain", color=(0.62, 0.52, 0.42), rough=0.12, metal=1.0), "gloss": dict(kind="plain", color=(0.012, 0.011, 0.014), rough=0.15), "gloss_floor": dict(kind="plain", color=(0.02, 0.018, 0.022), rough=0.22),
        "leather": dict(kind="leather", color=(0.06, 0.03, 0.022), rough=0.38), "led_white": dict(kind="glow", color=(0.76, 0.72, 1.0), power=4.5), "led_band": dict(kind="glow", color=(0.8, 0.75, 1.0), power=4.0), "led_dots": dict(kind="glow", color=(0.7, 0.73, 1.0), power=11.0), "led_stud": dict(kind="glow", color=(0.9, 0.95, 1.0), power=14.0),
        "bulb": dict(kind="glow", color=(1.0, 0.66, 0.3), power=45.0), "bulb_soft": dict(kind="glow", color=(1.0, 0.72, 0.42), power=8.0), "strip_dim": dict(kind="glow", color=(1.0, 0.55, 0.2), power=0.12), "strip_gold": dict(kind="glow", color=(1.0, 0.62, 0.24), power=6.0), "screen": dict(kind="glow", color=(0.3, 0.5, 1.0), power=2.0),
    }
    lamps = [dict(name="RingLight", at=[*ring_c, ring_z - 0.4], target=[*ring_c, -4], power=900, color=[0.62, 0.6, 1.0], size=7.0), dict(name="Stage", at=[2.8, 33, 2.5], target=[2.0, 18, -4], power=3200, color=[0.66, 0.56, 1.0], size=8.0)]
    atmosphere = dict(sky=[(0.0, 0.0, 0.0)] * 3, sky_power=0.0, clouds=0.0, haze=(0.0, 0.0, 0.0), haze_distance=1000, dust=0.0, dust_top=0, sun=dict(azimuth=0.0, elevation=1.5, power=0.0, color=(1, 1, 1), angle=0.01), lamps=lamps, finish=dict(fstop=8.0, focus=14.0, bloom=0.35, vignette=0.2))
    if show:  # dark room, blue LEDs and beams
        for name, color, power in (("led_white", (0.03, 0.12, 1.0), 1.5), ("led_band", (0.04, 0.1, 1.0), 1.6), ("led_dots", (0.3, 0.5, 1.0), 12.0)):
            materials[name].update(color=color, power=power)
        structure[-1]["density"] = 0.014
        for q in lamps:
            q.update(power=q["power"] * 0.16, color=[0.2, 0.35, 1.0])
    for group in (items, structure):
        for i, e in enumerate(group):
            e["id"] = f"{e['type']}_{i:02d}"
    camera = dict(position=[0.0, 0.0, EYE], yaw=0.0, pitch=PITCH, lens_mm=FOCAL / W * 36)
    return r3(dict(version=2, env="photo", seed=1, attempt=0, image=[W, H], camera=camera, materials=used_materials(materials, structure, items), structure=structure, items=items, atmosphere=atmosphere))


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(dumps(make_spec("show" in sys.argv[2:])), encoding="utf-8")
