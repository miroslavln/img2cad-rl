"""Recipe for one public photo of the Cubo beach bar in Varna: python -m scene_gen.recipes.cubo OUT.json

Positions were measured in the photo (911 x 683 px as viewed) with a level-horizon camera 1.62 m above the deck.
"""

import math
import sys
from pathlib import Path

from scene_gen.common import r3, used_materials
from scene_gen.spec import dumps

W, H, FOCAL, HORIZON, EYE, DECK = 911, 683, 688, 357, 1.62, 0.15


def floor(u, v):
    """Deck position seen at photo pixel (u, v)."""
    d = FOCAL * EYE / (v - HORIZON)
    return [(u - W / 2) / FOCAL * d, d]


def at(u, d):
    """Position at distance `d` in the photo column `u`."""
    return [(u - W / 2) / FOCAL * d, d]


def recipe() -> dict:
    canvas = lambda r, h, **k: dict(kind="market", radius=r, height=h, pole="wood_dark", materials=["canvas_cream"], vent=True, drop=0.27, **k)
    straw = dict(kind="thatch", radius=1.35, height=2.35, pole="wood_grey", materials=["straw"])
    stool = lambda p, yaw=0.0: dict(type="model", asset="painted_wooden_stool", center=p, yaw=yaw, scale=[0.92, 0.88, 0.76 / 0.579], tint=[0.5, 0.32, 0.17])
    pedestal = lambda p, u=None: dict(type="table", style="pedestal", center=p, yaw=0.0, size=[0.5, 0.5], height=0.76, material="wood_grey", foot_material="concrete_white", umbrella=u)
    trestle = lambda p, w, yaw=0.0: dict(type="table", style="trestle", center=p, yaw=yaw, size=[w, 0.7], height=0.78, material="wood_white")
    sofa_sea = math.pi / 2

    items = [
        pedestal(floor(336, 584), canvas(0.97, 2.27)), stool(floor(254, 588), 0.1), stool(floor(301, 562), -0.15), stool(floor(406, 579), 0.12), stool(floor(385, 514), 0.05), stool(floor(457, 509), -0.2),
        pedestal(floor(496, 538)),
        trestle(at(669, 7.9), 0.8), dict(type="parasol", center=at(669, 7.9), umbrella=canvas(1.42, 2.3)),
        stool(floor(628, 509), 0.1), stool(floor(677, 524), -0.05), stool(floor(737, 518), 0.2), stool(at(700, 9.0), 0.4),
        trestle(at(395, 9.0), 1.1), trestle(at(496, 10.0), 0.75), stool(at(330, 8.9)), stool(at(455, 9.4), 0.3), stool(at(540, 9.8), 0.1),
        dict(type="parasol", center=at(392, 10.7), umbrella=canvas(1.45, 2.3)), dict(type="parasol", center=at(499, 14.0), umbrella=canvas(1.3, 2.4)), dict(type="parasol", center=at(411, 16.5), umbrella=canvas(1.3, 1.95)),
        stool(floor(105, 520), 0.3), stool(floor(205, 512), -0.1), trestle(at(150, 7.6), 0.8, 0.2),
        # left: pine in a timber box, stall behind it
        dict(type="model", asset="planter_box_01", center=at(18, 6.1), yaw=0.0, scale=[1.45, 2.5, 1.0]),
        dict(type="pine_tree", center=at(18, 6.1), z=0.35, height=4.3, crown=1.7, trunk=0.105, bare=0.36, lean=0.1, lean_dir=0.2, branches=42, tufts=34, material="pine_bark", needles="needles"),
        dict(type="block", center=at(20, 9.5), yaw=0.0, size=[2.2, 0.8, 1.15], material="stall_dark"),
        dict(type="block", center=at(141, 8.2), yaw=0.0, size=[0.1, 0.1, 2.6], material="paint_white"),
        dict(type="model", asset="pachira_aquatica_01", pieces=["pachira_aquatica_01_bark_d", "pachira_aquatica_01_leaves_d"], center=at(180, 8.6), yaw=0.4, scale=[1.05] * 3),
        dict(type="model", asset="pachira_aquatica_01", pieces=["pachira_aquatica_01_bark_c", "pachira_aquatica_01_leaves_c"], center=at(205, 9.3), yaw=2.0, scale=[1.5] * 3),
        # right: grass, bar building with a terrace on top
        dict(type="grass_clump", center=at(915, 4.2), radius=0.42, height=1.6, blades=2200, material="grass"),
        dict(type="bar", center=[9.6, 14.6], facing=math.pi, width=8.0, shelves=2, stools=5, strip="bulb_warm", upholstery="wood_dark", front="wood_grey"),
        dict(type="canopy", center=[9.4, 14.6], yaw=math.pi / 2, size=[9.6, 5.0], height=2.3, material="paint_white", roof="flat", roof_material="wood_grey"),
        dict(type="railing", path=[[6.6, 8.8, 1.95], [6.6, 15.5, 1.3]], height=0.85, rails=3, material="paint_white"),
        dict(type="canopy", center=[10.2, 15.5], yaw=math.pi / 2, size=[7.0, 3.4], height=3.75, material="wood_dark", roof="slats", roof_material="wood_dark"),
        # behind: plants, cool box, board, chairs towards the sea
        dict(type="model", asset="pachira_aquatica_01", pieces=["pachira_aquatica_01_bark_c", "pachira_aquatica_01_leaves_c"], center=at(498, 17), yaw=0.0, scale=[1.4] * 3),
        dict(type="model", asset="potted_plant_02", center=at(476, 14.5), yaw=0.5, scale=[1.3] * 3), dict(type="grass_clump", center=at(604, 16), radius=0.45, height=1.3, blades=350, material="grass"),
        dict(type="block", center=at(401, 11.5), yaw=0.2, size=[0.55, 0.5, 0.95], material="blue"), dict(type="block", center=at(552, 16.5), yaw=0.0, size=[1.2, 0.06, 0.55], z=0.35, material="blue"),
        *[dict(type="parasol", center=at(u, d), umbrella=straw) for u, d in ((175, 19), (232, 21), (262, 17), (300, 24), (338, 30), (560, 34), (650, 31))],
        dict(type="sunbeds", center=[-2, 35], facing=sofa_sea, cols=9, rows=2, spacing=[4.2, 5.0], umbrella=straw, frame="wood_grey", cushion="canvas_cream", towel="blue"),
        dict(type="model", asset="pachira_aquatica_01", pieces=["pachira_aquatica_01_bark_d", "pachira_aquatica_01_leaves_d"], at=[[*at(165, 12), 1.0], [*at(230, 14), 2.4], [*at(262, 15.5), 4.0]], center=[0, 0], yaw=0.0, scale=[1.25] * 3),
        dict(type="model", asset="anthurium_botany_01", pieces=["anthurium_botany_01_a", "anthurium_botany_01_b"], at=[[*at(195, 8.2), 0.4], [*at(60, 5.7), 1.0]], center=[0, 0], yaw=0.0, z=0.0, scale=[0.9] * 3),
        dict(type="model", asset="potted_plant_02", center=at(243, 11), yaw=2.0, scale=[1.4] * 3),
        # small things that make it feel used
        dict(type="model", asset="wine_bottles_01", pieces=["wine_bottles_01_alsace", "wine_bottles_01_champagne"], center=at(395, 9.0), yaw=0.5, z=0.78, scale=[0.5, 0.5, 1.0]),
        dict(type="model", asset="standing_chalkboard_01", center=at(772, 10.5), yaw=0.25, scale=[0.8] * 3),
        dict(type="model", asset="plastic_crate_01", at=[[*at(797, 11.6), 0.2], [*at(812, 11.4), 0.5]], center=[0, 0], yaw=0.0, scale=[1.1] * 3), dict(type="model", asset="plastic_crate_01", center=at(797, 11.6), yaw=0.32, z=0.29, scale=[1.1] * 3),
        dict(type="model", asset="wooden_crate_01", center=at(112, 8.9), yaw=0.2, scale=[1.0] * 3),
        dict(type="model", asset="flood_lights", pieces=["flood_lights_floor_double_a"], center=at(853, 14.0), yaw=0.2, z=4.15, scale=[1.1] * 3), dict(type="block", center=at(853, 14.0), yaw=0.0, size=[0.06, 0.06, 4.15], material="wood_dark"),
        dict(type="palm_tree", center=at(368, 21), height=2.3, lean=0.05, lean_dir=0.3, crown=1.3, fronds=20, material="pine_bark"),
        # overhead: awning edge, bulbs, mirror ball
        dict(type="block", center=[-1.6, 0.35], yaw=-0.18, size=[9.0, 3.4, 0.12], z=2.6, material="awning"),
        dict(type="string_lights", points=[[2.12, 3.2, 3.03], [-2.3, 9.0, 3.2]], sag=0.17, spacing=0.42, poles=False, material=["bulb_green", "bulb_red", "bulb_yellow", "bulb_blue"]),
        dict(type="string_lights", points=[[-0.68, 2.94, 3.0], [-3.47, 9.2, 3.0]], sag=0.12, spacing=0.42, poles=False, material=["bulb_red", "bulb_yellow", "bulb_red", "bulb_blue", "bulb_green"]),
        dict(type="string_lights", points=[[0.18, 14.0, 3.0], [6.3, 10.7, 3.0]], sag=0.15, spacing=0.4, poles=False, material=["bulb_green", "bulb_red", "bulb_yellow", "bulb_blue"]),
        dict(type="mirror_ball", at=[*at(736, 4.0), 2.475], radius=0.225, hang=0.2),
    ]
    structure = [
        dict(type="deck", center=[0.5, 0.4], yaw=math.pi / 2, size=[7.0, 16.0], height=DECK, plank=0.115, steps_at=0.0, material="deck_wood"),
        dict(type="deck", center=[0.5, 6.1], yaw=0.0, size=[16.0, 4.4], height=DECK, plank=0.115, steps_at=0.0, material="deck_wood"),
        dict(type="deck", center=[7.3, 12.8], yaw=0.0, size=[6.4, 9.0], height=DECK, plank=0.115, steps_at=0.0, material="deck_wood"),
        dict(type="beach", sea_azimuth=0.05, shore=54.0, level=-0.75, bumps=0.08, noise_seed=11, headlands=[], materials=["sand", "hills"]),
        dict(type="sea", azimuth=0.05, waves=0.06, material="sea_water"),
    ]
    materials = {
        "canvas_cream": dict(kind="canvas", color=(0.9, 0.83, 0.62)), "awning": dict(kind="canvas", color=(0.2, 0.18, 0.16)), "straw": dict(kind="straw", color=(0.4, 0.31, 0.19)),
        "wood_dark": dict(kind="wood", color=(0.1, 0.045, 0.025)), "wood_stool": dict(kind="wood", color=(0.2, 0.125, 0.065), wear=0.7), "wood_grey": dict(kind="wood", color=(0.32, 0.27, 0.19), wear=0.7), "wood_white": dict(kind="wood", color=(0.55, 0.54, 0.48), wear=0.6),
        "deck_wood": dict(kind="boards", color=(0.33, 0.28, 0.21), fade=0.75), "paint_white": dict(kind="wood", color=(0.68, 0.66, 0.61)), "pine_bark": dict(kind="scan", texture="pine_bark", tint=(1.5, 1.35, 1.2), tile=0.8, depth=0.03),
        "concrete_white": dict(kind="plain", color=(0.5, 0.47, 0.4), rough=0.9, grain=(9, 0.35, 0.01)), "stall_dark": dict(kind="plain", color=(0.03, 0.03, 0.035), rough=0.6),
        "needles": dict(kind="blades", color=(0.42, 0.62, 0.23)), "grass": dict(kind="blades", color=(0.3, 0.37, 0.17)), "blue": dict(kind="plain", color=(0.01, 0.06, 0.36), rough=0.4),
        "sand": dict(kind="beach_sand", tint=(1.3, 1.14, 0.92), outdoor=True), "hills": dict(kind="scrub", color=(0.07, 0.09, 0.035), outdoor=True), "sea_water": dict(kind="sea", color=(0.04, 0.27, 0.33), deep=(0.008, 0.07, 0.2), foam=0.35, rough=0.05, outdoor=True),
        "bulb_warm": dict(kind="glow", color=(1.0, 0.62, 0.28), power=3.0), "bulb_red": dict(kind="glow", color=(0.75, 0.03, 0.015), power=0.15), "bulb_green": dict(kind="glow", color=(0.01, 0.3, 0.12), power=0.15), "bulb_yellow": dict(kind="glow", color=(0.85, 0.5, 0.03), power=0.15), "bulb_blue": dict(kind="glow", color=(0.01, 0.09, 0.45), power=0.15),
    }
    atmosphere = dict(sky=[(0.55, 0.78, 1.0), (0.16, 0.42, 0.98), (0.04, 0.19, 0.75)], sky_power=1.0, sky_light=(0.6, 0.61, 0.6), clouds=0.3, cloud_color=(1.0, 1.0, 1.0), haze=(0.6, 0.74, 0.88), haze_distance=3500, dust=0.2, dust_top=20,
                      sun=dict(azimuth=-2.78, elevation=0.87, power=7.5, color=(1.0, 0.94, 0.83), angle=0.012), lamps=[])
    for i, e in enumerate(items):
        e["id"] = f"{e['type']}_{i:02d}"
    for i, e in enumerate(structure):
        e["id"] = f"{e['type']}{i}"
    camera = dict(position=[0.0, 0.0, EYE + DECK], yaw=0.0, pitch=math.atan((HORIZON - H / 2) / FOCAL), lens_mm=FOCAL / W * 36)
    return r3(dict(version=2, env="photo", seed=1, attempt=0, image=[1280, 960], camera=camera, materials=used_materials(materials, structure, items), structure=structure, items=items, atmosphere=atmosphere))


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(dumps(recipe()), encoding="utf-8")
