"""Recipe for one public photo of the Cubo beach bar in Varna: python -m scene_gen.recipes.cubo OUT.json [night [bar|back]]

Positions were measured in the photo (911 x 683 px as viewed) with a level-horizon camera 1.62 m above the deck.
The night follows videos made there after dark: `bar` looks along the counter, `back` from the sand towards the building behind.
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


def after_dark(items) -> list:
    """Lamps under the parasols, candles on the tables and a tree by the building behind."""
    straw = [e["center"] for e in items if e["type"] == "parasol" and e["umbrella"]["kind"] == "thatch"]
    tables = [e for e in items if e["type"] == "table"]
    canvas = [e["center"] for e in items if e["type"] in ("table", "parasol") and (e.get("umbrella") or {}).get("kind") == "market"]
    return [
        dict(type="lamps", at=[[x, y, 1.95] for x, y in straw], radius=0.07, power=170, material="straw_lamp"),
        dict(type="lamps", at=[[e["center"][0] + 0.12, e["center"][1] - 0.1, e["height"] + 0.04] for e in tables], radius=0.022, power=4, material="candle"),
        dict(type="lamps", at=[[x + 0.1, y, 1.9] for x, y in canvas], radius=0.04, power=22, material="straw_lamp"),
        dict(type="tree", center=[7.4, -4.1], height=4.2, width=3.0, leaves="tree_leaf", bark="pine_bark"),
    ]


def recipe(night: bool = False, view: str = "") -> dict:
    canvas = lambda r, h, **k: dict(kind="market", radius=r, height=h, pole="wood_dark", materials=["canvas_cream"], vent=True, drop=0.27, **k)
    straw = dict(kind="thatch", radius=1.35, height=2.35, pole="wood_grey", materials=["straw"])
    stool = lambda p, yaw=0.0: dict(type="bar_stool", center=p, yaw=yaw, height=0.76, material="wood_stool")
    shrubs = [dict(asset="searsia_lucida", pieces=[f"searsia_lucida_{k}_"], tall=t, tint=[1.7, 2.0, 1.3]) for k, t in (("a", 2.31), ("b", 1.98), ("c", 1.66), ("d", 1.41), ("e", 1.01))]
    house = [dict(asset="CashRegister_01", at=[-1.2, 1.45, 1.1], scale=0.72), dict(asset="wicker_basket_01", at=[1.6, 1.5, 1.1], yaw=0.3), dict(asset="wicker_basket_01", at=[-5.6, 1.4, 1.1], yaw=-0.2), dict(asset="painted_wooden_cabinet", at=[4.3, -2.1, 0.0], yaw=math.pi),
             dict(asset="lifebuoy", at=[-7.13, 0.85, 1.15], yaw=-math.pi / 2), dict(asset="outdoor_table_chair_set_01", at=[-4.8, 1.2, 2.65], yaw=0.4), dict(asset="outdoor_table_chair_set_01", at=[2.0, 0.9, 2.65], yaw=1.9), dict(asset="wine_barrel_01", at=[6.3, 1.2, 0.0])]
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
        dict(type="pine_tree", center=at(18, 6.1), z=0.3, height=3.5, crown=1.45, trunk=0.1, bare=0.34, lean=0.14, lean_dir=0.0, branches=46, tufts=40, material="pine_bark", needles="needles"),
        dict(type="counter", center=at(20, 9.5), yaw=0.0, size=[2.2, 0.8, 1.15], material="wood_dark_old", top="wood_grey"),
        dict(type="block", center=at(141, 8.2), yaw=0.0, size=[0.1, 0.1, 2.6], material="paint_white"),
        dict(type="model", asset="pachira_aquatica_01", pieces=["pachira_aquatica_01_bark_d", "pachira_aquatica_01_leaves_d"], center=at(180, 8.6), yaw=0.4, scale=[1.05] * 3),
        dict(type="model", asset="pachira_aquatica_01", pieces=["pachira_aquatica_01_bark_c", "pachira_aquatica_01_leaves_c"], center=at(205, 9.3), yaw=2.0, scale=[1.5] * 3),
        # right: grass, bar building with a terrace on top
        dict(type="grass_clump", center=at(915, 4.2), radius=0.42, height=1.6, blades=2600, material="grass"),
        dict(type="beach_house", center=[10.6, 16.2], yaw=math.pi / 2 - 0.227, size=[14.0, 5.0], height=2.65, frame="paint_white", cladding="wood_dark", wood="wood_grey", seat="wood_stool", shade="straw", strip="bulb_warm", stools=8, parasols=4, umbrella=canvas(1.35, 2.35), stairs=True, braced=True, props=house, **(dict(fairy="fairy", flood="flood_red", flood_power=30, glow=240, counter_glow="led_warm", shelf_glow=["led_blue", "led_white"]) if night else dict(glow=90))),
        # behind: plants, cool box, board, chairs towards the sea
        dict(type="model", asset="pachira_aquatica_01", pieces=["pachira_aquatica_01_bark_c", "pachira_aquatica_01_leaves_c"], center=at(498, 17), yaw=0.0, scale=[1.4] * 3),
        dict(type="model", asset="potted_plant_02", center=at(476, 14.5), yaw=0.5, scale=[1.3] * 3), dict(type="grass_clump", center=at(604, 16), radius=0.45, height=1.3, blades=350, material="grass"),
        dict(type="model", asset="barrel_03", center=at(401, 11.5), yaw=0.6, scale=[0.95] * 3, tint=[0.35, 0.6, 1.5]), dict(type="block", center=at(552, 16.5), yaw=0.0, size=[1.2, 0.05, 0.55], z=0.35, material="blue_planks"), dict(type="block", center=[at(552, 16.5)[0] - 0.45, at(552, 16.5)[1] + 0.05], yaw=0.0, size=[0.07, 0.05, 1.0], material="wood_grey"), dict(type="block", center=[at(552, 16.5)[0] + 0.45, at(552, 16.5)[1] + 0.05], yaw=0.0, size=[0.07, 0.05, 1.0], material="wood_grey"),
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
        # more seats and stores
        dict(type="model", asset="plastic_monobloc_chair_01", at=[[*at(577, 17.5), 2.9], [*at(596, 18.3), 3.5], [*at(640, 21), 2.7], [-7.4, 14.2, 2.2], [-6.3, 14.9, 3.6]], center=[0, 0], yaw=0.0, scale=[1.0] * 3),
        dict(type="model", asset="wooden_picnic_table", at=[[-9.0, 12.5, 0.3], [-12.5, 16.5, 1.4], [-11.0, 7.5, 0.1], [1.5, 24.0, 0.2]], center=[0, 0], yaw=0.0, scale=[0.95] * 3),
        dict(type="model", asset="outdoor_table_chair_set_01", at=[[-3.6, -1.9, 0.5], [3.9, -2.0, 2.2], [6.3, -0.6, 1.2]], center=[0, 0], yaw=0.0, scale=[1.0] * 3),
        dict(type="model", asset="wine_barrel_01", at=[[*at(826, 9.9), 0.4]], center=[0, 0], yaw=0.0, scale=[1.0] * 3),
        dict(type="model", asset="plastic_crate_02", at=[[*at(790, 12.4), 0.9]], center=[0, 0], yaw=0.0, scale=[1.0] * 3),
        # tables in use, and what the wind brings
        dict(type="tableware", at=[floor(336, 584), floor(496, 538)], height=0.76, spread=0.17, wood="wood_dark"),
        dict(type="tableware", at=[at(669, 7.9), at(395, 9.0), at(496, 10.0), at(150, 7.6)], height=0.78, spread=0.26, wood="wood_dark"),
        dict(type="litter", center=[0.5, 7.0], yaw=0.0, size=[16, 13], count=5000, material="straw"),
        # all round: promenade and wooded slope behind, neighbours on both sides
        dict(type="promenade", center=[0, -13], yaw=0.0, size=[96, 6], height=0.7, paving="paving", wall="wall_stone", bench="wood_stool", models=["crossbar", "legs_double", "legs_single", "suspended_support_01", "back_support", "arm_rest", "seat$", "seat_back"], bins=["metal_trash_can$", "metal_trash_can_lid", "metal_trash_can_handle"]),
        dict(type="woods", center=[0, -46], yaw=0.0, size=[190, 52], count=190, height=9.5, leaves="tree_leaf", bark="pine_bark"),
        dict(type="woods", center=[0, -18.2], yaw=0.0, size=[120, 4.5], count=150, height=1.7, models=shrubs),
        dict(type="woods", center=[0, -21], yaw=0.0, size=[110, 7], count=24, height=6.2, models=[dict(asset="island_tree_02", tall=3.39, tint=[1.5, 1.8, 1.1])]),
        dict(type="beach_house", center=[-23, 7], yaw=-math.pi / 2 + 0.2, size=[10.0, 4.5], height=2.65, frame="wood_white", cladding="wood_grey", wood="wood_dark", seat="wood_stool", shade="straw", strip="bulb_warm", stools=5, parasols=3, umbrella=straw, stairs=False, glow=70),
        dict(type="sunbeds", center=[-38, 28], facing=sofa_sea, cols=5, rows=3, spacing=[4.2, 5.0], umbrella=straw, frame="wood_grey", cushion="canvas_cream", towel="blue"),
        dict(type="sunbeds", center=[34, 32], facing=sofa_sea, cols=6, rows=2, spacing=[4.2, 5.0], umbrella=straw, frame="wood_grey", cushion="canvas_cream", towel="blue"),
        dict(type="block", center=[-5.6, 1.2], yaw=0.0, size=[0.14, 0.14, 2.6], material="wood_dark"), dict(type="block", center=[2.4, -1.4], yaw=0.0, size=[0.14, 0.14, 2.6], material="wood_dark"), dict(type="block", center=[-5.6, -0.8], yaw=0.0, size=[0.14, 0.14, 2.6], material="wood_dark"),
        # overhead: awning edge, bulbs, mirror ball
        dict(type="block", center=[-1.6, 0.35], yaw=-0.18, size=[9.0, 3.4, 0.12], z=2.6, material="awning"),
        dict(type="string_lights", points=[[2.12, 3.2, 3.03], [-2.3, 9.0, 3.2]], sag=0.17, spacing=0.42, poles=False, cast=9 if night else 0, material=["bulb_green", "bulb_red", "bulb_yellow", "bulb_blue"]),
        dict(type="string_lights", points=[[-0.68, 2.94, 3.0], [-3.47, 9.2, 3.0]], sag=0.12, spacing=0.42, poles=False, cast=9 if night else 0, material=["bulb_red", "bulb_yellow", "bulb_red", "bulb_blue", "bulb_green"]),
        dict(type="string_lights", points=[[0.18, 14.0, 3.0], [6.3, 10.7, 3.0]], sag=0.15, spacing=0.4, poles=False, cast=9 if night else 0, material=["bulb_green", "bulb_red", "bulb_yellow", "bulb_blue"]),
        dict(type="mirror_ball", at=[*at(736, 4.0), 2.475], radius=0.225, hang=0.2),
        # the long white building behind the deck
        dict(type="lantern_gallery", center=[1.0, -7.3], yaw=0.0, size=[27.0, 4.2], heights=[3.0, 2.6], wall="wall_white", inside="wood_dark", window="led_window" if night else "window_day", warm="bulb_warm", colors=["bulb_red", "bulb_yellow", "bulb_green", "bulb_blue", "bulb_warm"], lanterns=64, power=9 if night else 0, glow=60 if night else 0),
    ]
    if night:
        items += after_dark(items)
    structure = [
        dict(type="deck", center=[0.5, 0.4], yaw=math.pi / 2, size=[7.0, 16.0], height=DECK, plank=0.115, steps_at=0.0, material="deck_wood"),
        dict(type="deck", center=[0.5, 6.1], yaw=0.0, size=[16.0, 4.4], height=DECK, plank=0.115, steps_at=0.0, material="deck_wood"),
        dict(type="deck", center=[7.3, 12.8], yaw=0.0, size=[6.4, 9.0], height=DECK, plank=0.115, steps_at=0.0, material="deck_wood"),
        dict(type="beach", sea_azimuth=0.05, shore=54.0, level=-0.75, bumps=0.08, noise_seed=11, around=True, headlands=[dict(center=[0, -120], radius=[280, 102], height=13)], materials=["sand", "hills"]),
        dict(type="sea", azimuth=0.05, around=True, waves=0.06, material="sea_water"),
    ]
    materials = {
        "canvas_cream": dict(kind="canvas", color=(0.9, 0.83, 0.62)), "awning": dict(kind="canvas", color=(0.2, 0.18, 0.16)), "straw": dict(kind="straw", color=(0.4, 0.31, 0.19)),
        "wood_dark": dict(kind="timber", color=(0.1, 0.045, 0.025), texture="wood_planks_grey", tint=(1.9, 1.05, 0.75), tile=1.6), "wood_stool": dict(kind="timber", color=(0.17, 0.102, 0.052), texture="wood_planks_grey", tint=(2.7, 1.7, 1.0), tile=1.4), "paving": dict(kind="scan", texture="concrete_floor_02", tint=(0.95, 0.9, 0.8), tile=2.4, depth=0.01), "wall_stone": dict(kind="scan", texture="seaworn_sandstone_brick", tint=(1.7, 1.8, 2.0), tile=2.0, depth=0.03), "tree_leaf": dict(kind="blades", color=(0.12, 0.2, 0.05)), "wood_grey": dict(kind="timber", color=(0.315, 0.264, 0.182), texture="wood_planks_grey", tint=(5.0, 4.4, 3.5), tile=1.6), "wood_white": dict(kind="timber", color=(0.542, 0.528, 0.478), texture="wood_planks_grey", tint=(8.6, 8.8, 9.2), tile=1.6),
        "deck_wood": dict(kind="boards", color=(0.4, 0.32, 0.215), fade=0.7), "paint_white": dict(kind="timber", color=(0.68, 0.66, 0.61), texture="wood_planks_grey", tint=(10.8, 11.0, 11.7), tile=1.6, wear=0.35), "pine_bark": dict(kind="scan", texture="pine_bark", tint=(1.5, 1.35, 1.2), tile=0.8, depth=0.03),
        "concrete_white": dict(kind="scan", texture="white_stucco", tint=(0.86, 0.85, 0.79), tile=0.7, depth=0.012, strength=1.0), "blue_planks": dict(kind="scan", texture="blue_painted_planks", tint=(0.35, 0.9, 2.6), tile=1.0, depth=0.01),
        "wood_dark_old": dict(kind="timber", color=(0.095, 0.06, 0.039), texture="wood_planks_grey", tint=(1.5, 1.0, 0.75), tile=1.6), "stall_dark": dict(kind="plain", color=(0.03, 0.03, 0.035), rough=0.6),
        "needles": dict(kind="blades", color=(0.21, 0.36, 0.085)), "grass": dict(kind="blades", color=(0.17, 0.215, 0.11)), "blue": dict(kind="plain", color=(0.01, 0.06, 0.36), rough=0.4),
        "sand": dict(kind="beach_sand", tint=(1.75, 1.6, 1.36), trampled=0.8, outdoor=True), "hills": dict(kind="scrub", color=(0.07, 0.09, 0.035), outdoor=True), "sea_water": dict(kind="sea", color=(0.03, 0.26, 0.36), deep=(0.005, 0.1, 0.3), foam=0.35, rough=0.05, outdoor=True),
        "bulb_warm": dict(kind="glow", color=(1.0, 0.62, 0.28), power=3.0), "bulb_red": dict(kind="glow", color=(0.75, 0.03, 0.015), power=0.15), "bulb_green": dict(kind="glow", color=(0.01, 0.3, 0.12), power=0.15), "bulb_yellow": dict(kind="glow", color=(0.85, 0.5, 0.03), power=0.15), "bulb_blue": dict(kind="glow", color=(0.01, 0.09, 0.45), power=0.15),
    }
    materials["wall_white"] = dict(kind="scan", texture="white_stucco", tint=(0.86, 0.85, 0.82), tile=2.0, depth=0.01, strength=0.6)
    materials["window_day"] = dict(kind="glow", color=(0.05, 0.055, 0.06), power=0.02)
    glow = lambda color, power: dict(kind="glow", color=color, power=power)
    if night:
        materials.update(
            bulb_red=glow((1.0, 0.025, 0.012), 9), bulb_green=glow((0.01, 0.8, 0.16), 6), bulb_yellow=glow((1.0, 0.42, 0.02), 8), bulb_blue=glow((0.02, 0.1, 1.0), 14), bulb_warm=glow((1.0, 0.55, 0.2), 9),
            fairy=glow((0.85, 0.92, 1.0), 9), flood_red=glow((1.0, 0.008, 0.012), 5), led_warm=glow((1.0, 0.68, 0.22), 9), led_blue=glow((0.08, 0.32, 1.0), 2.2), led_white=glow((0.95, 0.95, 0.85), 1.5), led_window=glow((0.4, 0.8, 1.0), 0.9), straw_lamp=glow((1.0, 0.45, 0.12), 9), candle=glow((1.0, 0.5, 0.14), 9))
    atmosphere = dict(sky=[(0.55, 0.78, 1.0), (0.16, 0.42, 0.98), (0.04, 0.19, 0.75)], sky_power=1.0, sky_light=(0.6, 0.61, 0.6), clouds=0.3, cloud_color=(1.0, 1.0, 1.0), haze=(0.6, 0.74, 0.88), haze_distance=3500, dust=0.2, dust_top=20,
                      sun=dict(azimuth=-2.78, elevation=0.87, power=7.5, color=(1.0, 0.94, 0.83), angle=0.012), lamps=[],
                      finish=dict(fstop=5.6, focus=6.0, bloom=0.12, vignette=0.22))
    if night:
        spot = lambda name, at_, target, power, color, size=0.3: dict(name=name, at=at_, target=target, power=power, color=color, size=size)
        lamps = [spot("Mast", [*at(853, 14.0), 4.5], [1.5, 8.5, 0], 420, (1.0, 0.82, 0.6)), spot("Mast", [-5.2, 0.6, 3.6], [-1.0, 7.0, 0], 300, (1.0, 0.72, 0.42)), spot("GalleryFlood", [-1.5, -4.6, 5.9], [-0.5, 6.0, 0], 420, (0.9, 0.95, 1.0)),
                 spot("Violet", [2.6, 12.6, 3.2], [2.2, 14.5, 0], 90, (0.55, 0.06, 1.0), 0.5), spot("TreeGreen", [6.8, -3.2, 0.5], [7.4, -4.0, 3.6], 90, (0.15, 1.0, 0.12)), spot("PineWarm", [-3.0, 5.0, 0.4], [-4.0, 6.1, 2.8], 40, (1.0, 0.6, 0.25)), spot("BallSpot", [-1.2, 1.2, 2.5], [*at(736, 4.0), 2.6], 70, (1.0, 0.95, 0.9), 0.1),
                 *[spot("Promenade", [x, -12.5, 4.6], [x, -12.5, 0], 60, (1.0, 0.66, 0.3)) for x in (-24, -12, 12, 24)]]
        atmosphere = dict(sky=[(0.016, 0.022, 0.042), (0.009, 0.014, 0.032), (0.003, 0.005, 0.014)], sky_power=1.0, clouds=0.0, haze=(0.003, 0.0045, 0.009), haze_distance=3500, dust=0.0, dust_top=20,
                          sun=dict(azimuth=-0.6, elevation=0.6, power=0.012, color=(0.6, 0.75, 1.0), angle=0.02), lamps=lamps, finish=dict(fstop=4.0, focus=8.0, bloom=0.4, vignette=0.2))
    for i, e in enumerate(items):
        e["id"] = f"{e['type']}_{i:02d}"
    for i, e in enumerate(structure):
        e["id"] = f"{e['type']}{i}"
    camera = dict(position=[0.0, 0.0, EYE + DECK], yaw=0.0, pitch=math.atan((HORIZON - H / 2) / FOCAL), lens_mm=FOCAL / W * 36)
    if view:
        place, target, lens = {"bar": ((4.3, 11.2), (8.3, 19.0), 22.0), "back": ((5.6, 8.0), (2.6, -6.0), 22.0)}[view]
        camera = dict(position=[*place, 1.62 + DECK], yaw=math.atan2(target[0] - place[0], target[1] - place[1]), pitch=0.06, lens_mm=lens)
    return r3(dict(version=2, env="photo", seed=1, attempt=0, image=[1280, 960], camera=camera, materials=used_materials(materials, structure, items), structure=structure, items=items, atmosphere=atmosphere))


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(dumps(recipe("night" in sys.argv[2:], next((v for v in sys.argv[2:] if v != "night"), ""))), encoding="utf-8")
