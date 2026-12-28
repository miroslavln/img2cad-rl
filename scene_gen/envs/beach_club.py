"""Beach club: sand and sea, a timber terrace with bar, canopies, pool and lounge seating, rows of sunbeds, palms.

The viewer stands at the origin looking towards +y; dry sand is at about z=0 and the sea lies in direction `sea_azimuth`.
"""

from __future__ import annotations

import math
import random
from typing import Any

from scene_gen.common import Layout, common_reject, make_spec, to_local, to_world

LOOKS: dict[str, dict[str, Any]] = {
    "noon": dict(sky=((0.6, 0.78, 0.92), (0.2, 0.45, 0.85), (0.06, 0.2, 0.6)), sky_power=1.0, clouds=0.35, cloud=(1.0, 1.0, 1.0), sun=(1.0, 0.94, 0.84), power=(5, 7.5), high=(42, 68),
                 haze=(0.6, 0.74, 0.88), haze_distance=3200, sea=(0.05, 0.4, 0.4), deep=(0.006, 0.075, 0.19), evening=False),
    "golden": dict(sky=((1.0, 0.72, 0.44), (0.55, 0.62, 0.74), (0.16, 0.3, 0.6)), sky_power=1.0, clouds=0.5, cloud=(1.0, 0.8, 0.62), sun=(1.0, 0.68, 0.38), power=(4, 6), high=(10, 22),
                   haze=(0.95, 0.68, 0.46), haze_distance=2400, sea=(0.06, 0.32, 0.32), deep=(0.012, 0.07, 0.14), evening=True),
    "sunset": dict(sky=((1.0, 0.42, 0.16), (0.72, 0.32, 0.38), (0.1, 0.12, 0.34)), sky_power=1.0, clouds=0.65, cloud=(1.0, 0.42, 0.3), sun=(1.0, 0.45, 0.2), power=(2, 3.5), high=(3, 9),
                   haze=(0.85, 0.42, 0.3), haze_distance=2000, sea=(0.07, 0.2, 0.22), deep=(0.02, 0.045, 0.09), evening=True),
    "dusk": dict(sky=((0.62, 0.36, 0.36), (0.16, 0.17, 0.36), (0.02, 0.035, 0.13)), sky_power=1.25, clouds=0.4, cloud=(0.42, 0.26, 0.36), sun=(0.8, 0.5, 0.5), power=(0.15, 0.4), high=(3, 8), softness=50,
                 haze=(0.2, 0.15, 0.22), haze_distance=2200, sea=(0.03, 0.13, 0.17), deep=(0.006, 0.025, 0.06), evening=True),
    "overcast": dict(sky=((0.72, 0.76, 0.8), (0.56, 0.61, 0.67), (0.4, 0.46, 0.54)), sky_power=1.0, clouds=0.9, cloud=(0.8, 0.82, 0.85), sun=(1.0, 0.96, 0.92), power=(0.8, 1.8), high=(35, 60),
                     haze=(0.66, 0.7, 0.75), haze_distance=1500, sea=(0.08, 0.27, 0.27), deep=(0.03, 0.095, 0.13), evening=False),
}
SANDS = {"white": (2.9, 2.75, 2.75), "gold": (2.7, 2.15, 1.65), "beige": (2.3, 2.05, 1.8), "grey": (1.6, 1.52, 1.5)}
WOODS = {"weathered": (0.3, 0.26, 0.22), "teak": (0.3, 0.155, 0.07), "bleached": (0.56, 0.5, 0.42), "dark": (0.07, 0.042, 0.028), "painted_white": (0.72, 0.71, 0.68)}
CLOTHS = {"white": (0.78, 0.77, 0.74), "sand": (0.56, 0.47, 0.36), "navy": (0.02, 0.04, 0.12), "turquoise": (0.04, 0.36, 0.38), "coral": (0.62, 0.15, 0.09), "yellow": (0.72, 0.42, 0.05), "olive": (0.13, 0.15, 0.07), "black": (0.02, 0.02, 0.022), "blue": (0.05, 0.17, 0.42)}
BULBS = {"warm": (1.0, 0.62, 0.28), "amber": (1.0, 0.42, 0.12)}


def rect_margin(deck, x, y) -> float:
    """Distance from a point to the deck's edge: positive on the deck, negative beside it."""
    lx, ly = to_local(deck["center"], deck["yaw"], x, y)
    dx, dy = abs(lx) - deck["size"][0] / 2, abs(ly) - deck["size"][1] / 2
    return -max(dx, dy) if max(dx, dy) < 0 else -math.hypot(max(dx, 0), max(dy, 0))


def dry_margin(shore, azimuth, x, y) -> float:
    """Metres from a point to sand that waves may reach (positive when safely dry)."""
    return shore - x * math.sin(azimuth) - y * math.cos(azimuth) - 8.5


def sample(seed: int, attempt: int = 0) -> dict[str, Any]:
    rng = random.Random(f"beach_club:1:{seed}:{attempt}")
    look = LOOKS[rng.choices(list(LOOKS), (3, 3, 2, 1, 1))[0]]  # in the order of LOOKS
    azimuth, shore = rng.choice((-1, 1)) * math.radians(rng.uniform(0, 72)), rng.uniform(28, 58)
    seaward = math.pi / 2 - azimuth  # the same direction as an ordinary angle, used for things that look at the sea
    dry = lambda x, y: dry_margin(shore, azimuth, x, y)
    wood, cloth, accent = f"wood_{rng.choice(list(WOODS))}", f"cloth_{rng.choice(('white', 'white', 'sand', 'turquoise', 'navy', 'black'))}", f"cloth_{rng.choice(list(CLOTHS))}"
    bulbs = f"bulb_{rng.choice(list(BULBS))}"
    items: list[dict] = []

    deck = None
    for _ in range(60 if rng.random() < 0.88 else 0):
        d, a, size = rng.uniform(9, 19), rng.uniform(-0.45, 0.45), [rng.uniform(9, 18), rng.uniform(6.5, 11.5)]
        trial = dict(type="deck", center=[d * math.sin(a), d * math.cos(a)], yaw=-azimuth, size=size, height=rng.uniform(0.18, 0.75), plank=rng.uniform(0.11, 0.19), steps_at=rng.uniform(-0.3, 0.3), material=wood)
        if all(dry(*to_world(trial["center"], trial["yaw"], sx * size[0] / 2, sy * size[1] / 2)) > 0 for sx in (-1, 1) for sy in (-1, 1)):
            deck = trial
            break
    on_deck = bool(deck) and rect_margin(deck, 0, 0) > 0
    height = rng.choice((rng.uniform(1.5, 1.9), rng.uniform(1.9, 5.0)))
    camera = dict(position=[0.0, 0.0, height + (deck["height"] if on_deck else 0.0)], lens_mm=rng.uniform(20, 34), yaw=rng.uniform(-0.08, 0.08), pitch=-math.radians(rng.uniform(1, 5) + (height - 1.5) * 2.4))

    taken = [(0.0, 0.0, 1.9)]
    terrace = Layout(lambda x, y: rect_margin(deck, x, y) + 0.25, rng, taken) if deck else None
    sand = Layout(lambda x, y: min(dry(x, y), 1e9 if not deck else -rect_margin(deck, x, y) - 0.3), rng, taken)
    lights: list[dict] = []

    def roofed(center, yaw, size, on):
        roof = rng.choice(("slats", "slats", "fabric", "thatch", "flat"))
        items.append(dict(type="canopy", center=list(center), yaw=yaw, size=size, height=rng.uniform(2.75, 3.3), material=wood, roof=roof, roof_material={"slats": wood, "flat": wood, "fabric": "cloth_white", "thatch": "straw"}[roof]))
        if look["evening"]:
            z = (deck["height"] if on == "deck" else 0) + items[-1]["height"] - 0.4
            lights.append(dict(name="CanopyLamp", at=[*center, z], target=[*center, 0], power=130 * size[0] * size[1] / 15, color=BULBS["warm"], size=1.5))

    def seating(p):
        yaw, kinds = seaward + rng.uniform(-0.3, 0.3), rng.choice(((3, 1, 1), (2, 1), (3, 2), (2, 2), (1, 1, 1)))
        seats = []
        for i, n in enumerate(kinds):
            a = yaw + math.pi + i * (2 * math.pi / 3 if len(kinds) == 3 else math.pi)
            seats.append(dict(center=[p[0] + 1.6 * math.cos(a), p[1] + 1.6 * math.sin(a)], facing=a + math.pi, seats=n, pillows=rng.choice((0, 1, 2)) if n > 1 else 0))
        items.append(dict(type="seating", center=list(p), yaw=yaw, seats=seats, upholstery=cloth, rug=rng.random() < 0.3, table=rng.choice(("box", "round")), table_size=rng.uniform(0.75, 1.0)))

    if deck:
        (lx, ly), c, yaw = deck["size"], deck["center"], deck["yaw"]
        at = lambda x, y: to_world(c, yaw, x, y)
        if ly > 8 and rng.random() < 0.55:
            w, d = rng.uniform(4, min(8, lx - 3)), rng.uniform(2.2, 3.2)
            px, py = rng.uniform(-1, 1) * (lx / 2 - w / 2 - 0.8), ly / 2 - d / 2 - 0.9
            circles = [(*at(px + k * (w / 2 - d / 2), py), d / 2 + 0.5) for k in (-1, -0.33, 0.33, 1)]
            if all(math.hypot(x, y) > r + 1.5 for x, y, r in circles):
                items.append(dict(type="pool", center=list(at(px, py)), yaw=yaw, size=[w, d], depth=rng.uniform(1.0, 1.4), tile="pool_tiles", water="pool_water"))
                taken += circles
        w, d = rng.uniform(4.5, max(5, lx * 0.6)), rng.uniform(3.6, 4.4)
        px, py = rng.choice((-1, 1)) * (lx / 2 - w / 2 - 0.4), -ly / 2 + d / 2 + 0.4
        spot = at(px, py)
        circles = [(*at(px + k * (w / 2 - d / 2), py), d / 2 + 0.2) for k in (-1, 0, 1)]
        if rng.random() < 0.85 and math.hypot(*spot) > w / 2 + 2.2 and all(math.hypot(x - a, y - b) > r + q for x, y, r in circles for a, b, q in taken):
            roofed(spot, yaw, [w, d], "deck")
            if rng.random() < 0.65:
                items.append(dict(type="bar", center=list(at(px, py - d / 2 + 0.75)), facing=seaward, width=min(w - 0.7, rng.uniform(3, 5)), shelves=2, stools=rng.randint(2, 5), strip=bulbs, upholstery=accent))
            else:
                seating(spot)
            taken += circles
        for _ in range(rng.randint(1, 3)):
            p = terrace.find(camera, 2.2, 4.5, 26, half_angle=0.9)
            if p:
                seating(p)
                taken.append((*p, 2.2))
        for _ in range(rng.randint(1, 5)):
            p = terrace.find(camera, 0.4, 3.5, 26, half_angle=0.9)
            if p:
                items.append(dict(type="potted_plant", center=list(p), kind=rng.choice(("broad", "palm", "fern")), size=rng.uniform(0.8, 1.6), leaves=rng.randint(12, 22)))
                taken.append((*p, 0.4))
        if rng.random() < (0.85 if look["evening"] else 0.45):
            h = rng.uniform(3.0, 3.7)
            corners = [[*at(sx * (lx / 2 - 0.15), sy * (ly / 2 - 0.15)), h] for sx, sy in ((-1, -1), (1, 1), (1, -1), (-1, 1))]
            items.append(dict(type="string_lights", points=corners if rng.random() < 0.5 else [corners[i] for i in (0, 3, 1, 2)], sag=rng.uniform(0.3, 0.8), spacing=rng.uniform(0.35, 0.6), poles=True, material=bulbs))

    parasol = dict(kind=rng.choice(("cloth", "cloth", "thatch")), radius=rng.uniform(1.25, 1.65), height=rng.uniform(2.2, 2.6), pole=wood)
    parasol["materials"] = ["straw"] if parasol["kind"] == "thatch" else rng.choice(([cloth], [accent], ["cloth_white", accent]))
    bed_wood = f"wood_{rng.choice(list(WOODS))}"
    for _ in range(rng.randint(2, 4)):
        cols, rows, gap = rng.randint(2, 7), rng.randint(1, 4), [rng.uniform(3.2, 4.0), rng.uniform(3.2, 4.2)]
        for k in range(240):
            if k % 60 == 59:  # does not fit: try a smaller group
                cols, rows = max(2, cols - 2), max(1, rows - 1)
            d, a = rng.uniform(7, 34), camera["yaw"] + rng.uniform(-0.65, 0.65)
            p = (d * math.sin(a), d * math.cos(a))
            cells = [(*to_world(p, seaward - math.pi / 2, (i - (cols - 1) / 2) * gap[0], (j - (rows - 1) / 2) * gap[1]), 1.35) for i in range(cols) for j in range(rows)]
            if all(sand.free(*q) for q in cells):
                items.append(dict(type="sunbeds", center=list(p), facing=seaward, cols=cols, rows=rows, spacing=gap, umbrella=dict(parasol), frame=bed_wood, cushion=cloth, towel=accent))
                taken += cells
                break
    for _ in range(rng.choice((0, 1, 2, 3, 4))):
        p = sand.find(camera, 1.5, 6, 28)
        if p:
            items.append(dict(type="daybed", center=list(p), facing=seaward + rng.uniform(-0.15, 0.15), size=rng.uniform(1.9, 2.3), material=bed_wood, cloth="cloth_white", pillow=accent, curtains=rng.random() < 0.75))
            taken.append((*p, 1.5))
    if not deck or rng.random() < 0.3:
        p = sand.find(camera, 3.2, 10, 28)
        if p:  # a bar hut on the sand
            roofed(p, -azimuth, [5.2, 4.2], "sand")
            q = to_world(p, -azimuth, 0, -1.35)
            items.append(dict(type="bar", center=list(q), facing=seaward, width=4.0, shelves=2, stools=rng.randint(2, 5), strip=bulbs, upholstery=accent))
            taken.append((*p, 3.2))
    for _ in range(rng.randint(2, 10)):
        p = sand.find(camera, 0.4, 9, 48, half_angle=0.75)
        if p:
            h = rng.uniform(4.5, 9.5)
            items.append(dict(type="palm_tree", center=list(p), height=h, lean=rng.uniform(0.02, 0.32), lean_dir=seaward + rng.uniform(-1.2, 1.2), crown=rng.uniform(2.6, 3.8), fronds=rng.randint(18, 28), material="palm_bark"))
            taken.append((*p, 0.4))
    for _ in range(rng.choice((0, 0, 1, 2, 3))):
        d, a = rng.uniform(90, 420), azimuth * rng.uniform(0.3, 1) + rng.uniform(-0.3, 0.3)
        p = [d * math.sin(a), d * math.cos(a)]
        if dry(*p) < -45:
            items.append(dict(type="boat", center=p, yaw=rng.uniform(-math.pi, math.pi), length=rng.uniform(7, 15), sails=rng.random() < 0.75, material="boat_white"))

    headlands = []
    for _ in range(rng.randint(0, 4)):
        d, a = rng.uniform(420, 1200), rng.uniform(-0.75, 0.75)
        headlands.append(dict(center=[d * math.sin(a), d * math.cos(a)], radius=[rng.uniform(120, 340), rng.uniform(80, 200)], height=rng.uniform(22, 120)))
    structure = ([deck] if deck else []) + [dict(type="beach", sea_azimuth=azimuth, shore=shore, level=-0.75, bumps=rng.uniform(0.04, 0.2), noise_seed=rng.randint(0, 999), headlands=headlands, materials=["sand", "hills"]),
                                            dict(type="sea", azimuth=azimuth, waves=rng.uniform(0.03, 0.16), material="sea_water")]
    materials = {
        **{f"wood_{k}": dict(kind="wood", color=v) for k, v in WOODS.items()}, **{f"cloth_{k}": dict(kind="fabric", color=v) for k, v in CLOTHS.items()}, **{f"bulb_{k}": dict(kind="glow", color=v, power=22.0 if look["evening"] else 5.0) for k, v in BULBS.items()},
        "sand": dict(kind="beach_sand", tint=SANDS[rng.choice(list(SANDS))], outdoor=True), "hills": dict(kind="scrub", color=(0.07, 0.09, 0.035), outdoor=True),
        "sea_water": dict(kind="sea", color=look["sea"], deep=look["deep"], foam=rng.uniform(0.5, 1.0), rough=0.05, outdoor=True),
        "pool_tiles": dict(kind="pool_tile", color=rng.choice(((0.05, 0.4, 0.46), (0.04, 0.22, 0.42), (0.2, 0.5, 0.45)))), "pool_water": dict(kind="pool_water", color=(0.05, 0.42, 0.48)),
        "straw": dict(kind="straw", color=(0.36, 0.25, 0.12)), "palm_bark": dict(kind="wood", color=(0.22, 0.165, 0.115)), "boat_white": dict(kind="plain", color=(0.75, 0.75, 0.72), rough=0.35, outdoor=True),
    }
    behind = rng.random() < 0.35  # sun in the picture side of the sky or behind the viewer
    sun = dict(azimuth=(math.pi if behind else 0) + rng.uniform(-1.2, 1.2), elevation=math.radians(rng.uniform(*look["high"])), power=rng.uniform(*look["power"]), color=look["sun"], angle=math.radians(look.get("softness", 0.9)))
    atmosphere = dict(sky=look["sky"], sky_power=look["sky_power"], clouds=min(1.0, look["clouds"] * rng.uniform(0.5, 1.4)), cloud_color=look["cloud"], haze=look["haze"], haze_distance=look["haze_distance"], dust=0.25, dust_top=20, sun=sun, lamps=lights)
    return make_spec("beach_club", seed, attempt, camera=camera, materials=materials, structure=structure, items=items, atmosphere=atmosphere)


def reject(share: dict[str, float], blocked: float) -> str:
    """Why this view is not worth keeping, or an empty string."""
    if share.get("sea", 0) < 0.025:
        return f"sea covers only {share.get('sea', 0):.1%}"
    return common_reject(share, blocked, 5, ("boat", "palm_tree"))
