"""Arched cave or bunker lounge with a big window onto a desert, in the style of the Mars lounge image.

The viewer stands near y=0 looking towards +y; metres, z up, floor at z=0.
"""

from __future__ import annotations

import math
import random
from typing import Any

from scene_gen.common import Layout, common_reject, make_spec
from scene_gen.tunnel import max_wall_height, room_margin, wall_point

PALETTES: dict[str, dict[str, Any]] = {
    "mars": dict(rock=(0.66, 0.45, 0.44), cliff=(1.15, 0.86, 0.76), sand=(3.3, 1.9, 1.15), haze=(0.9, 0.47, 0.165), haze_dist=700, dust=1.0,
                 sky=((1.0, 0.56, 0.2), (1.0, 0.63, 0.28), (0.52, 0.34, 0.19)), sky_power=1.15, sun=(1.0, 0.66, 0.34), lamp=(1.0, 0.68, 0.42)),
    "canyon": dict(rock=(0.95, 0.8, 0.8), cliff=(1.7, 1.35, 1.2), sand=(2.4, 1.9, 1.6), haze=(0.62, 0.72, 0.85), haze_dist=1500, dust=0.35,
                   sky=((0.72, 0.8, 0.9), (0.34, 0.54, 0.86), (0.1, 0.24, 0.6)), sky_power=1.0, sun=(1.0, 0.9, 0.76), lamp=(1.0, 0.82, 0.62)),
    "moon": dict(rock=(0.42, 0.62, 1.0), cliff=(1.0, 1.5, 2.4), sand=(1.6, 1.95, 2.9), haze=(0.02, 0.022, 0.03), haze_dist=9000, dust=0.0,
                 sky=((0.004, 0.005, 0.009), (0.002, 0.003, 0.006), (0.001, 0.001, 0.003)), sky_power=1.0, sun=(1.0, 0.97, 0.92), lamp=(0.86, 0.92, 1.0)),
    "ice": dict(rock=(0.62, 1.25, 2.3), cliff=(1.9, 3.4, 6.2), sand=(4.4, 5.8, 9.4), haze=(0.6, 0.74, 0.9), haze_dist=750, dust=0.9,
                sky=((0.78, 0.84, 0.92), (0.55, 0.68, 0.86), (0.28, 0.42, 0.68)), sky_power=0.95, sun=(1.0, 0.86, 0.7), lamp=(0.84, 0.92, 1.0)),
    "dusk": dict(rock=(0.55, 0.52, 0.78), cliff=(1.1, 0.95, 1.5), sand=(1.9, 1.5, 2.3), haze=(0.62, 0.27, 0.34), haze_dist=800, dust=0.8,
                 sky=((1.0, 0.4, 0.26), (0.5, 0.2, 0.36), (0.07, 0.06, 0.2)), sky_power=0.9, sun=(1.0, 0.5, 0.3), lamp=(1.0, 0.7, 0.5)),
}
PIPE_PAINTS = {
    "yellow": (0.5, 0.27, 0.03), "rust": (0.075, 0.05, 0.035), "teal": (0.05, 0.2, 0.19), "red": (0.36, 0.06, 0.035),
    "white": (0.5, 0.48, 0.44), "green": (0.09, 0.17, 0.07), "blue": (0.05, 0.11, 0.26),
}
UPHOLSTERY = {
    "black_leather": (0.017, 0.015, 0.014), "tan_leather": (0.27, 0.115, 0.04), "cream": (0.5, 0.43, 0.34),
    "forest": (0.03, 0.075, 0.045), "rust_fabric": (0.24, 0.07, 0.025), "slate": (0.07, 0.085, 0.105),
}
STRIPS = {"warm": (1.0, 0.66, 0.34), "amber": (1.0, 0.4, 0.1), "cool": (0.55, 0.8, 1.0), "teal": (0.2, 0.95, 0.85)}


def _pipes(rng, side, shell) -> list[dict]:
    """A plausible cluster of pipes on one wall: a few runs, risers and floor loops sharing one or two paints."""
    paints = [f"paint_{p}" for p in rng.sample(list(PIPE_PAINTS), 2)]
    out, base = [], 0.0 if shell["wall"] == "panel" else 0.45
    s0 = rng.uniform(0.3, 0.5)
    used: list[tuple[float, float]] = []  # (height, radius) of horizontal runs
    for _ in range(rng.randint(1, 4)):
        r = rng.choice((0.07, 0.1, 0.14, 0.2, 0.26))
        h = rng.uniform(1.6, 5.2)
        if any(abs(h - a) < r + b + 0.12 for a, b in used):
            continue
        used.append((h, r))
        a = rng.uniform(0.15, s0)
        b = min(0.95, a + rng.uniform(0.25, 0.6))
        out.append(dict(type="pipe_run", side=side, s=[a, b], h=[h, h + rng.uniform(-0.15, 0.15)], radius=r, inset=base + r + 0.05,
                        paint=rng.choice(paints), flanges=sorted(rng.uniform(0.05, 0.95) for _ in range(rng.randint(1, 4)))))
    for _ in range(rng.randint(0, 3)):
        r = rng.choice((0.09, 0.13, 0.2))
        a = rng.uniform(0.3, 0.8)
        top = rng.uniform(2.4, 5.0)
        out.append(dict(type="pipe_riser", side=side, s=a, h=top, turn=rng.choice((0.0, 0.0, 0.18, -0.14)), radius=r, inset=base + r + 0.42, paint=rng.choice(paints),
                        flanges=sorted(rng.uniform(0.08, 0.6) for _ in range(rng.randint(1, 3))), valve=rng.random() < 0.55))
    if rng.random() < 0.6:
        r = rng.choice((0.12, 0.18, 0.25))
        a = rng.uniform(0.45, 0.75)
        out.append(dict(type="pipe_loop", side=side, s=[a, a + rng.uniform(0.09, 0.14)], h=rng.uniform(0.7, 1.4) + r, radius=r, inset=base + r + rng.uniform(0.5, 1.0),
                        paint=rng.choice(paints), valve=rng.random() < 0.75))
    for _ in range(rng.randint(0, 3)):
        a = rng.uniform(0.1, 0.55)
        out.append(dict(type="cables", side=side, s=[a, min(0.96, a + rng.uniform(0.2, 0.45))], h=[rng.uniform(2.6, 5.6)] * 2, count=rng.randint(3, 8), spread=rng.uniform(0.15, 0.6),
                        radius=rng.uniform(0.025, 0.045), sag=rng.choice((0.03, 0.1, 0.4, 0.8)), inset=base + rng.uniform(0.1, 0.35), clamps=rng.randint(0, 3)))
    for e in out:  # low rooms: keep everything below the ceiling
        s0, s1 = e["s"] if isinstance(e["s"], list) else (e["s"], e["s"] + e["turn"])
        top = max_wall_height(shell, s0, s1) - e["radius"]
        e["h"] = [min(h, top) for h in e["h"]] if isinstance(e["h"], list) else min(e["h"], top)
    return out


def sample(seed: int, attempt: int = 0) -> dict[str, Any]:
    rng = random.Random(f"1:{seed}:{attempt}")
    look = PALETTES[rng.choice(list(PALETTES))]
    depth, width = rng.uniform(13, 23), rng.uniform(10, 17)
    turn, shift = math.radians(rng.uniform(-24, 24)), rng.uniform(-1.5, 1.5)
    win_w = width * rng.uniform(0.72, 0.98)
    c, k = math.cos(turn) * win_w / 2, math.sin(turn) * win_w / 2
    window = dict(left=[shift - c, depth - k], right=[shift + c, depth + k], apex=win_w * rng.uniform(0.44, 0.68), spring=rng.uniform(0.6, 2.4))
    window["apex"] = max(window["apex"], window["spring"] + win_w * 0.3)
    back = dict(left=[-width / 2, -4.0], right=[width / 2, -4.0], apex=max(window["apex"] * rng.uniform(1.0, 1.25), 6.0), spring=rng.uniform(1.0, 2.5))
    wall = rng.choices(("rock", "panel"), (0.72, 0.28))[0]
    n_ribs = rng.randint(1, 3) if wall == "rock" else rng.randint(2, 5)
    ribs = sorted({round(0.42 + 0.5 * (i + rng.uniform(0.2, 0.8)) / n_ribs, 3) for i in range(n_ribs)})
    shell = dict(window=window, back=back, wall=wall, ribs=ribs, rib_depth=rng.uniform(0.3, 0.75), relief=rng.uniform(0.45, 1.0), rock_scale=rng.uniform(1.6, 3.2), sill=rng.uniform(0.15, 0.7),
                 mullions=dict(vertical=[(i + 1) / (m + 1) for m in [rng.randint(1, 4)] for i in range(m)], horizontal=[rng.uniform(0.35, 0.72)] if rng.random() < 0.75 else [], curve=rng.uniform(0, 0.12)))

    height = rng.uniform(1.6, 4.3)
    camera = dict(position=[rng.uniform(-0.2, 0.2) * width, 0.0, height], lens_mm=rng.uniform(20, 32))
    aim_x, aim_y = shift + rng.uniform(-0.22, 0.22) * width, depth
    camera["yaw"] = math.atan2(aim_x - camera["position"][0], aim_y)
    camera["pitch"] = -math.radians(rng.uniform(1, 5) + (height - 1.6) * 2.2)

    lay = Layout(lambda x, y: room_margin(shell, x, y), rng)
    lay.add([(camera["position"][0], 0.0, 1.6)])
    elements: list[dict] = []
    strip = f"strip_{rng.choice(list(STRIPS))}"
    if rng.random() < 0.55:
        r = rng.uniform(1.6, 2.7)
        p = lay.find(camera, r, 7, depth * 0.75, half_angle=0.25)
        if p:
            elements.append(dict(type="floor_rings", center=p, radius=r, rings=rng.randint(1, 4), step=rng.choice((0.0, 0.1, 0.13)), strip=strip))
            lay.add([(*p, r)])
    if rng.random() < 0.5:
        side, s = rng.choice(("left", "right")), rng.uniform(0.68, 0.86)
        w = rng.uniform(2.6, 4.2)
        x, y, _ = wall_point(shell, side, s, 0, 1.0)
        if all(math.hypot(x - a, y - b) > w / 2 + q for a, b, q in lay.items):
            a, b = wall_point(shell, side, s - 0.03, 0, 0), wall_point(shell, side, s + 0.03, 0, 0)
            along = math.atan2(b[1] - a[1], b[0] - a[0])
            elements.append(dict(type="bar", center=[x, y], facing=along + (-math.pi / 2 if side == "left" else math.pi / 2), width=w, shelves=rng.randint(2, 4), stools=rng.randint(0, 4), strip=rng.choice(("strip_amber", "strip_warm", strip))))
            lay.add([(x, y, w / 2 + 0.9)])
    cloth = f"cloth_{rng.choice(list(UPHOLSTERY))}"
    for _ in range(rng.randint(1, 3)):
        p = lay.find(camera, 2.1, 5, depth * 0.95)
        if not p:
            continue
        yaw, seats = rng.uniform(-math.pi, math.pi), []
        kinds = rng.choice(((3, 1, 1), (2, 1), (3, 2), (1, 1), (2, 2, 1), (1, 1, 1)))
        for i, n in enumerate(kinds):
            a = yaw + i * (2 * math.pi / 3 if len(kinds) == 3 else math.pi) + rng.uniform(-0.15, 0.15)
            d = 1.55 + 0.12 * rng.random()
            seats.append(dict(center=[p[0] + d * math.cos(a), p[1] + d * math.sin(a)], facing=a + math.pi, seats=n, pillows=rng.choice((0, 0, 1, 2)) if n > 1 else rng.choice((0, 0, 1))))
        elements.append(dict(type="seating", center=p, yaw=yaw, seats=seats, upholstery=cloth, rug=rng.random() < 0.65, table=rng.choice(("box", "round", "none")) if len(kinds) > 1 else "round", table_size=rng.uniform(0.75, 1.1)))
        lay.add([(*p, 2.1)])
    for _ in range(rng.randint(0, 3)):
        half, length = rng.uniform(0.45, 0.85), rng.uniform(1.2, 4.5)
        p = lay.find(camera, half + 0.3, 4.5, depth * 0.95)
        if not p:
            continue
        a, bend = rng.uniform(0, math.pi), rng.uniform(-0.35, 0.35)
        path = [[p[0] + t * length * math.cos(a + bend * t), p[1] + t * length * math.sin(a + bend * t)] for t in (-0.5, -0.17, 0.17, 0.5)]
        if all(lay.free(x, y, half) for x, y in path):
            elements.append(dict(type="planter", path=path, half_width=half, height=rng.uniform(0.4, 0.95), plants=rng.sample(("broad", "palm", "fern"), rng.randint(1, 3)), density=rng.uniform(4, 9), leaf_size=rng.uniform(0.6, 1.05)))
            lay.add([(x, y, half) for x, y in path])
    for _ in range(rng.randint(0, 3)):
        p = lay.find(camera, 0.4, 4, depth * 0.95)
        if p:
            elements.append(dict(type="potted_plant", center=p, kind=rng.choice(("broad", "palm", "fern")), size=rng.uniform(0.8, 1.7), leaves=rng.randint(12, 22)))
            lay.add([(*p, 0.4)])
    for side in ("left", "right"):
        if rng.random() < 0.8:
            elements += _pipes(rng, side, shell)

    outside = dict(ground=rng.uniform(-6.5, -1.5), dunes=rng.uniform(0.3, 3.2), rock_seed=rng.randint(0, 999), mesas=[], buttes=[], domes=[])
    span = lambda: camera["yaw"] + rng.uniform(-0.62, 0.62)
    for _ in range(rng.randint(2, 7)):
        d, a = rng.uniform(420, 1000), span()
        outside["mesas"].append(dict(center=[d * math.sin(a), d * math.cos(a)], radius=[rng.uniform(60, 190), rng.uniform(50, 100)], height=rng.uniform(25, 95)))
    for _ in range(rng.randint(0, 6)):
        d, a = depth + rng.uniform(13, 55), span()
        size = rng.uniform(1.2, 5.5)
        outside["buttes"].append(dict(center=[d * math.sin(a), d * math.cos(a)], radius=[size, size * rng.uniform(0.7, 1.1)], height=size * rng.uniform(0.5, 2.6), lean=rng.uniform(0.08, 0.4)))
    if rng.random() < 0.6:
        d, a = rng.uniform(130, 210), span() * 0.6
        for _ in range(rng.randint(2, 7)):
            q, t = a + rng.uniform(-0.16, 0.16), d + rng.uniform(-12, 12)
            outside["domes"].append(dict(center=[t * math.sin(q), t * math.cos(q)], radius=rng.uniform(3.2, 8)))
    sun = dict(azimuth=camera["yaw"] + rng.choice((-1, 1)) * math.radians(rng.uniform(25, 85)), elevation=math.radians(rng.uniform(10, 42)), power=rng.uniform(4, 8), color=look["sun"], angle=math.radians(1.5))
    fill = rng.uniform(0.6, 1.5)
    floor = "floor_" + rng.choice(("terrazzo", "concrete", "dark_metal"))
    for e in elements:
        if e["type"] == "floor_rings":
            e["floor"] = floor
        if e["type"] == "bar":
            e["upholstery"] = cloth if any(x["type"] == "seating" for x in elements) else "cloth_black_leather"
    wall_mat = "wall_rock" if wall == "rock" else "concrete"
    structure = [dict(type="tunnel", material=wall_mat, **{k: v for k, v in shell.items() if k not in ("sill", "mullions")}),
                 dict(type="window", sill=shell["sill"], **shell["mullions"]), dict(type="floor", material=floor),
                 dict(type="desert", ground=outside["ground"], dunes=outside["dunes"], rock_seed=outside["rock_seed"], mesas=outside["mesas"], materials=["cliff", "sand"])]
    elements += [dict(type="rock_tower", material="tower_rock", **b) for b in outside["buttes"]] + [dict(type="dome", material="dome_shell", **d) for d in outside["domes"]]
    materials = {
        **{f"paint_{k}": dict(kind="worn", color=v) for k, v in PIPE_PAINTS.items()},
        **{f"cloth_{k}": dict(kind="leather" if "leather" in k else "fabric", color=v) for k, v in UPHOLSTERY.items()},
        **{f"strip_{k}": dict(kind="glow", color=v) for k, v in STRIPS.items()},
        "wall_rock": dict(kind="rock", tint=look["rock"], tile=2.6),
        "cliff": dict(kind="rock", tint=look["cliff"], tile=28, cracks=False, outdoor=True),
        "tower_rock": dict(kind="rock", tint=look["cliff"], tile=5.0, outdoor=True),
        "sand": dict(kind="scan", texture="sand_03", tint=look["sand"], tile=7.0, depth=0.22, outdoor=True),
        "dome_shell": dict(kind="plain", color=(0.62, 0.55, 0.48), rough=0.4, outdoor=True),
        "floor_terrazzo": dict(kind="terrazzo"),
        "floor_concrete": dict(kind="scan", texture="concrete_floor_02", tint=(0.7, 0.72, 0.85), tile=3.5, depth=0.006, strength=0.5),
        "floor_dark_metal": dict(kind="plain", color=(0.045, 0.043, 0.042), rough=0.3, metal=0.7, grain=(2.5, 0.08, 0.02)),
    }
    atmosphere = dict(sky=look["sky"], sky_power=look["sky_power"], clouds=0.0, haze=look["haze"], haze_distance=look["haze_dist"], dust=look["dust"], dust_top=outside["ground"] + 26, sun=sun, lamps=_lamps(window, look["lamp"], fill))
    return make_spec("lounge", seed, attempt, camera=camera, materials=materials, structure=structure, items=elements, atmosphere=atmosphere)


def _lamps(window, color, fill) -> list[dict]:
    """Hidden studio lights: daylight through the window, a soft room light and one on each wall."""
    (lx, ly), (rx, ry) = window["left"], window["right"]
    cx, cy, width = (lx + rx) / 2, (ly + ry) / 2, math.hypot(rx - lx, ry - ly)
    nx, ny = (ry - ly) / width, -(rx - lx) / width  # from the window into the room
    lamp = lambda name, at, target, power, size: dict(name=name, at=at, target=target, power=power * fill, color=color, size=size)
    return [lamp("WindowFill", [cx + nx * 1.6, cy + ny * 1.6, window["apex"] * 0.5], [0, 5, 0.5], 1150 * width * window["apex"] / 100, width * 0.5),
            lamp("RoomFill", [0, 3.5, 5.0], [0, cy * 0.65, 0.5], 330, 3.5)] + [lamp("WallWash", [x, cy * 0.55, 3.6], [x * 7, cy * 0.6, 2.2], 190, 1.4) for x in (-1, 1)]


def reject(share: dict[str, float], blocked: float) -> str:
    """Why this view is not worth keeping, or an empty string. `share` is the part of the picture each element covers."""
    view = sum(v for k, v in share.items() if k.startswith(("background", "desert", "rock_tower", "dome")))
    return f"window covers only {view:.0%}" if view < 0.08 else common_reject(share, blocked, 4, ("rock_tower", "dome"))
