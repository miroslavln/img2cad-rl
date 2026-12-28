"""Recipe for a photo of the George Peabody Library, Baltimore: python -m scene_gen.recipes.peabody OUT.json

Photo: "George Peabody Library - 23977620954" by Patrick Gillespie, Wikimedia Commons, CC BY 2.0. Measured at 1280 x 853 px: the
11 mm lens gives the focal length, the floor lines the horizon, and a 0.78 m desk the scale. The hall is 10 m wide, with a column
every 3.3 m, a gallery every 2.45 m and the skylight 17 m up.
"""

import math
import sys
from pathlib import Path

from scene_gen.common import r3, used_materials
from scene_gen.spec import dumps

W, H, FOCAL, HORIZON, EYE = 1280, 853, 599, 622, 1.65


def make_spec() -> dict:
    piers = [-3.5 + 3.3 * i for i in range(8)]
    end = dict(end_wall=1.25)
    structure = [
        dict(type="library_hall", half=5.2, y=[-6.3, 22.4], depth=4.1, piers=piers, levels=[0.0, 2.6, 5.05, 7.5, 9.95, 12.4], cornice=14.85, iron="iron", gold="gold", plaster="plaster", cove="cove", floor="marble", floor_dark="slate", glass="sky", muntin="muntin",
             inlay=dict(start=6.6, period=2.7, length=1.75, columns=[[0.38, 1.5], [2.2, 3.35]], lines=[3.6, 4.62]), skylight=dict(half=3.05, height=17.2, panel=2.75, light=6500, color=[0.76, 0.88, 1.0])),
        dict(type="library_columns", x=5.0, **end),
    ]
    desks = [[s * 1.55, 8.45 + 2.56 * i, s * math.pi / 2] for i in range(4) for s in (-1, 1)]
    chairs = [[s * (2.42 + 0.1 * (i % 3)), 7.75 + 1.25 * i, 0.12 * ((i * 7) % 5 - 2) + (0 if s < 0 else math.pi)] for i in range(8) for s in (-1, 1) if (i, s) not in ((3, 1), (5, -1))]
    items = [
        dict(type="library_rails", material="rail", accent="gold"),
        dict(type="library_stacks", wood="shelf", books="bindings", shelves=7, height=2.16, gap=[0.42, 0.22], kinds=36, **end),
        dict(type="globe_lamps", x=5.0, z=1.85, brass="brass", globe="globe", power=55, color=[1.0, 0.66, 0.26], upper=[1.0, 0.77, 0.46], bays=[400, 230, 200, 185, 170, 155]),
        dict(type="end_door", wood="mahogany", daylight="daylight", paper="paper", **end),
        dict(type="reading_desks", at=[*desks, [0.0, 19.6, 0.0]], size=[2.34, 1.0, 0.78], wood="mahogany", brass="brass", books="bindings"),
        dict(type="reading_desks", at=[[5.5, 8.05, math.pi / 2]], size=[1.9, 0.75, 0.76], plain=True, wood="mahogany", brass="brass", books="bindings"),
        dict(type="library_chairs", at=[*chairs, [4.75, 8.3, 0.2], [-4.2, 17.8, 0.4]], wood="mahogany"),
    ]
    materials = {
        "iron": dict(kind="aged_paint", color=(0.33, 0.3, 0.25), dirt=(0.24, 0.17, 0.1), rough=0.45, reach=0.09), "rail": dict(kind="aged_paint", color=(0.2, 0.17, 0.135), dirt=(0.35, 0.28, 0.2), rough=0.42, metal=0.35, reach=0.03),
        "gold": dict(kind="aged_paint", color=(0.62, 0.42, 0.16), dirt=(0.35, 0.22, 0.1), rough=0.36, metal=0.75, reach=0.03), "plaster": dict(kind="aged_paint", color=(0.5, 0.41, 0.28), dirt=(0.6, 0.5, 0.38), rough=0.8, reach=0.25, texture="plastered_wall_04"),
        "cove": dict(kind="aged_paint", color=(0.42, 0.3, 0.16), dirt=(0.55, 0.42, 0.28), rough=0.7, reach=0.25, texture="plastered_wall_04"), "marble": dict(kind="marble", color=(0.72, 0.68, 0.61), vein=(0.34, 0.32, 0.3), slab=0.62), "slate": dict(kind="marble", color=(0.028, 0.029, 0.034), vein=(0.11, 0.11, 0.115), slab=1.8),
        "shelf": dict(kind="timber", texture="walnut_veneer_02", tile=1.2, tint=(0.42, 0.27, 0.15), color=(0.2, 0.1, 0.05), wear=0.35, sideways=True, relief=0.3), "mahogany": dict(kind="timber", texture="wood_table_001", tile=0.7, tint=(1.7, 1.25, 0.85), color=(0.2, 0.06, 0.03), wear=0.3, relief=0.25, shine=0.8),
        "bindings": dict(kind="bindings", color=(0.15, 0.06, 0.03)), "brass": dict(kind="plain", color=(0.62, 0.42, 0.17), rough=0.28, metal=1.0), "muntin": dict(kind="plain", color=(0.09, 0.085, 0.08), rough=0.6), "paper": dict(kind="plain", color=(0.62, 0.55, 0.42), rough=0.8),
        "globe": dict(kind="glow", color=(1.0, 0.72, 0.38), power=14.0), "sky": dict(kind="glow", color=(0.74, 0.87, 1.0), power=1.9), "daylight": dict(kind="glow", color=(0.85, 0.93, 1.0), power=4.0),
    }
    atmosphere = dict(sky=[(0.6, 0.7, 0.8)] * 3, sky_power=0.3, clouds=0.0, haze=(0.0, 0.0, 0.0), haze_distance=1000, dust=0.0, dust_top=0, sun=dict(azimuth=0.0, elevation=1.5, power=0.0, color=(1, 1, 1), angle=0.1), lamps=[], finish=dict(fstop=11.0, focus=9.0, bloom=0.12, vignette=0.12))
    for group in (structure, items):
        for i, e in enumerate(group):
            e["id"] = f"{e['type']}_{i:02d}"
    camera = dict(position=[0.0, 0.0, EYE], yaw=0.0, pitch=math.atan((HORIZON - H / 2) / FOCAL), lens_mm=FOCAL / W * 36)
    return r3(dict(version=2, env="photo", seed=1, attempt=0, image=[W, H], camera=camera, materials=used_materials(materials, structure, items), structure=structure, items=items, atmosphere=atmosphere))


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(dumps(make_spec()), encoding="utf-8")
