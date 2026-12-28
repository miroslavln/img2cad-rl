"""Random scene specs of every environment: repeatable, valid JSON, laid out without collisions."""

import json
import math
import unittest

from scene_gen.common import to_world
from scene_gen.envs import ENVS
from scene_gen.envs.beach_club import dry_margin, rect_margin
from scene_gen.envs.lounge import PALETTES
from scene_gen.spec import dumps, sample_spec
from scene_gen.tunnel import max_wall_height, room_margin, wall_point

SPECS = {env: [sample_spec(env, s) for s in range(300)] for env in ENVS}


def circles(e):
    """Footprints as the samplers reserve them."""
    if e["type"] == "planter":
        return [(x, y, e["half_width"]) for x, y in e["path"]]
    if e["type"] == "sunbeds":
        c, r, (gx, gy) = e["cols"], e["rows"], e["spacing"]
        return [(*to_world(e["center"], e["facing"] - math.pi / 2, (i - (c - 1) / 2) * gx, (j - (r - 1) / 2) * gy), 1.35) for i in range(c) for j in range(r)]
    r = {"floor_rings": e.get("radius"), "seating": 2.1, "potted_plant": 0.4, "daybed": 1.5, "palm_tree": 0.4}.get(e["type"])
    return [(*e["center"], r)] if r else []


def under_canopy(s, e):  # seating may stand under a canopy, which is not a floor item
    return e["type"] == "seating" and any(c["type"] == "canopy" and c["center"] == e["center"] for c in s["items"])


def shell(s):
    return next(e for e in s["structure"] if e["type"] == "tunnel")


class EveryEnvironment(unittest.TestCase):
    def test_same_seed_gives_same_scene(self):
        for env, specs in SPECS.items():
            for s in range(20):
                self.assertEqual(sample_spec(env, s), specs[s])
            self.assertNotEqual(sample_spec(env, 0, attempt=1), specs[0])

    def test_json_round_trip_and_shared_layers(self):
        for env, specs in SPECS.items():
            for s in specs:
                self.assertEqual(json.loads(dumps(s)), s)
                self.assertEqual(s["env"], env)
                self.assertTrue({"camera", "materials", "structure", "items", "atmosphere"} <= set(s))
                ids = [e["id"] for e in s["structure"] + s["items"]]
                self.assertEqual(len(ids), len(set(ids)))

    def test_floor_items_do_not_overlap(self):
        for specs in SPECS.values():
            for s in specs:
                groups = [circles(e) for e in s["items"] if circles(e) and not under_canopy(s, e)]
                for i, g in enumerate(groups):
                    for x, y, r in g:
                        for a, b, q in (c for h in groups[:i] for c in h):
                            self.assertGreater(math.hypot(x - a, y - b), r + q + 0.1, (s["env"], s["seed"]))


class Lounge(unittest.TestCase):
    def test_floor_items_stay_inside(self):
        for s in SPECS["lounge"]:
            for e in s["items"]:
                for x, y, r in circles(e):
                    self.assertGreater(room_margin(shell(s), x, y), r + 0.4, s["seed"])

    def test_wall_points_lie_on_the_requested_side(self):
        for s in SPECS["lounge"]:
            for h in (0.0, 2.0, max_wall_height(shell(s), 0.6, 0.6)):
                left, right = (wall_point(shell(s), k, 0.6, h, 0.3) for k in ("left", "right"))
                self.assertLess(left[0], right[0])
                self.assertEqual(left[2], h)

    def test_wall_items_stay_below_the_ceiling(self):
        for s in SPECS["lounge"]:
            for e in s["items"]:
                if "side" in e:
                    at = e["s"] if isinstance(e["s"], list) else [e["s"], e["s"] + e["turn"]]
                    top = max(e["h"]) if isinstance(e["h"], list) else e["h"]
                    self.assertLessEqual(top, max_wall_height(shell(s), *at) - e["radius"] + 0.01, (s["seed"], e["id"]))

    def test_every_option_appears(self):
        self.assertEqual({tuple(s["atmosphere"]["sky"][0]) for s in SPECS["lounge"]}, {tuple(p["sky"][0]) for p in PALETTES.values()})
        types = {e["type"] for s in SPECS["lounge"] for e in s["items"]}
        self.assertEqual(types, {"floor_rings", "bar", "seating", "planter", "potted_plant", "pipe_run", "pipe_riser", "pipe_loop", "cables", "rock_tower", "dome"})


class BeachClub(unittest.TestCase):
    def test_everything_stands_on_dry_ground(self):
        for s in SPECS["beach_club"]:
            land = next(e for e in s["structure"] if e["type"] == "beach")
            for e in s["items"]:
                if e["type"] != "boat":
                    for x, y in [e["center"]] if "center" in e else [p[:2] for p in e["points"]]:
                        self.assertGreater(dry_margin(land["shore"], land["sea_azimuth"], x, y), -0.01, (s["seed"], e["id"]))

    def test_beach_items_keep_off_the_deck(self):
        for s in SPECS["beach_club"]:
            for deck in (e for e in s["structure"] if e["type"] == "deck"):
                for e in s["items"]:
                    if e["type"] in ("sunbeds", "daybed", "palm_tree"):
                        for x, y, r in circles(e):
                            self.assertLess(rect_margin(deck, x, y), -r, (s["seed"], e["id"]))
                    if e["type"] == "pool":
                        for sx in (-1, 1):
                            for sy in (-1, 1):
                                self.assertGreater(rect_margin(deck, *to_world(e["center"], e["yaw"], sx * e["size"][0] / 2, sy * e["size"][1] / 2)), 0.3, s["seed"])

    def test_every_option_appears(self):
        types = {e["type"] for s in SPECS["beach_club"] for e in s["structure"] + s["items"]}
        self.assertEqual(types, {"deck", "beach", "sea", "pool", "canopy", "bar", "seating", "potted_plant", "string_lights", "sunbeds", "daybed", "palm_tree", "boat"})


if __name__ == "__main__":
    unittest.main()
