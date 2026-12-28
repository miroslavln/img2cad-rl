"""Photo-to-scene loop without Blender or the network: pixel geometry, recipe checks, spending cap and the loop itself."""

import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from PIL import Image

from scene_gen.photo import catalog as C
from scene_gen.photo import model as M
from scene_gen.photo import run as R
from scene_gen.photo.compare import compare
from scene_gen.photo.recipe import View, Wrong, apply, read_answer, resolve

W, H = 911, 683


def sample(f: C.Field, mats: dict):
    """A valid value for a field: its default, or something in the middle of its range."""
    q = f.q
    if f.default is not C.REQUIRED and f.default is not None:
        return f.default
    if f.kind in ("num", "int"):
        v = q["lo"] + (q["hi"] - q["lo"]) * 0.2
        return int(v) + 1 if f.kind == "int" else v
    if f.kind == "mat":
        kind = q.get("of", ("plain",))[0]
        mats.setdefault(f"m_{kind}", dict(kind=kind, **{k: sample(g, mats) for k, g in C.MATERIALS[kind][1].items()}))
        return f"m_{kind}"
    return {"flag": lambda: True, "text": lambda: "x", "choice": lambda: q["of"][0], "pos": lambda: [0.5, 9.0], "pos3": lambda: [0.5, 9.0, 2.0], "color": lambda: [0.4, 0.3, 0.2],
            "obj": lambda: {k: sample(g, mats) for k, g in q["fields"].items()}, "list": lambda: [sample(q["of"], mats) for _ in range(max(1, q["lo"]))]}[f.kind]()


def every_part(env: str) -> dict:
    """Recipe with one of every part (and material kind) that can stand in a `beach`, `tunnel` or `club` scene."""
    from scene_gen.photo.recipe import NEEDS

    indoor = {"tunnel", "window", "floor", "desert"} | {k for k, v in NEEDS.items() if v in ("tunnel", "desert")}
    club = {"club_shell", "ring_chandelier", "stage_lights", "crystal_column", "bulb_chandelier", "balcony", "soffit", "drum", "column", "slat_wall", "stage_screens", "club_bar", "dj_booth", "banquette", "crowd", "haze"}
    mats, things = {}, {}
    for t, (_, fields) in {**C.STRUCTURE, **C.ITEMS}.items():
        if ("club" if t in club else "tunnel" if t in indoor else "beach") == env:
            things[t] = dict(type=t, **{k: sample(f, mats) for k, f in fields.items() if k != "variant"})
    if env == "club":
        path = [[-8, 14], [-6, 6], [0, 3], [6, 6], [8, 14]]
        things["club_shell"].update(center=[0, 12], radius=[14, 18], wall_top=9)
        things["balcony"].update(path=path, z=3.5)
        things["soffit"].update(path=[[5, 22], [-5, 22]], led_z=[6, 6.5])
        things["ring_chandelier"].update(center=[0, 13], z=6, rings=[dict(inner=2, outer=2.6), dict(inner=1, outer=1.5)], heads=[dict(radius=2.3, count=8, beam=dict(color=[0.1, 0.3, 1.0]))])
        things["stage_lights"].update(at=[[-3, 18, 6], [3, 18, 6]], aim=[0, 12, 0], beam=dict(color=[1.0, 0.1, 0.4]))
        things["crystal_column"].update(center=[0, 13], z=6.5, top=9)
        things["bulb_chandelier"].update(center=[-6, 16], z=5)
        things["drum"].update(center=[-6, 16], z=6)
        things["column"].update(center=[6, 18], z=[0, 6])
        things["slat_wall"].update(center=[7, 22], size=[4, 2.5])
        things["stage_screens"].update(center=[0, 27], z=6, widths=[10, 9, 7], pitch=0.9, lights=[[-2, 0.2], [2, 0.2]])
        things["club_bar"].update(center=[0, 25])
        things["dj_booth"].update(center=[0, 18])
        things["banquette"].update(center=[-5, 12])
        things["crowd"].update(area=[[-4, 9], [4, 9], [4, 17], [-4, 17]], count=30, look=[0, 18], keep_out=[dict(center=[0, 18], radius=2)])
        del things["crowd"]["line"]
        things["crowd_2"] = dict(type="crowd", line=path, z=3.5, count=12, look=[0, 18])
        things["haze"].update(x=[-14, 14], y=[-6, 30], z=[0, 14])
    elif env == "tunnel":
        things["tunnel"].update(back=dict(left=[-6, -4], right=[6, -4], apex=6, spring=2), window=dict(left=[-5, 16], right=[5, 16], apex=5, spring=1.5))
        things["rock_tower"]["center"], things["dome"]["center"] = [2, 60], [-5, 90]
        for k in ("pipe_run", "pipe_riser", "pipe_loop", "cables"):
            things[k].update(s=[0.3, 0.5] if isinstance(things[k]["s"], list) else 0.4)
    else:
        things["beach"]["shore"], things["boat"]["center"], things["deck"].update(size=[12, 12], center=[0, 9])
        things["beach"]["shore"], things["boat"]["center"] = 40, [5, 80]
        things["railing"]["path"] = [[-3, 8, 0], [-1, 8, 0]]
        things["string_lights"]["points"] = [[-3, 8, 3], [3, 8, 3]]
        things["planter"]["path"] = [[-4, 10], [-2, 10]]
        for a, (_, _, v) in C.ASSETS.items():
            for x in v or [None]:
                things[f"model_{a}_{x}"] = dict(type="model", asset=a, center=[-3, 7], tint=[1, 0.9, 0.8], **({"variant": x} if x else {}))
        del things["model"]
        things["umbrella_2"] = dict(type="parasol", center=[2, 8], umbrella=dict(things["parasol"]["umbrella"], kind="thatch"))
        things["umbrella_3"] = dict(type="parasol", center=[3, 8], umbrella=dict(things["parasol"]["umbrella"], kind="cloth"))
    for i, kind in enumerate(k for k in C.MATERIALS if k not in ("sea", "boards")):
        mats[f"k_{kind}"] = dict(kind=kind, **{k: sample(g, mats) for k, g in C.MATERIALS[kind][1].items()})
        things[f"block_{kind}"] = dict(type="block", center=[-3 + 0.4 * i, 6], size=[0.3, 0.3, 0.3], material=f"k_{kind}")
    air = {k: sample(f, mats) for k, f in C.ATMOSPHERE.items()}
    return dict(camera=dict(horizon=357, focal=688, eye=1.8), atmosphere={**air, "clouds": 0.3}, materials=mats, set=things)


def small() -> dict:
    return dict(camera=dict(horizon=357, focal=688, eye=1.77), atmosphere=dict(sky=[[0.5, 0.7, 1]] * 3, sun=dict(azimuth=3, elevation=0.9, power=7)),
                materials=dict(sand=dict(kind="beach_sand", tint=[1, 1, 1]), wood=dict(kind="wood", color=[0.3, 0.2, 0.1])),
                set=dict(ground=dict(type="beach", shore=50, materials=["sand", "sand"]), deck=dict(type="deck", center=[0, 4], size=[8, 6], material="wood"), box=dict(type="block", center={"px": [300, 560]}, size=[1, 1, 1], material="wood")))


class Recipe(unittest.TestCase):
    def item(self, recipe, name):
        s = resolve(recipe, W, H)
        return next(e for e in s["items"] + s["structure"] if e["id"] == name)

    def faults(self, recipe):
        with self.assertRaises(Wrong) as e:
            resolve(recipe, W, H)
        return "\n".join(e.exception.args[0])

    def test_pixels_and_metres_agree(self):
        for horizon in (150, 357, 600):
            v = View(dict(horizon=horizon, focal=688, eye=1.7), W, H)
            for x, y in ((0, 3), (-2, 6), (5, 20)):  # project a floor point like Blender's camera does, then go back
                c, s = math.cos(v.pitch), math.sin(v.pitch)
                depth, up = y * c - 1.7 * s, -y * s - 1.7 * c
                u, w = W / 2 + 688 * x / depth, H / 2 - 688 * up / depth
                got = v.floor(u, w)
                self.assertAlmostEqual(got[0], x, 6)
                self.assertAlmostEqual(got[1], y, 6)

    def test_things_stand_on_the_deck_or_the_ground(self):
        r = small()
        on = self.item(r, "box")["center"]
        r["set"]["deck"]["center"] = [0, 40]
        off = self.item(r, "box")["center"]
        self.assertAlmostEqual(on[1] / off[1], (1.77 - 0.15) / 1.77, 2)

    def test_sizes_in_pixels(self):
        r = small()
        r["set"]["box"].update(center={"u": 455.5, "dist": 6.0}, size=[{"px": 114.67}, 1, {"top_px": 357}])
        size = self.item(r, "box")["size"]
        self.assertAlmostEqual(size[0], 1.0, 2)
        self.assertAlmostEqual(size[2], 1.77 - 0.15, 2)  # as high as the eye

    def test_every_fault_is_named(self):
        r = small()
        r["set"]["box"].update(material="gold", colour=1, center={"px": [300, 100]})
        r["set"]["x"] = dict(type="castle")
        r["set"]["boat"] = dict(type="boat", center=[0, 60], length=5, material="wood")
        text = self.faults(r)
        for word in ("gold", "colour", "horizon", "castle", "needs a `sea`"):
            self.assertIn(word, text)
        for bad in (float("nan"), True, "3", 1e9):
            r = small()
            r["set"]["box"]["yaw"] = bad
            self.assertIn("box.yaw", self.faults(r))

    def test_changes_are_merged(self):
        r = small()
        n = apply(r, dict(set=dict(box=dict(yaw=1.0, center=[1, 5])), remove=["deck"], camera=dict(eye=2.0)))
        self.assertEqual((n["set"]["box"]["size"], n["set"]["box"]["center"], n["camera"]["focal"], n["camera"]["eye"]), ([1, 1, 1], [1, 5], 688, 2.0))
        self.assertNotIn("deck", n["set"])
        self.assertIn("deck", r["set"])

    def test_every_part_can_be_described(self):
        for env in ("beach", "tunnel", "club"):
            resolve(every_part(env), W, H)
        for word in ("mirror_ball", "ring_chandelier", "pachira_aquatica_01", "top_px"):
            self.assertIn(word, C.guide())

    def test_points_at_another_height(self):
        v = View(dict(horizon=357, focal=688, eye=5.8), W, H)
        for x, y, z in ((-4, 12, 3.8), (3, 9, 7.5)):  # below and above the viewer
            c, s = math.cos(v.pitch), math.sin(v.pitch)
            depth, up = y * c + (z - 5.8) * s, -y * s + (z - 5.8) * c
            got = v.level(W / 2 + 688 * x / depth, H / 2 - 688 * up / depth, z)
            self.assertAlmostEqual(got[0], x, 6)
            self.assertAlmostEqual(got[1], y, 6)
        self.assertRaises(ValueError, v.level, 400, 500, 7.5)

    def test_club_rules(self):
        r = every_part("club")
        r["set"]["haze"]["z"] = [5, 1]
        r["set"]["crowd"]["line"] = [[0, 5], [1, 6]]
        r["set"]["ring_chandelier"]["rings"] = [dict(inner=2, outer=1)]
        r["set"]["balcony"]["path"] = [{"px": [100, 100], "z": 1.0}, [0, 5]]
        r["set"]["sand"] = small()["set"]["ground"]
        text = self.faults(r)
        for word in ("haze.z", "either `area` or `line`", "rings[0]", "balcony.path[0]", "is closed"):
            self.assertIn(word, text)

    def test_answers_with_text_around_them(self):
        self.assertEqual(read_answer('Here:\n```json\n{"done": true}\n```')["done"], True)
        for bad in ("no", "{1}", '{"items": []}', '{"set": []}'):
            self.assertRaises(Wrong, read_answer, bad)


class FakeClient:
    """Stands in for the SDK and records what was sent."""

    def __init__(self, answers, stop="end_turn", output=2000):
        self.answers, self.sent, self.stop, self.output = list(answers), [], stop, output
        self.beta = SimpleNamespace(messages=self)

    def stream(self, **q):
        self.sent.append({**q, "messages": list(q["messages"])})
        usage = SimpleNamespace(input_tokens=1000, output_tokens=self.output, cache_read_input_tokens=0, cache_creation_input_tokens=0)
        r = SimpleNamespace(content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=self.answers.pop(0))], stop_reason=self.stop, usage=usage, model=M.MODEL)
        cm = mock.MagicMock()
        cm.__enter__.return_value.get_final_message.return_value = r
        return cm


class Render(unittest.TestCase):
    def test_a_failure_must_happen_twice(self):
        good, bad = (SimpleNamespace(stdout=s, stderr="") for s in ("DONE built", "RuntimeError: no ray hit anything"))
        for results, fault in (([bad, good], False), ([bad, bad], True)):
            with tempfile.TemporaryDirectory() as d, mock.patch.object(R, "blender", return_value="blender"), mock.patch.object(R.subprocess, "run", side_effect=results) as called:
                (Path(d) / "image.png").touch()
                self.assertEqual("no ray hit" in R.render({}, Path(d), 1, 1), fault)
                self.assertEqual(called.call_count, 2)


class Loop(unittest.TestCase):
    def play(self, answers, shades, **q):
        """Run the loop with a renderer that paints one grey level per round."""
        photo, shades = Image.new("RGB", (W, H), (200, 200, 200)), iter(shades)
        photo.paste((90, 90, 90), (0, 400, W, H))

        def render(spec, out, *_, **__):
            out.mkdir(parents=True, exist_ok=True)
            (out / "spec.json").write_text(json.dumps(spec))
            (out / "labels.json").write_text(json.dumps(dict(visible=[dict(id="box", bbox=[0, 0, 9, 9], nearest_m=2)], hidden=[])))
            im = Image.new("RGB", (W, H), (next(shades, 0),) * 3)
            im.paste((90, 90, 90), (0, 400, W, H))
            im.save(out / "image.png")
            return ""

        client = FakeClient(answers)
        with tempfile.TemporaryDirectory() as t, mock.patch.object(R, "render", render):
            photo.save(Path(t) / "p.png")
            return R.run(Path(t) / "p.png", Path(t) / "out", M.Claude(q.pop("budget", 5.0), client=client), log=lambda s: None, **q), client

    def test_repairs_then_keeps_the_best_round(self):
        bad = small()
        bad["set"]["box"]["material"] = "gold"
        move = lambda x: json.dumps(dict(set=dict(box=dict(yaw=x))))
        report, client = self.play([json.dumps(bad), json.dumps(small()), move(0.1), move(0.2), '{"done": true}'], [120, 190, 20])
        self.assertEqual((report["best_round"], len(report["rounds"]), len(report["calls"])), (1, 3, 5))
        self.assertIn("gold", client.sent[1]["messages"][-1]["content"][0]["text"])
        for a, b in zip(client.sent, client.sent[1:]):  # the conversation only grows
            self.assertEqual(b["messages"][: len(a["messages"])], a["messages"])

    def test_gives_up_on_a_model_that_never_answers_properly(self):
        report, client = self.play(["sorry"] * 9, [])
        self.assertEqual((report["best_round"], len(client.sent)), (None, R.REPAIRS + 1))

    def test_never_exceeds_the_budget(self):
        client = FakeClient(["{}"] * 50, output=30000)
        talk, asked = M.Claude(2.0, client=client), 0
        with self.assertRaises(M.Stopped):
            while asked < 50:
                talk.ask([M.text_block("x" * 1000)])
                asked += 1
        self.assertGreater(asked, 1)
        self.assertLessEqual(talk.spent, 2.0)
        for q in client.sent:
            self.assertLess(q["max_tokens"] * M.DEAREST[1] / 1e6, 2.0)

    def test_refusal_and_cut_off_answers_stop_the_run(self):
        for stop in ("refusal", "max_tokens"):
            self.assertRaises(M.Stopped, M.Claude(5, client=FakeClient(["{}"], stop)).ask, [M.text_block("x")])

    def test_score_prefers_the_closer_picture(self):
        a = Image.effect_noise((320, 240), 90).resize((960, 720)).convert("RGB")
        self.assertGreater(compare(a, a)["score"], 99)
        self.assertGreater(compare(a, a.rotate(1))["score"], compare(a, a.rotate(40))["score"])


if __name__ == "__main__":
    unittest.main()
