"""Merges the model's answers into a recipe, checks it, and turns photo pixels into metres. No Blender needed."""

from __future__ import annotations

import json
import math
from typing import Any

from scene_gen.common import r3, to_local, used_materials
from scene_gen.photo import catalog as C

MARKS = {"px", "u", "top_px"}  # keys of a value given in photo pixels
ORDER = ["tunnel", "club_shell", "deck", "beach", "desert", "sea", "window", "floor"]  # what must be built before what
NEEDS = {"sea": "beach", "boat": "sea", "window": "tunnel", "floor": "tunnel", "floor_rings": "tunnel", "pipe_run": "tunnel", "pipe_riser": "tunnel", "pipe_loop": "tunnel", "cables": "tunnel", "rock_tower": "desert", "dome": "desert", "pool": "deck"}
GROUND = ("beach", "desert", "tunnel", "club_shell")
RISING = {"haze": ("x", "y", "z"), "balcony": ("led_z",), "soffit": ("led_z",), "column": ("z",), "crowd": ("band",)}  # pairs that go from low to high
PARTS = {**C.STRUCTURE, **C.ITEMS}


class Wrong(Exception):
    """The recipe breaks a rule; `args[0]` lists every fault in words the model can act on."""


def read_answer(text: str) -> dict:
    a, b = text.find("{"), text.rfind("}")
    try:
        out = json.loads(text[a : b + 1]) if a >= 0 else None
    except json.JSONDecodeError as e:
        raise Wrong([f"the answer is not valid JSON: {e}"]) from None
    if not isinstance(out, dict):
        raise Wrong(["the answer must be one JSON object"])
    unknown = set(out) - {"notes", "camera", "atmosphere", "materials", "set", "remove", "missing", "done"}
    if unknown:
        raise Wrong([f"unknown keys in the answer: {', '.join(sorted(unknown))}"])
    for k, kind in dict(camera=dict, atmosphere=dict, materials=dict, set=dict, remove=list, missing=list).items():
        if k in out and not isinstance(out[k], kind):
            raise Wrong([f"`{k}` must be {'an object' if kind is dict else 'a list'}"])
    return out


def merge(old: Any, new: Any) -> Any:
    if isinstance(old, dict) and isinstance(new, dict) and not MARKS & (set(old) | set(new)):
        return {**old, **{k: merge(old.get(k), v) for k, v in new.items()}}
    return new


def apply(recipe: dict, answer: dict) -> dict:
    """The recipe after the changes in `answer`; the old one is left as it was."""
    out = {k: merge(recipe.get(k, {}), answer.get(k, {})) for k in ("camera", "atmosphere", "materials")}
    out["set"] = {k: v for k, v in recipe.get("set", {}).items() if k not in answer.get("remove", [])}
    for k, v in answer.get("set", {}).items():
        old = out["set"].get(k, {})
        same = not isinstance(v, dict) or v.get("type", old.get("type")) == old.get("type")
        out["set"][k] = merge(old, v) if same else v  # another type starts afresh
    return out


class View:
    """The photo's camera: pixels to rays."""

    def __init__(self, camera: dict, width: int, height: int):
        self.w, self.h, self.f, self.eye = width, height, camera["focal"], camera["eye"]
        self.pitch = math.atan((camera["horizon"] - height / 2) / self.f)
        self.decks: list = []

    def ray(self, u, v):
        a, b, c, s = (u - self.w / 2) / self.f, (self.h / 2 - v) / self.f, math.cos(self.pitch), math.sin(self.pitch)
        return a, c - b * s, s + b * c

    def column(self, u, dist):
        """Floor point `dist` metres ahead in column `u`, taken at the height of the horizon."""
        return [u_x(self, u) * dist, dist]

    def base(self, x, y):
        return next((d["height"] for d in self.decks if all(abs(q) < s / 2 for q, s in zip(to_local(d["center"], d["yaw"], x, y), d["size"]))), 0.0)

    def floor(self, u, v, height=None):
        x, y, z = self.ray(u, v)
        if z >= -1e-4:
            raise ValueError(f"row {v:g} is not below the horizon, so it cannot be on the floor; use u and dist")
        for h in [height] if height is not None else sorted({d["height"] for d in self.decks}, reverse=True):
            if h < self.eye:
                p = [x / -z * (self.eye - h), y / -z * (self.eye - h)]
                if height is not None or self.base(*p) == h:
                    return p
        return [x / -z * self.eye, y / -z * self.eye]

    def level(self, u, v, height):
        """Point `height` metres above the floor seen at a pixel."""
        x, y, z = self.ray(u, v)
        if abs(z) < 1e-4 or (height - self.eye) / z <= 0:
            raise ValueError(f"nothing at height {height:g} can be seen in row {v:g}: the camera is at {self.eye:g}, so higher things are above the horizon and lower ones below it")
        return [x * (height - self.eye) / z, y * (height - self.eye) / z]

    def air(self, u, v, dist):
        x, y, z = self.ray(u, v)
        x, z = x / y * dist, self.eye + z / y * dist
        return [x, dist, z - self.base(x, dist)]


def u_x(view, u):
    a, y, _ = view.ray(u, view.h / 2 + view.f * math.tan(view.pitch))
    return a / y


def number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


class Checker:
    def __init__(self, view: View | None, materials: dict):
        self.view, self.materials, self.faults = view, materials, []

    def fail(self, where, why):
        self.faults.append(f"{where}: {why}")

    def fields(self, where, value, fields, center=None, floor=None):
        if not isinstance(value, dict):
            return self.fail(where, "must be an object")
        for k in value:
            if k not in fields:
                self.fail(where, f"unknown field `{k}`; it has {', '.join(fields)}")
        out = {}
        if "center" in fields and "center" in value:  # first, since pixel sizes depend on it
            c = self.value(f"{where}.center", value["center"], fields["center"], None, floor)
            center = c or center
        for k, f in fields.items():
            if k not in value or (value[k] is None and f.default is None):
                if f.default is C.REQUIRED:
                    self.fail(where, f"`{k}` is missing")
                elif f.default is not None:
                    out[k] = f.default
            else:
                out[k] = c if k == "center" else self.value(f"{where}.{k}", value[k], f, center, floor)
        return out

    def value(self, where, x, f, center=None, floor=None):
        q = f.q
        if f.kind in ("num", "int"):
            if isinstance(x, dict) and set(x) in ({"px"}, {"top_px"}) and self.view:
                n = next(iter(x.values()))
                if not number(n) or not center or center[1] <= 0:
                    return self.fail(where, "pixels need a number and an item whose `center` is in front of the camera")
                if "px" in x:
                    x = n * center[1] / self.view.f
                else:
                    x = self.view.air(self.view.w / 2, n, center[1])[2] + self.view.base(0, center[1]) - self.view.base(*center)
                note = " (from pixels)"
            else:
                note = ""
            if not number(x):
                return self.fail(where, "must be a number")
            if not q["lo"] <= x <= q["hi"]:
                return self.fail(where, f"{x:.4g}{note} is outside {q['lo']:g}..{q['hi']:g}")
            return round(x) if f.kind == "int" else x
        if f.kind == "text":
            return x if isinstance(x, str) and len(x) < 60 else self.fail(where, "must be a short text")
        if f.kind == "flag":
            return x if isinstance(x, bool) else self.fail(where, "must be true or false")
        if f.kind == "choice":
            return x if isinstance(x, str) and x in q["of"] else self.fail(where, f"must be one of {', '.join(q['of'])}")
        if f.kind == "mat":
            if not isinstance(x, str) or (x not in self.materials and x not in C.STANDARD):
                return self.fail(where, f"no material named {x!r}")
            kind = self.materials.get(x, {}).get("kind", "plain")
            return x if "of" not in q or kind in q["of"] else self.fail(where, f"{x!r} is of kind {kind}, but this needs {'/'.join(q['of'])}")
        if f.kind == "color":
            hi = q.get("hi", 1)
            return x if isinstance(x, list) and len(x) == 3 and all(number(v) and 0 <= v <= hi for v in x) else self.fail(where, f"must be [r, g, b] with values 0..{hi:g}")
        if f.kind == "obj":
            return self.fields(where, x, q["fields"], center, floor)
        if f.kind == "list":
            if not isinstance(x, list) or not q["lo"] <= len(x) <= q["hi"]:
                return self.fail(where, f"must be a list of {q['lo']}..{q['hi']} entries")
            return [self.value(f"{where}[{i}]", v, q["of"], center, floor) for i, v in enumerate(x)]
        return self.place(where, x, f.kind == "pos3", floor)

    def place(self, where, x, air, floor):
        n = 3 if air else 2
        if isinstance(x, list) and len(x) == n and all(number(v) for v in x):
            out = list(x)
        elif not isinstance(x, dict) or not self.view:
            return self.fail(where, f"must be {n} numbers or a place given in pixels")
        else:
            px, u, d = x.get("px"), x.get("u"), x.get("dist")
            pixel = isinstance(px, list) and len(px) == 2 and all(number(v) for v in px)
            if d is not None and not (number(d) and 0 < d < 5000):
                return self.fail(where, "`dist` must be metres ahead of the camera")
            if air and pixel and d:
                out = self.view.air(*px, d)
            elif not air and pixel and set(x) == {"px"}:
                try:
                    out = self.view.floor(*px, floor)
                except ValueError as e:
                    return self.fail(where, str(e))
            elif not air and pixel and set(x) == {"px", "z"} and number(x["z"]):
                try:
                    out = self.view.level(*px, x["z"])
                except ValueError as e:
                    return self.fail(where, str(e))
            elif not air and number(u) and d and set(x) == {"u", "dist"}:
                out = self.view.column(u, d)
            else:
                return self.fail(where, 'use {"px": [u, v], "dist": d}' if air else 'use {"px": [u, v]}, {"px": [u, v], "z": height} or {"u": u, "dist": d}')
        return out if all(abs(v) < 6000 for v in out) else self.fail(where, f"is {max(map(abs, out)):.0f} m away; the pixel is too close to the horizon, use u and dist")


def club_faults(k: Checker, name: str, t: str, e: dict) -> None:
    """Rules between the fields of one club part."""
    for f in RISING.get(t, ()):
        v = e.get(f)
        if v and None not in v and v[0] >= v[1]:
            k.fail(f"{name}.{f}", "the first number must be the lower one")
    if t == "crowd" and ("area" in e) == ("line" in e):
        k.fail(name, "give either `area` or `line`")
    if t == "crystal_column" and None not in (e.get("z"), e.get("top")) and not 0 < e["top"] - e["z"] <= 12:
        k.fail(f"{name}.top", "must be 0..12 m above z")
    for i, q in enumerate(e.get("rings") or [] if t == "ring_chandelier" else []):
        if q and None not in (q.get("inner"), q.get("outer")) and q["outer"] - q["inner"] < 0.2:
            k.fail(f"{name}.rings[{i}]", "outer must be at least 0.2 more than inner")
    if t == "stage_screens" and None not in (e.get("pitch"), e.get("gap")) and e["gap"] >= e["pitch"]:
        k.fail(f"{name}.gap", "must be smaller than pitch")


def resolve(recipe: dict, width: int, height: int) -> dict:
    """Scene spec in metres for scene_gen/build.py. Raises Wrong with every fault found."""
    first = Checker(None, {})
    cam = first.fields("camera", recipe["camera"], C.CAMERA)
    mats = {}
    for k, v in recipe["materials"].items():
        kind = v.get("kind") if isinstance(v, dict) else None
        if not isinstance(kind, str) or kind not in C.MATERIALS:
            first.fail(f"materials.{k}", f"kind must be one of {', '.join(C.MATERIALS)}")
        else:
            mats[k] = dict(kind=kind, **(first.fields(f"materials.{k}", {a: b for a, b in v.items() if a != "kind"}, {**C.MATERIALS[kind][1], "outdoor": C.OUTDOOR}) or {}))
    if first.faults:
        raise Wrong(first.faults)
    view = View(cam, width, height)
    k = Checker(view, mats)
    types = {}
    for name, e in recipe["set"].items():
        if not isinstance(e, dict) or not isinstance(e.get("type"), str) or e["type"] not in PARTS:
            k.fail(name, f"no type {e.get('type') if isinstance(e, dict) else e!r}; it must be one of {', '.join(PARTS)}")
        else:
            types[name] = e["type"]
    if len(types) > 200:
        k.fail("set", f"{len(types)} ids, but at most 200 are allowed")
    built = {}
    for name in sorted(types, key=lambda n: types[n] != "deck"):  # decks first: other things stand on them
        t, e = types[name], {a: b for a, b in recipe["set"][name].items() if a != "type"}
        deck = e.get("height", 0.15) if t == "deck" else None
        got = k.fields(name, e, PARTS[t][1], floor=deck if number(deck) else None)
        if got is not None:
            built[name] = dict(type=t, id=name, **got)
            club_faults(k, name, t, got)
            if t == "deck" and not any(f.startswith(name) for f in k.faults):
                view.decks.append(built[name])
        if t in NEEDS and NEEDS[t] not in types.values():
            k.fail(name, f"{t} needs a `{NEEDS[t]}`")
        if t in ORDER and t != "deck" and list(types.values()).count(t) > 1:
            k.fail(name, f"only one {t} is allowed")
        if t == "model" and got and got.get("asset"):
            variants, v = C.ASSETS[got["asset"]][2], built[name].pop("variant", None)
            if variants and v not in variants:
                k.fail(name, f"`variant` must be one of {', '.join(variants)}")
            elif variants:
                built[name]["pieces"] = variants[v]
            elif v:
                k.fail(name, f"{got['asset']} has no variants")
    if "tunnel" in types.values() and "beach" in types.values():
        k.fail("set", "a tunnel looks out on a `desert`, not a `beach`")
    if not set(GROUND) & set(types.values()):
        k.fail("set", "the scene needs ground: `beach`, `desert`, `tunnel` or `club_shell`")
    if "club_shell" in types.values() and set(GROUND[:3]) & set(types.values()):
        k.fail("set", "a `club_shell` is closed, so leave out `beach`, `desert` and `tunnel`")
    air = k.fields("atmosphere", recipe["atmosphere"], C.ATMOSPHERE)
    if k.faults:
        raise Wrong(k.faults)
    structure = sorted((e for e in built.values() if e["type"] in ORDER), key=lambda e: ORDER.index(e["type"]))
    items = [e for e in built.values() if e["type"] not in ORDER]
    camera = dict(position=[0.0, 0.0, cam["eye"]], yaw=0.0, pitch=view.pitch, lens_mm=cam["focal"] / width * 36)
    return r3(dict(version=2, env="photo", seed=1, attempt=0, image=[width, height], camera={**camera, "pitch": round(view.pitch, 5)}, materials=used_materials(mats, structure, items), structure=structure, items=items, atmosphere=air))
