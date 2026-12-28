"""Helpers shared by the scene samplers. No Blender needed."""

from __future__ import annotations

import math
from typing import Any, Callable

VERSION = 2
WIDTH, HEIGHT = 1280, 720


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


class Layout:
    """Keeps floor items apart, using circles as footprints. `margin(x, y)` is the distance to the edge of the allowed area."""

    def __init__(self, margin: Callable[[float, float], float], rng, items=None):
        self.margin, self.rng, self.items = margin, rng, [] if items is None else items

    def free(self, x, y, r, gap=0.25):
        return self.margin(x, y) > r + 0.45 and all(math.hypot(x - a, y - b) > r + c + gap for a, b, c in self.items)

    def add(self, circles):
        self.items += circles

    def find(self, cam, r, near, far, tries=250, half_angle=0.6):
        for _ in range(tries):
            d, a = self.rng.uniform(near, far), cam["yaw"] + self.rng.uniform(-half_angle, half_angle)
            x, y = cam["position"][0] + d * math.sin(a), cam["position"][1] + d * math.cos(a)
            if self.free(x, y, r):
                return x, y
        return None


def r3(x):
    """Round every number in a nested structure so specs stay short and stable."""
    if isinstance(x, float):
        return round(x, 3)
    if isinstance(x, dict):
        return {k: r3(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [r3(v) for v in x]
    return x


def used_materials(library: dict[str, dict], *layers) -> dict[str, dict]:
    """The library entries that are mentioned by name anywhere in `layers`."""
    names: set[str] = set()

    def walk(x):
        if isinstance(x, str):
            names.add(x)
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                walk(v)

    walk(layers)
    return {k: v for k, v in library.items() if k in names}


def make_spec(env: str, seed: int, attempt: int, *, camera, materials, structure, items, atmosphere) -> dict[str, Any]:
    """Assemble the layers every environment shares; items are numbered in order."""
    for i, e in enumerate(items):
        e["id"] = f"{e['type']}_{i:02d}"
    for e in structure:
        e.setdefault("id", e["type"])
    return r3(dict(version=VERSION, env=env, seed=seed, attempt=attempt, image=[WIDTH, HEIGHT], camera=camera, materials=used_materials(materials, structure, items), structure=structure, items=items, atmosphere=atmosphere))


def common_reject(share: dict[str, float], blocked: float, least: int, scenery: tuple[str, ...] = ()) -> str:
    """Faults that spoil a view in any environment; items whose id starts with `scenery` do not count as content."""
    items = {k: v for k, v in share.items() if k[-3:-2] == "_" and not k.startswith(scenery or ("\0",))}
    if blocked > 0.04:
        return "something blocks the camera"
    for k, v in items.items():
        if v > 0.4:
            return f"{k} fills the picture"
    seen = sum(v > 0.001 for v in items.values())
    return "" if seen >= least else f"only {seen} things in view"


def to_local(center, yaw, x, y) -> tuple[float, float]:
    """Coordinates of a floor point in the frame of something at `center` turned by `yaw`."""
    dx, dy, c, s = x - center[0], y - center[1], math.cos(yaw), math.sin(yaw)
    return dx * c + dy * s, -dx * s + dy * c


def to_world(center, yaw, x, y) -> tuple[float, float]:
    c, s = math.cos(yaw), math.sin(yaw)
    return center[0] + x * c - y * s, center[1] + x * s + y * c
