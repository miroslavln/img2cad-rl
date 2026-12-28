"""Shape of an arched room: a tunnel whose cross-section morphs from the `back` arch (s=0) to the `window` arch (s=1).

Things fixed to a wall are placed by `side` (left/right), `s` along the tunnel and `h` above the floor. No Blender needed.
"""

from __future__ import annotations

import math

from scene_gen.common import lerp


def arch_at(shell: dict, s: float) -> dict:
    """Cross-section of the room at `s`: feet, apex height and height where the curve springs from the wall."""
    a, b = shell["back"], shell["window"]
    return {
        "left": [lerp(p, q, s) for p, q in zip(a["left"], b["left"])],
        "right": [lerp(p, q, s) for p, q in zip(a["right"], b["right"])],
        "apex": lerp(a["apex"], b["apex"], s),
        "spring": lerp(a["spring"], b["spring"], s),
    }


def wall_point(shell: dict, side: str, s: float, h: float, inset: float) -> tuple[float, float, float]:
    """Point at height `h` on the left or right wall, `inset` metres into the room."""
    a = arch_at(shell, s)
    (lx, ly), (rx, ry) = a["left"], a["right"]
    half = math.hypot(rx - lx, ry - ly) / 2
    dx, dy = (rx - lx) / (2 * half), (ry - ly) / (2 * half)
    over = max(0.0, h - a["spring"]) / (a["apex"] - a["spring"])
    reach = half * math.sqrt(max(0.0, 1 - over * over)) - inset
    k = -reach if side == "left" else reach
    return ((lx + rx) / 2 + dx * k, (ly + ry) / 2 + dy * k, h)


def max_wall_height(shell: dict, s0: float, s1: float) -> float:
    """Highest point between `s0` and `s1` that still counts as wall rather than ceiling."""
    return min(a["spring"] + 0.8 * (a["apex"] - a["spring"]) for a in (arch_at(shell, s0), arch_at(shell, s1)))


def room_margin(shell: dict, x: float, y: float) -> float:
    """Signed distance from a floor point to the nearest side wall or window line (positive inside the room)."""
    def inside(p, q):  # left of the directed line p->q
        ex, ey = q[0] - p[0], q[1] - p[1]
        return (ex * (y - p[1]) - ey * (x - p[0])) / math.hypot(ex, ey)

    b, w = shell["back"], shell["window"]
    return min(inside(b["right"], w["right"]), inside(w["right"], w["left"]), inside(w["left"], b["left"]))
