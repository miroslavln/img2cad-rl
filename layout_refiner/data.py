"""Scene batches for the layout refiner: normalized frame, SAM 3D-like synthetic errors, and the real pilot outputs.

Frame: camera at the origin, +y horizontal view direction, +z up, lengths divided by the scene's median object distance.
A box is `[x, y, z, ex, ey, ez, yaw_deg]`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

NYU_IDS = [3, 4, 5, 6, 7, 10, 12, 14, 15, 17, 24, 25, 32, 35, 36]
MAX_OBJ = 12

# Spread of SAM 3D Objects' errors after scene alignment, measured on the 10-scene S1.1 pilot (30 runs) and multiplied by
# 0.85 so that the uncorrected synthetic score matches the real one (0.49 mean box IoU)
RAY_SD, LATERAL_SD, EXT_SD, YAW_SD = 0.027, 0.047, 0.21, 9.5
SHARED_WITH_POINTS = 0.4  # correlation between SAM 3D's and MoGe-2's distance errors


@dataclass
class Scene:
    name: str
    gt: np.ndarray  # (n, 7), in the frame described above for synthetic scenes; Hypersim world frame for the pilot
    pts: np.ndarray  # (n, 256, 3)
    bg: np.ndarray  # (512, 3)
    cls: np.ndarray  # (n,)
    img: np.ndarray  # (n, 5): 2D box and pixel share
    pred: np.ndarray | None = None  # real SAM 3D boxes, if any


def canonical(b: np.ndarray, ref_yaw: np.ndarray | None = None) -> np.ndarray:
    """Same box with yaw within 45 degrees of `ref_yaw` (default 0), swapping x/y extents on odd quarter turns."""
    b = b.copy()
    ref = np.zeros(len(b)) if ref_yaw is None else ref_yaw
    q = np.floor((b[:, 6] - ref + 45.0) / 90.0)
    b[:, 6] -= 90.0 * q
    odd = q.astype(int) % 2 == 1
    b[odd, 3:5] = b[odd][:, [4, 3]]
    return b


def rot_z(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def load_rooms(folder: Path) -> list[Scene]:
    out = []
    for f in sorted(folder.glob("ai_*.npz")):
        if f.name.endswith(".tmp.npz"):
            continue
        z = np.load(f)
        for k in sorted(k[:-4] for k in z.files if k.endswith("|obj")):
            o, c = z[f"{k}|obj"].astype(float), z[f"{k}|c2w"].astype(float)
            fwd = -c[:, 2]
            if abs(fwd[2]) > 0.95:  # looking straight up or down: no horizontal view direction
                continue
            a = np.pi / 2 - np.arctan2(fwd[1], fwd[0])
            r = rot_z(a)
            gt = np.concatenate([(o[:, :3] - c[:, 3]) @ r.T, o[:, 3:6], o[:, 6:7] + np.degrees(a)], 1)
            rc = r @ c[:, :3]
            cls = np.array([NYU_IDS.index(int(v)) for v in o[:, 7]])
            out.append(Scene(f"{f.stem}|{k}", canonical(gt), z[f"{k}|pts"] @ rc.T, z[f"{k}|bg"] @ rc.T, cls, o[:, 8:13]))
    return out


def load_pilot(path: Path) -> list[list[Scene]]:
    """Real SAM 3D outputs: one list per scene, one entry per seed."""
    z = np.load(path)
    return [
        [Scene(s, z[f"{s}|gt"], z[f"{s}|pts"], z[f"{s}|bg"], z[f"{s}|cls"], z[f"{s}|img"], canonical(z[f"{s}|pred{k}"])) for k in range(3)]
        for s in sorted({k.split("|")[0] for k in z.files})
    ]


def _heavy(rng: np.random.Generator, size: tuple, sd: float) -> np.ndarray:
    return rng.standard_t(4, size) / np.sqrt(2.0) * sd  # t(4) has sd sqrt(2)


def corrupt(s: Scene, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(pred, pts, bg)` with SAM 3D-like box errors and MoGe-like point errors, in metres."""
    n = len(s.gt)
    dist = np.linalg.norm(s.gt[:, :3], axis=1, keepdims=True)
    u = s.gt[:, :3] / dist
    size = np.linalg.norm(s.gt[:, 3:6], axis=1, keepdims=True)
    # MoGe-2 per object, measured on the pilot photos: usually within 1.5%, sometimes far off, sd 3.4%
    pt_ray = np.where(rng.random((n, 1)) < 0.2, 0.07, 0.013) * rng.normal(size=(n, 1))
    a = SHARED_WITH_POINTS
    ray = (a * np.clip(pt_ray / 0.034, -3, 3) + np.sqrt(1 - a * a) * _heavy(rng, (n, 1), 1.0)) * RAY_SD
    lateral = _heavy(rng, (n, 3), LATERAL_SD) * size
    lateral -= (lateral * u).sum(1, keepdims=True) * u
    pred = s.gt.copy()
    pred[:, :3] += ray * dist * u + lateral
    common = _heavy(rng, (n, 1), EXT_SD * 0.5)
    pred[:, 3:6] *= np.exp(np.clip(common + _heavy(rng, (n, 3), EXT_SD * 0.85), -1.0, 1.0))
    pred[:, 6] += np.clip(_heavy(rng, (n,), YAW_SD), -44, 44)
    # Each object's surface is also bent a little, and points on its outline leak onto the background (~4%) or forward (~1%)
    rel = (s.pts - np.median(s.pts, 1, keepdims=True)) / size[:, None]
    bend = rng.normal(size=(n, 1, 3)) * 0.03 * np.exp(rng.normal(size=(n, 1, 1)) * 0.6)
    leak = rng.random((n, s.pts.shape[1], 1)) < rng.gamma(1.0, 0.055, (n, 1, 1))
    far = np.where(rng.random(leak.shape) < 0.77, 1.0, -0.4) * rng.uniform(0.08, 0.7, leak.shape)
    pts = s.pts * (1 + pt_ray[:, None] + (rel * bend).sum(-1, keepdims=True) + rng.normal(size=leak.shape) * 0.004 + leak * far)
    bg = s.bg * (1 + rng.normal() * 0.02)
    # Depth curvature error common to the whole point map, then points at a slightly different scale and tilt
    g = rng.normal() * 0.06
    k = np.exp(rng.normal() * 0.09)
    tilt = np.radians(rng.normal(size=2) * 1.2)
    rx = np.array([[1, 0, 0], [0, np.cos(tilt[0]), -np.sin(tilt[0])], [0, np.sin(tilt[0]), np.cos(tilt[0])]])
    ry = np.array([[np.cos(tilt[1]), 0, np.sin(tilt[1])], [0, 1, 0], [-np.sin(tilt[1]), 0, np.cos(tilt[1])]])
    med = float(np.median(dist))
    warp = lambda p: p * k * (np.linalg.norm(p, axis=-1, keepdims=True) / med + 1e-6) ** g @ (rx @ ry).T  # noqa: E731
    return canonical(pred), warp(pts), warp(bg)


def features(pred: np.ndarray, pts: np.ndarray, bg: np.ndarray, cls: np.ndarray, img: np.ndarray) -> dict[str, np.ndarray]:
    """Put boxes and points on one scale and normalize. Uses only information available at test time."""
    pd = np.linalg.norm(np.median(pts, 1), axis=1)
    unit = float(np.median(pd))
    box_scale = float(np.median(np.linalg.norm(pred[:, :3], axis=1) / pd))  # box units per metre of the point map
    b = pred.copy()
    b[:, :6] /= box_scale * unit
    p, g = pts / unit, bg / unit
    yaw = np.radians(b[:, 6])
    d = p - b[:, None, :3]
    c, s = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
    loc = np.stack([d[..., 0] * c + d[..., 1] * s, -d[..., 0] * s + d[..., 1] * c, d[..., 2]], -1)
    size = np.linalg.norm(b[:, 3:6], axis=1)
    view = -b[:, :3] / np.linalg.norm(b[:, :3], axis=1, keepdims=True)
    vl = np.stack([view[:, 0] * c[:, 0] + view[:, 1] * s[:, 0], -view[:, 0] * s[:, 0] + view[:, 1] * c[:, 0], view[:, 2]], -1)
    obj = np.concatenate([b[:, :3], np.log(b[:, 3:6]), np.sin(yaw)[:, None], np.cos(yaw)[:, None], np.log(size)[:, None], vl, img[:, :4], np.log(img[:, 4:5]) / 4, np.full((len(b), 1), np.log(unit))], 1)
    pt = np.concatenate([loc / b[:, None, 3:6], loc / size[:, None, None]], -1)
    return {"box": b, "obj": obj, "pt": np.clip(pt, -4, 4), "bg": np.clip(g, -6, 6), "cls": cls, "unit": np.float64(box_scale * unit)}


def mirror(s: Scene) -> Scene:
    f = np.array([-1.0, 1, 1])
    gt = s.gt.copy()
    gt[:, 0] *= -1
    gt[:, 6] *= -1
    img = s.img.copy()
    img[:, [0, 2]] = 1 - s.img[:, [2, 0]]
    return Scene(s.name, canonical(gt), s.pts * f, s.bg * f, s.cls, img)
