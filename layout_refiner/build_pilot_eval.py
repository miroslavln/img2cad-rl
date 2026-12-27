"""Pack SAM 3D Objects' real S1.1 pilot outputs with local `MoGe-2` points into one file for testing the layout refiner."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

PILOT = Path("outputs/s1_hypersim_pilot")
NAMES = "cabinet bed chair sofa table bookshelf counter desk shelf dresser refrigerator television nightstand lamp bathtub".split()


def camera_rotation(room: dict) -> np.ndarray:
    """OpenCV camera -> predicted-world rotation used by the pilot run, rebuilt from its saved view direction and roll."""
    f = np.subtract(room["cam_target"], room["cam_location"])
    f /= np.linalg.norm(f)
    right = np.cross(f, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(f, right)
    a = -np.radians(room["roll_deg"])
    return np.stack([right * np.cos(a) + down * np.sin(a), down * np.cos(a) - right * np.sin(a), f], 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--meta", type=Path, required=True, help="Extracted s1_progress_meta archive")
    ap.add_argument("--moge", type=Path, required=True, help="Folder of local MoGe-2 <scene_id>.npz files")
    ap.add_argument("--out", type=Path, default=Path("outputs/layout_refiner/pilot_eval.npz"))
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    out: dict[str, np.ndarray] = {}
    for s in json.loads((PILOT / "pilot_manifest.json").read_text())["scenes"]:
        sid, w, h = s["scene_id"], s["width_px"], s["height_px"]
        room = json.loads((a.meta / "moge_cache" / f"{sid}.json").read_text())
        r, z = camera_rotation(room), np.load(a.moge / f"{sid}.npz")
        pc, ok = z["points"].astype(float), z["mask"].astype(bool)
        assert pc.shape[:2] == (h, w), pc.shape
        masks = [np.asarray(Image.open(PILOT / g["mask_rel"]).convert("L")) > 127 for g in s["gt_boxes"]]

        def sample(m: np.ndarray, n: int) -> np.ndarray:
            idx = np.flatnonzero(m & ok & np.isfinite(pc).all(-1))
            return pc.reshape(-1, 3)[rng.choice(idx, n, replace=len(idx) < n)] @ r.T

        box = lambda o: [*o["center"], *o["extents"], o["yaw_deg"]]  # noqa: E731
        x0y0x1y1 = [np.array(g["bbox_2d_px"]) / [w, h, w, h] for g in s["gt_boxes"]]
        out[f"{sid}|gt"] = np.array([box(g) for g in s["gt_boxes"]])
        out[f"{sid}|c2w"] = np.array(s["cam_to_world_opengl_4x4"])
        out[f"{sid}|cls"] = np.array([NAMES.index(g["label"]) for g in s["gt_boxes"]])
        out[f"{sid}|img"] = np.array([[*b, m.mean()] for b, m in zip(x0y0x1y1, masks)])
        out[f"{sid}|pts"] = np.array([sample(m, 256) for m in masks])
        out[f"{sid}|bg"] = sample(~np.any(masks, 0), 512)
        for k in range(3):
            p = json.loads((a.meta / f"predictions/C0_sam3d_raw/seed_{k}/{sid}.json").read_text())["objects"]
            b = np.array([box(o) for o in p])
            b[:, :3] -= room["cam_location"]  # camera at the origin, as for the points
            out[f"{sid}|pred{k}"] = b
    np.savez_compressed(a.out, **out)
    print(f"Saved {a.out}")


if __name__ == "__main__":
    main()
