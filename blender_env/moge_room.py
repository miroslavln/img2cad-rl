"""Layer 1 (`docs/SOTA_HYBRID_PLAN.md` §2): Metric Camera, Gravity, & Room/Facade Geometry from `MoGe-2`.

Responsibilities:
  1. Run `MoGe-2` (`microsoft/moge-2-vitl-normal` or `microsoft/moge-2-vitb-normal`, metric 3D point map + surface
     normals + intrinsics; never non-metric `MoGe-1`). Also supports `from_ground_truth_camera_and_depth(...)` for
     the Phase S1 diagnostic ablation ("swapping in ground-truth camera, masks, and depth one at a time").
  2. Infer indoor vs. outdoor strictly from image pixels & depth/mask statistics (never caption keywords).
  3. Estimate 3D gravity (`up_cam`) from floor/ceiling surface normals via RANSAC, or fallback to the cross-product
     of two non-parallel vertical wall normals when floor/ceiling is occluded.
     Weakly supported estimates set `low_confidence_gravity = True`; if they also imply a large roll, use a level camera.
  4. Handle occluded floors (`< 8%` visible floor coverage): anchor `Z = 0` at the lower of the visible floor patch and
     the lowest bottom among detected objects not touching the image border or occluded at their base. With neither,
     fall back to `1.45m` camera height and flag `low_confidence_floor = True`.
  5. Fit gravity-constrained orthogonal room planes (indoor) or 2D-mask-clipped 3D facade polygons (outdoor, never
     infinite intersecting walls).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
import os
from pathlib import Path
import subprocess
from typing import Any, Optional, Sequence

import numpy as np
from PIL import Image


@dataclass
class Layer1RoomEstimate:
    """Metric camera, gravity-aligned world transform, and parametric room / facade estimate."""

    is_outdoor: bool
    width_m: float
    depth_m: float
    height_m: float
    cam_location: tuple[float, float, float]
    cam_target: tuple[float, float, float]
    cam_to_world_4x4: np.ndarray  # OpenCV cam (+X right, +Y down, +Z forward) -> Blender world (+X right, +Y fwd, +Z up)
    intrinsics_3x3: np.ndarray  # Pixel intrinsics K for (width_px, height_px)
    width_px: int
    height_px: int
    lens_mm: float
    pitch_deg: float
    roll_deg: float
    visible_floor_fraction: float
    low_confidence_floor: bool
    floor_rgb: tuple[float, float, float]
    wall_rgb: tuple[float, float, float]
    window_side: str
    points_world: np.ndarray  # (H, W, 3) metric 3D points in gravity-aligned world frame (floor Z = 0)
    normals_world: Optional[np.ndarray]  # (H, W, 3) unit surface normals in world frame
    valid_mask: np.ndarray  # (H, W) bool
    outdoor_facades: list[dict[str, Any]] = field(default_factory=list)
    gravity_support: float = 1.0  # Share of floor/ceiling/wall normals consistent with the chosen up vector
    low_confidence_gravity: bool = False

    def summary_dict(self) -> dict[str, Any]:
        d = {
            "is_outdoor": self.is_outdoor,
            "width_m": round(self.width_m, 3),
            "depth_m": round(self.depth_m, 3),
            "height_m": round(self.height_m, 3),
            "cam_location": [round(x, 4) for x in self.cam_location],
            "cam_target": [round(x, 4) for x in self.cam_target],
            "lens_mm": round(self.lens_mm, 2),
            "pitch_deg": round(self.pitch_deg, 2),
            "roll_deg": round(self.roll_deg, 2),
            "visible_floor_fraction": round(self.visible_floor_fraction, 4),
            "low_confidence_floor": self.low_confidence_floor,
            "gravity_support": round(self.gravity_support, 3),
            "low_confidence_gravity": self.low_confidence_gravity,
            "floor_rgb": [round(c, 3) for c in self.floor_rgb],
            "wall_rgb": [round(c, 3) for c in self.wall_rgb],
            "window_side": self.window_side,
            "outdoor_facade_count": len(self.outdoor_facades),
        }
        return d


def _ensure_moge2_checkpoint(model_id: str) -> Path:
    """Download `model.pt` via authenticated `curl.exe` if needed to avoid `huggingface_hub` Xet Windows stalls."""
    safe_name = model_id.replace("/", "--")
    cache_dir = Path(os.environ.get("IMG2CAD_MOGE_CACHE", Path.home() / ".cache" / "img2cad_moge2")) / safe_name
    cache_dir.mkdir(parents=True, exist_ok=True)
    pt_path = cache_dir / "model.pt"
    if pt_path.exists() and pt_path.stat().st_size > 50_000_000:
        return pt_path

    tok_file = Path.home() / ".cache" / "huggingface" / "token"
    hdr: list[str] = []
    if os.environ.get("HF_TOKEN"):
        hdr = ["-H", f"Authorization: Bearer {os.environ['HF_TOKEN'].strip()}"]
    elif tok_file.exists():
        hdr = ["-H", f"Authorization: Bearer {tok_file.read_text(encoding='utf-8').strip()}"]

    url = f"https://huggingface.co/{model_id}/resolve/main/model.pt"
    curl_bin = "curl.exe" if os.name == "nt" else "curl"
    subprocess.run([curl_bin, "-sSL", "-C", "-", *hdr, "-o", str(pt_path), url], check=True)
    return pt_path


def _estimate_normals_from_points(points_cam: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Compute camera-facing unit surface normals from an organized `(H, W, 3)` camera-space point map."""
    dz_dx = np.zeros_like(points_cam)
    dz_dy = np.zeros_like(points_cam)
    dz_dx[:, 1:-1] = 0.5 * (points_cam[:, 2:] - points_cam[:, :-2])
    dz_dx[:, 0] = points_cam[:, 1] - points_cam[:, 0]
    dz_dx[:, -1] = points_cam[:, -1] - points_cam[:, -2]

    dz_dy[1:-1, :] = 0.5 * (points_cam[2:, :] - points_cam[:-2, :])
    dz_dy[0, :] = points_cam[1, :] - points_cam[0, :]
    dz_dy[-1, :] = points_cam[-1, :] - points_cam[-2, :]

    # In OpenCV cam coords (+X right, +Y down, +Z forward), cross(dy, dx) points toward camera (-Z)
    n = np.cross(dz_dy, dz_dx)
    norm = np.linalg.norm(n, axis=-1, keepdims=True).clip(min=1e-8)
    n = n / norm
    # Ensure normals face the camera (n · p < 0)
    dot = np.sum(n * points_cam, axis=-1, keepdims=True)
    n = np.where(dot > 0.0, -n, n)
    n[~valid_mask] = 0.0
    return n


def _infer_outdoor_from_pixels(
    rgb_arr: np.ndarray,
    points_cam: np.ndarray,
    valid_mask: np.ndarray,
) -> bool:
    """Infer indoor vs. outdoor strictly from pixels (sky/infinity regions + metric depth quantiles)."""
    h, _w = valid_mask.shape
    top_h = max(1, int(0.30 * h))
    top_band_valid = valid_mask[:top_h, :]
    invalid_sky_frac = 1.0 - float(np.mean(top_band_valid))

    top_rgb = rgb_arr[:top_h, :]
    blue_sky_mask = (top_rgb[..., 2] > 0.55) & (top_rgb[..., 2] > top_rgb[..., 0] + 0.08) & (top_rgb[..., 1] > 0.45)
    bright_overcast_sky = (np.min(top_rgb, axis=-1) > 0.82) & (~top_band_valid)
    sky_pixel_frac = float(np.mean(blue_sky_mask | bright_overcast_sky))

    z_vals = points_cam[..., 2][valid_mask]
    far_z = float(np.percentile(z_vals, 92)) if len(z_vals) > 32 else 4.5
    if invalid_sky_frac > 0.28 and sky_pixel_frac > 0.14:
        return True
    if far_z > 14.0 and sky_pixel_frac > 0.10:
        return True
    return False


def _estimate_up_vector_cam(
    points_cam: np.ndarray,
    normals_cam: np.ndarray,
    valid_mask: np.ndarray,
) -> np.ndarray:
    """Estimate unit world-up vector `up_cam` in OpenCV camera coordinates (+X right, +Y down, +Z forward).

    Default camera-level `up_cam` is approximately `(0, -1, 0)`.
    1. Primary: RANSAC consensus on upward/downward horizontal surface normals (floor/ceiling).
    2. Fallback: Cross-product `n1 x n2` of two dominant non-parallel vertical wall normal clusters.
    """
    h, w = valid_mask.shape
    default_up = np.array([0.0, -1.0, 0.0], dtype=np.float64)

    # Subsample valid normals for speed
    step = max(1, int(math.sqrt((h * w) / 4096)))
    n_sub = normals_cam[::step, ::step]
    m_sub = valid_mask[::step, ::step]
    ys_grid = np.broadcast_to(np.linspace(0.0, 1.0, n_sub.shape[0])[:, None], m_sub.shape)

    n_valid = n_sub[m_sub]
    y_valid = ys_grid[m_sub]
    if len(n_valid) < 32:
        return default_up

    # Floor candidates: lower 65% of image with normal pointing roughly upward (ny < -0.55)
    # Ceiling candidates: upper 40% of image with normal pointing roughly downward (ny > 0.55)
    floor_n = n_valid[(y_valid > 0.35) & (n_valid[:, 1] < -0.55)]
    ceil_n = -n_valid[(y_valid < 0.40) & (n_valid[:, 1] > 0.55)]
    horiz_n = np.vstack([floor_n, ceil_n]) if (len(floor_n) + len(ceil_n)) > 0 else np.zeros((0, 3))

    rng = np.random.default_rng(0)
    if len(horiz_n) >= 40:
        cand_idx = rng.choice(len(horiz_n), size=min(64, len(horiz_n)), replace=False)
        cands = horiz_n[cand_idx]
        dots = cands @ horiz_n.T  # (K, M)
        inliers = dots > math.cos(math.radians(10.0))
        best_i = int(np.argmax(np.sum(inliers, axis=1)))
        if int(np.sum(inliers[best_i])) >= 25:
            up = np.mean(horiz_n[inliers[best_i]], axis=0)
            up /= max(float(np.linalg.norm(up)), 1e-8)
            if up[1] > 0:
                up = -up
            return up

    # Fallback: two non-parallel vertical wall normal clusters (`|ny| < 0.45`)
    wall_n = n_valid[np.abs(n_valid[:, 1]) < 0.45]
    if len(wall_n) >= 60:
        cand_idx = rng.choice(len(wall_n), size=min(64, len(wall_n)), replace=False)
        cands = wall_n[cand_idx]
        dots = np.abs(cands @ wall_n.T)
        inliers1 = dots > math.cos(math.radians(10.0))
        i1 = int(np.argmax(np.sum(inliers1, axis=1)))
        n1 = np.mean(wall_n[inliers1[i1]] * np.sign((wall_n[inliers1[i1]] @ cands[i1])[:, None] + 1e-9), axis=0)
        n1 /= max(float(np.linalg.norm(n1)), 1e-8)

        rem = wall_n[~inliers1[i1]]
        if len(rem) >= 30:
            cands2 = rem[rng.choice(len(rem), size=min(48, len(rem)), replace=False)]
            # Must be non-parallel to n1 (`|c · n1| < 0.75`)
            cands2 = cands2[np.abs(cands2 @ n1) < 0.75]
            if len(cands2) > 0:
                dots2 = np.abs(cands2 @ rem.T)
                inliers2 = dots2 > math.cos(math.radians(10.0))
                i2 = int(np.argmax(np.sum(inliers2, axis=1)))
                if int(np.sum(inliers2[i2])) >= 20:
                    n2 = np.mean(rem[inliers2[i2]] * np.sign((rem[inliers2[i2]] @ cands2[i2])[:, None] + 1e-9), axis=0)
                    n2 /= max(float(np.linalg.norm(n2)), 1e-8)
                    up = np.cross(n1, n2)
                    if np.linalg.norm(up) > 0.25:
                        up /= float(np.linalg.norm(up))
                        if up[1] > 0:
                            up = -up
                        return up

    return default_up


# In the S1 pilot, 9 correct scenes had support >= 0.74 and the one failure (34 deg error) had 0.41.
MIN_GRAVITY_SUPPORT = 0.60
MAX_UNSUPPORTED_ROLL_DEG = 20.0


def _gravity_support(up_cam: np.ndarray, normals_cam: np.ndarray, valid_mask: np.ndarray) -> float:
    """Share of candidate floor/ceiling/wall normals that agree with `up_cam` (parallel, or perpendicular for walls)."""
    h, w = valid_mask.shape
    step = max(1, int(math.sqrt((h * w) / 4096)))
    m_sub = valid_mask[::step, ::step]
    y = np.broadcast_to(np.linspace(0.0, 1.0, m_sub.shape[0])[:, None], m_sub.shape)[m_sub]
    n = normals_cam[::step, ::step][m_sub]
    horiz = np.vstack([n[(y > 0.35) & (n[:, 1] < -0.55)], -n[(y < 0.40) & (n[:, 1] > 0.55)]])
    walls = n[np.abs(n[:, 1]) < 0.45]
    total = len(horiz) + len(walls)
    if total < 32:
        return 0.0
    agree = np.sum(horiz @ up_cam > math.cos(math.radians(10.0))) + np.sum(
        np.abs(walls @ up_cam) < math.sin(math.radians(6.0))
    )
    return float(agree) / float(total)


def _estimate_gravity(
    points_cam: np.ndarray,
    normals_cam: np.ndarray,
    valid_mask: np.ndarray,
) -> tuple[np.ndarray, float, bool]:
    """Return `(up_cam, support, low_confidence)`.

    Stairs or sloped ceilings can win the normal vote and tilt the whole scene. Photos are rarely rolled far, so a
    large roll with weak support is replaced by the best-supported camera-level (zero-roll) up vector.
    """
    up = _estimate_up_vector_cam(points_cam, normals_cam, valid_mask)
    support = _gravity_support(up, normals_cam, valid_mask)
    low_confidence = support < MIN_GRAVITY_SUPPORT
    _, _, roll_deg = _build_cam_to_world_rotation(up)
    if low_confidence and abs(roll_deg) > MAX_UNSUPPORTED_ROLL_DEG:
        pitches = np.radians(np.arange(-45.0, 45.5, 1.0))
        level = [np.array([0.0, -math.cos(p), math.sin(p)], dtype=np.float64) for p in pitches]
        scores = [_gravity_support(u, normals_cam, valid_mask) for u in level]
        best = int(np.argmax(scores))
        up, support = level[best], scores[best]
    return up, support, low_confidence


def _build_cam_to_world_rotation(up_cam: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Build `R_c2w (3, 3)` mapping OpenCV camera coords (`+X right, +Y down, +Z fwd`) to Blender world
    (`+X right, +Y fwd, +Z up`) such that `R_c2w @ up_cam == [0, 0, 1]` and camera horizontal look aligns with `+Y_world`.
    """
    z_w_in_cam = np.asarray(up_cam, dtype=np.float64)
    z_w_in_cam /= max(float(np.linalg.norm(z_w_in_cam)), 1e-8)

    # Project camera optical axis (0, 0, 1) onto horizontal plane perpendicular to up_cam -> +Y_world
    look_cam = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    y_w_in_cam = look_cam - float(np.dot(look_cam, z_w_in_cam)) * z_w_in_cam
    if np.linalg.norm(y_w_in_cam) < 1e-5:
        y_w_in_cam = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    y_w_in_cam /= float(np.linalg.norm(y_w_in_cam))

    # Right-handed world basis: X_world = Y_world x Z_world
    x_w_in_cam = np.cross(y_w_in_cam, z_w_in_cam)
    x_w_in_cam /= max(float(np.linalg.norm(x_w_in_cam)), 1e-8)

    # Rows of R_c2w are the world axes expressed in camera coordinates
    r_c2w = np.stack([x_w_in_cam, y_w_in_cam, z_w_in_cam], axis=0)

    # Camera pitch (downward tilt < 0) and roll in degrees
    fwd_world = r_c2w @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right_world = r_c2w @ np.array([1.0, 0.0, 0.0], dtype=np.float64)
    pitch_deg = math.degrees(math.asin(float(np.clip(fwd_world[2], -1.0, 1.0))))
    roll_deg = math.degrees(math.asin(float(np.clip(right_world[2], -1.0, 1.0))))
    return r_c2w, pitch_deg, roll_deg


def build_room_from_point_map(
    image: Image.Image,
    points_cam: np.ndarray,
    intrinsics_3x3: np.ndarray,
    normals_cam: Optional[np.ndarray] = None,
    valid_mask: Optional[np.ndarray] = None,
    object_masks: Optional[Sequence[np.ndarray]] = None,
) -> Layer1RoomEstimate:
    """Core Layer-1 geometric solver from `(points_cam, intrinsics_3x3, normals_cam, object_masks)`."""
    rgb = image.convert("RGB")
    w, h = rgb.size
    rgb_arr = np.asarray(rgb, dtype=np.float32) / 255.0

    pts_c = np.asarray(points_cam, dtype=np.float64)
    if valid_mask is None:
        vmask = np.all(np.isfinite(pts_c), axis=-1) & (pts_c[..., 2] > 0.1) & (pts_c[..., 2] < 60.0)
    else:
        vmask = np.asarray(valid_mask, dtype=bool) & np.all(np.isfinite(pts_c), axis=-1) & (pts_c[..., 2] > 0.1)

    norms_c = (
        np.asarray(normals_cam, dtype=np.float64)
        if normals_cam is not None
        else _estimate_normals_from_points(pts_c, vmask)
    )

    is_outdoor = _infer_outdoor_from_pixels(rgb_arr, pts_c, vmask)
    up_cam, gravity_support, low_conf_gravity = _estimate_gravity(pts_c, norms_c, vmask)
    r_c2w, pitch_deg, roll_deg = _build_cam_to_world_rotation(up_cam)

    # Rotate points & normals into gravity-aligned camera-centered world coordinates (camera currently at (0,0,0))
    pts_rot = np.einsum("ij,hwj->hwi", r_c2w, np.where(vmask[..., None], pts_c, 0.0))
    norms_w = np.einsum("ij,hwj->hwi", r_c2w, np.where(vmask[..., None], norms_c, 0.0))

    # Exclude foreground object pixels when fitting structural floor/wall planes if masks are provided
    fg_union = np.zeros((h, w), dtype=bool)
    if object_masks:
        for om in object_masks:
            m_bool = np.asarray(om, dtype=bool)
            if m_bool.shape == (h, w):
                fg_union |= m_bool

    yy = np.broadcast_to(np.linspace(0.0, 1.0, h)[:, None], (h, w))
    floor_cand_mask = vmask & (~fg_union) & (norms_w[..., 2] > 0.78) & (yy > 0.35)
    z_floor_cands = pts_rot[..., 2][floor_cand_mask]

    floor_z_in_rot: Optional[float] = None
    inlier_floor_mask = np.zeros((h, w), dtype=bool)
    if len(z_floor_cands) >= 50:
        # 1D histogram / RANSAC mode along gravity Z for floor plane z = const
        q_lo, q_hi = float(np.percentile(z_floor_cands, 2)), float(np.percentile(z_floor_cands, 60))
        grid_z = np.linspace(q_lo, q_hi, 80)
        counts = [int(np.sum(np.abs(z_floor_cands - gz) <= 0.05)) for gz in grid_z]
        best_gz = float(grid_z[int(np.argmax(counts))])
        inlier_floor_mask = vmask & (norms_w[..., 2] > 0.72) & (np.abs(pts_rot[..., 2] - best_gz) <= 0.06)
        floor_z_in_rot = float(np.median(pts_rot[..., 2][inlier_floor_mask]))

    vis_floor_frac = float(np.mean(inlier_floor_mask))
    low_conf_floor = False

    # Plan §2: when visible floor covers < 8% of the image, use lowest unoccluded, non-border-clipped object bottom!
    if vis_floor_frac < 0.08 or floor_z_in_rot is None:
        obj_bottoms: list[float] = []
        if object_masks:
            border_pad = 6
            depth_z = pts_c[..., 2]
            for idx, om in enumerate(object_masks):
                mb = np.asarray(om, dtype=bool) & vmask
                if mb.shape != (h, w) or int(np.sum(mb)) < 32:
                    continue
                ys_m, xs_m = np.where(mb)
                # Reject objects cut off by image border
                if (
                    ys_m.max() >= h - border_pad
                    or xs_m.min() <= border_pad
                    or xs_m.max() >= w - border_pad
                ):
                    continue
                # Check if another nearer object mask immediately borders the bottom edge
                y_bot = int(ys_m.max())
                bot_band = mb & (ys_m_grid := (np.arange(h)[:, None] >= max(0, y_bot - 6)))
                obj_med_d = float(np.median(depth_z[mb]))
                below_row = min(h - 1, y_bot + 3)
                bot_xs = xs_m[ys_m >= y_bot - 3]
                occluded_at_base = False
                if len(bot_xs) > 0:
                    for j_other, om_other in enumerate(object_masks):
                        if j_other == idx:
                            continue
                        mo = np.asarray(om_other, dtype=bool)
                        if mo.shape == (h, w) and np.any(mo[below_row, bot_xs]):
                            other_d = float(np.median(depth_z[mo & vmask])) if np.any(mo & vmask) else 1e9
                            if other_d < obj_med_d - 0.08:
                                occluded_at_base = True
                                break
                if not occluded_at_base and np.any(bot_band):
                    obj_bottoms.append(float(np.percentile(pts_rot[..., 2][bot_band], 10)))

        # Objects may lower the floor estimate but never raise it: the only unclipped objects are often wall cabinets
        # or lamps, and even a small visible floor patch is better evidence than those.
        if floor_z_in_rot is not None:
            floor_z_in_rot = min([floor_z_in_rot, *obj_bottoms])
        elif obj_bottoms:
            floor_z_in_rot = min(obj_bottoms)
            # No floor plane at all: if much of the scene lies below the lowest object, that object is not on the floor
            z_all = pts_rot[..., 2][vmask]
            if float(np.mean(z_all < floor_z_in_rot - 0.15)) > 0.10:
                floor_z_in_rot = float(np.percentile(z_all, 2))
                low_conf_floor = True
        else:
            floor_z_in_rot = -1.45
            low_conf_floor = True

    # Floor height is measured along the gravity axis, so it is no more reliable than gravity
    low_conf_floor = low_conf_floor or low_conf_gravity

    cam_height_m = max(0.35, min(4.5, -float(floor_z_in_rot)))

    # Center room horizontally around median background XY so room fits `scene_lib.add_room` world coordinates
    bg_valid = vmask & (~fg_union)
    ref_pts = pts_rot[bg_valid] if int(np.sum(bg_valid)) >= 128 else pts_rot[vmask]
    if len(ref_pts) >= 32:
        min_x, max_x = float(np.percentile(ref_pts[:, 0], 4)), float(np.percentile(ref_pts[:, 0], 96))
        min_y, max_y = float(np.percentile(ref_pts[:, 1], 4)), float(np.percentile(ref_pts[:, 1], 96))
        max_z_rel = float(np.percentile(ref_pts[:, 2] - floor_z_in_rot, 96))
    else:
        min_x, max_x, min_y, max_y, max_z_rel = -2.8, 2.8, 1.2, 5.4, 2.9

    center_x = 0.5 * (min_x + max_x)
    room_width = float(np.clip((max_x - min_x) * 1.06, 3.8, 12.0))
    room_depth = float(np.clip(max_y * 1.08, 3.8, 12.0))
    room_height = float(np.clip(max(2.6, max_z_rel), 2.6, 4.5))
    # Align `scene_lib.add_room`'s back wall (`back_y = 0.42 * depth`) with estimated far Y plane `max_y`
    back_y_scene = 0.42 * room_depth
    shift_x = -center_x
    shift_y = back_y_scene - max_y
    shift_z = cam_height_m

    cam_loc = (float(shift_x), float(shift_y), float(shift_z))
    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, :3] = r_c2w
    c2w[:3, 3] = np.array(cam_loc, dtype=np.float64)

    pts_world = pts_rot + np.array([shift_x, shift_y, shift_z], dtype=np.float64)[None, None, :]
    pts_world[~vmask] = np.nan

    look_pt = c2w[:3, 3] + 3.0 * (r_c2w @ np.array([0.0, 0.0, 1.0], dtype=np.float64))
    cam_target = (float(look_pt[0]), float(look_pt[1]), float(look_pt[2]))

    fx_px = float(intrinsics_3x3[0, 0])
    # Blender horizontal sensor width defaults to 36.0mm
    lens_mm = float(np.clip(36.0 * fx_px / max(float(w), 1.0), 16.0, 95.0))

    # Extract outdoor 2D-mask-clipped facade segments (never infinite planes!)
    outdoor_facades: list[dict[str, Any]] = []
    if is_outdoor:
        vert_mask = vmask & (~fg_union) & (np.abs(norms_w[..., 2]) < 0.32) & (pts_world[..., 2] > 0.25)
        if int(np.sum(vert_mask)) >= 120:
            v_pts = pts_world[vert_mask]
            outdoor_facades.append(
                {
                    "min_x": round(float(np.percentile(v_pts[:, 0], 5)), 3),
                    "max_x": round(float(np.percentile(v_pts[:, 0], 95)), 3),
                    "median_y": round(float(np.median(v_pts[:, 1])), 3),
                    "height_m": round(float(np.clip(np.percentile(v_pts[:, 2], 95), 0.8, 4.5)), 3),
                }
            )

    # Sample floor & wall albedo colors from verified plane pixels
    floor_px = rgb_arr[inlier_floor_mask] if int(np.sum(inlier_floor_mask)) >= 32 else rgb_arr[int(h * 0.78) :, :]
    wall_mask = vmask & (~fg_union) & (np.abs(norms_w[..., 2]) < 0.35)
    wall_px = rgb_arr[wall_mask] if int(np.sum(wall_mask)) >= 32 else rgb_arr[: int(h * 0.40), :]
    floor_rgb = tuple(float(np.clip(c, 0.06, 0.92)) for c in np.median(floor_px.reshape(-1, 3), axis=0))
    wall_rgb = tuple(float(np.clip(c, 0.08, 0.95)) for c in np.median(wall_px.reshape(-1, 3), axis=0))

    lum = 0.2126 * rgb_arr[..., 0] + 0.7152 * rgb_arr[..., 1] + 0.0722 * rgb_arr[..., 2]
    left_l = float(np.mean(lum[: int(0.75 * h), : max(1, int(0.16 * w))]))
    right_l = float(np.mean(lum[: int(0.75 * h), int(0.84 * w) :]))
    window_side = "none" if is_outdoor else ("left" if left_l > right_l + 0.06 else "right")

    return Layer1RoomEstimate(
        is_outdoor=is_outdoor,
        width_m=room_width,
        depth_m=room_depth,
        height_m=room_height,
        cam_location=cam_loc,
        cam_target=cam_target,
        cam_to_world_4x4=c2w,
        intrinsics_3x3=np.asarray(intrinsics_3x3, dtype=np.float64),
        width_px=w,
        height_px=h,
        lens_mm=lens_mm,
        pitch_deg=pitch_deg,
        roll_deg=roll_deg,
        visible_floor_fraction=vis_floor_frac,
        low_confidence_floor=low_conf_floor,
        floor_rgb=floor_rgb,  # type: ignore[arg-type]
        wall_rgb=wall_rgb,  # type: ignore[arg-type]
        window_side=window_side,
        points_world=pts_world,
        normals_world=norms_w,
        valid_mask=vmask,
        outdoor_facades=outdoor_facades,
        gravity_support=gravity_support,
        low_confidence_gravity=low_conf_gravity,
    )


class MoGe2RoomEstimator:
    """Production `MoGe-2` (`microsoft/moge-2-vitl-normal` / `vitb-normal`) Layer-1 room & camera estimator."""

    def __init__(
        self,
        model_id: str = "microsoft/moge-2-vitb-normal",
        device: Optional[str] = None,
    ) -> None:
        self.model_id = model_id
        self.device = device
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is not None:
            return self._model
        import torch
        from moge.model.v2 import MoGeModel

        dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        ckpt_path = _ensure_moge2_checkpoint(self.model_id)
        mdl = MoGeModel.from_pretrained(str(ckpt_path)).to(dev).eval()
        self._model = mdl
        self.device = dev
        return mdl

    def offload(self) -> None:
        if self._model is not None:
            import gc
            import torch

            self._model = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def estimate(
        self,
        image: Image.Image,
        object_masks: Optional[Sequence[np.ndarray]] = None,
    ) -> Layer1RoomEstimate:
        import torch

        mdl = self._load()
        rgb = image.convert("RGB")
        w, h = rgb.size
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
        inp = torch.from_numpy(arr).permute(2, 0, 1).to(self.device)
        with torch.inference_mode():
            out = mdl.infer(inp)

        pts_c = out["points"].detach().float().cpu().numpy()  # (H, W, 3) metric meters in OpenCV camera space
        vmask = out["mask"].detach().bool().cpu().numpy()  # (H, W)
        norms_c = out["normal"].detach().float().cpu().numpy() if "normal" in out and out["normal"] is not None else None
        k_norm = out["intrinsics"].detach().float().cpu().numpy()  # normalized [0, 1] intrinsics
        k_px = np.array(
            [
                [k_norm[0, 0] * w, 0.0, k_norm[0, 2] * w],
                [0.0, k_norm[1, 1] * h, k_norm[1, 2] * h],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        return build_room_from_point_map(
            image=rgb,
            points_cam=pts_c,
            intrinsics_3x3=k_px,
            normals_cam=norms_c,
            valid_mask=vmask,
            object_masks=object_masks,
        )
