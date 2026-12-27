"""Layer 3 (`docs/SOTA_HYBRID_PLAN.md` §2 & §4 S1): Visible-Surface 5-DoF / 7-DoF Pose Solver & `C1` Cleanup.

Implements both open Layer-3 candidates for the Phase S1 geometry bake-off:
  1. `cleanup_contact_and_extents` (**System C1** on top of raw `SAM 3D Objects` **C0**):
     - Floor/parent tabletop gravity contact snapping (`z_base = 0` or supporting `z_top`),
     - Mild observed-depth extent outlier clamping (when `MoGe-2` mask points are supplied), and
     - Whole-scene lift out of the floor, preserving relative layout. Horizontal box separation is opt-in only.
  2. `solve_scene_poses` (**System D**: `5-DoF` vs. `7-DoF` continuous visible-surface pose solver):
     - **Yaw first:** Scores 12 angular candidates (`0°..330°`) + optional `Orient Anything` prior against
       visible-surface depth + 2D mask silhouette IoU, then refines the top-3 yaw candidates.
     - **Visible-surface matching only:** Fits partial `MoGe-2` object points strictly to the camera-visible
       subset of mesh surface points (never the occluded back surface, preventing forward depth/scale bias).
     - **5-DoF (`x, y, z_base, yaw, s`) vs. 7-DoF (`x, y, z_base, yaw, sx, sy, sz`) ablation:**
         * Keeps `yaw` locked within `±20°` of each candidate so `sx/sy` swap cannot disguise a `90°` yaw error.
         * Limits per-axis stretch in 7-DoF to `±35%` around `s_iso` with a log-ratio anisotropy prior.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import math
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree
import trimesh

from benchmarks.eval_recon import OrientedBox3D


@dataclass
class SolvedObjectPose:
    name: str
    label: str
    glb_path: Optional[str]
    center_xyz: tuple[float, float, float]
    z_base: float
    extents_xyz: tuple[float, float, float]
    scale_xyz: tuple[float, float, float]
    yaw_deg: float
    loss: float
    dof: int
    raw_center_xyz: Optional[tuple[float, float, float]] = None  # Solver output before scene cleanup

    def to_oriented_box(self, symmetry: str = "4way", front_axis_verified: bool = True) -> OrientedBox3D:
        return OrientedBox3D(
            center=self.center_xyz,
            extents=self.extents_xyz,
            yaw_deg=self.yaw_deg,
            label=self.label,
            symmetry=symmetry,
            front_axis_verified=front_axis_verified,
        )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["center_xyz"] = [round(x, 4) for x in self.center_xyz]
        d["extents_xyz"] = [round(x, 4) for x in self.extents_xyz]
        d["scale_xyz"] = [round(x, 4) for x in self.scale_xyz]
        d["z_base"] = round(self.z_base, 4)
        d["yaw_deg"] = round(self.yaw_deg, 2)
        d["loss"] = round(self.loss, 5)
        return d


def load_canonical_mesh_samples(
    mesh_or_path: str | Path | trimesh.Trimesh | trimesh.Scene,
    n_samples: int = 1200,
    gltf_yup_to_blender_zup: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load a mesh in canonical grounded coordinates (`XY` centered at `(0,0)`, `z_min = 0`, unit height `1.0`).

    Returns `(pts_local (N, 3), normals_local (N, 3), raw_unit_extents (3,))`.
    Note: glTF files store `+Y` up and `-Z` forward; Blender's glTF importer maps `(x, y, z)_gltf -> (x, -z, y)_blender`.
    """
    if isinstance(mesh_or_path, (str, Path)):
        loaded = trimesh.load(str(mesh_or_path), force="scene")
    else:
        loaded = mesh_or_path

    if isinstance(loaded, trimesh.Scene):
        mesh = loaded.to_geometry() if hasattr(loaded, "to_geometry") else loaded.dump(concatenate=True)
    else:
        mesh = loaded.copy()

    if isinstance(mesh_or_path, (str, Path)) and gltf_yup_to_blender_zup:
        # Match Blender's `bpy.ops.import_scene.gltf` axis conversion (+90° around X: y_new = -z_old, z_new = y_old)
        rot_x90 = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, -1.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        mesh.apply_transform(rot_x90)

    verts = np.asarray(mesh.vertices, dtype=np.float64)
    vmin = verts.min(axis=0)
    vmax = verts.max(axis=0)
    cur_h = max(float(vmax[2] - vmin[2]), 1e-4)
    cx = 0.5 * float(vmin[0] + vmax[0])
    cy = 0.5 * float(vmin[1] + vmax[1])
    mz = float(vmin[2])

    mesh.apply_translation([-cx, -cy, -mz])
    mesh.apply_scale(1.0 / cur_h)

    pts, face_idx = trimesh.sample.sample_surface(mesh, n_samples, seed=42)
    pts_arr = np.asarray(pts, dtype=np.float64)
    norms_arr = np.asarray(mesh.face_normals[face_idx], dtype=np.float64)
    bmin = pts_arr.min(axis=0)
    bmax = pts_arr.max(axis=0)
    unit_extents = np.maximum(bmax - bmin, 1e-3)
    return pts_arr, norms_arr, unit_extents


def _transform_mesh_points(
    pts_local: np.ndarray,
    normals_local: np.ndarray,
    x: float,
    y: float,
    z_base: float,
    yaw_deg: float,
    sx: float,
    sy: float,
    sz: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Scale in local object frame (`z in [0, 1]`), rotate by `yaw_deg` around `+Z`, and translate to `(x, y, z_base)`."""
    scaled = pts_local * np.array([sx, sy, sz], dtype=np.float64)[None, :]
    # Inverse-transpose scale for normals
    n_scaled = normals_local / np.array([max(sx, 1e-4), max(sy, 1e-4), max(sz, 1e-4)], dtype=np.float64)[None, :]
    n_scaled /= np.linalg.norm(n_scaled, axis=1, keepdims=True).clip(min=1e-8)

    rad = math.radians(yaw_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    rot2 = np.array([[ca, -sa], [sa, ca]], dtype=np.float64)

    xy_w = scaled[:, :2] @ rot2.T + np.array([x, y], dtype=np.float64)[None, :]
    z_w = scaled[:, 2:3] + z_base
    pts_w = np.hstack([xy_w, z_w])

    n_xy = n_scaled[:, :2] @ rot2.T
    norms_w = np.hstack([n_xy, n_scaled[:, 2:3]])
    return pts_w, norms_w


def _select_camera_visible_points(
    pts_world: np.ndarray,
    normals_world: np.ndarray,
    cam_pos: np.ndarray,
) -> np.ndarray:
    """Filter canonical mesh samples to the camera-facing visible surface (`normal · view_ray <= 0.15` + front depth)."""
    to_pt = pts_world - cam_pos[None, :]
    dists = np.linalg.norm(to_pt, axis=1).clip(min=1e-6)
    rays = to_pt / dists[:, None]
    front_facing = np.sum(normals_world * rays, axis=1) <= 0.18
    if int(np.sum(front_facing)) < 32:
        # Fallback: closest 55% points to camera
        q = float(np.quantile(dists, 0.55))
        return pts_world[dists <= q]
    pts_ff = pts_world[front_facing]
    d_ff = dists[front_facing]
    # Trim back-most 15% self-occluded interior faces
    q85 = float(np.quantile(d_ff, 0.85))
    keep = d_ff <= q85
    return pts_ff[keep] if int(np.sum(keep)) >= 24 else pts_ff


def _project_world_to_pixels(
    pts_world: np.ndarray,
    w2c_4x4: np.ndarray,
    k_3x3: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project world 3D points into OpenCV pixel `(u, v)` and camera depth `z_cam`."""
    pts_h = np.hstack([pts_world, np.ones((len(pts_world), 1), dtype=np.float64)])
    pts_c = (pts_h @ w2c_4x4.T)[:, :3]
    zc = np.maximum(pts_c[:, 2], 0.05)
    u = k_3x3[0, 0] * (pts_c[:, 0] / zc) + k_3x3[0, 2]
    v = k_3x3[1, 1] * (pts_c[:, 1] / zc) + k_3x3[1, 2]
    return u, v, pts_c[:, 2]


def _bbox_iou_2d(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 1e-6 else 0.0


def solve_single_object_pose(
    name: str,
    label: str,
    mesh_or_path: str | Path | trimesh.Trimesh | trimesh.Scene,
    mask_2d: np.ndarray,
    points_world_map: np.ndarray,
    valid_point_mask: np.ndarray,
    cam_to_world_4x4: np.ndarray,
    intrinsics_3x3: np.ndarray,
    dof: int = 5,
    orient_anything_yaw_deg: Optional[float] = None,
    support_z_base: float = 0.0,
    max_aniso_stretch: float = 0.35,
    yaw_lock_deg: float = 20.0,
) -> SolvedObjectPose:
    """Fit 5-DoF (`x, y, z, yaw, s`) or 7-DoF (`x, y, z, yaw, sx, sy, sz`) pose to visible `MoGe-2` points + 2D mask."""
    if dof not in (5, 7):
        raise ValueError(f"dof must be 5 or 7, got {dof}")

    pts_local, norms_local, unit_ext = load_canonical_mesh_samples(mesh_or_path, n_samples=900)
    glb_str = str(mesh_or_path) if isinstance(mesh_or_path, (str, Path)) else None

    h, w = mask_2d.shape
    mb = np.asarray(mask_2d, dtype=bool)
    ys_m, xs_m = np.where(mb)
    if len(xs_m) < 16:
        raise ValueError(f"Mask for {name} has <16 pixels.")
    gt_bbox_2d = (float(xs_m.min()), float(ys_m.min()), float(xs_m.max()), float(ys_m.max()))

    obs_valid = mb & np.asarray(valid_point_mask, dtype=bool) & np.all(np.isfinite(points_world_map), axis=-1)
    obs_pts = points_world_map[obs_valid]
    if len(obs_pts) < 16:
        raise ValueError(f"Insufficient valid MoGe-2 3D points inside mask for {name} ({len(obs_pts)} pts).")

    # Trim depth outliers (erode boundary bleed onto far walls)
    cam_pos = np.asarray(cam_to_world_4x4[:3, 3], dtype=np.float64)
    d_obs = np.linalg.norm(obs_pts - cam_pos[None, :], axis=1)
    q10, q85 = float(np.quantile(d_obs, 0.08)), float(np.quantile(d_obs, 0.84))
    inlier_obs = obs_pts[(d_obs >= q10 - 0.05) & (d_obs <= q85 + 0.05)]
    if len(inlier_obs) > 600:
        rng = np.random.default_rng(7)
        inlier_obs = inlier_obs[rng.choice(len(inlier_obs), size=600, replace=False)]

    w2c = np.linalg.inv(np.asarray(cam_to_world_4x4, dtype=np.float64))
    k_mat = np.asarray(intrinsics_3x3, dtype=np.float64)

    # Initial metric estimates from observed front-surface 3D points
    z_top_est = float(np.percentile(inlier_obs[:, 2], 97))
    # Check if object is elevated well above floor (e.g. tabletop prop or wall-mounted)
    z_bot_obs = float(np.percentile(inlier_obs[:, 2], 5))
    touches_bottom_border = int(ys_m.max()) >= h - 5
    z0_init = support_z_base if (abs(z_bot_obs - support_z_base) < 0.35 or touches_bottom_border) else max(support_z_base, z_bot_obs)
    h_init = float(np.clip(z_top_est - z0_init, 0.20, 3.20))

    # Push initial center slightly away from camera along view ray by ~0.35 * object radius (since obs_pts are front surface!)
    med_xy = np.median(inlier_obs[:, :2], axis=0)
    ray_xy = med_xy - cam_pos[:2]
    ray_len = max(float(np.linalg.norm(ray_xy)), 1e-6)
    xy_init = med_xy + (ray_xy / ray_len) * (0.28 * h_init * float(np.mean(unit_ext[:2])))

    obs_tree = cKDTree(inlier_obs)

    def _loss_for_pose(x: float, y: float, zb: float, yaw: float, sx: float, sy: float, sz: float) -> float:
        pts_w, norms_w = _transform_mesh_points(pts_local, norms_local, x, y, zb, yaw, sx, sy, sz)
        vis_w = _select_camera_visible_points(pts_w, norms_w, cam_pos)

        # 1. Bidirectional visible-surface Huber/Chamfer loss (inlier_obs <-> vis_w)
        vis_tree = cKDTree(vis_w)
        d_o2v, _ = vis_tree.query(inlier_obs, k=1)
        d_v2o, _ = obs_tree.query(vis_w, k=1)
        # Robust truncated L1 so unoccluded/partially occluded parts don't blow up
        l_3d = 0.60 * float(np.mean(np.minimum(d_o2v, 0.45))) + 0.40 * float(np.mean(np.minimum(d_v2o, 0.45)))

        # 2. 2D silhouette bounding-box + mask coverage loss
        u, v, zc = _project_world_to_pixels(vis_w, w2c, k_mat)
        in_front = zc > 0.08
        if not np.any(in_front):
            return 10.0 + l_3d
        uf, vf = u[in_front], v[in_front]
        pred_bb = (
            float(np.percentile(uf, 2)),
            float(np.percentile(vf, 2)),
            float(np.percentile(uf, 98)),
            float(np.percentile(vf, 98)),
        )
        l_bb = 1.0 - _bbox_iou_2d(pred_bb, gt_bbox_2d)

        ui = np.clip(np.round(uf).astype(np.int64), 0, w - 1)
        vi = np.clip(np.round(vf).astype(np.int64), 0, h - 1)
        inside_frac = float(np.mean(mb[vi, ui]))
        l_sil = 0.65 * l_bb + 0.35 * (1.0 - inside_frac)

        # 3. Gravity floor/support prior + 7-DoF log-anisotropy regularizer
        l_grav = 0.35 * abs(zb - z0_init)
        s_iso = (max(sx, 1e-3) * max(sy, 1e-3) * max(sz, 1e-3)) ** (1.0 / 3.0)
        l_aniso = 0.18 * (
            math.log(max(sx, 1e-3) / s_iso) ** 2
            + math.log(max(sy, 1e-3) / s_iso) ** 2
            + math.log(max(sz, 1e-3) / s_iso) ** 2
        )
        l_oa = 0.0
        if orient_anything_yaw_deg is not None:
            diff_oa = abs(((yaw - orient_anything_yaw_deg + 180.0) % 360.0) - 180.0)
            l_oa = 0.08 * (diff_oa / 180.0)

        return l_3d + 0.45 * l_sil + l_grav + l_aniso + l_oa

    # Stage A: Coarse 12-yaw sweep (+ Orient Anything candidate if supplied) -> pick top 3 yaws!
    cand_yaws = [float(k) for k in range(0, 360, 30)]
    if orient_anything_yaw_deg is not None:
        cand_yaws.append(float(orient_anything_yaw_deg % 360.0))

    coarse_scored: list[tuple[float, float]] = []
    for cyaw in cand_yaws:
        val = _loss_for_pose(float(xy_init[0]), float(xy_init[1]), z0_init, cyaw, h_init, h_init, h_init)
        coarse_scored.append((val, cyaw))
    coarse_scored.sort(key=lambda t: t[0])

    top_yaws: list[float] = []
    for _sc, cyaw in coarse_scored:
        if all(abs(((cyaw - ty + 180.0) % 360.0) - 180.0) >= 25.0 for ty in top_yaws):
            top_yaws.append(cyaw)
        if len(top_yaws) >= 3:
            break

    # Stage B: Continuous optimization on each top-3 yaw candidate
    best_pose: Optional[SolvedObjectPose] = None
    for base_yaw in top_yaws:
        if dof == 5:
            p0 = np.array([xy_init[0], xy_init[1], z0_init, base_yaw, h_init], dtype=np.float64)
            bounds_5 = [
                (xy_init[0] - 1.5, xy_init[0] + 1.5),
                (xy_init[1] - 1.5, xy_init[1] + 1.5),
                (max(0.0, z0_init - 0.10), z0_init + 0.25),
                (base_yaw - yaw_lock_deg, base_yaw + yaw_lock_deg),
                (max(0.15, h_init * 0.45), min(3.8, h_init * 2.1)),
            ]
            res = minimize(
                lambda p: _loss_for_pose(float(p[0]), float(p[1]), float(p[2]), float(p[3]), float(p[4]), float(p[4]), float(p[4])),
                p0,
                method="Powell",
                bounds=bounds_5,
                options={"maxiter": 65, "ftol": 1e-3},
            )
            px, py, pzb, pyaw, ps = [float(v) for v in res.x]
            sx, sy, sz = ps, ps, ps
            loss_val = float(res.fun)
        else:
            # First quick 5-DoF warm-start, then 7-DoF within ±35% per-axis stretch and ±20° yaw lock!
            p0_5 = np.array([xy_init[0], xy_init[1], z0_init, base_yaw, h_init], dtype=np.float64)
            bounds_5 = [
                (xy_init[0] - 1.5, xy_init[0] + 1.5),
                (xy_init[1] - 1.5, xy_init[1] + 1.5),
                (max(0.0, z0_init - 0.10), z0_init + 0.25),
                (base_yaw - yaw_lock_deg, base_yaw + yaw_lock_deg),
                (max(0.15, h_init * 0.45), min(3.8, h_init * 2.1)),
            ]
            r5 = minimize(
                lambda p: _loss_for_pose(float(p[0]), float(p[1]), float(p[2]), float(p[3]), float(p[4]), float(p[4]), float(p[4])),
                p0_5,
                method="Powell",
                bounds=bounds_5,
                options={"maxiter": 40, "ftol": 1e-3},
            )
            wx, wy, wzb, wyaw, ws = [float(v) for v in r5.x]
            s_lo = max(0.12, ws * (1.0 - max_aniso_stretch))
            s_hi = min(4.2, ws * (1.0 + max_aniso_stretch))
            p0_7 = np.array([wx, wy, wzb, wyaw, ws, ws, ws], dtype=np.float64)
            bounds_7 = [
                (wx - 0.75, wx + 0.75),
                (wy - 0.75, wy + 0.75),
                (max(0.0, z0_init - 0.08), z0_init + 0.20),
                (base_yaw - yaw_lock_deg, base_yaw + yaw_lock_deg),
                (s_lo, s_hi),
                (s_lo, s_hi),
                (s_lo, s_hi),
            ]
            r7 = minimize(
                lambda p: _loss_for_pose(float(p[0]), float(p[1]), float(p[2]), float(p[3]), float(p[4]), float(p[5]), float(p[6])),
                p0_7,
                method="Powell",
                bounds=bounds_7,
                options={"maxiter": 55, "ftol": 1e-3},
            )
            px, py, pzb, pyaw, sx, sy, sz = [float(v) for v in r7.x]
            loss_val = float(r7.fun)

        # Snap nearly-grounded objects flush to support plane
        if abs(pzb - support_z_base) <= 0.12:
            pzb = support_z_base

        ext_xyz = (float(unit_ext[0] * sx), float(unit_ext[1] * sy), float(unit_ext[2] * sz))
        cand_pose = SolvedObjectPose(
            name=name,
            label=label,
            glb_path=glb_str,
            center_xyz=(px, py, pzb + 0.5 * ext_xyz[2]),
            z_base=pzb,
            extents_xyz=ext_xyz,
            scale_xyz=(sx, sy, sz),
            yaw_deg=pyaw % 360.0,
            loss=loss_val,
            dof=dof,
        )
        if best_pose is None or cand_pose.loss < best_pose.loss:
            best_pose = cand_pose

    assert best_pose is not None
    return best_pose


def cleanup_contact_and_extents(
    raw_boxes: Sequence[OrientedBox3D],
    floor_z: float = 0.0,
    snap_floor_tol_m: float = 0.04,
    separation_margin_m: float = 0.025,
    max_iters: int = 25,
    observed_point_extents: Optional[Sequence[Optional[tuple[float, float, float]]]] = None,
    max_floating_drop_m: float = 0.0,
    separate_overlaps: bool = False,
) -> list[OrientedBox3D]:
    """System **C1** (`SAM 3D Objects` + contact/extent cleanup):
    1. Optional mild extent clamping against extreme hallucinated depth spikes (`> 1.65x` observed 3D spread).
    2. If anything is below the floor, lift the WHOLE scene by the deepest penetration. The estimated floor height is
       less reliable than the predicted relative layout, and lifting only the sunken objects distorts that layout.
    3. Snap objects already within `snap_floor_tol_m` of the floor, or near the top of a support object.
    4. Optional (`separate_overlaps=True`): push horizontally overlapping AABBs apart. Off by default because boxes
       of correctly placed objects do overlap (chairs under tables), so this damages good layouts.
    """
    cleaned: list[OrientedBox3D] = []
    for idx, b in enumerate(raw_boxes):
        wx, dy, hz = [max(0.05, float(e)) for e in b.extents]
        if observed_point_extents is not None and idx < len(observed_point_extents) and observed_point_extents[idx] is not None:
            ox, oy, oz = observed_point_extents[idx]  # type: ignore[misc]
            wx = min(wx, max(0.20, ox * 1.65))
            dy = min(dy, max(0.20, oy * 1.65))
            hz = float(np.clip(hz, max(0.15, oz * 0.65), max(0.25, oz * 1.50)))
        cleaned.append(
            OrientedBox3D(
                center=(float(b.center[0]), float(b.center[1]), float(b.center[2])),
                extents=(wx, dy, hz),
                yaw_deg=float(b.yaw_deg) % 360.0,
                label=b.label,
                symmetry=b.symmetry,
                front_axis_verified=b.front_axis_verified,
            )
        )

    # 1. Rigid lift: remove floor penetration without changing any object's position relative to the others
    if cleaned:
        lift = floor_z - min(b.center[2] - 0.5 * b.extents[2] for b in cleaned)
        if lift > 0.0:
            cleaned = [replace(b, center=(b.center[0], b.center[1], b.center[2] + lift)) for b in cleaned]

    # 2. Floor & parent-support gravity snapping (sort bottom-up by z_min)
    order = sorted(range(len(cleaned)), key=lambda i: cleaned[i].center[2] - 0.5 * cleaned[i].extents[2])
    parent_of: dict[int, int] = {}
    for i in order:
        bi = cleaned[i]
        z_min = bi.center[2] - 0.5 * bi.extents[2]
        if abs(z_min - floor_z) <= snap_floor_tol_m or z_min < floor_z:
            cleaned[i] = OrientedBox3D(
                center=(bi.center[0], bi.center[1], floor_z + 0.5 * bi.extents[2]),
                extents=bi.extents,
                yaw_deg=bi.yaw_deg,
                label=bi.label,
                symmetry=bi.symmetry,
                front_axis_verified=bi.front_axis_verified,
            )
            continue

        # Check if resting near top of an already-grounded support object
        best_sup: Optional[tuple[float, int, float]] = None
        ci_corners = bi.corners_3d()
        ax0, ax1 = float(ci_corners[:, 0].min()), float(ci_corners[:, 0].max())
        ay0, ay1 = float(ci_corners[:, 1].min()), float(ci_corners[:, 1].max())
        area_i = max((ax1 - ax0) * (ay1 - ay0), 1e-4)

        for j in order:
            if i == j:
                continue
            bj = cleaned[j]
            z_top_j = bj.center[2] + 0.5 * bj.extents[2]
            if abs(z_min - z_top_j) <= 0.22:
                cj_corners = bj.corners_3d()
                bx0, bx1 = float(cj_corners[:, 0].min()), float(cj_corners[:, 0].max())
                by0, by1 = float(cj_corners[:, 1].min()), float(cj_corners[:, 1].max())
                iw = max(0.0, min(ax1, bx1) - max(ax0, bx0))
                ih = max(0.0, min(ay1, by1) - max(ay0, by0))
                if (iw * ih) / area_i >= 0.30:
                    gap = abs(z_min - z_top_j)
                    if best_sup is None or gap < best_sup[0]:
                        best_sup = (gap, j, z_top_j)

        if best_sup is not None:
            _, j_par, z_top_j = best_sup
            parent_of[i] = j_par
            cleaned[i] = OrientedBox3D(
                center=(bi.center[0], bi.center[1], z_top_j + 0.5 * bi.extents[2]),
                extents=bi.extents,
                yaw_deg=bi.yaw_deg,
                label=bi.label,
                symmetry=bi.symmetry,
                front_axis_verified=bi.front_axis_verified,
            )
        elif max_floating_drop_m > 0.0 and z_min < floor_z + max_floating_drop_m:
            # Floating low prop with no parent -> ground onto floor
            cleaned[i] = OrientedBox3D(
                center=(bi.center[0], bi.center[1], floor_z + 0.5 * bi.extents[2]),
                extents=bi.extents,
                yaw_deg=bi.yaw_deg,
                label=bi.label,
                symmetry=bi.symmetry,
                front_axis_verified=bi.front_axis_verified,
            )

    if not separate_overlaps:
        return cleaned

    # 3. Iterative minimum-displacement horizontal separation for overlapping non-stacked boxes
    eps = 0.012
    for _it in range(max_iters):
        moved = False
        aabbs = []
        for b in cleaned:
            c = b.corners_3d()
            aabbs.append(
                (
                    float(c[:, 0].min()),
                    float(c[:, 0].max()),
                    float(c[:, 1].min()),
                    float(c[:, 1].max()),
                    float(c[:, 2].min()),
                    float(c[:, 2].max()),
                )
            )
        for i in range(len(cleaned)):
            for j in range(i + 1, len(cleaned)):
                if parent_of.get(i) == j or parent_of.get(j) == i:
                    continue
                ax0, ax1, ay0, ay1, az0, az1 = aabbs[i]
                bx0, bx1, by0, by1, bz0, bz1 = aabbs[j]
                if abs(az0 - bz1) <= 0.04 or abs(bz0 - az1) <= 0.04:
                    continue
                ox = min(ax1, bx1) - max(ax0, bx0)
                oy = min(ay1, by1) - max(ay0, by0)
                oz = min(az1, bz1) - max(az0, bz0)
                if ox > eps and oy > eps and oz > eps:
                    bi, bj = cleaned[i], cleaned[j]
                    vi = max(0.01, bi.extents[0] * bi.extents[1] * bi.extents[2])
                    vj = max(0.01, bj.extents[0] * bj.extents[1] * bj.extents[2])
                    wi = vj / (vi + vj)
                    wj = vi / (vi + vj)
                    if ox <= oy:
                        sgn = -1.0 if bi.center[0] <= bj.center[0] else 1.0
                        sep = ox + separation_margin_m
                        dxi, dyi, dxj, dyj = sgn * sep * wi, 0.0, -sgn * sep * wj, 0.0
                    else:
                        sgn = -1.0 if bi.center[1] <= bj.center[1] else 1.0
                        sep = oy + separation_margin_m
                        dxi, dyi, dxj, dyj = 0.0, sgn * sep * wi, 0.0, -sgn * sep * wj

                    cleaned[i] = OrientedBox3D(
                        center=(bi.center[0] + dxi, bi.center[1] + dyi, bi.center[2]),
                        extents=bi.extents,
                        yaw_deg=bi.yaw_deg,
                        label=bi.label,
                        symmetry=bi.symmetry,
                        front_axis_verified=bi.front_axis_verified,
                    )
                    cleaned[j] = OrientedBox3D(
                        center=(bj.center[0] + dxj, bj.center[1] + dyj, bj.center[2]),
                        extents=bj.extents,
                        yaw_deg=bj.yaw_deg,
                        label=bj.label,
                        symmetry=bj.symmetry,
                        front_axis_verified=bj.front_axis_verified,
                    )
                    moved = True
        if not moved:
            break

    return cleaned


def solve_scene_poses(
    objects: Sequence[dict[str, Any]],
    points_world_map: np.ndarray,
    valid_point_mask: np.ndarray,
    cam_to_world_4x4: np.ndarray,
    intrinsics_3x3: np.ndarray,
    dof: int = 5,
) -> list[SolvedObjectPose]:
    """Solve poses for all detected scene objects (`dof=5` or `dof=7`) and apply joint contact/non-penetration cleanup."""
    solved: list[SolvedObjectPose] = []
    for idx, item in enumerate(objects):
        pose = solve_single_object_pose(
            name=str(item.get("name", f"Obj_{idx}")),
            label=str(item.get("label", "object")),
            mesh_or_path=item["mesh_or_path"],
            mask_2d=item["mask_2d"],
            points_world_map=points_world_map,
            valid_point_mask=valid_point_mask,
            cam_to_world_4x4=cam_to_world_4x4,
            intrinsics_3x3=intrinsics_3x3,
            dof=dof,
            orient_anything_yaw_deg=item.get("orient_anything_yaw_deg"),
            support_z_base=float(item.get("support_z_base", 0.0)),
        )
        solved.append(pose)

    if len(solved) >= 2:
        raw_boxes = [p.to_oriented_box(symmetry="none", front_axis_verified=True) for p in solved]
        clean_boxes = cleanup_contact_and_extents(raw_boxes, floor_z=0.0)
        for idx, cb in enumerate(clean_boxes):
            sp = solved[idx]
            new_zb = cb.center[2] - 0.5 * cb.extents[2]
            solved[idx] = SolvedObjectPose(
                name=sp.name,
                label=sp.label,
                glb_path=sp.glb_path,
                center_xyz=cb.center,
                z_base=new_zb,
                extents_xyz=cb.extents,
                scale_xyz=sp.scale_xyz,
                yaw_deg=cb.yaw_deg,
                loss=sp.loss,
                dof=sp.dof,
                raw_center_xyz=sp.center_xyz,
            )

    return solved
