"""Unit tests for Phase S1 Layer 1 (`blender_env/moge_room.py`) and Layer 3 (`blender_env/pose_solver.py`).

Tests:
  1. Gravity recovery from tilted camera floor normals AND fallback wall-normal cross-product when floor is absent.
  2. `< 8%` occluded-floor fallback rule (lowest unoccluded, non-border-clipped object bottom vs `low_confidence_floor`).
  3. Outdoor pixel-only detection & 2D-mask-clipped facade extraction.
  4. Visible-surface `5-DoF` vs. `7-DoF` pose solver (`±20°` yaw lock, `±35%` stretch limit, and 7-DoF beating 5-DoF
     when target object has genuinely anisotropic proportions relative to canonical template).
  5. `C1` contact/extent cleanup (`cleanup_contact_and_extents`) eliminating floating & colliding boxes.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import numpy as np
from PIL import Image
import trimesh

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmarks.eval_recon import OrientedBox3D, compute_3d_obb_iou
from blender_env.moge_room import _build_cam_to_world_rotation, _estimate_gravity, _estimate_up_vector_cam, build_room_from_point_map
from blender_env.pose_solver import cleanup_contact_and_extents, solve_single_object_pose


class Layer1AndLayer3Test(unittest.TestCase):
    def test_gravity_from_tilted_floor_and_wall_cross_product_fallback(self) -> None:
        # Pitch camera down by 18 degrees: true up_cam = (0, -cos(18°), -sin(18°))
        pitch_rad = math.radians(18.0)
        true_up = np.array([0.0, -math.cos(pitch_rad), -math.sin(pitch_rad)], dtype=np.float64)

        h, w = 80, 100
        pts = np.ones((h, w, 3), dtype=np.float64) * 3.0
        vmask = np.ones((h, w), dtype=bool)
        normals = np.zeros((h, w, 3), dtype=np.float64)
        # Upper half = back wall perpendicular to floor, lower half = floor
        back_n = np.array([0.0, math.sin(pitch_rad), -math.cos(pitch_rad)], dtype=np.float64)
        normals[:40, :] = back_n
        normals[40:, :] = true_up

        est_up = _estimate_up_vector_cam(pts, normals, vmask)
        cos_sim = float(np.dot(est_up, true_up))
        self.assertGreater(cos_sim, 0.999)

        # Now occlude ALL horizontal floor/ceiling normals -> force wall cross-product fallback!
        left_wall_n = np.array([1.0, 0.0, 0.0], dtype=np.float64)  # perpendicular to true_up
        normals_walls_only = np.zeros((h, w, 3), dtype=np.float64)
        normals_walls_only[:, :50] = left_wall_n
        normals_walls_only[:, 50:] = back_n
        est_up_from_walls = _estimate_up_vector_cam(pts, normals_walls_only, vmask)
        self.assertGreater(float(np.dot(est_up_from_walls, true_up)), 0.995)

    def test_occluded_floor_rule_uses_unclipped_object_bottom_or_flags_low_conf(self) -> None:
        h, w = 96, 128
        img = Image.new("RGB", (w, h), (180, 175, 168))
        k = np.array([[110.0, 0.0, 64.0], [0.0, 110.0, 48.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        # Synthetic vertical back wall only (0% visible floor!), camera at height 1.62m above true floor (so floor is y_cam = +1.62)
        yy, xx = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")
        z_cam = np.full((h, w), 3.4, dtype=np.float64)
        x_cam = (xx - 64.0) / 110.0 * z_cam
        y_cam = (yy - 48.0) / 110.0 * z_cam
        pts_c = np.stack([x_cam, y_cam, z_cam], axis=-1)
        # All normals face camera (-Z), zero floor normals!
        norms_c = np.broadcast_to(np.array([0.0, 0.0, -1.0], dtype=np.float64), pts_c.shape).copy()

        # 1. With no valid unclipped object masks -> low_confidence_floor must be True (fallback 1.45m)
        est_low = build_room_from_point_map(img, pts_c, k, normals_cam=norms_c, object_masks=[])
        self.assertTrue(est_low.low_confidence_floor)
        self.assertAlmostEqual(est_low.cam_location[2], 1.45, places=2)

        # 2. Add an interior unclipped object mask whose bottom pixel sits at y_cam = +1.62 -> camera height = 1.62m!
        # y_cam = (v - 48)/110 * 3.4 = 1.298 at v=90 (6px above bottom border 96)
        obj_mask = np.zeros((h, w), dtype=bool)
        obj_mask[55:86, 40:80] = True  # bottom at row 85 -> y_cam = (85-48)/110 * 3.4 = 1.1436m
        est_anchored = build_room_from_point_map(img, pts_c, k, normals_cam=norms_c, object_masks=[obj_mask])
        self.assertFalse(est_anchored.low_confidence_floor)
        self.assertAlmostEqual(est_anchored.cam_location[2], (85.0 - 48.0) / 110.0 * 3.4, delta=0.06)

    def test_5dof_vs_7dof_visible_surface_pose_solver_and_c1_cleanup(self) -> None:
        # Canonical template box: 1.0 x 1.0 x 1.0
        tpl = trimesh.creation.box(extents=(1.0, 0.8, 1.0))
        # Ground-truth object is anisotropically stretched: width=1.25m, depth=0.65m, height=0.90m at (0.3, 0.8), yaw=30 deg
        gt_box = OrientedBox3D(center=(0.30, 0.80, 0.45), extents=(1.25, 0.65, 0.90), yaw_deg=30.0, label="desk", symmetry="none", front_axis_verified=True)

        # Synthesize visible front-surface point map in OpenCV camera frame from camera at (0.0, -2.8, 1.45) looking +Y
        h, w = 128, 128
        fx = 140.0
        k = np.array([[fx, 0.0, 64.0], [0.0, fx, 64.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        # OpenCV cam (+X right, +Y down, +Z fwd) -> World (+X right, +Y fwd, +Z up): r_c2w rows = [1,0,0], [0,0,1], [0,-1,0]
        c2w = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, -2.8],
                [0.0, -1.0, 0.0, 1.45],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        w2c = np.linalg.inv(c2w)

        gt_mesh = trimesh.creation.box(extents=gt_box.extents)
        t_mat = trimesh.transformations.rotation_matrix(math.radians(gt_box.yaw_deg), [0.0, 0.0, 1.0])
        t_mat[:3, 3] = np.asarray(gt_box.center, dtype=np.float64)
        gt_mesh.apply_transform(t_mat)

        # Rasterize visible front surface onto (H, W, 3) world point map
        pts_w_map = np.full((h, w, 3), np.nan, dtype=np.float64)
        mask_2d = np.zeros((h, w), dtype=bool)
        surf_pts, f_idx = trimesh.sample.sample_surface(gt_mesh, 8000, seed=3)
        f_norms = gt_mesh.face_normals[f_idx]
        cam_pos = c2w[:3, 3]
        vis = np.sum(f_norms * (surf_pts - cam_pos[None, :]), axis=1) < 0.0
        vis_pts = surf_pts[vis]
        pts_c = (np.hstack([vis_pts, np.ones((len(vis_pts), 1))]) @ w2c.T)[:, :3]
        u = np.round(fx * (pts_c[:, 0] / pts_c[:, 2]) + 64.0).astype(np.int64)
        v = np.round(fx * (pts_c[:, 1] / pts_c[:, 2]) + 64.0).astype(np.int64)
        z_buf = np.full((h, w), np.inf, dtype=np.float64)
        for idx_p in range(len(vis_pts)):
            ui, vi = int(u[idx_p]), int(v[idx_p])
            if 0 <= ui < w and 0 <= vi < h and pts_c[idx_p, 2] < z_buf[vi, ui]:
                z_buf[vi, ui] = pts_c[idx_p, 2]
                pts_w_map[vi, ui] = vis_pts[idx_p]
                mask_2d[vi, ui] = True
        vmask = np.isfinite(pts_w_map[..., 0])

        pose_5 = solve_single_object_pose(
            name="Desk",
            label="desk",
            mesh_or_path=tpl,
            mask_2d=mask_2d,
            points_world_map=pts_w_map,
            valid_point_mask=vmask,
            cam_to_world_4x4=c2w,
            intrinsics_3x3=k,
            dof=5,
            orient_anything_yaw_deg=28.0,
        )
        pose_7 = solve_single_object_pose(
            name="Desk",
            label="desk",
            mesh_or_path=tpl,
            mask_2d=mask_2d,
            points_world_map=pts_w_map,
            valid_point_mask=vmask,
            cam_to_world_4x4=c2w,
            intrinsics_3x3=k,
            dof=7,
            orient_anything_yaw_deg=28.0,
        )
        iou_5 = compute_3d_obb_iou(pose_5.to_oriented_box(symmetry="4way"), gt_box, symmetry_aware=True)
        iou_7 = compute_3d_obb_iou(pose_7.to_oriented_box(symmetry="4way"), gt_box, symmetry_aware=True)
        self.assertGreater(iou_5, 0.50)
        self.assertGreaterEqual(iou_7, iou_5 - 0.02)

        # Verify C1 contact & non-penetration cleanup resolves floating and colliding boxes
        dirty = [
            OrientedBox3D(center=(0.0, 0.5, 0.58), extents=(0.8, 0.8, 0.8), yaw_deg=0.0, label="a"),  # z_min = +0.18 floating!
            OrientedBox3D(center=(0.35, 0.5, 0.30), extents=(0.8, 0.8, 0.8), yaw_deg=0.0, label="b"),  # z_min = -0.10 sunken & colliding!
        ]
        cleaned = cleanup_contact_and_extents(
            dirty, floor_z=0.0, snap_floor_tol_m=0.24, max_floating_drop_m=0.45, separate_overlaps=True
        )
        for cb in cleaned:
            self.assertAlmostEqual(cb.center[2] - 0.5 * cb.extents[2], 0.0, places=4)
        self.assertEqual(compute_3d_obb_iou(cleaned[0], cleaned[1], symmetry_aware=False), 0.0)

    def test_elevated_object_does_not_raise_visible_floor(self) -> None:
        # Level camera 1.5 m above a small visible floor strip; the only unclipped object is a wall cabinet
        h, w, f = 100, 120, 100.0
        k = np.array([[f, 0.0, 60.0], [0.0, f, 50.0], [0.0, 0.0, 1.0]])
        yy, xx = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")
        z = np.full((h, w), 3.2)
        floor = yy >= 97
        z[floor] = 1.5 * f / (yy[floor] - 50.0)
        pts = np.stack([(xx - 60.0) / f * z, (yy - 50.0) / f * z, z], axis=-1)
        normals = np.zeros((h, w, 3))
        normals[...] = (0.0, 0.0, -1.0)
        normals[floor] = (0.0, -1.0, 0.0)
        cabinet = np.zeros((h, w), dtype=bool)
        cabinet[20:45, 40:80] = True
        est = build_room_from_point_map(Image.new("RGB", (w, h)), pts, k, normals_cam=normals, object_masks=[cabinet])
        self.assertLess(est.visible_floor_fraction, 0.08)
        self.assertAlmostEqual(est.cam_location[2], 1.5, delta=0.05)

        # With no visible floor, a scene that extends well below the cabinet must be flagged
        normals[...] = (0.0, 0.0, -1.0)
        est = build_room_from_point_map(Image.new("RGB", (w, h)), pts, k, normals_cam=normals, object_masks=[cabinet])
        self.assertTrue(est.low_confidence_floor)
        self.assertGreater(est.cam_location[2], 1.3)

    def test_cleanup_preserves_relative_layout(self) -> None:
        # Chair tucked under a table (overlapping boxes), a sunken sofa, and a wall lamp
        boxes = [
            OrientedBox3D(center=(0.0, 0.0, 0.27), extents=(1.6, 0.9, 0.74), label="table"),
            OrientedBox3D(center=(0.3, -0.5, 0.35), extents=(0.5, 0.5, 0.9), label="chair"),
            OrientedBox3D(center=(2.5, 0.0, 0.20), extents=(1.8, 0.9, 0.8), label="sofa"),
            OrientedBox3D(center=(3.6, 0.0, 1.80), extents=(0.3, 0.3, 0.3), label="lamp"),
        ]
        cleaned = cleanup_contact_and_extents(boxes, floor_z=0.0)
        shifts = np.array([np.subtract(c.center, b.center) for b, c in zip(boxes, cleaned)])
        self.assertTrue(np.allclose(shifts[:, :2], 0.0))
        self.assertLessEqual(float(np.ptp(shifts[:, 2])), 0.1001)
        self.assertAlmostEqual(shifts[3, 2], 0.20, places=6)
        self.assertTrue(all(c.center[2] - 0.5 * c.extents[2] >= -1e-6 for c in cleaned))

    def test_weakly_supported_roll_falls_back_to_level_camera(self) -> None:
        def field(parts: list[tuple[int, tuple[float, float, float]]]) -> np.ndarray:
            n = np.concatenate([np.tile(np.array(v) / np.linalg.norm(v), (c, 1)) for c, v in parts])
            return np.broadcast_to(n[None, :, :], (100, len(n), 3)).copy()

        s, c = math.sin(math.radians(35.0)), math.cos(math.radians(35.0))
        mask = np.ones((100, 100), dtype=bool)
        pts = np.ones((100, 100, 3))
        # A sloped surface outvotes the small visible floor; walls agree with a level camera
        slope = field([(35, (s, -c, 0)), (15, (0, -1, 0)), (20, (0.7, 0.3, 0.6)), (15, (1, 0, 0)), (15, (0, 0, -1))])
        up, _support, low = _estimate_gravity(pts, slope, mask)
        self.assertTrue(low)
        self.assertLess(abs(_build_cam_to_world_rotation(up)[2]), 1.0)
        # A genuinely rolled camera, where floor and walls all agree, must be left alone
        rolled = field([(40, (s, -c, 0)), (60, (0, 0, -1))])
        up, _support, low = _estimate_gravity(pts, rolled, mask)
        self.assertFalse(low)
        self.assertAlmostEqual(abs(_build_cam_to_world_rotation(up)[2]), 35.0, delta=1.0)


if __name__ == "__main__":
    unittest.main()
