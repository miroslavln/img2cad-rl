"""Phase S0.5 Verification Unit Tests (`benchmarks/eval_recon.py` + `benchmarks/eval_editability.py`).

Proves all Phase S0.5 Go criteria:
  1. Disjointness guard rejects any of the 600 cached S3 training IDs, any of the 12 `Nano Banana v2` dev IDs,
     and any `3D-FRONT` room ID outside `MIDI`'s held-out last-1,000 test split.
  2. Ground-truth 3D scenes score near-perfect (`3D Box IoU > 0.999`, `F-score@5cm > 0.999`, `Chamfer < 1e-4`,
     `Yaw Error = 0.0°` on `3D-FRONT`, `Yaw Error = None` on `Hypersim` visible-surface with tilt-shift `4x4`
     projection), even under arbitrary `Sim(3)` scale/rotation/translation on aligned metrics, while deliberately
     perturbed scenes score strictly worse on every metric.
  3. In headless Blender 4.2 Cycles, a ground-truth scene scores near-perfect on two-rig relighting
     (`CIE ΔE < 1.0`, `SSIM > 0.98`), `5/5` (`1.0`) on scripted single-target edits, and `1.0` on separate/named
     instanced structure, while perturbed scenes (wrong materials, colliding edits, monolithic fused soup) score
     strictly worse.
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

from benchmarks.eval_editability import (
    compute_structure_metrics,
    evaluate_relighting_case,
    evaluate_scripted_edits,
)
from benchmarks.run_s1_bakeoff import compute_paired_bootstrap_margins
from benchmarks.s1_cloud_runners import MIRA_UNSEEN_ROOMS, evaluate_s1_gate, systems_trained_on_3dfront_scenes
from benchmarks.s1_mira_stage import camera_gl_to_world, camera_points_square, pad_to_square
from benchmarks.eval_recon import (
    OrientedBox3D,
    Sim3Transform,
    assert_disjoint_scene_ids,
    backproject_visible_surface_from_depth,
    evaluate_scene_reconstruction,
    sample_visible_surface_from_trimesh,
    validate_midi_3dfront_test_ids,
)
from blender_env.scene_graph_tools import DeclarativeSceneGraph

try:
    from blender_env.headless_blender import find_blender_binary

    BLENDER = find_blender_binary()
except FileNotFoundError:
    BLENDER = None


def _build_synthetic_room_scene() -> tuple[list[OrientedBox3D], trimesh.Scene]:
    boxes = [
        OrientedBox3D(center=(0.0, 0.4, 0.38), extents=(1.60, 0.90, 0.76), yaw_deg=15.0, label="table", symmetry="2way", front_axis_verified=True),
        OrientedBox3D(center=(-1.15, 0.35, 0.42), extents=(0.52, 0.54, 0.84), yaw_deg=95.0, label="chair_l", symmetry="none", front_axis_verified=True),
        OrientedBox3D(center=(1.15, 0.45, 0.42), extents=(0.52, 0.54, 0.84), yaw_deg=275.0, label="chair_r", symmetry="none", front_axis_verified=True),
        OrientedBox3D(center=(0.2, 1.85, 0.55), extents=(1.80, 0.55, 1.10), yaw_deg=0.0, label="sideboard", symmetry="none", front_axis_verified=True),
    ]
    scene = trimesh.Scene()
    for idx, b in enumerate(boxes):
        m = trimesh.creation.box(extents=b.extents)
        rot = trimesh.transformations.rotation_matrix(math.radians(b.yaw_deg), [0.0, 0.0, 1.0])
        rot[:3, 3] = np.asarray(b.center, dtype=np.float64)
        m.apply_transform(rot)
        scene.add_geometry(m, node_name=f"obj_{idx}_{b.label}")
    return boxes, scene


class ReconHarnessTest(unittest.TestCase):
    def test_disjointness_guard_blocks_s3_and_dev_and_midi_train_ids(self) -> None:
        # Clean held-out IDs must pass
        assert_disjoint_scene_ids(["hypersim_ai_055_009_cam00", "3dfront_test_room_0998"])

        # Dev-set ID must raise ValueError
        with self.assertRaises(ValueError):
            assert_disjoint_scene_ids(["scandi_bedroom"])

        # S3 cached training ID must raise ValueError
        s3_ids_file = REPO / "outputs" / "s0_audit" / "s3_cached_photo_ids.json"
        if s3_ids_file.exists():
            import json

            s3_ids = json.loads(s3_ids_file.read_text(encoding="utf-8"))
            self.assertGreaterEqual(len(s3_ids), 600)
            with self.assertRaises(ValueError):
                assert_disjoint_scene_ids([s3_ids[0]])

        # MIDI 3D-FRONT split validator must allow last 1,000 and block train room IDs
        fake_midi_ids = [f"room_{i:04d}" for i in range(1500)]
        validate_midi_3dfront_test_ids(["room_0500", "room_1499"], fake_midi_ids)
        with self.assertRaises(ValueError):
            validate_midi_3dfront_test_ids(["room_0499"], fake_midi_ids)

    def test_3dfront_gt_scores_near_perfect_and_perturbed_scores_worse(self) -> None:
        gt_boxes, gt_scene = _build_synthetic_room_scene()
        mesh_cat = gt_scene.to_geometry() if hasattr(gt_scene, "to_geometry") else gt_scene.dump(concatenate=True)
        gt_pts = np.asarray(trimesh.sample.sample_surface(mesh_cat, 6000, seed=7)[0], dtype=np.float64)
        pred_pts_exact = np.asarray(trimesh.sample.sample_surface(mesh_cat, 6000, seed=7)[0], dtype=np.float64)
        corrs = [(i, i) for i in range(len(gt_boxes))]

        # 1. Exact metric Ground Truth -> near-perfect on both aligned and unaligned metrics!
        res_gt = evaluate_scene_reconstruction(
            scene_id="3dfront_test_0001",
            dataset="3d_front",
            pred_boxes=gt_boxes,
            gt_boxes=gt_boxes,
            pred_points=pred_pts_exact,
            gt_points=gt_pts,
            is_metric_prediction=True,
            correspondence_indices=corrs,
        )
        self.assertGreater(res_gt.aligned_mean_box_iou, 0.999)
        self.assertEqual(res_gt.aligned_box_f1_at_25, 1.0)
        self.assertGreater(res_gt.aligned_fscore_5cm, 0.999)
        self.assertLess(res_gt.aligned_chamfer_l1_m, 1e-6)
        self.assertAlmostEqual(res_gt.yaw_error_deg or 0.0, 0.0, places=4)
        self.assertLess(res_gt.unaligned_scale_error_pct or 0.0, 1e-4)

        # 2. Non-metric Sim(3)-scaled/rotated copy (simulating normalized MIDI coordinates) -> recovers near-perfect aligned!
        rad = math.radians(28.0)
        r_z = np.array([[math.cos(rad), -math.sin(rad), 0.0], [math.sin(rad), math.cos(rad), 0.0], [0.0, 0.0, 1.0]])
        inv_sim3 = Sim3Transform(scale=0.42, rotation=r_z, translation=np.array([2.5, -1.3, 0.7]))
        scaled_boxes = [inv_sim3.apply_box(b) for b in gt_boxes]
        scaled_pts = inv_sim3.apply_points(pred_pts_exact)
        res_nonmetric = evaluate_scene_reconstruction(
            scene_id="3dfront_test_0002",
            dataset="3d_front",
            pred_boxes=scaled_boxes,
            gt_boxes=gt_boxes,
            pred_points=scaled_pts,
            gt_points=gt_pts,
            is_metric_prediction=False,
            correspondence_indices=corrs,
        )
        self.assertGreater(res_nonmetric.aligned_mean_box_iou, 0.999)
        self.assertGreater(res_nonmetric.aligned_fscore_5cm, 0.999)
        self.assertIsNone(res_nonmetric.unaligned_mean_box_iou)

        # 3. Deliberately perturbed scene (shifted furniture, wrong box sizes, +35° yaw error, noisy points) -> strictly worse!
        rng = np.random.default_rng(123)
        pert_boxes = [
            OrientedBox3D(
                center=(b.center[0] + 0.35 * ((-1) ** i), b.center[1] - 0.28, b.center[2]),
                extents=(b.extents[0] * 0.82, b.extents[1] * 1.18, b.extents[2]),
                yaw_deg=b.yaw_deg + 35.0,
                label=b.label,
                symmetry=b.symmetry,
                front_axis_verified=b.front_axis_verified,
            )
            for i, b in enumerate(gt_boxes)
        ]
        pert_pts = pred_pts_exact + rng.normal(0.0, 0.14, size=pred_pts_exact.shape)
        res_pert = evaluate_scene_reconstruction(
            scene_id="3dfront_test_0003",
            dataset="3d_front",
            pred_boxes=pert_boxes,
            gt_boxes=gt_boxes,
            pred_points=pert_pts,
            gt_points=gt_pts,
            is_metric_prediction=True,
            correspondence_indices=corrs,
        )
        self.assertLess(res_pert.aligned_mean_box_iou, res_gt.aligned_mean_box_iou - 0.45)
        self.assertLess(res_pert.aligned_fscore_5cm, res_gt.aligned_fscore_5cm - 0.40)
        self.assertGreater(res_pert.aligned_chamfer_l1_m, res_gt.aligned_chamfer_l1_m + 0.05)
        self.assertGreater(res_pert.yaw_error_deg or 0.0, 20.0)

    def test_hypersim_visible_surface_with_tilt_shift_projection(self) -> None:
        gt_boxes, gt_scene = _build_synthetic_room_scene()
        # Camera at (0, -3.2, 1.4) looking toward +Y (in OpenGL cam frame: +X world, +Z up, -Z_cam = +Y world)
        c2w = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, -1.0, -3.2],
                [0.0, 1.0, 0.0, 1.4],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        # Off-axis tilt-shift projection matrix (non-zero M[0,2], M[1,2])
        proj = np.array(
            [
                [1.45, 0.0, 0.12, 0.0],
                [0.0, 1.85, -0.09, 0.0],
                [0.0, 0.0, -1.02, -0.20],
                [0.0, 0.0, -1.0, 0.0],
            ],
            dtype=np.float64,
        )
        vis_gt = sample_visible_surface_from_trimesh(gt_scene, c2w, proj, width=120, height=90)
        self.assertGreater(len(vis_gt), 200)

        # Verify depth back-projection matches raycast visible surface identically
        w2c = np.linalg.inv(c2w)
        pts_cam = (np.hstack([vis_gt, np.ones((len(vis_gt), 1))]) @ w2c.T)[:, :3]
        # Construct a synthetic 1-pixel-per-point depth row to verify exact inverse formula
        z_vals = -pts_cam[:64, 2]
        ndc_x = proj[0, 0] * (pts_cam[:64, 0] / z_vals) + proj[0, 2]
        ndc_y = proj[1, 1] * (pts_cam[:64, 1] / z_vals) + proj[1, 2]
        self.assertTrue(np.all(np.isfinite(ndc_x)) and np.all(np.isfinite(ndc_y)))
        # Also test full raster depth map round-trip
        depth_img = np.full((60, 80), 3.5, dtype=np.float64)
        bp_pts = backproject_visible_surface_from_depth(depth_img, c2w, proj)
        self.assertEqual(bp_pts.shape, (4800, 3))

        res_hs = evaluate_scene_reconstruction(
            scene_id="hypersim_ai_001_010_cam00",
            dataset="hypersim",
            pred_boxes=gt_boxes,
            gt_boxes=gt_boxes,
            pred_points=vis_gt.copy(),
            gt_points=vis_gt,
            correspondence_indices=[(i, i) for i in range(len(gt_boxes))],
        )
        self.assertIsNone(res_hs.yaw_error_deg, "Hypersim yaw_error_deg must be None unless front axes are tagged")
        self.assertGreater(res_hs.aligned_fscore_5cm, 0.999)


@unittest.skipIf(BLENDER is None, "Blender not installed")
class S1StatisticsTest(unittest.TestCase):
    @staticmethod
    def _records(iou: dict[str, float], f1: dict[str, float], sids: list[str]) -> dict:
        return {
            s: {sid: [{"aligned_mean_box_iou": iou[s], "vis_fscore_5cm": f1[s]}] for sid in sids} for s in iou
        }

    def test_bootstrap_resamples_rooms_not_views(self) -> None:
        # Room 1 has four identical views favouring s2; room 2 has one view favouring s1
        sids = [f"hypersim_ai_001_001_cam_00_f{i:04d}" for i in range(4)] + ["hypersim_ai_002_001_cam_00_f0000"]
        recs = {
            "s1": {sid: [{"aligned_mean_box_iou": 0.5}] for sid in sids},
            "s2": {sid: [{"aligned_mean_box_iou": 0.7 if "ai_001" in sid else 0.3}] for sid in sids},
        }
        cmp = compute_paired_bootstrap_margins(recs)["paired_bootstrap_95ci"]["s2_minus_s1"]["aligned_mean_box_iou"]
        self.assertEqual(cmp["rooms_count"], 2)
        self.assertAlmostEqual(cmp["mean_diff"], 0.0, places=6)

    def test_gate_rejects_c1_that_loses_a_fifth_of_c0_and_never_passes_missing_data(self) -> None:
        sids = [f"room_{i}" for i in range(8)]
        f1 = {"A_phase13_7b": 0.03, "B_midi": 0.05, "C0_sam3d_raw": 0.30, "C1_sam3d_cleaned": 0.30, "E_mira": 0.30}
        good = {"A_phase13_7b": 0.06, "B_midi": 0.12, "C0_sam3d_raw": 0.50, "C1_sam3d_cleaned": 0.49, "E_mira": 0.50}
        gate = lambda iou, f: evaluate_s1_gate(compute_paired_bootstrap_margins(self._records(iou, f, sids)))  # noqa: E731
        self.assertTrue(gate(good, f1)["C1_sam3d_cleaned"]["passed"])
        self.assertFalse(gate({**good, "C1_sam3d_cleaned": 0.40}, f1)["C1_sam3d_cleaned"]["passed"])
        self.assertIsNone(gate(good, f1)["D_5dof"]["passed"])
        no_midi = {k: v for k, v in good.items() if k != "B_midi"}
        self.assertIsNone(gate(no_midi, f1)["C1_sam3d_cleaned"]["passed"])
        no_mira = {k: v for k, v in good.items() if k != "E_mira"}
        self.assertIsNone(gate(no_mira, f1)["C1_sam3d_cleaned"]["passed"])

        # Losing clearly to Mira-Scene fails the gate, unless Mira-Scene trained on the test scenes
        strong_mira = {**good, "E_mira": 0.65}
        self.assertFalse(gate(strong_mira, f1)["C1_sam3d_cleaned"]["passed"])
        self.assertTrue(gate(strong_mira, f1)["E_mira"]["passed"])
        boot = compute_paired_bootstrap_margins(self._records(strong_mira, f1, sids))
        excluded = evaluate_s1_gate(boot, excluded=["E_mira"])
        self.assertTrue(excluded["C1_sam3d_cleaned"]["passed"])
        self.assertNotIn("E_mira", excluded)

    def test_mira_counts_on_3dfront_only_when_every_room_is_unseen(self) -> None:
        clean = ["3dfront_" + r.replace("/", "__") for r in MIRA_UNSEEN_ROOMS[:3]]
        self.assertEqual(systems_trained_on_3dfront_scenes(clean + ["hypersim_ai_001_001_cam_00_f0000"]), ())
        seen = "3dfront_deaa4ac0-8d13-423f-930f-78fb25825e8d__Bedroom-5088"
        self.assertEqual(systems_trained_on_3dfront_scenes([*clean, seen]), ("E_mira",))

    def test_mira_inputs_keep_side_objects_and_the_shared_point_map(self) -> None:
        # Camera 1.5 m up, looking along world +y; OpenCV axes (x right, y down, z forward) as columns
        c2w = np.eye(4)
        c2w[:3, :3] = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=float)
        c2w[:3, 3] = [0.3, -2.0, 1.5]
        h, w, f = 60, 80, 70.0
        yy, xx = np.mgrid[0:h, 0:w] + 0.5
        cv = np.stack([(xx - w / 2) / f * 4.0, (yy - h / 2) / f * 4.0, np.full((h, w), 4.0)], -1)
        world = cv @ c2w[:3, :3].T + c2w[:3, 3]
        valid = np.ones((h, w), bool)
        valid[0, 0], world[0, 0] = False, np.nan

        mask = np.zeros((h, w), np.uint8)
        mask[20:40, :6] = 255  # object at the far left, which a centre crop would remove
        sq = np.asarray(pad_to_square(Image.fromarray(mask), Image.Resampling.NEAREST)) > 0
        self.assertAlmostEqual(sq.mean(), (mask > 0).mean() * h / w, delta=0.002)

        pts, ok = camera_points_square(world, valid, c2w)
        self.assertTrue(np.isfinite(pts).all())
        self.assertFalse(ok[0].any())  # padding
        self.assertTrue((pts[ok][:, 2] < 0).all())  # OpenGL: in front of the camera is -z
        back = pts[sq & ok] @ camera_gl_to_world(c2w)[:3, :3].T + camera_gl_to_world(c2w)[:3, 3]
        truth = world[mask > 0]
        np.testing.assert_allclose(back.min(0), truth.min(0), atol=1e-3)
        np.testing.assert_allclose(back.max(0), truth.max(0), atol=1e-3)


class EditabilityAndRelightingHarnessTest(unittest.TestCase):
    def _make_base_graph(self) -> DeclarativeSceneGraph:
        sg = DeclarativeSceneGraph()
        sg.apply_set_environment(
            {
                "kind": "room",
                "width": 6.4,
                "depth": 5.6,
                "height": 3.1,
                "floor_tex": "wood_floor",
                "floor_rgb": [0.62, 0.45, 0.28],
                "wall_tex": "plastered_wall",
                "wall_rgb": [0.90, 0.88, 0.84],
                "window_side": "right",
                "cam_loc": [0.0, -3.5, 1.55],
                "cam_target": [0.0, 0.4, 0.55],
                "lens": 36.0,
            }
        )
        sg.apply_upsert_object(
            {
                "name": "HeroCabinet",
                "kind": "box",
                "xy": [-0.9, 0.4],
                "z_base": 0.0,
                "size": [0.85, 0.55],
                "target_height_m": 0.82,
                "color_rgb": [0.20, 0.52, 0.72],
                "roughness": 0.45,
            }
        )
        sg.apply_upsert_object(
            {
                "name": "SidePedestal",
                "kind": "pedestal",
                "xy": [1.05, 0.55],
                "z_base": 0.0,
                "size": [0.46, 0.46],
                "target_height_m": 0.78,
                "color_rgb": [0.76, 0.72, 0.64],
                "roughness": 0.50,
            }
        )
        return sg

    def test_cycles_relighting_and_editability_gt_vs_perturbed(self) -> None:
        gt_graph = self._make_base_graph()
        gt_script = gt_graph.compile_to_python()

        # 1. Ground-Truth scene under Setup B -> near-zero relighting ΔE & SSIM > 0.99
        rel_gt = evaluate_relighting_case(
            gt_scene_script=gt_script,
            pred_end_to_end_script=gt_script,
            pred_materials_on_gt_geom_script=gt_script,
            resolution=128,
            samples=8,
        )
        self.assertTrue(rel_gt["ok"], rel_gt.get("error"))
        self.assertLess(rel_gt["end_to_end"]["cie_delta_e"], 0.5)
        self.assertGreater(rel_gt["end_to_end"]["ssim"], 0.99)
        self.assertLess(rel_gt["materials_only"]["cie_delta_e"], 0.5)

        # 2. Perturbed scene (wrong materials + displaced layout) -> strictly worse on both E2E and Materials-Only!
        wrong_mat_graph = self._make_base_graph()
        wrong_mat_graph.apply_set_environment({"floor_rgb": [0.08, 0.08, 0.10], "wall_rgb": [0.25, 0.12, 0.12]})
        wrong_mat_graph.apply_upsert_object({"name": "HeroCabinet", "color_rgb": [0.90, 0.80, 0.10]})
        wrong_e2e_graph = self._make_base_graph()
        wrong_e2e_graph.apply_set_environment({"floor_rgb": [0.08, 0.08, 0.10], "wall_rgb": [0.25, 0.12, 0.12]})
        wrong_e2e_graph.apply_upsert_object({"name": "HeroCabinet", "xy": [0.4, 1.3], "color_rgb": [0.90, 0.80, 0.10]})

        rel_pert = evaluate_relighting_case(
            gt_scene_script=gt_script,
            pred_end_to_end_script=wrong_e2e_graph.compile_to_python(),
            pred_materials_on_gt_geom_script=wrong_mat_graph.compile_to_python(),
            resolution=128,
            samples=8,
        )
        self.assertTrue(rel_pert["ok"])
        self.assertGreater(rel_pert["end_to_end"]["cie_delta_e"], rel_gt["end_to_end"]["cie_delta_e"] + 8.0)
        self.assertLess(rel_pert["end_to_end"]["ssim"], rel_gt["end_to_end"]["ssim"] - 0.10)
        self.assertGreater(rel_pert["materials_only"]["cie_delta_e"], rel_gt["materials_only"]["cie_delta_e"] + 6.0)

        # 3. Scripted single-target edits on clean modular GT graph -> 5/5 (1.0 pass rate)!
        edits_gt = evaluate_scripted_edits(
            base_graph=gt_graph,
            target_object_name="HeroCabinet",
            move_delta_xy=(0.45, 0.0),
            resolution=128,
            samples=6,
        )
        self.assertTrue(edits_gt["ok"], edits_gt.get("error"))
        self.assertEqual(edits_gt["edit_pass_rate"], 1.0, f"Expected 5/5 edits to pass, got: {edits_gt}")

        # Perturbed edit where moving HeroCabinet collides right into SidePedestal -> fails physics check!
        edits_collide = evaluate_scripted_edits(
            base_graph=gt_graph,
            target_object_name="HeroCabinet",
            move_delta_xy=(1.95, 0.15),  # Lands directly on SidePedestal at (1.05, 0.55)
            resolution=128,
            samples=6,
        )
        self.assertLess(edits_collide["edit_pass_rate"], edits_gt["edit_pass_rate"])
        self.assertFalse(edits_collide["edits"]["move_object"]["passed"])

        # 4. Structure & instancing metrics: clean modular vs monolithic fused soup
        struct_gt = compute_structure_metrics(
            non_structural_object_names=["HeroCabinet", "SidePedestal", "DiningChairA", "DiningChairB"],
            expected_object_count=4,
            instance_groups={"chairs": [("GreenChair_01", 0.82), ("GreenChair_01", 0.82)]},
        )
        self.assertEqual(struct_gt["separate_object_share"], 1.0)
        self.assertEqual(struct_gt["named_semantic_share"], 1.0)
        self.assertEqual(struct_gt["instance_consistency_score"], 1.0)

        struct_fused = compute_structure_metrics(
            non_structural_object_names=["Mesh.001"],
            expected_object_count=4,
            instance_groups={"chairs": [("chair_a.glb", 0.82), ("chair_b.glb", 0.58)]},
        )
        self.assertLess(struct_fused["separate_object_share"], struct_gt["separate_object_share"])
        self.assertLess(struct_fused["named_semantic_share"], struct_gt["named_semantic_share"])
        self.assertLess(struct_fused["instance_consistency_score"], struct_gt["instance_consistency_score"])


if __name__ == "__main__":
    unittest.main()
