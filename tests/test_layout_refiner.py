"""Checks for the scene layout refiner's geometry, inputs and loss (synthetic data only, no downloads)."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from PIL import Image
import trimesh

from benchmarks.eval_recon import OrientedBox3D, compute_3d_obb_iou
from layout_refiner import apply_s1
from layout_refiner.data import Scene, canonical, corrupt, features, mirror
from layout_refiner.model import LayoutRefiner, layout_loss
from layout_refiner.train import collate, refine


def _scene(rng: np.random.Generator, n: int = 5) -> Scene:
    gt = np.concatenate([rng.uniform([-2, 2, -1.5], [2, 6, 0], (n, 3)), rng.uniform(0.4, 2.0, (n, 3)), rng.uniform(-180, 180, (n, 1))], 1)
    pts = gt[:, None, :3] + rng.uniform(-0.2, 0.2, (n, 256, 3))
    img = np.sort(rng.random((n, 5)), 1)
    return Scene("t", canonical(gt), pts, rng.uniform(-3, 6, (512, 3)), rng.integers(0, 15, n), img)


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    f = lambda r: OrientedBox3D(tuple(r[:3]), tuple(r[3:6]), float(r[6]), "x", "none")  # noqa: E731
    return compute_3d_obb_iou(f(a), f(b))


class LayoutRefinerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.rng = np.random.default_rng(0)

    def test_canonical_keeps_the_same_box(self) -> None:
        b = _scene(self.rng, 30).gt
        b[:, 6] = self.rng.uniform(-400, 400, 30)
        ref = self.rng.uniform(-45, 45, 30)
        c = canonical(b, ref)
        self.assertTrue((np.abs(c[:, 6] - ref) <= 45.0 + 1e-6).all())
        for x, y in zip(b, c):
            self.assertGreater(_iou(x, y), 0.999)

    def test_untrained_model_returns_its_input_boxes(self) -> None:
        s = _scene(self.rng)
        pred, pts, bg = corrupt(s, self.rng)
        for kw in ({}, {"joint": False}, {"use_points": False}):
            out = refine(LayoutRefiner(**kw), [(pred, pts, bg, s.cls, s.img)], "cpu")[0]
            np.testing.assert_allclose(out, pred, atol=1e-4)

    def test_features_ignore_the_scale_of_the_predicted_scene(self) -> None:
        # SAM 3D's scenes have arbitrary scale, so a scaled prediction must look the same to the model
        s = _scene(self.rng)
        pred, pts, bg = corrupt(s, self.rng)
        big = pred.copy()
        big[:, :6] *= 3.0
        a, b = features(pred, pts, bg, s.cls, s.img), features(big, pts, bg, s.cls, s.img)
        for k in ("box", "obj", "pt", "bg"):
            np.testing.assert_allclose(a[k], b[k], atol=1e-9)

    def test_loss_is_zero_only_at_the_truth_and_ignores_scene_shift_and_scale(self) -> None:
        s = _scene(self.rng)
        f = features(s.gt, s.pts, s.bg, s.cls, s.img)
        gt = s.gt.copy()
        gt[:, :6] /= f["unit"]
        b = collate([f], [gt], "cpu")
        perfect = torch.cat([b["gt"][..., :3], b["gt"][..., 3:6].log(), b["gt"][..., 6:]], -1)
        moved = perfect.clone()
        moved[..., :3] = moved[..., :3] * 1.1 + 0.3
        moved[..., 3:6] += np.log(1.1)
        wrong = perfect.clone()
        wrong[0, 0, 0] += 0.2
        self.assertLess(layout_loss(perfect, b["gt"], b["mask"]).item(), 1e-4)
        self.assertLess(layout_loss(moved, b["gt"], b["mask"]).item(), 1e-3)
        self.assertGreater(layout_loss(wrong, b["gt"], b["mask"]).item(), 0.02)

    def test_mirror_twice_is_identity(self) -> None:
        s = _scene(self.rng)
        m = mirror(mirror(s))
        for a, b in zip(s.gt, m.gt):
            self.assertGreater(_iou(a, b), 0.999)
        np.testing.assert_allclose(m.pts, s.pts)
        np.testing.assert_allclose(m.img, s.img)


def _s1_run(root: Path, heading_deg: float, model: Path) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Fake S1 outputs in a world turned by `heading_deg`; returns raw boxes, refined boxes and refined mesh corners."""
    rng = np.random.default_rng(1)
    h, w = 60, 80
    turn, move = apply_s1.rot_z(np.radians(heading_deg)), np.array([3.0, -1.0, 0.5])
    boxes = np.array([[-1.2, 4, 0.5, 1, 0.6, 1, 20], [0.2, 5, 0.4, 0.8, 1.5, 0.8, -70], [1.3, 3.5, 0.6, 0.5, 0.5, 1.2, 100.0], [0, 6, 1, 1, 1, 1, 0]])
    pw, gts = rng.uniform([-3, 2, 0], [3, 8, 2.5], (h, w, 3)), []
    (root / "work/moge_cache").mkdir(parents=True)
    (root / "work/predictions/C0_sam3d_raw/seed_0").mkdir(parents=True)
    valid = np.ones((h, w), bool)
    objs, world = [], boxes.copy()
    world[:, :3] = boxes[:, :3] @ turn.T + move
    world[:, 6] += heading_deg
    for i, b in enumerate(boxes):
        m = np.zeros((h, w), bool)
        m[10:35, 2 + 19 * i : 18 + 19 * i] = True
        pw[m] = b[:3] + rng.uniform(-0.2, 0.2, (m.sum(), 3))
        valid[m] = i < 3  # the last object has no depth
        Image.fromarray(m.astype(np.uint8) * 255).save(root / f"m{i}.png")
        gts.append({"label": "chair", "mask_rel": f"m{i}.png", "bbox_2d_px": [2 + 19 * i, 10, 17 + 19 * i, 34]})
        t = np.eye(4)
        t[:3, :3], t[:3, 3] = apply_s1.rot_z(np.radians(world[i, 6])), world[i, :3]
        trimesh.creation.box(b[3:6], t).export(root / f"work/m{i}.ply")
        objs.append({"center": world[i, :3].tolist(), "extents": b[3:6].tolist(), "yaw_deg": world[i, 6], "label": "chair", "mesh_rel": f"m{i}.ply"})
    c2w = np.eye(4)
    c2w[:3, :3], c2w[:3, 3] = turn @ np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0.0]]), np.array([0, 0, 1.5]) @ turn.T + move
    np.savez(root / "work/moge_cache/s.npz", points_world=pw @ turn.T + move, valid_mask=valid, cam_to_world_4x4=c2w)
    (root / "pilot_manifest.json").write_text(json.dumps({"scenes": [{"scene_id": "s", "gt_boxes": gts}]}))
    pred = {"scene_id": "s", "system": "C0_sam3d_raw", "seed": 0, "is_metric_prediction": False, "wall_sec": 1.0, "objects": objs}
    (root / "work/predictions/C0_sam3d_raw/seed_0/s.json").write_text(json.dumps(pred))
    notes = apply_s1.apply(root / "work", root, root / "out", "C0_sam3d_raw", [model])
    assert notes["objects_left_raw"] == {"s": [3]}, notes
    done = json.loads((root / f"out/predictions/refined_{model.stem}/seed_0/s.json").read_text())["objects"]
    corners = [np.asarray(trimesh.load(root / "out" / o["mesh_rel"], force="mesh").vertices) for o in done]
    return world, np.array([[*o["center"], *o["extents"], o["yaw_deg"]] for o in done]), corners


class ApplyToS1Test(unittest.TestCase):
    def test_refined_meshes_follow_their_boxes_whatever_way_the_camera_faces(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            torch.manual_seed(0)
            net = LayoutRefiner()
            torch.nn.init.normal_(net.head[-1].weight, std=0.05)  # an arbitrary but non-trivial correction
            path = Path(d) / "net.pt"
            torch.save({"variant": "joint", "state": net.state_dict()}, path)
            raw, new, corners = _s1_run(Path(d) / "a", 0.0, path)
            _, new_turned, _ = _s1_run(Path(d) / "b", 130.0, path)
        self.assertGreater(np.abs(new[:3, :6] - raw[:3, :6]).max(), 0.01)
        self.assertGreater(_iou(raw[3], new[3]), 0.999)  # no depth points, so left as it was
        for b, v in zip(new, corners):
            local = (v - b[:3]) @ apply_s1.rot_z(np.radians(b[6]))
            np.testing.assert_allclose(np.ptp(local, 0), b[3:6], atol=1e-3)
            np.testing.assert_allclose(local.max(0) + local.min(0), 0, atol=1e-3)
        back = new_turned.copy()
        back[:, :3] = (new_turned[:, :3] - [3.0, -1.0, 0.5]) @ apply_s1.rot_z(np.radians(130.0))
        back[:, 6] -= 130.0
        same = new.copy()
        same[:, :3] -= [3.0, -1.0, 0.5]
        for x, y in zip(same, back):
            self.assertGreater(_iou(x, y), 0.99)

    def test_verdict_needs_the_planned_test_and_never_passes_incomplete_data(self) -> None:
        def records(gain: float, f1: float, n: int = 50) -> dict:
            ids = [f"hypersim_ai_{i // 2:03d}_001_cam_00_f{i:04d}" for i in range(n)]
            run = lambda i, g, f: [{"seed": 0, "aligned_mean_box_iou": 0.5 + 0.001 * (i % 5) + g, "vis_fscore_5cm": 0.3 + f}]  # noqa: E731
            out = {"C0_sam3d_raw": {s: run(i, 0, 0) for i, s in enumerate(ids)}}
            for k, noise in enumerate((-0.01, 0.0, 0.01)):
                out[f"m{k}"] = {s: run(i, gain + noise, f1) for i, s in enumerate(ids)}
            out["C0_sam3d_raw"]["3dfront_x"] = run(0, 0, 0)
            return out

        names = ["m0", "m1", "m2"]
        check = lambda r, **k: apply_s1.step1_verdict(r, k.get("source", "C0_sam3d_raw"), names, k.get("frozen", True))["passed"]  # noqa: E731
        self.assertIs(check(records(0.04, 0.0)), True)
        self.assertIs(check(records(0.01, 0.0)), False)  # gain too small
        self.assertIs(check(records(0.04, -0.05)), False)  # surface accuracy lost
        self.assertIsNone(check(records(0.04, 0.0, 49)))
        self.assertIsNone(check(records(0.04, 0.0), frozen=False))
        self.assertIsNone(check(records(0.04, 0.0), source="E_mira"))
        partial = records(0.04, 0.0)
        partial["m2"].pop(next(iter(partial["m2"])))
        self.assertIsNone(check(partial))


if __name__ == "__main__":
    unittest.main()
