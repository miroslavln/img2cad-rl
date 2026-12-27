"""Checks for the scene layout refiner's geometry, inputs and loss (synthetic data only, no downloads)."""

import unittest

import numpy as np
import torch

from benchmarks.eval_recon import OrientedBox3D, compute_3d_obb_iou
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


if __name__ == "__main__":
    unittest.main()
