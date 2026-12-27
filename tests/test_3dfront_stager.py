"""Checks for the 3D-FRONT benchmark stager's camera and scale (synthetic data only; needs the stager's own packages)."""

import unittest

import numpy as np
import trimesh

from benchmarks.s1_cloud_runners import fit_gravity_aligned_obb_from_mesh
from benchmarks.stage_s1_full_benchmark import (
    camera_for_photo,
    extract_obb_and_semantic_front_from_mesh,
    mask_coverage,
    room_height_units,
)


class FrontStagerTest(unittest.TestCase):
    def test_3dfront_photo_uses_its_own_camera_and_mesh_lands_on_mask(self) -> None:
        # Photo 0000 is `locations[0]`, whose frames are named render_0003; the camera of render_0000 is another one
        front = [[1, 0, 0, 0], [0, 0, -1, -4], [0, 1, 0, 1], [0, 0, 0, 1]]  # OpenGL camera looking along +y
        side = [[0, 0, 1, 4], [1, 0, 0, 0], [0, 1, 0, 1], [0, 0, 0, 1]]  # looking along -x
        meta = {"locations": [
            {"index": "0000", "transform_matrix": front, "frames": [{"type": "render", "name": "render_0003.webp"}]},
            {"index": "0001", "transform_matrix": side, "frames": [{"type": "render", "name": "render_0000.webp"}]},
        ]}
        cam = camera_for_photo(meta, "0000")
        self.assertEqual(cam, front)
        box = trimesh.creation.box([0.6, 0.6, 0.6], trimesh.transformations.translation_matrix([-1.0, 0.0, 1.0]))
        proj = [[2, 0, 0, 0], [0, 2, 0, 0], [0, 0, -1.002, -0.2002], [0, 0, -1, 0]]
        mask = np.zeros((200, 200), bool)
        mask[84:116, 32:66] = True  # where a camera 4 m away sees the box
        self.assertGreater(mask_coverage(box, mask, np.array(cam), np.array(proj)), 0.95)
        self.assertLess(mask_coverage(box, mask, np.array(side), np.array(proj)), 0.3)

    def test_room_scale_without_a_ceiling_comes_from_walls_or_furniture(self) -> None:
        chairs = [("Chair_a_1", -0.5, 0.5), ("Table_b_2", -0.5, 0.35)]
        self.assertAlmostEqual(room_height_units(chairs, 2.2, None), 2.7)  # ceiling mesh
        self.assertAlmostEqual(room_height_units([*chairs, ("Lighting_c_3", 1.5, 2.2)], None, None), 2.7)  # lamp
        self.assertAlmostEqual(room_height_units(chairs, None, 2.2), 2.7)  # walls
        chair_m = 1.0 * 2.70 / room_height_units(chairs, None, None)
        self.assertTrue(0.8 < chair_m < 0.95, chair_m)  # furniture only: not a 2.7 m chair

    def test_box_keeps_a_headboard_made_of_few_vertices(self) -> None:
        mattress = trimesh.creation.box([2.0, 1.6, 0.5], trimesh.transformations.translation_matrix([0, 0, 0.25]))
        for _ in range(5):
            mattress = mattress.subdivide()
        headboard = trimesh.creation.box([0.05, 1.6, 1.1], trimesh.transformations.translation_matrix([-1.0, 0, 0.55]))
        bed = trimesh.util.concatenate([mattress, headboard])
        box = extract_obb_and_semantic_front_from_mesh(bed, "Bed")
        self.assertAlmostEqual(box["extents"][2], 1.1, places=3)
        # The scorer must measure a predicted mesh the same way, or a perfect answer loses points
        pred = fit_gravity_aligned_obb_from_mesh(bed, label="bed", extract_semantic_front=True)
        np.testing.assert_allclose(pred.extents, box["extents"], atol=1e-3)
        self.assertAlmostEqual(pred.yaw_deg % 360, box["yaw_deg"] % 360, places=3)


if __name__ == "__main__":
    unittest.main()
