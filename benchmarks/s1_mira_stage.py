"""System E for the S1 bake-off: `Mira-Scene` (arXiv 2609.23796), run from its released code and weights.

Mira-Scene predicts, for each object, a canonical coordinate map and voxels, generates the mesh with SAM 3D Objects' second
stage, and places the mesh by matching the coordinate map to a depth point map. Choices made here for a fair comparison:

  - Same ground-truth masks as every other system.
  - Mira's own loader centre-crops photos to a square, which would cut off objects at the sides of our 4:3 photos. Photos
    are padded to a square instead, so every object stays in view.
  - Depth comes from the shared Layer-1 `MoGe-2` cache, as for C1 and D. `MoGe-2` is one of Mira's supported depth options;
    its default is Pixel-Perfect Depth.
  - Placement uses the `joint` solver, the one Mira's own evaluation script uses. No floor or scene graph is needed.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import trimesh
from PIL import Image

SIZE = 518  # Mira-Scene's input resolution
SYSTEM = "E_mira"
GL_FROM_CV = np.diag([1.0, -1.0, -1.0])


def square_layout(width: int, height: int, size: int = SIZE) -> tuple[int, int, int, int]:
    """Return `(new_w, new_h, left, top)` for scaling an image to fit a `size` square, centred, without cropping."""
    s = size / max(width, height)
    nw, nh = max(1, round(width * s)), max(1, round(height * s))
    return nw, nh, (size - nw) // 2, (size - nh) // 2


def pad_to_square(img: Image.Image, resample: Image.Resampling) -> Image.Image:
    nw, nh, left, top = square_layout(*img.size)
    out = Image.new(img.mode, (SIZE, SIZE))
    out.paste(img.resize((nw, nh), resample), (left, top))
    return out


def camera_points_square(points_world: np.ndarray, valid: np.ndarray, cam_to_world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Resample the cached world point map onto the padded square, in the OpenGL camera frame Mira-Scene expects."""
    h, w = valid.shape
    nw, nh, left, top = square_layout(w, h)
    yy = np.minimum(((np.arange(nh) + 0.5) * h / nh).astype(int), h - 1)
    xx = np.minimum(((np.arange(nw) + 0.5) * w / nw).astype(int), w - 1)
    p = points_world[np.ix_(yy, xx)].astype(np.float64)
    ok = valid[np.ix_(yy, xx)] & np.isfinite(p).all(-1)
    p = (np.where(ok[..., None], p, 0.0) - cam_to_world[:3, 3]) @ cam_to_world[:3, :3] @ GL_FROM_CV
    pts, mask = np.zeros((SIZE, SIZE, 3), np.float32), np.zeros((SIZE, SIZE), bool)
    pts[top : top + nh, left : left + nw] = np.where(ok[..., None], p, 0.0)
    mask[top : top + nh, left : left + nw] = ok
    return pts, mask


def camera_gl_to_world(cam_to_world: np.ndarray) -> np.ndarray:
    m = cam_to_world.astype(np.float64).copy()
    m[:3, :3] = m[:3, :3] @ GL_FROM_CV
    return m


def prepare_case(case_dir: Path, photo: Path, masks: Sequence[Path]) -> None:
    inp = case_dir / "input"
    inp.mkdir(parents=True, exist_ok=True)
    pad_to_square(Image.open(photo).convert("RGB"), Image.Resampling.LANCZOS).save(inp / "scene.png")
    for i, m in enumerate(masks):
        pad_to_square(Image.open(m).convert("L").point(lambda v: 255 if v > 127 else 0), Image.Resampling.NEAREST).save(inp / f"mask_{i:03d}.png")


def _load_mesh(case_dir: Path, i: int) -> tuple[trimesh.Trimesh, bool]:
    """Object mesh in Mira's canonical Z-up frame, plus whether the point-cloud hull had to stand in for a failed mesh."""
    glb = case_dir / "mesh" / "sam3d" / f"{i:03d}.glb"
    if glb.exists():
        m = trimesh.load(str(glb), force="mesh")
        if isinstance(m, trimesh.Trimesh) and len(m.vertices) > 0:
            m.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
            return m, False
    return trimesh.convex.convex_hull(np.asarray(trimesh.load(str(case_dir / "CCM" / f"canonical_pcd_{i:03d}.ply")).vertices)), True


def run_stage_mira(
    pilot_dir: Path,
    work_dir: Path,
    seeds: Sequence[int],
    mira_repo_dir: Path,
    mira_ckpt_dir: Path,
    sam3d_python: Path,
    sam3d_repo_dir: Path,
    sam3d_config: Path,
    shard_index: int = 0,
    num_shards: int = 1,
    subset_multi_seed_only: bool = False,
) -> None:
    """Run in the Mira-CCM environment. The mesh step runs in the existing SAM 3D Objects environment."""
    import torch

    from benchmarks.s1_cloud_runners import _save_prediction_bundle, _seeds_for_scene, _select_shard_scenes, fit_gravity_aligned_obb_from_mesh

    infer = mira_repo_dir / "infer_scripts"
    sys.path.insert(0, str(infer))
    from utils.solve_transform import solve_similarity_transforms_joint

    paths = [infer, mira_repo_dir / "Mira-CCM" / "src", mira_repo_dir / "UniDataset" / "src"]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(map(str, paths)), "MIRA_SAM3D_ROOT": str(sam3d_repo_dir), "LIDRA_SKIP_INIT": "true"}
    scenes = _select_shard_scenes(json.loads((pilot_dir / "pilot_manifest.json").read_text(encoding="utf-8")), shard_index, num_shards)

    for seed in seeds:
        todo = [
            sc
            for sc in scenes
            if seed in _seeds_for_scene(sc, seeds, subset_multi_seed_only)
            and not (work_dir / "predictions" / SYSTEM / f"seed_{seed}" / f"{sc['scene_id']}.json").exists()
        ]
        if not todo:
            continue
        root = work_dir / "mira" / f"seed_{seed}"
        for sc in todo:
            case = root / sc["scene_id"]
            shutil.rmtree(case, ignore_errors=True)  # a half-finished case from an interrupted run
            prepare_case(case, pilot_dir / sc["photo_rel"], [pilot_dir / g["mask_rel"] for g in sc["gt_boxes"]])
        cases = [a for sc in todo for a in ("--case", sc["scene_id"])]
        common = ["--demo_dir", str(root), "--eval_seed", str(42 + 1000 * seed), *cases]
        t0 = time.perf_counter()
        ccm = [sys.executable, "-u", str(infer / "2_inference_CCM.py"), "--ckpt_dir", str(mira_ckpt_dir), "--use_cropped_condition"]
        subprocess.run([*ccm, *common], env=env, check=True)
        mesh = [str(sam3d_python), "-u", str(infer / "3_inference_mesh.py"), "--ckpt_dir", str(sam3d_config)]
        subprocess.run([*mesh, *common], env=env, check=True)
        shared_sec = (time.perf_counter() - t0) / len(todo)

        for sc in todo:
            sid, n = sc["scene_id"], len(sc["gt_boxes"])
            case = root / sid
            t0 = time.perf_counter()
            moge = np.load(work_dir / "moge_cache" / f"{sid}.npz")
            c2w = moge["cam_to_world_4x4"].astype(np.float64)
            pts, valid = camera_points_square(moge["points_world"], moge["valid_mask"].astype(bool), c2w)
            maps = torch.from_numpy(np.load(case / "CCM" / "canonical_coord_map_restored.npy")).float().cuda()
            if maps.shape != (n, 3, SIZE, SIZE):
                raise RuntimeError(f"{sid}: expected {n} coordinate maps of {SIZE}px, got {tuple(maps.shape)}")
            torch.manual_seed(42 + seed)
            solved = solve_similarity_transforms_joint(
                maps,
                torch.from_numpy(pts).cuda().expand(n, -1, -1, -1),
                torch.from_numpy(valid).cuda().expand(n, -1, -1),
                (maps.abs().sum(1, keepdim=True) > 1e-6).float(),
            )
            to_world = camera_gl_to_world(c2w)
            meshes, boxes, hulls, unplaced = [], [], [], []
            for i, (s, g) in enumerate(zip(solved, sc["gt_boxes"])):
                t = np.asarray(s["transform_matrix"], dtype=np.float64)
                if np.allclose(t, np.eye(4)):
                    unplaced.append(i)  # too few matches: Mira leaves the object at the camera
                m, is_hull = _load_mesh(case, i)
                if is_hull:
                    hulls.append(i)
                m.apply_transform(to_world @ t)
                meshes.append(m)
                boxes.append(fit_gravity_aligned_obb_from_mesh(m, label=g["label"]))
            _save_prediction_bundle(
                work_dir=work_dir,
                system=SYSTEM,
                seed=seed,
                scene_id=sid,
                is_metric=True,
                wall_sec=shared_sec + time.perf_counter() - t0,
                boxes=boxes,
                world_meshes=meshes,
                extra={"wall_sec_includes_model_loading": True, "hull_fallback_objects": hulls, "unplaced_objects": unplaced},
            )
            print(f"[Stage Mira] {sid} (seed={seed}): {n} objects, {len(hulls)} mesh failures, {len(unplaced)} not placed")
