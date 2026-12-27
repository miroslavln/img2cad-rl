"""Phase S1 GPU Bake-Off Stage Runners (`A`, `B: MIDI`, `C0/C1: SAM 3D`, `D: MoGe-2 + HY3D + OA`, `E: Mira-Scene`).

Designed for zero dependency clashes and crash-safe resumability across isolated environments on a `>=32 GB`
Ada/Ampere GPU node (e.g. `RTX 6000 Ada 48GB` / `RTX A6000 48GB` / `A40 48GB`):

  - `--stage moge`        : Layer-1 `MoGe-2` (`microsoft/moge-2-vitl-normal`) metric point map, gravity & room planes.
  - `--stage hy3d_orient` : Shared shape-only `Hunyuan3D-2` (`tencent/Hunyuan3D-2`) `.glb`s + `Viglong/Orient-Anything`
                            azimuth priors across all seeds (`0, 1, 2`).
  - `--stage system_d`    : `D_5dof` and `D_7dof` visible-surface pose solver using `MoGe-2` + `Hunyuan3D-2` + `OA`.
  - `--stage system_a`    : Phase 13 `7B` VLM (`Qwen2.5-VL-7B` + Phase 13 LoRA adapter) assembling scenes with the
                            exact same `Hunyuan3D-2` `.glb` shapes & fixed glTF quaternion rotation across seeds.
  - `--stage midi`        : Official `VAST-AI/MIDI-3D` multi-object diffusion baseline across seeds (`is_metric=False`).
  - `--stage sam3d`       : Official `facebook/sam-3d-objects` raw output (`C0`) + `cleanup_contact_and_extents` (`C1`)
                            across seeds (`is_metric=True`).
  - `--stage mira`        : Released `VAST-AI-Research/Mira-Scene` code and weights (`E`), see `benchmarks/s1_mira_stage.py`.
  - `--stage evaluate`    : Unified `Sim(3)` + unaligned evaluation (`benchmarks/eval_recon.py`), `Hypersim` tilt-shift
                            visible-surface raycasting, shared-room Blender 4.2 Cycles physics verification, paired
                            bootstrap 95% CIs, empirical margins†, and S1 Gate evaluation.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Iterable, Optional, Sequence

import numpy as np
from PIL import Image
from scipy.spatial import ConvexHull
import trimesh

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.eval_recon import (
    OrientedBox3D,
    assert_disjoint_scene_ids,
    compute_pointcloud_metrics,
    estimate_scene_sim3,
    evaluate_scene_reconstruction,
    sample_visible_surface_from_trimesh,
)
from blender_env.pose_solver import (
    cleanup_contact_and_extents,
    load_canonical_mesh_samples,
    solve_scene_poses,
)


def _free_cuda() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def fit_gravity_aligned_obb_from_mesh(
    mesh: trimesh.Trimesh,
    label: str = "object",
    extract_semantic_front: bool = False,
) -> OrientedBox3D:
    """Fit a minimum-volume gravity-aligned (`+Z` up) 3D `OrientedBox3D` via 2D convex-hull rotating calipers.

    When `extract_semantic_front=True` and `label` is an asymmetric seating/bed class (`bed`, `chair`, `sofa`),
    extracts the true `[0, 360)` semantic front direction pointing away from the upper-35% headboard/backrest mass.
    """
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    verts = verts[np.all(np.isfinite(verts), axis=1)]
    if len(verts) < 4:
        return OrientedBox3D(center=(0.0, 0.0, 0.25), extents=(0.4, 0.4, 0.5), yaw_deg=0.0, label=label)

    if extract_semantic_front:
        # 3D-FRONT scoring: full height, like the true boxes. A vertex percentile depends on how densely each part is
        # meshed and cuts off thin headboards, so even a perfect mesh would lose box IoU.
        z_min, z_max = float(verts[:, 2].min()), float(verts[:, 2].max())
    else:
        z_min, z_max = float(np.percentile(verts[:, 2], 0.5)), float(np.percentile(verts[:, 2], 99.5))
    hz = max(0.05, z_max - z_min)
    cz = 0.5 * (z_min + z_max)

    xy = verts[:, :2]
    try:
        hull = ConvexHull(xy)
        h_pts = xy[hull.vertices]
    except Exception:
        x0, y0 = xy.min(axis=0)
        x1, y1 = xy.max(axis=0)
        return OrientedBox3D(
            center=(float(0.5 * (x0 + x1)), float(0.5 * (y0 + y1)), cz),
            extents=(max(0.05, float(x1 - x0)), max(0.05, float(y1 - y0)), hz),
            yaw_deg=0.0,
            label=label,
        )

    best_area = float("inf")
    best_params = (0.0, 0.0, 0.5, 0.5, 0.0)
    for i in range(len(h_pts)):
        edge = h_pts[(i + 1) % len(h_pts)] - h_pts[i]
        norm_e = float(np.linalg.norm(edge))
        if norm_e < 1e-8:
            continue
        ang = math.atan2(float(edge[1]), float(edge[0]))
        ca, sa = math.cos(-ang), math.sin(-ang)
        rot = np.array([[ca, -sa], [sa, ca]], dtype=np.float64)
        proj = h_pts @ rot.T
        mn = proj.min(axis=0)
        mx = proj.max(axis=0)
        w_e = max(0.05, float(mx[0] - mn[0]))
        d_e = max(0.05, float(mx[1] - mn[1]))
        area = w_e * d_e
        if area < best_area:
            best_area = area
            c_rot = 0.5 * (mn + mx)
            ca_f, sa_f = math.cos(ang), math.sin(ang)
            cx = float(c_rot[0] * ca_f - c_rot[1] * sa_f)
            cy = float(c_rot[0] * sa_f + c_rot[1] * ca_f)
            best_params = (cx, cy, w_e, d_e, math.degrees(ang) % 360.0)

    cx, cy, wx, dy, base_yaw = best_params
    yaw_deg = base_yaw
    symmetry = "4way"
    front_verified = False

    if extract_semantic_front:
        lbl_low = label.lower()
        surf_pts = (
            np.asarray(trimesh.sample.sample_surface(mesh, 3072, seed=7)[0], dtype=np.float64)
            if len(mesh.faces) > 0
            else verts
        )
        if any(k in lbl_low for k in ("bed", "chair", "sofa", "couch")) and "stool" not in lbl_low:
            upper_mask = surf_pts[:, 2] >= (z_min + 0.65 * hz)
            if int(upper_mask.sum()) >= 30:
                upper_xy = surf_pts[upper_mask, :2].mean(axis=0)
                ca, sa = math.cos(math.radians(-base_yaw)), math.sin(math.radians(-base_yaw))
                rot_l = np.array([[ca, -sa], [sa, ca]], dtype=np.float64)
                delta_local = rot_l @ (upper_xy - np.array([cx, cy], dtype=np.float64))
                rel_u = delta_local[0] / max(wx, 1e-4)
                rel_v = delta_local[1] / max(dy, 1e-4)
                if max(abs(rel_u), abs(rel_v)) >= 0.08:
                    if abs(rel_u) >= abs(rel_v):
                        yaw_deg = ((base_yaw + 180.0) if rel_u > 0 else base_yaw) % 360.0
                    else:
                        yaw_deg = ((base_yaw - 90.0) if rel_v > 0 else (base_yaw + 90.0)) % 360.0
                        wx, dy = dy, wx
                    front_verified = True
                    symmetry = "none"
        if not front_verified:
            if dy > wx:
                wx, dy = dy, wx
                yaw_deg = (base_yaw + 90.0) % 360.0
            symmetry = "2way" if (wx / max(dy, 1e-4) >= 1.28) else "4way"

    return OrientedBox3D(
        center=(cx, cy, cz),
        extents=(wx, dy, hz),
        yaw_deg=yaw_deg,
        label=label,
        symmetry=symmetry,
        front_axis_verified=front_verified,
    )


def _select_shard_scenes(
    manifest: dict[str, Any],
    shard_index: int = 0,
    num_shards: int = 1,
) -> list[dict[str, Any]]:
    scenes = list(manifest["scenes"])
    if num_shards <= 1:
        return scenes
    if not (0 <= shard_index < num_shards):
        raise ValueError(f"Invalid shard_index={shard_index} for num_shards={num_shards}")
    return scenes[shard_index::num_shards]


def _seeds_for_scene(
    sc: dict[str, Any],
    seeds: Sequence[int],
    subset_multi_seed_only: bool = False,
) -> list[int]:
    if not subset_multi_seed_only or bool(sc.get("is_multi_seed_subset", True)):
        return list(seeds)
    return [seeds[0]]


def _place_unit_glb_into_world_trimesh(glb_path: Path, box: OrientedBox3D) -> trimesh.Trimesh:
    """Transform a Y-up `.glb` mesh so its Z-up world OBB matches `box` (`center`, `extents`, `yaw_deg`)."""
    loaded = trimesh.load(str(glb_path), force="scene")
    mesh = loaded.to_geometry() if hasattr(loaded, "to_geometry") else loaded.dump(concatenate=True)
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
    vmin, vmax = verts.min(axis=0), verts.max(axis=0)
    raw_ext = np.maximum(vmax - vmin, 1e-4)
    mesh.apply_translation([-0.5 * (vmin[0] + vmax[0]), -0.5 * (vmin[1] + vmax[1]), -0.5 * (vmin[2] + vmax[2])])
    mesh.apply_scale([box.extents[0] / raw_ext[0], box.extents[1] / raw_ext[1], box.extents[2] / raw_ext[2]])
    t_mat = trimesh.transformations.rotation_matrix(math.radians(box.yaw_deg), [0.0, 0.0, 1.0])
    t_mat[:3, 3] = np.asarray(box.center, dtype=np.float64)
    mesh.apply_transform(t_mat)
    return mesh


def _save_prediction_bundle(
    work_dir: Path,
    system: str,
    seed: int,
    scene_id: str,
    is_metric: bool,
    wall_sec: float,
    boxes: Sequence[OrientedBox3D],
    world_meshes: Sequence[trimesh.Trimesh],
    extra: Optional[dict[str, Any]] = None,
) -> Path:
    pred_dir = work_dir / "predictions" / system / f"seed_{seed}"
    mesh_dir = pred_dir / "meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)

    objs_json: list[dict[str, Any]] = []
    for idx, (box, m) in enumerate(zip(boxes, world_meshes)):
        mp = mesh_dir / f"{scene_id}__{idx:02d}_{box.label}.ply"
        m.export(str(mp))
        objs_json.append(
            {
                "center": [round(float(v), 5) for v in box.center],
                "extents": [round(float(v), 5) for v in box.extents],
                "yaw_deg": round(float(box.yaw_deg), 3),
                "label": box.label,
                "mesh_rel": str(mp.relative_to(work_dir)).replace("\\", "/"),
            }
        )

    payload = {
        "scene_id": scene_id,
        "system": system,
        "seed": seed,
        "is_metric_prediction": is_metric,
        "wall_sec": round(float(wall_sec), 4),
        "objects": objs_json,
        "extra": extra or {},
    }
    out_p = pred_dir / f"{scene_id}.json"
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_p


# ---------------------------------------------------------------------------
# Stage 1: Layer-1 MoGe-2 (`microsoft/moge-2-vitl-normal`)
# ---------------------------------------------------------------------------
def run_stage_moge(
    pilot_dir: Path,
    work_dir: Path,
    model_id: str = "microsoft/moge-2-vitl-normal",
    shard_index: int = 0,
    num_shards: int = 1,
) -> None:
    from blender_env.moge_room import MoGe2RoomEstimator

    manifest = json.loads((pilot_dir / "pilot_manifest.json").read_text(encoding="utf-8"))
    shard_scenes = _select_shard_scenes(manifest, shard_index, num_shards)
    moge_dir = work_dir / "moge_cache"
    moge_dir.mkdir(parents=True, exist_ok=True)

    est_model = MoGe2RoomEstimator(model_id=model_id)
    for sc in shard_scenes:
        sid = sc["scene_id"]
        npz_p = moge_dir / f"{sid}.npz"
        meta_p = moge_dir / f"{sid}.json"
        if npz_p.exists() and meta_p.exists():
            print(f"[Stage MoGe-2] Cached {sid}")
            continue
        img = Image.open(pilot_dir / sc["photo_rel"]).convert("RGB")
        masks = [np.asarray(Image.open(pilot_dir / gb["mask_rel"]).convert("L")) > 127 for gb in sc["gt_boxes"]]
        t0 = time.perf_counter()
        est = est_model.estimate(img, object_masks=masks)
        dt = time.perf_counter() - t0
        np.savez_compressed(
            npz_p,
            points_world=est.points_world.astype(np.float32),
            valid_mask=est.valid_mask,
            cam_to_world_4x4=est.cam_to_world_4x4,
            intrinsics_3x3=est.intrinsics_3x3,
        )
        summary = {**est.summary_dict(), "wall_sec": round(dt, 4)}
        meta_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[Stage MoGe-2] {sid}: {dt:.2f}s | room={est.width_m:.2f}x{est.depth_m:.2f}m lens={est.lens_mm:.1f}mm")
    est_model.offload()


# ---------------------------------------------------------------------------
# Stage 2: Shared Shape-Only Hunyuan3D-2 + Viglong/Orient-Anything
# ---------------------------------------------------------------------------
def run_stage_hy3d_and_orient(
    pilot_dir: Path,
    work_dir: Path,
    seeds: Sequence[int],
    hy3d_model_id: str = "tencent/Hunyuan3D-2",
    oa_repo_dir: Optional[Path] = None,
    shard_index: int = 0,
    num_shards: int = 1,
    subset_multi_seed_only: bool = False,
) -> None:
    import torch
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

    manifest = json.loads((pilot_dir / "pilot_manifest.json").read_text(encoding="utf-8"))
    shard_scenes = _select_shard_scenes(manifest, shard_index, num_shards)
    shapes_root = work_dir / "hy3d_shapes"
    shapes_root.mkdir(parents=True, exist_ok=True)
    timings_p = shapes_root / "hy3d_timings.json"
    timings: dict[str, float] = json.loads(timings_p.read_text(encoding="utf-8")) if timings_p.exists() else {}

    print(f"[Stage HY3D] Loading shape-only {hy3d_model_id} (shard {shard_index}/{num_shards}, {len(shard_scenes)} scenes) ...")
    pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(hy3d_model_id)

    for sc in shard_scenes:
        sid = sc["scene_id"]
        sc_seeds = _seeds_for_scene(sc, seeds, subset_multi_seed_only)
        for seed in sc_seeds:
            s_dir = shapes_root / f"seed_{seed}"
            s_dir.mkdir(parents=True, exist_ok=True)
            t_scene = 0.0
            for idx, gb in enumerate(sc["gt_boxes"]):
                out_glb = s_dir / f"{sid}__{idx:02d}_{gb['label']}.glb"
                if out_glb.exists() and out_glb.stat().st_size > 1024:
                    continue
                crop_rgba = Image.open(pilot_dir / gb["crop_rel"]).convert("RGBA")
                gen = torch.Generator(device="cuda").manual_seed(10000 + seed * 101 + idx)
                t0 = time.perf_counter()
                with torch.inference_mode():
                    mesh = pipe(image=crop_rgba, num_inference_steps=30, generator=gen)[0]
                t_scene += time.perf_counter() - t0
                mesh.export(str(out_glb))
            if t_scene > 0:
                timings[f"{sid}__seed_{seed}"] = round(t_scene, 4)
                timings_p.write_text(json.dumps(timings, indent=2), encoding="utf-8")
                print(f"  [HY3D seed={seed}] {sid}: {t_scene:.2f}s ({len(sc['gt_boxes'])} shapes)")

    del pipe
    _free_cuda()

    # Run Viglong/Orient-Anything on all crops once (deterministic argmax over 360 azimuth bins)
    oa_out_dir = work_dir / "orient_anything"
    oa_out_dir.mkdir(parents=True, exist_ok=True)
    oa_dir = oa_repo_dir or Path("/workspace/Orient-Anything")
    if not oa_dir.exists():
        print(f"[Stage OA] Warning: Orient-Anything repo not found at {oa_dir}; skipping OA priors.")
        return

    prev_cwd = os.getcwd()
    os.chdir(str(oa_dir))
    try:
        sys.path.insert(0, str(oa_dir))
        from huggingface_hub import hf_hub_download
        from transformers import AutoImageProcessor
        from vision_tower import DINOv2_MLP
        from inference import get_3angle
    finally:
        os.chdir(prev_cwd)

    ckpt_path = hf_hub_download(repo_id="Viglong/Orient-Anything", filename="croplargeEX2/dino_weight.pt", repo_type="model")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dino = DINOv2_MLP(dino_mode="large", in_dim=1024, out_dim=360 + 180 + 180 + 2, evaluate=True, mask_dino=False, frozen_back=False)
    dino.eval()
    dino.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
    dino = dino.to(device)
    val_preprocess = AutoImageProcessor.from_pretrained("facebook/dinov2-large")

    for sc in shard_scenes:
        sid = sc["scene_id"]
        oa_p = oa_out_dir / f"{sid}.json"
        if oa_p.exists():
            continue
        t0 = time.perf_counter()
        preds = []
        for idx, gb in enumerate(sc["gt_boxes"]):
            # Composite RGBA cutout onto clean white background as expected by Orient-Anything
            rgba = Image.open(pilot_dir / gb["crop_rel"]).convert("RGBA")
            white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            comp = Image.alpha_composite(white, rgba).convert("RGB")
            angles = get_3angle(comp, dino, val_preprocess, device)
            preds.append(
                {
                    "idx": idx,
                    "label": gb["label"],
                    "azimuth_deg": round(float(angles[0]), 2),
                    "polar_deg": round(float(angles[1]), 2),
                    "rotation_deg": round(float(angles[2]), 2),
                    "confidence": round(float(angles[3]), 4),
                }
            )
        dt = time.perf_counter() - t0
        oa_p.write_text(json.dumps({"wall_sec": round(dt, 4), "objects": preds}, indent=2), encoding="utf-8")
        print(f"  [Orient-Anything] {sid}: {dt:.2f}s | azimuths={[p['azimuth_deg'] for p in preds]}")

    del dino
    _free_cuda()


# ---------------------------------------------------------------------------
# Stage 3: System D (`D_5dof` and `D_7dof` Visible-Surface Pose Solvers)
# ---------------------------------------------------------------------------
def run_stage_system_d(
    pilot_dir: Path,
    work_dir: Path,
    seeds: Sequence[int],
    shard_index: int = 0,
    num_shards: int = 1,
    subset_multi_seed_only: bool = False,
    dof_list: Sequence[int] = (5, 7),
) -> None:
    manifest = json.loads((pilot_dir / "pilot_manifest.json").read_text(encoding="utf-8"))
    shard_scenes = _select_shard_scenes(manifest, shard_index, num_shards)
    hy3d_timings_p = work_dir / "hy3d_shapes" / "hy3d_timings.json"
    hy3d_timings = json.loads(hy3d_timings_p.read_text(encoding="utf-8")) if hy3d_timings_p.exists() else {}

    dof_pairs = [(d, f"D_{d}dof") for d in dof_list]
    for sc in shard_scenes:
        sid = sc["scene_id"]
        moge_npz = np.load(work_dir / "moge_cache" / f"{sid}.npz")
        moge_meta = json.loads((work_dir / "moge_cache" / f"{sid}.json").read_text(encoding="utf-8"))
        oa_p = work_dir / "orient_anything" / f"{sid}.json"
        oa_data = json.loads(oa_p.read_text(encoding="utf-8")) if oa_p.exists() else {"wall_sec": 0.0, "objects": []}
        oa_by_idx = {int(o["idx"]): o for o in oa_data.get("objects", [])}

        pts_w = moge_npz["points_world"].astype(np.float64)
        vmask = moge_npz["valid_mask"].astype(bool)
        c2w = moge_npz["cam_to_world_4x4"].astype(np.float64)
        k_mat = moge_npz["intrinsics_3x3"].astype(np.float64)
        masks = [np.asarray(Image.open(pilot_dir / gb["mask_rel"]).convert("L")) > 127 for gb in sc["gt_boxes"]]

        for seed in _seeds_for_scene(sc, seeds, subset_multi_seed_only):
            glb_paths = [
                work_dir / "hy3d_shapes" / f"seed_{seed}" / f"{sid}__{idx:02d}_{gb['label']}.glb"
                for idx, gb in enumerate(sc["gt_boxes"])
            ]
            objs_spec = []
            for idx, (gb, m_bool, gp) in enumerate(zip(sc["gt_boxes"], masks, glb_paths)):
                oa_yaw = None
                if idx in oa_by_idx and float(oa_by_idx[idx].get("confidence", 0.0)) >= 0.35:
                    # Convert camera-relative Orient-Anything azimuth to world yaw around +Z
                    oa_yaw = (180.0 - float(oa_by_idx[idx]["azimuth_deg"])) % 360.0
                objs_spec.append(
                    {
                        "name": gb["name"],
                        "label": gb["label"],
                        "mesh_or_path": gp,
                        "mask_2d": m_bool,
                        "orient_anything_yaw_deg": oa_yaw,
                        "support_z_base": 0.0,
                    }
                )

            shared_overhead = float(moge_meta.get("wall_sec", 0.0)) + float(oa_data.get("wall_sec", 0.0)) + float(
                hy3d_timings.get(f"{sid}__seed_{seed}", 0.0)
            )
            for dof, sys_tag in dof_pairs:
                out_json = work_dir / "predictions" / sys_tag / f"seed_{seed}" / f"{sid}.json"
                if out_json.exists():
                    continue
                t0 = time.perf_counter()
                solved = solve_scene_poses(
                    objects=objs_spec,
                    points_world_map=pts_w,
                    valid_point_mask=vmask,
                    cam_to_world_4x4=c2w,
                    intrinsics_3x3=k_mat,
                    dof=dof,
                )
                solver_sec = time.perf_counter() - t0
                boxes = [s.to_oriented_box(symmetry="4way", front_axis_verified=False) for s in solved]
                world_meshes = [_place_unit_glb_into_world_trimesh(gp, b) for gp, b in zip(glb_paths, boxes)]
                _save_prediction_bundle(
                    work_dir=work_dir,
                    system=sys_tag,
                    seed=seed,
                    scene_id=sid,
                    is_metric=True,
                    wall_sec=shared_overhead + solver_sec,
                    boxes=boxes,
                    world_meshes=world_meshes,
                    extra={
                        "solver_only_sec": round(solver_sec, 4),
                        "shared_backbone_sec": round(shared_overhead, 4),
                        # Cleanup changes centers only, so these allow re-scoring other cleanup rules offline
                        "raw_centers": [[round(float(v), 5) for v in (s.raw_center_xyz or s.center_xyz)] for s in solved],
                    },
                )
            print(f"[Stage D] Completed {[t for _, t in dof_pairs]} for {sid} (seed={seed})")


# ---------------------------------------------------------------------------
# Stage 4: System A (`Phase 13` `7B` LoRA VLM + Shared HY3D Shapes + Fixed Rotation)
# ---------------------------------------------------------------------------
def run_stage_system_a(
    pilot_dir: Path,
    work_dir: Path,
    seeds: Sequence[int],
    adapter_dir: str,
    shard_index: int = 0,
    num_shards: int = 1,
    subset_multi_seed_only: bool = False,
    subset_only: bool = False,
) -> None:
    import torch
    from unsloth import FastVisionModel
    from blender_env.scene_graph_tools import ATOMIC_TOOL_SYSTEM_PROMPT, DeclarativeSceneGraph, parse_atomic_tool_calls
    from blender_env.vision_priors import MetricDepthPriorExtractor, format_geometry_prior_for_prompt

    manifest = json.loads((pilot_dir / "pilot_manifest.json").read_text(encoding="utf-8"))
    shard_scenes = _select_shard_scenes(manifest, shard_index, num_shards)
    if subset_only:
        shard_scenes = [s for s in shard_scenes if bool(s.get("is_multi_seed_subset", True))]
    if not shard_scenes:
        print("[Stage A] No scenes assigned to this shard; skipping.")
        return
    hy3d_timings_p = work_dir / "hy3d_shapes" / "hy3d_timings.json"
    hy3d_timings = json.loads(hy3d_timings_p.read_text(encoding="utf-8")) if hy3d_timings_p.exists() else {}

    prior_ext = MetricDepthPriorExtractor(mock_mode=False)
    priors_by_sid: dict[str, dict[str, Any]] = {}
    for sc in shard_scenes:
        sid = sc["scene_id"]
        img = Image.open(pilot_dir / sc["photo_rel"]).convert("RGB")
        w, h = img.size
        dets = [
            {
                "label": gb["label"],
                "bbox_2d": [
                    int(round(gb["bbox_2d_px"][0] / w * 1000)),
                    int(round(gb["bbox_2d_px"][1] / h * 1000)),
                    int(round(gb["bbox_2d_px"][2] / w * 1000)),
                    int(round(gb["bbox_2d_px"][3] / h * 1000)),
                ],
            }
            for gb in sc["gt_boxes"]
        ]
        priors_by_sid[sid] = prior_ext.analyze_photo(img, detections=dets)
    prior_ext.offload()
    _free_cuda()

    print(f"[Stage A] Loading Phase 13 7B LoRA adapter from {adapter_dir} ({len(shard_scenes)} scenes) ...")
    model, processor = FastVisionModel.from_pretrained(model_name=adapter_dir, load_in_4bit=True)
    FastVisionModel.for_inference(model)
    if hasattr(processor, "image_processor") and hasattr(processor.image_processor, "size"):
        processor.image_processor.size["shortest_edge"] = 256 * 256
        processor.image_processor.size["longest_edge"] = 384 * 384
    device = next(model.parameters()).device

    for sc in shard_scenes:
        sid = sc["scene_id"]
        for seed in _seeds_for_scene(sc, seeds, subset_multi_seed_only):
            out_json = work_dir / "predictions" / "A_phase13_7b" / f"seed_{seed}" / f"{sid}.json"
            if out_json.exists():
                continue

            img = Image.open(pilot_dir / sc["photo_rel"]).convert("RGB")
            priors = priors_by_sid[sid]
            glb_paths = [
                work_dir / "hy3d_shapes" / f"seed_{seed}" / f"{sid}__{idx:02d}_{gb['label']}.glb"
                for idx, gb in enumerate(sc["gt_boxes"])
            ]

            priors_for_seed = dict(priors)
            objs_for_seed = []
            for idx, (gb, gp) in enumerate(zip(sc["gt_boxes"], glb_paths)):
                o3 = dict(priors["objects_3d"][idx]) if idx < len(priors.get("objects_3d", [])) else {"label": gb["label"]}
                o3["glb_path"] = str(gp)
                o3["name"] = gb["name"]
                objs_for_seed.append(o3)
            priors_for_seed["objects_3d"] = objs_for_seed
            prior_block = format_geometry_prior_for_prompt(priors_for_seed)
            user_prompt = (
                "Reconstruct this indoor photograph into a 3D Blender scene using `set_environment` and `upsert_object` "
                "for EVERY listed pre-generated Hunyuan3D-2 `.glb` object (`kind='glb'`, adjusting `xy`, `target_height_m`, "
                "and `rot_z_deg` to match the photograph), then call `finish_scene`.\n\n"
                f"{prior_block}"
            )
            msgs = [
                {"role": "system", "content": [{"type": "text", "text": ATOMIC_TOOL_SYSTEM_PROMPT}]},
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user_prompt}]},
            ]
            prompt_str = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[prompt_str], images=[img], return_tensors="pt")
            inputs = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inputs.items()}

            torch.manual_seed(3000 + seed)
            t0 = time.perf_counter()
            with torch.inference_mode():
                out_ids = model.generate(
                    **inputs,
                    max_new_tokens=1024,
                    do_sample=(seed > 0),
                    temperature=0.65 if seed > 0 else 1.0,
                    top_p=0.92 if seed > 0 else 1.0,
                )
            vlm_sec = time.perf_counter() - t0
            raw_text = processor.decode(out_ids[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)

            sg = DeclarativeSceneGraph()
            for call in parse_atomic_tool_calls(raw_text):
                if call["name"] == "set_environment":
                    sg.apply_set_environment(call.get("arguments", {}))
                elif call["name"] == "upsert_object":
                    sg.apply_upsert_object(call.get("arguments", {}))

            # Map VLM predictions back to the shared `.glb` list by source filename, name, or index
            vlm_objs = list(sg.objects.values())
            used_vlm_names: set[str] = set()
            boxes: list[OrientedBox3D] = []
            world_meshes: list[trimesh.Trimesh] = []
            for idx, (gb, gp) in enumerate(zip(sc["gt_boxes"], glb_paths)):
                _pts, _n, unit_ext = load_canonical_mesh_samples(gp, n_samples=400)
                matched = None
                for v_name, v_obj in sg.objects.items():
                    if v_name in used_vlm_names:
                        continue
                    src_base = Path(str(v_obj.get("source", ""))).name
                    if src_base == gp.name or v_name == gb["name"]:
                        matched = v_obj
                        used_vlm_names.add(v_name)
                        break
                if matched is None and idx < len(vlm_objs) and vlm_objs[idx]["name"] not in used_vlm_names:
                    matched = vlm_objs[idx]
                    used_vlm_names.add(matched["name"])
                if matched is not None:
                    xy = matched["xy"]
                    th = float(matched["target_height_m"])
                    zb = float(matched["z_base"])
                    yaw = float(matched["rot_z_deg"]) % 360.0
                else:
                    o3 = priors["objects_3d"][idx] if idx < len(priors.get("objects_3d", [])) else {}
                    xy = o3.get("est_xy_m", [0.0, 0.6])
                    th = float(o3.get("est_height_m", 0.85))
                    zb = 0.0
                    yaw = 0.0
                ext = (float(unit_ext[0] * th), float(unit_ext[1] * th), float(unit_ext[2] * th))
                b = OrientedBox3D(
                    center=(float(xy[0]), float(xy[1]), zb + 0.5 * ext[2]),
                    extents=ext,
                    yaw_deg=yaw,
                    label=gb["label"],
                    symmetry="4way",
                    front_axis_verified=False,
                )
                boxes.append(b)
                world_meshes.append(_place_unit_glb_into_world_trimesh(gp, b))

            hy_sec = float(hy3d_timings.get(f"{sid}__seed_{seed}", 0.0))
            _save_prediction_bundle(
                work_dir=work_dir,
                system="A_phase13_7b",
                seed=seed,
                scene_id=sid,
                is_metric=True,
                wall_sec=hy_sec + vlm_sec,
                boxes=boxes,
                world_meshes=world_meshes,
                extra={"vlm_only_sec": round(vlm_sec, 4), "parsed_objects": len(sg.objects)},
            )
            print(f"[Stage A] {sid} (seed={seed}): vlm={vlm_sec:.2f}s parsed={len(sg.objects)}/{len(sc['gt_boxes'])}")

    del model
    _free_cuda()


# ---------------------------------------------------------------------------
# Stage 5: System B (`VAST-AI/MIDI-3D`, non-metric multi-object diffusion)
# ---------------------------------------------------------------------------
def run_stage_midi(
    pilot_dir: Path,
    work_dir: Path,
    seeds: Sequence[int],
    midi_repo_dir: Path,
    shard_index: int = 0,
    num_shards: int = 1,
    subset_multi_seed_only: bool = False,
) -> None:
    import torch

    sys.path.insert(0, str(midi_repo_dir))
    from scripts.inference_midi import prepare_pipeline, run_midi

    manifest = json.loads((pilot_dir / "pilot_manifest.json").read_text(encoding="utf-8"))
    shard_scenes = _select_shard_scenes(manifest, shard_index, num_shards)
    print(f"[Stage MIDI] Loading VAST-AI/MIDI-3D pipeline (bfloat16, {len(shard_scenes)} scenes) ...")
    pipe = prepare_pipeline("cuda", torch.bfloat16)

    # Map MIDI Y-up -> Z-up (+90 deg around X)
    rot_x90 = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    for sc in shard_scenes:
        sid = sc["scene_id"]
        for seed in _seeds_for_scene(sc, seeds, subset_multi_seed_only):
            out_json = work_dir / "predictions" / "B_midi" / f"seed_{seed}" / f"{sid}.json"
            if out_json.exists():
                continue

            rgb_p = str(pilot_dir / sc["photo_rel"])
            seg_p = str(pilot_dir / sc["seg_map_rel"])
            t0 = time.perf_counter()
            tm_scene = run_midi(
                pipe,
                rgb_image=rgb_p,
                seg_image=seg_p,
                seed=42 + seed,
                num_inference_steps=50,
                guidance_scale=7.0,
                do_image_padding=True,
            )
            dt = time.perf_counter() - t0

            geoms = list(tm_scene.geometry.values())
            boxes: list[OrientedBox3D] = []
            world_meshes: list[trimesh.Trimesh] = []
            for idx, m in enumerate(geoms):
                mc = m.copy()
                mc.apply_transform(rot_x90)
                lbl = sc["gt_boxes"][idx]["label"] if idx < len(sc["gt_boxes"]) else "object"
                boxes.append(fit_gravity_aligned_obb_from_mesh(mc, label=lbl))
                world_meshes.append(mc)

            _save_prediction_bundle(
                work_dir=work_dir,
                system="B_midi",
                seed=seed,
                scene_id=sid,
                is_metric=False,
                wall_sec=dt,
                boxes=boxes,
                world_meshes=world_meshes,
            )
            print(f"[Stage MIDI] {sid} (seed={seed}): {dt:.2f}s | {len(world_meshes)} meshes")

    del pipe
    _free_cuda()


# ---------------------------------------------------------------------------
# Stage 6: Systems C0 & C1 (`facebook/sam-3d-objects` Raw & Contact-Cleaned)
# ---------------------------------------------------------------------------
def run_stage_sam3d(
    pilot_dir: Path,
    work_dir: Path,
    seeds: Sequence[int],
    sam3d_repo_dir: Path,
    ckpt_config_path: Path,
    shard_index: int = 0,
    num_shards: int = 1,
    subset_multi_seed_only: bool = False,
) -> None:
    import torch
    from pytorch3d.transforms import quaternion_to_matrix

    os.environ["LIDRA_SKIP_INIT"] = "true"
    if "CONDA_PREFIX" in os.environ and "CUDA_HOME" not in os.environ:
        os.environ["CUDA_HOME"] = os.environ["CONDA_PREFIX"]

    sys.path.insert(0, str(sam3d_repo_dir))
    sys.path.insert(0, str(sam3d_repo_dir / "notebook"))
    from inference import Inference
    from sam3d_objects.data.dataset.tdfy.transforms_3d import compose_transform

    manifest = json.loads((pilot_dir / "pilot_manifest.json").read_text(encoding="utf-8"))
    shard_scenes = _select_shard_scenes(manifest, shard_index, num_shards)
    print(f"[Stage SAM3D] Loading facebook/sam-3d-objects from {ckpt_config_path} ({len(shard_scenes)} scenes) ...")
    sam3d_inf = Inference(str(ckpt_config_path), compile=False)

    zup_to_yup = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64)

    for sc in shard_scenes:
        sid = sc["scene_id"]
        for seed in _seeds_for_scene(sc, seeds, subset_multi_seed_only):
            c0_json = work_dir / "predictions" / "C0_sam3d_raw" / f"seed_{seed}" / f"{sid}.json"
            c1_json = work_dir / "predictions" / "C1_sam3d_cleaned" / f"seed_{seed}" / f"{sid}.json"
            if c0_json.exists() and c1_json.exists():
                continue

            moge_npz = np.load(work_dir / "moge_cache" / f"{sid}.npz")
            c2w_cv = moge_npz["cam_to_world_4x4"].astype(np.float64)
            pts_w_moge2 = moge_npz["points_world"].astype(np.float64)
            vmask_moge2 = moge_npz["valid_mask"].astype(bool)
            t_cam_w = c2w_cv[:3, 3]
            r_c2w = c2w_cv[:3, :3]

            img_np = np.asarray(Image.open(pilot_dir / sc["photo_rel"]).convert("RGB"), dtype=np.uint8)
            c0_boxes: list[OrientedBox3D] = []
            c0_meshes: list[trimesh.Trimesh] = []
            c0_cam_verts: list[np.ndarray] = []
            scale_ratios: list[float] = []
            t_scene = 0.0

            for idx, gb in enumerate(sc["gt_boxes"]):
                mask_bool = np.asarray(Image.open(pilot_dir / gb["mask_rel"]).convert("L")) > 127
                t0 = time.perf_counter()
                out = sam3d_inf(img_np, mask_bool, seed=42 + seed * 17 + idx)
                t_scene += time.perf_counter() - t0

                glb_mesh = out.get("glb")
                if glb_mesh is None:
                    # Fallback if decoder emitted Gaussian splat centers only
                    gs = out["gaussian"][0]
                    pts_loc = gs.get_xyz.detach().float().cpu().numpy()
                    glb_mesh = trimesh.convex.convex_hull(pts_loc)
                else:
                    glb_mesh = glb_mesh.copy()

                # Apply Meta's exact local->PyTorch3D camera transform (`layout_post_optimization_utils.py:get_mesh`)
                v_yup = np.asarray(glb_mesh.vertices, dtype=np.float64) @ zup_to_yup.T
                v_t = torch.from_numpy(v_yup).float().to(out["translation"].device)
                r_l2c = quaternion_to_matrix(out["rotation"])
                tfm = compose_transform(scale=out["scale"], rotation=r_l2c, translation=out["translation"])
                v_p3d = tfm.transform_points(v_t.unsqueeze(0))[0].detach().float().cpu().numpy()

                # PyTorch3D cam (+X left, +Y up, +Z fwd) -> OpenCV cam (+X right, +Y down, +Z fwd)
                v_cv3 = np.stack([-v_p3d[:, 0], -v_p3d[:, 1], v_p3d[:, 2]], axis=1).astype(np.float64)
                c0_cam_verts.append(v_cv3)

                # Ratio between Layer-1 MoGe-2 metric camera distance and SAM3D's internal MoGe-1 SSI camera distance
                m_valid = mask_bool & vmask_moge2
                if int(m_valid.sum()) >= 16:
                    d_moge2 = float(np.median(np.linalg.norm(pts_w_moge2[m_valid] - t_cam_w[None, :], axis=1)))
                    d_sam3d = float(np.median(np.linalg.norm(v_cv3, axis=1)))
                    if d_moge2 > 1e-3 and d_sam3d > 1e-3:
                        scale_ratios.append(d_moge2 / d_sam3d)

                v_world = v_cv3 @ r_c2w.T + t_cam_w[None, :]
                glb_mesh.vertices = v_world

                c0_meshes.append(glb_mesh)
                c0_boxes.append(fit_gravity_aligned_obb_from_mesh(glb_mesh, label=gb["label"]))

            # Raw SAM 3D Objects uses ScaleShiftInvariant MoGe-1 (`Ruicheng/moge-vitl`), so is_metric=False
            _save_prediction_bundle(
                work_dir=work_dir,
                system="C0_sam3d_raw",
                seed=seed,
                scene_id=sid,
                is_metric=False,
                wall_sec=t_scene,
                boxes=c0_boxes,
                world_meshes=c0_meshes,
            )

            # System C1: calibrate SAM3D's global MoGe-1 SSI scale to Layer-1 MoGe-2 metric scale (is_metric=True),
            # then apply physics-only floor interpenetration & horizontal collision cleanup (preserving elevated fixtures).
            t_c1 = time.perf_counter()
            s_cal = float(np.median(scale_ratios)) if scale_ratios else 1.0
            c1_metric_meshes: list[trimesh.Trimesh] = []
            c1_raw_metric_boxes: list[OrientedBox3D] = []
            for m0, v_cv3, gb in zip(c0_meshes, c0_cam_verts, sc["gt_boxes"]):
                m_met = m0.copy()
                m_met.vertices = (s_cal * v_cv3) @ r_c2w.T + t_cam_w[None, :]
                c1_metric_meshes.append(m_met)
                c1_raw_metric_boxes.append(fit_gravity_aligned_obb_from_mesh(m_met, label=gb["label"]))

            c1_boxes = cleanup_contact_and_extents(
                c1_raw_metric_boxes,
                floor_z=0.0,
                snap_floor_tol_m=0.04,
                max_floating_drop_m=0.0,
            )
            c1_meshes: list[trimesh.Trimesh] = []
            for m_met, b0_met, b1 in zip(c1_metric_meshes, c1_raw_metric_boxes, c1_boxes):
                m1 = m_met.copy()
                delta = np.asarray(b1.center, dtype=np.float64) - np.asarray(b0_met.center, dtype=np.float64)
                m1.apply_translation(delta)
                c1_meshes.append(m1)
            dt_c1 = time.perf_counter() - t_c1

            _save_prediction_bundle(
                work_dir=work_dir,
                system="C1_sam3d_cleaned",
                seed=seed,
                scene_id=sid,
                is_metric=True,
                wall_sec=t_scene + dt_c1,
                boxes=c1_boxes,
                world_meshes=c1_meshes,
                extra={"cleanup_only_sec": round(dt_c1, 5), "moge2_global_scale_factor": round(s_cal, 4)},
            )
            print(f"[Stage SAM3D] {sid} (seed={seed}): {t_scene:.2f}s ({len(c0_meshes)} objects -> C0 & C1 saved)")


# ---------------------------------------------------------------------------
# Stage 7: Unified Evaluation, Shard Aggregation, Bootstrap CIs, & S1 Gate
# ---------------------------------------------------------------------------
def _summarize_per_scene_records(
    per_scene_by_system: dict[str, dict[str, list[dict[str, Any]]]],
    dataset_filter: Optional[str] = None,
) -> dict[str, Any]:
    from benchmarks.run_s1_bakeoff import compute_paired_bootstrap_margins

    filtered: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for sys_name, by_sid in per_scene_by_system.items():
        sub = {
            sid: [r for r in runs if (dataset_filter is None or r.get("dataset") == dataset_filter)]
            for sid, runs in by_sid.items()
        }
        filtered[sys_name] = {sid: runs for sid, runs in sub.items() if runs}

    summaries: dict[str, Any] = {}
    for sys_name, by_sid in sorted(filtered.items()):
        runs = [r for sr in by_sid.values() for r in sr]
        if not runs:
            continue
        metric_scales = [r["unaligned_scale_error_pct"] for r in runs if r.get("unaligned_scale_error_pct") is not None]
        yaws = [r["yaw_error_deg"] for r in runs if r.get("yaw_error_deg") is not None]
        midi_f1s = [r["midi_native_fscore_tau01"] for r in runs if r.get("midi_native_fscore_tau01") is not None]
        walls = [float(r["wall_sec"]) for r in runs if r.get("wall_sec") is not None]
        summaries[sys_name] = {
            "runs_count": len(runs),
            "scenes_count": len(by_sid),
            "mean_aligned_box_iou": round(float(np.mean([r["aligned_mean_box_iou"] for r in runs])), 4),
            "mean_aligned_box_f1_at_25": round(float(np.mean([r["aligned_box_f1_at_25"] for r in runs])), 4),
            "mean_fscore_5cm": round(float(np.mean([r["aligned_fscore_5cm"] for r in runs])), 4),
            "mean_fscore_10cm": round(float(np.mean([r["aligned_fscore_10cm"] for r in runs])), 4),
            "mean_chamfer_l1_m": round(float(np.mean([r["aligned_chamfer_l1_m"] for r in runs])), 4),
            "mean_yaw_error_deg": round(float(np.mean(yaws)), 2) if yaws else None,
            "mean_midi_native_fscore_tau01": round(float(np.mean(midi_f1s)), 4) if midi_f1s else None,
            "mean_unaligned_scale_error_pct": round(float(np.mean(metric_scales)), 2) if metric_scales else None,
            "mean_wall_sec_per_scene": round(float(np.mean(walls)), 3) if walls else None,
        }

    non_empty = {k: v for k, v in filtered.items() if v}
    bootstrap = compute_paired_bootstrap_margins(non_empty) if len(non_empty) >= 2 else {}
    return {"system_summaries": summaries, "bootstrap_and_margins": bootstrap}


# Mira-Scene trained on 582 of the 619 houses in MIDI's 3D-FRONT test split; these rooms are in the other houses
MIRA_UNSEEN_ROOMS = json.loads((REPO_ROOT / "benchmarks" / "mira_unseen_3dfront_rooms.json").read_text(encoding="utf-8"))["rooms"]


def systems_trained_on_3dfront_scenes(scene_ids: Iterable[str]) -> tuple[str, ...]:
    """Return `E_mira` if any scored 3D-FRONT room is in a house from Mira-Scene's training data."""
    unseen = {"3dfront_" + r.replace("/", "__") for r in MIRA_UNSEEN_ROOMS}
    return ("E_mira",) if any(s.startswith("3dfront_") and s not in unseen for s in scene_ids) else ()


# Superiority over A and B: locked from the S1.1 pilot. Non-inferiority to C0 and E: about 10% of C0's pilot score, because the
# superiority margins would let a system lose a quarter of C0's Box IoU and still count as "no worse".
SUPERIORITY_MARGINS = {"aligned_mean_box_iou": 0.127, "vis_fscore_5cm": 0.167}
NON_INFERIORITY_MARGINS = {"aligned_mean_box_iou": 0.05, "vis_fscore_5cm": 0.03}


def evaluate_s1_gate(bootstrap: dict[str, Any], excluded: Sequence[str] = ()) -> dict[str, Any]:
    """Check each backbone candidate against the plan's S1 gate: beat A and B, and be no worse than the best open systems.

    Missing comparisons are reported as `None`, never as a pass. `excluded` systems trained on the test scenes, so they are
    neither candidates nor references.
    """
    pairs = bootstrap.get("paired_bootstrap_95ci", {})

    def diff(cand: str, base: str, metric: str) -> Optional[tuple[float, float]]:
        """Return `(mean_diff, ci95_low)` for `cand - base`, whichever way round the pair was stored."""
        fwd = pairs.get(f"{cand}_minus_{base}", {}).get(metric)
        if fwd:
            return fwd["mean_diff"], fwd["ci95_low"]
        rev = pairs.get(f"{base}_minus_{cand}", {}).get(metric)
        return (-rev["mean_diff"], -rev["ci95_high"]) if rev else None

    out: dict[str, Any] = {}
    for cand in ("C1_sam3d_cleaned", "D_5dof", "E_mira"):
        if cand in excluded:
            continue
        checks: dict[str, Optional[bool]] = {}
        for metric, margin in SUPERIORITY_MARGINS.items():
            for base in ("A_phase13_7b", "B_midi"):
                d = diff(cand, base, metric)
                checks[f"beats_{base}:{metric}"] = None if d is None else bool(d[0] > margin and d[1] > 0.0)
        for metric, margin in NON_INFERIORITY_MARGINS.items():
            for ref in ("C0_sam3d_raw", "E_mira"):
                if ref == cand or ref in excluded:
                    continue
                d = diff(cand, ref, metric)
                checks[f"no_worse_than_{ref}:{metric}"] = None if d is None else bool(d[1] > -margin)
        vals = list(checks.values())
        passed = False if False in vals else (None if None in vals else True)
        out[cand] = {"passed": passed, "checks": checks}
    return out


def _finalize_s1_report(
    per_scene_by_system: dict[str, dict[str, list[dict[str, Any]]]],
    benchmark_name: str,
    seeds: Sequence[int],
    out_p: Path,
) -> dict[str, Any]:
    overall = _summarize_per_scene_records(per_scene_by_system, dataset_filter=None)
    hs_block = _summarize_per_scene_records(per_scene_by_system, dataset_filter="hypersim")
    tf_block = _summarize_per_scene_records(per_scene_by_system, dataset_filter="3d_front")

    trained = systems_trained_on_3dfront_scenes({sid for by_sid in per_scene_by_system.values() for sid in by_sid})
    ov_sum = overall["system_summaries"]
    report = {
        "dataset": benchmark_name,
        "seeds": list(seeds),
        "system_summaries": ov_sum,
        "bootstrap_and_margins": overall["bootstrap_and_margins"],
        "by_benchmark": {
            "hypersim": hs_block,
            "3d_front": tf_block,
        },
        "s1_gate": {
            "hypersim": evaluate_s1_gate(hs_block["bootstrap_and_margins"]),
            "3d_front": evaluate_s1_gate(tf_block["bootstrap_and_margins"], excluded=trained),
        },
        "excluded_from_3d_front_gate": list(trained),
        "per_scene_results": per_scene_by_system,
    }
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\n=== {benchmark_name.upper()} OVERALL SUMMARY ===")
    for k, v in ov_sum.items():
        yaw_str = f" | YawErr={v['mean_yaw_error_deg']:.1f}deg" if v.get("mean_yaw_error_deg") is not None else ""
        print(
            f"  {k:<20} | Scenes={v['scenes_count']:2d} (runs={v['runs_count']:3d}) "
            f"| BoxIoU={v['mean_aligned_box_iou']:.4f} | F1@5cm={v['mean_fscore_5cm']:.4f} "
            f"| F1@10cm={v['mean_fscore_10cm']:.4f} | Chamfer={v['mean_chamfer_l1_m']*100:.1f}cm"
            f"{yaw_str} | sec/scene={v['mean_wall_sec_per_scene']:.2f}s"
        )
    for ds_label, blk in (("HYPERSIM (Visible-Surface + Metric Scale)", hs_block), ("3D-FRONT (Full-Surface + Verified Yaw)", tf_block)):
        if blk["system_summaries"]:
            print(f"\n--- {ds_label} ---")
            for k, v in blk["system_summaries"].items():
                extra = ""
                if v.get("mean_unaligned_scale_error_pct") is not None:
                    extra += f" | ScaleErr={v['mean_unaligned_scale_error_pct']:.1f}%"
                if v.get("mean_yaw_error_deg") is not None:
                    extra += f" | YawErr={v['mean_yaw_error_deg']:.1f}deg"
                if v.get("mean_midi_native_fscore_tau01") is not None:
                    extra += f" | MIDI_F1@0.1={v['mean_midi_native_fscore_tau01']:.4f}"
                print(
                    f"  {k:<20} | Scenes={v['scenes_count']:2d} | BoxIoU={v['mean_aligned_box_iou']:.4f} "
                    f"| F1@5cm={v['mean_fscore_5cm']:.4f} | F1@10cm={v['mean_fscore_10cm']:.4f} "
                    f"| Chamfer={v['mean_chamfer_l1_m']*100:.1f}cm{extra}"
                )
    for ds, cands in report["s1_gate"].items():
        for cand, g in cands.items():
            print(f"[S1 Gate] {ds:<9} {cand:<18} passed={g['passed']}")
    print(f"\nSaved report -> {out_p}")
    return report


def run_stage_evaluate(
    pilot_dir: Path,
    work_dir: Path,
    seeds: Sequence[int],
    shard_index: int = 0,
    num_shards: int = 1,
    subset_multi_seed_only: bool = False,
    enforce_pilot_exclusion: bool = False,
) -> dict[str, Any]:
    manifest = json.loads((pilot_dir / "pilot_manifest.json").read_text(encoding="utf-8"))
    shard_scenes = _select_shard_scenes(manifest, shard_index, num_shards)
    pilot_excl_p = (REPO_ROOT / "outputs" / "s0_audit" / "s1_pilot_scene_ids.json") if enforce_pilot_exclusion else None
    check_ids = [s["scene_id"] for s in shard_scenes] + [s["raw_scene_name"] for s in shard_scenes if "raw_scene_name" in s]
    assert_disjoint_scene_ids(check_ids, pilot_ids_path=pilot_excl_p)

    pred_root = work_dir / "predictions"
    systems = sorted([d.name for d in pred_root.iterdir() if d.is_dir()]) if pred_root.exists() else []
    if not systems:
        raise RuntimeError(f"No system predictions found under {pred_root}")

    per_scene_by_system: dict[str, dict[str, list[dict[str, Any]]]] = {s: {} for s in systems}

    for sc_idx, sc in enumerate(shard_scenes):
        sid = sc["scene_id"]
        ds_name = str(sc.get("dataset", "hypersim")).strip().lower()
        is_metric_gt = bool(sc.get("is_metric_gt", ds_name == "hypersim"))
        pts_rel = sc.get("gt_points_rel") or sc.get("gt_visible_points_rel")
        gt_pts = np.load(pilot_dir / pts_rel).astype(np.float64)
        c2w_gl = np.asarray(sc["cam_to_world_opengl_4x4"], dtype=np.float64)
        proj_gl = np.asarray(sc["proj_opengl_4x4"], dtype=np.float64)
        gt_boxes = [
            OrientedBox3D(
                center=tuple(gb["center"]),
                extents=tuple(gb["extents"]),
                yaw_deg=float(gb["yaw_deg"]),
                label=str(gb["label"]),
                symmetry=str(gb.get("symmetry", "4way")),
                front_axis_verified=bool(gb.get("front_axis_verified", False)),
            )
            for gb in sc["gt_boxes"]
        ]

        sc_seeds = _seeds_for_scene(sc, seeds, subset_multi_seed_only)
        for sys_name in systems:
            for seed in sc_seeds:
                p_json = pred_root / sys_name / f"seed_{seed}" / f"{sid}.json"
                if not p_json.exists():
                    continue
                pdata = json.loads(p_json.read_text(encoding="utf-8"))

                pred_boxes: list[OrientedBox3D] = []
                pred_meshes: list[trimesh.Trimesh] = []
                for obj in pdata["objects"]:
                    loaded = trimesh.load(str(work_dir / obj["mesh_rel"]), force="mesh")
                    if isinstance(loaded, trimesh.Scene):
                        loaded = loaded.to_geometry() if hasattr(loaded, "to_geometry") else loaded.dump(concatenate=True)
                    pred_meshes.append(loaded)
                    if ds_name == "3d_front":
                        # Extract canonical backrest/headboard front yaw identically across all 5 systems from mesh geometry
                        pred_boxes.append(
                            fit_gravity_aligned_obb_from_mesh(
                                loaded,
                                label=str(obj["label"]),
                                extract_semantic_front=True,
                            )
                        )
                    else:
                        pred_boxes.append(
                            OrientedBox3D(
                                center=tuple(obj["center"]),
                                extents=tuple(obj["extents"]),
                                yaw_deg=float(obj["yaw_deg"]),
                                label=str(obj["label"]),
                                symmetry="4way",
                                front_axis_verified=False,
                            )
                        )

                tm_scene = trimesh.Scene(pred_meshes)
                cat_mesh = tm_scene.to_geometry() if hasattr(tm_scene, "to_geometry") else tm_scene.dump(concatenate=True)
                pred_surf_pts = (
                    np.asarray(trimesh.sample.sample_surface(cat_mesh, 12000, seed=19)[0], dtype=np.float64)
                    if len(cat_mesh.faces) > 0
                    else np.zeros((0, 3), dtype=np.float64)
                )

                corrs = [(i, i) for i in range(len(gt_boxes))] if len(pred_boxes) == len(gt_boxes) else None
                res = evaluate_scene_reconstruction(
                    scene_id=sid,
                    dataset=ds_name,
                    pred_boxes=pred_boxes,
                    gt_boxes=gt_boxes,
                    pred_points=pred_surf_pts,
                    gt_points=gt_pts,
                    is_metric_prediction=bool(pdata["is_metric_prediction"]) and is_metric_gt,
                    correspondence_indices=corrs,
                    pilot_ids_path=pilot_excl_p,
                )

                rec = {
                    **res.to_dict(),
                    "seed": seed,
                    "wall_sec": pdata["wall_sec"],
                }

                if ds_name == "hypersim":
                    sim3 = estimate_scene_sim3(
                        pred_boxes=pred_boxes,
                        gt_boxes=gt_boxes,
                        pred_pts=pred_surf_pts,
                        gt_pts=gt_pts,
                        correspondence_indices=corrs,
                    )
                    aligned_meshes = []
                    for pm in pred_meshes:
                        pmc = pm.copy()
                        pmc.vertices = sim3.apply_points(np.asarray(pmc.vertices, dtype=np.float64))
                        aligned_meshes.append(pmc)
                    vis_pred_pts = sample_visible_surface_from_trimesh(
                        trimesh.Scene(aligned_meshes),
                        cam_to_world_4x4=c2w_gl,
                        proj_4x4=proj_gl,
                        width=200,
                        height=150,
                    )
                    if len(vis_pred_pts) < 32 and len(pred_surf_pts) > 0:
                        vis_pred_pts = sim3.apply_points(pred_surf_pts)
                    vis_pc = compute_pointcloud_metrics(vis_pred_pts, gt_pts)
                    rec["aligned_fscore_5cm"] = round(vis_pc["fscore_5cm"], 5)
                    rec["aligned_fscore_10cm"] = round(vis_pc["fscore_10cm"], 5)
                    rec["aligned_chamfer_l1_m"] = round(vis_pc["chamfer_l1_m"], 5)
                    rec["vis_fscore_5cm"] = round(vis_pc["fscore_5cm"], 5)
                    rec["vis_fscore_10cm"] = round(vis_pc["fscore_10cm"], 5)
                    rec["vis_chamfer_l1_m"] = round(vis_pc["chamfer_l1_m"], 5)
                else:
                    # 3D-FRONT: full-scene surface F-score & Chamfer (already in res), plus MIDI native [-1,1]^3 tau=0.1 F-score
                    sim3 = estimate_scene_sim3(
                        pred_boxes=pred_boxes,
                        gt_boxes=gt_boxes,
                        pred_pts=pred_surf_pts,
                        gt_pts=gt_pts,
                        correspondence_indices=corrs,
                    )
                    al_pts = sim3.apply_points(pred_surf_pts) if len(pred_surf_pts) > 0 else pred_surf_pts
                    m_per_midi = float(sc.get("meters_per_midi_unit", 1.7))
                    tau_m = 0.10 * m_per_midi
                    tag = f"{int(round(tau_m * 100))}cm"
                    midi_pc = compute_pointcloud_metrics(al_pts, gt_pts, thresholds=(tau_m,))
                    rec["midi_native_fscore_tau01"] = round(midi_pc[f"fscore_{tag}"], 5)
                    rec["vis_fscore_5cm"] = rec["aligned_fscore_5cm"]
                    rec["vis_fscore_10cm"] = rec["aligned_fscore_10cm"]
                    rec["vis_chamfer_l1_m"] = rec["aligned_chamfer_l1_m"]

                per_scene_by_system[sys_name].setdefault(sid, []).append(rec)
        print(f"[Stage Eval {sc_idx+1}/{len(shard_scenes)}] Scored {sid} ({ds_name})")

    if num_shards > 1:
        shard_out = work_dir / f"shard_{shard_index}_of_{num_shards}_eval_records.json"
        shard_payload = {
            "benchmark": manifest.get("benchmark", manifest.get("dataset", "phase_s1_bakeoff")),
            "shard_index": shard_index,
            "num_shards": num_shards,
            "seeds": list(seeds),
            "per_scene_results": per_scene_by_system,
        }
        shard_out.write_text(json.dumps(shard_payload, indent=2), encoding="utf-8")
        print(f"[Stage Eval] Saved shard {shard_index}/{num_shards} records -> {shard_out}")
        return _finalize_s1_report(
            per_scene_by_system,
            benchmark_name=f"{shard_payload['benchmark']}_shard_{shard_index}_of_{num_shards}",
            seeds=seeds,
            out_p=work_dir / f"s1_shard_{shard_index}_report.json",
        )

    bname = str(manifest.get("benchmark") or manifest.get("dataset") or "hypersim_official_test_split_10scene_pilot")
    out_name = "s1_full_cloud_report.json" if enforce_pilot_exclusion else "s1_pilot_cloud_report.json"
    return _finalize_s1_report(per_scene_by_system, benchmark_name=bname, seeds=seeds, out_p=work_dir / out_name)


def run_stage_merge_shards(work_dir: Path, seeds: Sequence[int], out_report_name: str = "s1_full_cloud_report.json") -> dict[str, Any]:
    shard_files = sorted(work_dir.glob("shard_*_of_*_eval_records.json"))
    if not shard_files:
        raise RuntimeError(f"No shard_*_of_*_eval_records.json files found in {work_dir}")

    merged: dict[str, dict[str, list[dict[str, Any]]]] = {}
    bname = "phase_s1_full_80scene_bakeoff"
    for sf in shard_files:
        d = json.loads(sf.read_text(encoding="utf-8"))
        bname = str(d.get("benchmark", bname))
        for sys_name, by_sid in d["per_scene_results"].items():
            sys_bucket = merged.setdefault(sys_name, {})
            for sid, runs in by_sid.items():
                sys_bucket[sid] = runs
    print(f"[Merge Shards] Merged {len(shard_files)} shard files across systems={sorted(merged.keys())}")
    return _finalize_s1_report(merged, benchmark_name=bname, seeds=seeds, out_p=work_dir / out_report_name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase S1 Isolated Cloud Bake-Off Stage Runner")
    parser.add_argument("--stage", required=True, choices=("moge", "hy3d_orient", "system_d", "system_a", "midi", "sam3d", "mira", "evaluate", "merge_shards"))
    parser.add_argument("--pilot-dir", type=Path, default=Path("/workspace/s1_full_benchmark"))
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=str, default="0,1,2")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--subset-multi-seed-only", action="store_true", help="Run all seeds on 20-scene subset and seed 0 elsewhere")
    parser.add_argument("--system-a-subset-only", action="store_true", help="Cap System A at the 20-scene multi-seed subset")
    parser.add_argument("--dof-list", type=str, default="5,7", help="Comma-separated DoF solvers for System D (e.g. '5' in S1.2)")
    parser.add_argument("--enforce-pilot-exclusion", action="store_true", help="Assert zero overlap with S1.1 pilot IDs")
    parser.add_argument("--moge-model", type=str, default="microsoft/moge-2-vitl-normal")
    parser.add_argument("--hy3d-model", type=str, default="tencent/Hunyuan3D-2")
    parser.add_argument("--adapter-dir", type=str, default="/workspace/phase13_7b_adapter")
    parser.add_argument("--oa-repo-dir", type=Path, default=Path("/workspace/Orient-Anything"))
    parser.add_argument("--midi-repo-dir", type=Path, default=Path("/workspace/MIDI-3D"))
    parser.add_argument("--sam3d-repo-dir", type=Path, default=Path("/workspace/sam-3d-objects"))
    parser.add_argument("--sam3d-config", type=Path, default=Path("/workspace/sam-3d-objects/checkpoints/hf/pipeline.yaml"))
    parser.add_argument("--mira-repo-dir", type=Path, default=Path("/workspace/Mira-Scene"))
    parser.add_argument("--mira-ckpt-dir", type=Path, default=Path("/workspace/checkpoints/mira-scene/pipeline"))
    parser.add_argument("--sam3d-python", type=Path, default=Path("/workspace/venvs/sam3d/bin/python"))
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    dofs = [int(x.strip()) for x in args.dof_list.split(",") if x.strip()]
    args.work_dir.mkdir(parents=True, exist_ok=True)

    if args.stage == "moge":
        run_stage_moge(args.pilot_dir, args.work_dir, model_id=args.moge_model, shard_index=args.shard_index, num_shards=args.num_shards)
    elif args.stage == "hy3d_orient":
        run_stage_hy3d_and_orient(
            args.pilot_dir,
            args.work_dir,
            seeds=seeds,
            hy3d_model_id=args.hy3d_model,
            oa_repo_dir=args.oa_repo_dir,
            shard_index=args.shard_index,
            num_shards=args.num_shards,
            subset_multi_seed_only=args.subset_multi_seed_only,
        )
    elif args.stage == "system_d":
        run_stage_system_d(
            args.pilot_dir,
            args.work_dir,
            seeds=seeds,
            shard_index=args.shard_index,
            num_shards=args.num_shards,
            subset_multi_seed_only=args.subset_multi_seed_only,
            dof_list=dofs,
        )
    elif args.stage == "system_a":
        run_stage_system_a(
            args.pilot_dir,
            args.work_dir,
            seeds=seeds,
            adapter_dir=args.adapter_dir,
            shard_index=args.shard_index,
            num_shards=args.num_shards,
            subset_multi_seed_only=args.subset_multi_seed_only,
            subset_only=args.system_a_subset_only,
        )
    elif args.stage == "midi":
        run_stage_midi(
            args.pilot_dir,
            args.work_dir,
            seeds=seeds,
            midi_repo_dir=args.midi_repo_dir,
            shard_index=args.shard_index,
            num_shards=args.num_shards,
            subset_multi_seed_only=args.subset_multi_seed_only,
        )
    elif args.stage == "sam3d":
        run_stage_sam3d(
            args.pilot_dir,
            args.work_dir,
            seeds=seeds,
            sam3d_repo_dir=args.sam3d_repo_dir,
            ckpt_config_path=args.sam3d_config,
            shard_index=args.shard_index,
            num_shards=args.num_shards,
            subset_multi_seed_only=args.subset_multi_seed_only,
        )
    elif args.stage == "mira":
        from benchmarks.s1_mira_stage import run_stage_mira

        run_stage_mira(
            args.pilot_dir,
            args.work_dir,
            seeds=seeds,
            mira_repo_dir=args.mira_repo_dir,
            mira_ckpt_dir=args.mira_ckpt_dir,
            sam3d_python=args.sam3d_python,
            sam3d_repo_dir=args.sam3d_repo_dir,
            sam3d_config=args.sam3d_config,
            shard_index=args.shard_index,
            num_shards=args.num_shards,
            subset_multi_seed_only=args.subset_multi_seed_only,
        )
    elif args.stage == "evaluate":
        run_stage_evaluate(
            args.pilot_dir,
            args.work_dir,
            seeds=seeds,
            shard_index=args.shard_index,
            num_shards=args.num_shards,
            subset_multi_seed_only=args.subset_multi_seed_only,
            enforce_pilot_exclusion=args.enforce_pilot_exclusion,
        )
    elif args.stage == "merge_shards":
        run_stage_merge_shards(args.work_dir, seeds=seeds)


if __name__ == "__main__":
    main()
