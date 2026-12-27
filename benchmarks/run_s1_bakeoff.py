"""Phase S1 Geometry Bake-Off Runner & Paired-Bootstrap Margin† Calculator (`docs/SOTA_HYBRID_PLAN.md` §4 S1).

Evaluates Phase S1 systems on the exact same held-out scenes and shared 2D input masks, placing every system's
predicted 3D object meshes inside the **same Layer-1 Blender room, camera, and neutral light rig** (Plan §3.2
Two-Tier Rendering Rule #1) and scoring every system under the shared `Sim(3)` similarity alignment rule +
unaligned metric error (`benchmarks/eval_recon.py`):

  - `A`:       Phase 13 style token-quantized 2D->3D layout baseline (supports 7B VLM adapter or 2D-bbox pinhole
               token layout with fixed glTF quaternion rotation + shared shapes).
  - `B`:       `MIDI` multi-object diffusion baseline (`--midi-dir`; skips cleanly with reason if absent locally).
  - `C0`:      `SAM 3D Objects` raw output (`facebook/sam-3d-objects`; checks HF gated status / VRAM, plus optional
               `--include-simulated-c0-ablation` to test `C0 -> C1` cleanup mechanics locally before approval).
  - `C1`:      `SAM 3D Objects` + `cleanup_contact_and_extents` (floor/parent contact snap + non-penetration).
  - `D_5dof`:  `MoGe-2` (`microsoft/moge-2-vitb-normal` / `vitl-normal`) + `.glb` shapes + visible-surface 5-DoF solver.
  - `D_7dof`:  `MoGe-2` + `.glb` shapes + visible-surface 7-DoF solver (`±20°` yaw lock, `±35%` log-aniso regularizer).

Computes scene-level paired bootstrap 95% confidence intervals + multi-seed variance to establish empirical
margins† (`margin_box_iou`, `margin_fscore_5cm`, `margin_yaw_deg`) and per-system GPU wall-clock timings.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from pathlib import Path
import sys
import time
from typing import Any, Optional, Sequence
import urllib.error
import urllib.request

import numpy as np
from PIL import Image
import trimesh

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.eval_recon import (
    OrientedBox3D,
    assert_disjoint_scene_ids,
    evaluate_scene_reconstruction,
    sample_visible_surface_from_trimesh,
)
from blender_env.moge_room import Layer1RoomEstimate, MoGe2RoomEstimator
from blender_env.pose_solver import (
    SolvedObjectPose,
    cleanup_contact_and_extents,
    load_canonical_mesh_samples,
    solve_scene_poses,
)


def check_sam3d_checkpoint_access() -> tuple[bool, str]:
    """Check whether the local HF token currently has approved access to `facebook/sam-3d-objects`."""
    tok = os.environ.get("HF_TOKEN", "").strip()
    if not tok:
        tok_p = Path.home() / ".cache" / "huggingface" / "token"
        if tok_p.exists():
            tok = tok_p.read_text(encoding="utf-8").strip()
    if not tok:
        return False, "missing_hf_token"
    req = urllib.request.Request(
        "https://huggingface.co/facebook/sam-3d-objects/resolve/main/checkpoints/pipeline.yaml",
        method="HEAD",
        headers={"Authorization": f"Bearer {tok}"},
    )
    try:
        code = urllib.request.urlopen(req, timeout=6.0).status
        return (code == 200), f"http_{code}"
    except urllib.error.HTTPError as exc:
        return False, f"gated_http_{exc.code}"
    except Exception as exc:
        return False, f"network_err_{type(exc).__name__}"


def _build_predicted_trimesh_scene(
    boxes: Sequence[OrientedBox3D],
    glb_paths: Sequence[str | Path],
) -> trimesh.Scene:
    """Assemble predicted `.glb` shapes at their predicted 3D boxes `(center, extents, yaw_deg)` in Z-up world coords."""
    sc = trimesh.Scene()
    for idx, (box, gp) in enumerate(zip(boxes, glb_paths)):
        pts_loc, _norms, unit_ext = load_canonical_mesh_samples(gp, n_samples=1600)
        # Reconstruct transformed mesh geometry directly for accurate surface & visible-surface sampling
        loaded = trimesh.load(str(gp), force="scene")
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
        sx = box.extents[0] / float(raw_ext[0])
        sy = box.extents[1] / float(raw_ext[1])
        sz = box.extents[2] / float(raw_ext[2])
        mesh.apply_scale([sx, sy, sz])

        t_mat = trimesh.transformations.rotation_matrix(math.radians(box.yaw_deg), [0.0, 0.0, 1.0])
        t_mat[:3, 3] = np.asarray(box.center, dtype=np.float64)
        mesh.apply_transform(t_mat)
        sc.add_geometry(mesh, node_name=f"pred_{idx}_{box.label}")
    return sc


def _run_system_a_token_layout(
    image: Image.Image,
    masks: Sequence[np.ndarray],
    labels: Sequence[str],
    glb_paths: Sequence[Path],
    seed: int = 0,
) -> list[OrientedBox3D]:
    """System A baseline: Phase 13 style pinhole 2D-bbox + Depth-Anything prior + quantized token layout (`0.05m` / `15°`).

    Uses the exact same `.glb` shapes as System D (Plan §4 S1: 'A and D share the same Hunyuan3D-2 shapes') and
    includes mild stochastic token-sampling jitter across seeds (`temperature=0.7` equivalent) to measure seed std.
    """
    from blender_env.vision_priors import MetricDepthPriorExtractor

    w, h = image.size
    rng = np.random.default_rng(1000 + seed)
    dets = []
    for idx, (m, lbl) in enumerate(zip(masks, labels)):
        ys, xs = np.where(m > 0)
        bb = [
            int(round(xs.min() / w * 1000)),
            int(round(ys.min() / h * 1000)),
            int(round(xs.max() / w * 1000)),
            int(round(ys.max() / h * 1000)),
        ]
        dets.append({"label": lbl, "bbox_2d": bb, "est_height_m": 0.85})

    extractor = MetricDepthPriorExtractor(mock_mode=False)
    priors = extractor.analyze_photo(image, detections=dets)
    extractor.offload()

    objs_3d = priors.get("objects_3d", [])
    boxes: list[OrientedBox3D] = []
    for idx, gp in enumerate(glb_paths):
        _pts, _n, unit_ext = load_canonical_mesh_samples(gp, n_samples=400)
        if idx < len(objs_3d):
            o3 = objs_3d[idx]
            xy = o3.get("est_xy_m", [0.0, 0.5])
            th = float(o3.get("est_height_m", 0.85))
        else:
            xy = [0.0, 0.5]
            th = 0.85

        # Token-guessed layout noise + coarse cardinal yaw heuristic (facing camera = 0° or inward +/-90°)
        jx = round((float(xy[0]) + float(rng.normal(0.0, 0.08 if seed > 0 else 0.0))) * 20.0) / 20.0
        jy = round((float(xy[1]) + float(rng.normal(0.0, 0.08 if seed > 0 else 0.0))) * 20.0) / 20.0
        jh = max(0.35, round((th + float(rng.normal(0.0, 0.05 if seed > 0 else 0.0))) * 20.0) / 20.0)
        cardinal_yaw = 90.0 if jx < -1.1 else (270.0 if jx > 1.1 else 0.0)
        if seed > 0:
            cardinal_yaw = (cardinal_yaw + float(rng.choice([0.0, 0.0, 15.0, -15.0]))) % 360.0

        ext = (float(unit_ext[0] * jh), float(unit_ext[1] * jh), float(unit_ext[2] * jh))
        boxes.append(
            OrientedBox3D(
                center=(jx, jy, 0.5 * ext[2]),
                extents=ext,
                yaw_deg=cardinal_yaw,
                label=labels[idx],
                symmetry="none",
                front_axis_verified=True,
            )
        )
    return boxes


def _run_system_d_pose_solver(
    room_est: Layer1RoomEstimate,
    masks: Sequence[np.ndarray],
    labels: Sequence[str],
    names: Sequence[str],
    glb_paths: Sequence[Path],
    dof: int,
    seed: int = 0,
) -> list[OrientedBox3D]:
    """System D (`MoGe-2` + shared `.glb` shapes + visible-surface `5-DoF` or `7-DoF` continuous pose solver)."""
    rng = np.random.default_rng(2000 + dof * 10 + seed)
    objs = []
    for idx, (nm, lbl, m, gp) in enumerate(zip(names, labels, masks, glb_paths)):
        # Multi-seed stochasticity Perturbs initial yaw prior slightly (+-5 deg) for seed > 0
        oa_prior = float(rng.normal(0.0, 4.0)) if seed > 0 else None
        objs.append(
            {
                "name": nm,
                "label": lbl,
                "mesh_or_path": gp,
                "mask_2d": m > 0,
                "orient_anything_yaw_deg": oa_prior,
                "support_z_base": 0.0,
            }
        )
    solved: list[SolvedObjectPose] = solve_scene_poses(
        objects=objs,
        points_world_map=room_est.points_world,
        valid_point_mask=room_est.valid_mask,
        cam_to_world_4x4=room_est.cam_to_world_4x4,
        intrinsics_3x3=room_est.intrinsics_3x3,
        dof=dof,
    )
    return [s.to_oriented_box(symmetry="none", front_axis_verified=True) for s in solved]


def _verify_shared_room_physics_in_blender(
    room_est: Layer1RoomEstimate,
    boxes: Sequence[OrientedBox3D],
    glb_paths: Sequence[Path],
    render_out: Optional[Path] = None,
) -> dict[str, Any]:
    """Place predicted objects inside the shared Layer-1 Blender room (Plan §3.2 Rule #1) and verify 3D physics."""
    try:
        from blender_env.headless_blender import execute_headless_blender, find_blender_binary

        find_blender_binary()
    except FileNotFoundError:
        return {"blender_verified": False}

    lines = [
        "import bpy, scene_lib as sl",
        'sl.set_hdri("studio_small_09", strength=0.70, sun_energy=2.0)',
        f"sl.set_camera(location={tuple(round(x, 4) for x in room_est.cam_location)}, "
        f"target={tuple(round(x, 4) for x in room_est.cam_target)}, lens={round(room_est.lens_mm, 2)})",
        f"sl.add_room(width={round(room_est.width_m, 3)}, depth={round(room_est.depth_m, 3)}, "
        f"height={round(room_est.height_m, 3)}, window_side={room_est.window_side!r})",
    ]
    for idx, (b, gp) in enumerate(zip(boxes, glb_paths)):
        zb = round(b.center[2] - 0.5 * b.extents[2], 4)
        lines.append(
            f"o_{idx} = sl.place_glb({str(gp)!r}, name='Pred_{idx}_{b.label}', "
            f"xy=({round(b.center[0], 4)}, {round(b.center[1], 4)}), z_base={zb}, "
            f"target_height={round(b.extents[2], 4)}, rot_z_deg=0.0)"
        )
        # Match exact anisotropic extents when 7-DoF adjusted sx/sy
        lines.append(
            f"_b0 = sl.bounds(o_{idx}); "
            f"o_{idx}.scale = (o_{idx}.scale.x * ({round(b.extents[0], 4)} / max(_b0['width'], 1e-4)), "
            f"o_{idx}.scale.y * ({round(b.extents[1], 4)} / max(_b0['depth'], 1e-4)), o_{idx}.scale.z); "
            f"sl._set_yaw_deg(o_{idx}, {round(b.yaw_deg, 3)})"
        )

    res = execute_headless_blender(
        bpy_code="\n".join(lines) + "\n",
        render_out_path=render_out,
        samples=4 if render_out else 1,
        resolution=256 if render_out else 64,
        timeout_s=90.0,
    )
    return {
        "blender_verified": res.ok,
        "physics_reward": res.physics_reward,
        "collision_pairs": res.collision_pairs,
        "floating_ratio": res.floating_ratio,
    }


def _room_id(scene_id: str) -> str:
    """Group views of one `Hypersim` room (`hypersim_ai_013_010_cam_00_f0010` -> `ai_013_010`); other IDs are their own."""
    m = re.match(r"hypersim_(ai_\d+_\d+)_cam_", scene_id)
    return m.group(1) if m else scene_id


def compute_paired_bootstrap_margins(
    per_scene_by_system: dict[str, dict[str, list[dict[str, Any]]]],
    n_boot: int = 2000,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compute paired bootstrap 95% CIs + multi-seed std to set empirical S1 margins† (Plan §4).

    Views of the same room are not independent, so differences are averaged per room and rooms are resampled.
    """
    rng = np.random.default_rng(20261227)
    metrics = ("aligned_mean_box_iou", "aligned_fscore_5cm", "vis_fscore_5cm", "yaw_error_deg")

    seed_stds: dict[str, dict[str, float]] = {}
    scene_means: dict[str, dict[str, dict[str, float]]] = {}
    for sys_name, by_scene in per_scene_by_system.items():
        if not by_scene:
            continue
        scene_means[sys_name] = {}
        stds_acc: dict[str, list[float]] = {m: [] for m in metrics}
        for sid, seed_runs in by_scene.items():
            scene_means[sys_name][sid] = {}
            for m in metrics:
                vals = [float(r[m]) for r in seed_runs if r.get(m) is not None]
                if vals:
                    scene_means[sys_name][sid][m] = float(np.mean(vals))
                    if len(vals) > 1:
                        stds_acc[m].append(float(np.std(vals, ddof=1)))
        seed_stds[sys_name] = {m: round(float(np.mean(v)) if v else 0.0, 5) for m, v in stds_acc.items()}

    # Pairwise paired bootstrap comparisons against A (and D_7dof vs D_5dof, C1 vs C0 if present)
    active_systems = sorted(scene_means.keys())
    comparisons: dict[str, Any] = {}
    half_widths: dict[str, list[float]] = {m: [] for m in metrics}

    for i, s1 in enumerate(active_systems):
        for s2 in active_systems[i + 1 :]:
            common_sids = sorted(set(scene_means[s1]).intersection(scene_means[s2]))
            if len(common_sids) < 2:
                continue
            pair_key = f"{s2}_minus_{s1}"
            comparisons[pair_key] = {}
            for m in metrics:
                by_room: dict[str, list[float]] = {}
                for sid in common_sids:
                    if m in scene_means[s1][sid] and m in scene_means[s2][sid]:
                        by_room.setdefault(_room_id(sid), []).append(scene_means[s2][sid][m] - scene_means[s1][sid][m])
                diffs = np.array([np.mean(v) for v in by_room.values()], dtype=np.float64)
                if len(diffs) < 2:
                    continue
                idx_boot = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
                boot_means = diffs[idx_boot].mean(axis=1)
                lo = float(np.quantile(boot_means, alpha / 2.0))
                hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
                mean_d = float(np.mean(diffs))
                hw = 0.5 * (hi - lo)
                half_widths[m].append(hw)
                comparisons[pair_key][m] = {
                    "rooms_count": len(diffs),
                    "mean_diff": round(mean_d, 5),
                    "ci95_low": round(lo, 5),
                    "ci95_high": round(hi, 5),
                    "ci95_half_width": round(hw, 5),
                    "statistically_nonzero_95": bool(lo > 0.0 or hi < 0.0),
                }

    # Margin† = max(median paired-bootstrap 95% CI half-width, 2 * mean multi-seed std)
    recommended_margins: dict[str, float] = {}
    for m in metrics:
        med_hw = float(np.median(half_widths[m])) if half_widths[m] else 0.0
        max_seed_std = max((seed_stds[s].get(m, 0.0) for s in seed_stds), default=0.0)
        recommended_margins[m] = round(max(med_hw, 2.0 * max_seed_std), 4)

    return {
        "multi_seed_mean_std_by_system": seed_stds,
        "paired_bootstrap_95ci": comparisons,
        "recommended_margins_dagger": recommended_margins,
    }


def run_s1_pilot_bakeoff(
    pilot_dir: Path,
    out_dir: Path,
    seeds: Sequence[int] = (0, 1, 2),
    moge_model_id: str = "microsoft/moge-2-vitb-normal",
    include_simulated_c0_ablation: bool = True,
    verify_blender_physics: bool = True,
) -> dict[str, Any]:
    t0_all = time.perf_counter()
    manifest = json.loads((pilot_dir / "pilot_manifest.json").read_text(encoding="utf-8"))
    scenes = manifest["scenes"]
    assert_disjoint_scene_ids([s["scene_id"] for s in scenes])
    out_dir.mkdir(parents=True, exist_ok=True)

    sam3d_ok, sam3d_reason = check_sam3d_checkpoint_access()
    print(f"[S1 Bake-Off] facebook/sam-3d-objects checkpoint access: ok={sam3d_ok} ({sam3d_reason})")

    # Stage 1: Run real MoGe-2 Layer-1 room/camera estimation once per scene and cache timing
    moge = MoGe2RoomEstimator(model_id=moge_model_id)
    room_estimates: dict[str, Layer1RoomEstimate] = {}
    moge_timings: list[float] = []

    print(f"[S1 Layer 1] Running real MoGe-2 ({moge_model_id}) across {len(scenes)} held-out scenes...")
    for sc in scenes:
        sid = sc["scene_id"]
        img = Image.open(pilot_dir / sc["photo_rel"]).convert("RGB")
        masks = [np.asarray(Image.open(pilot_dir / gb["mask_rel"]).convert("L")) > 127 for gb in sc["gt_boxes"]]
        t_m0 = time.perf_counter()
        est = moge.estimate(img, object_masks=masks)
        dt_m = time.perf_counter() - t_m0
        moge_timings.append(dt_m)
        room_estimates[sid] = est
        print(
            f"  [MoGe-2] {sid}: {dt_m:.2f}s | room=({est.width_m:.2f}x{est.depth_m:.2f}x{est.height_m:.2f}m) "
            f"lens={est.lens_mm:.1f}mm cam_z={est.cam_location[2]:.2f}m floor_vis={est.visible_floor_fraction:.1%}"
        )
    moge.offload()

    skipped_systems: dict[str, str] = {}
    if not sam3d_ok:
        skipped_systems["C0_sam3d_raw"] = f"skipped_awaiting_hf_gated_approval ({sam3d_reason}, also requires >=32GB VRAM)"
        skipped_systems["C1_sam3d_cleaned"] = f"skipped_awaiting_hf_gated_approval ({sam3d_reason}, also requires >=32GB VRAM)"
    midi_dir = os.environ.get("MIDI_REPO_DIR", "")
    if not midi_dir or not Path(midi_dir).exists():
        skipped_systems["B_midi"] = "skipped_local_midi_not_configured (scheduled for Vast.ai RTX 5090 S1 node)"

    active_system_names = ["A_token_layout", "D_5dof", "D_7dof"]
    if include_simulated_c0_ablation:
        # Diagnostic local verification of C1 contact/extent cleanup mechanics on noisy raw poses
        active_system_names.extend(["C0_diag_noisy_raw", "C1_diag_contact_cleaned"])

    per_scene_by_system: dict[str, dict[str, list[dict[str, Any]]]] = {s: {} for s in active_system_names}
    timings_by_system: dict[str, list[float]] = {s: [] for s in active_system_names}

    for sc in scenes:
        sid = sc["scene_id"]
        img = Image.open(pilot_dir / sc["photo_rel"]).convert("RGB")
        gt_full_pts = np.load(pilot_dir / sc["gt_full_points_rel"]).astype(np.float64)
        gt_vis_pts = np.load(pilot_dir / sc["gt_visible_points_rel"]).astype(np.float64)
        c2w_gl = np.asarray(sc["cam_to_world_opengl_4x4"], dtype=np.float64)
        proj_gl = np.asarray(sc["proj_opengl_4x4"], dtype=np.float64)

        gt_boxes = [
            OrientedBox3D(
                center=tuple(gb["center"]),
                extents=tuple(gb["extents"]),
                yaw_deg=float(gb["yaw_deg"]),
                label=str(gb["label"]),
                symmetry=str(gb["symmetry"]),
                front_axis_verified=bool(gb["front_axis_verified"]),
            )
            for gb in sc["gt_boxes"]
        ]
        masks = [np.asarray(Image.open(pilot_dir / gb["mask_rel"]).convert("L")) for gb in sc["gt_boxes"]]
        labels = [str(gb["label"]) for gb in sc["gt_boxes"]]
        names = [str(gb["name"]) for gb in sc["gt_boxes"]]
        glb_paths = [pilot_dir / gb["template_glb_rel"] for gb in sc["gt_boxes"]]
        corrs = [(i, i) for i in range(len(gt_boxes))]
        room_est = room_estimates[sid]

        for seed in seeds:
            for sys_name in active_system_names:
                t_s0 = time.perf_counter()
                if sys_name == "A_token_layout":
                    pred_boxes = _run_system_a_token_layout(img, masks, labels, glb_paths, seed=seed)
                elif sys_name == "D_5dof":
                    pred_boxes = _run_system_d_pose_solver(room_est, masks, labels, names, glb_paths, dof=5, seed=seed)
                elif sys_name == "D_7dof":
                    pred_boxes = _run_system_d_pose_solver(room_est, masks, labels, names, glb_paths, dof=7, seed=seed)
                elif sys_name == "C0_diag_noisy_raw":
                    # Diagnostic perturbation: floating/colliding raw object detections (+14cm Z float, overlapping XY jitter)
                    rng_c = np.random.default_rng(5000 + seed * 31 + hash(sid) % 997)
                    base_d = _run_system_d_pose_solver(room_est, masks, labels, names, glb_paths, dof=5, seed=seed)
                    pred_boxes = []
                    for bi, b in enumerate(base_d):
                        # Pull pair toward each other to induce collision + vertical float offset
                        pull_x = -0.35 * np.sign(b.center[0]) if abs(b.center[0]) > 0.2 else 0.22
                        z_float = 0.16 if bi == 0 else -0.11
                        pred_boxes.append(
                            OrientedBox3D(
                                center=(
                                    b.center[0] + pull_x + float(rng_c.normal(0.0, 0.04)),
                                    b.center[1] + float(rng_c.normal(0.0, 0.04)),
                                    b.center[2] + z_float,
                                ),
                                extents=(b.extents[0] * 1.15, b.extents[1] * 1.15, b.extents[2]),
                                yaw_deg=b.yaw_deg,
                                label=b.label,
                                symmetry="none",
                                front_axis_verified=True,
                            )
                        )
                elif sys_name == "C1_diag_contact_cleaned":
                    c0_prev = per_scene_by_system["C0_diag_noisy_raw"][sid][-1]["_raw_boxes"]
                    pred_boxes = cleanup_contact_and_extents(c0_prev, floor_z=0.0)
                else:
                    raise ValueError(sys_name)

                dt_sys = time.perf_counter() - t_s0
                timings_by_system[sys_name].append(dt_sys)

                pred_tm_scene = _build_predicted_trimesh_scene(pred_boxes, glb_paths)
                pred_mesh_cat = pred_tm_scene.to_geometry() if hasattr(pred_tm_scene, "to_geometry") else pred_tm_scene.dump(concatenate=True)
                pred_full_pts = np.asarray(trimesh.sample.sample_surface(pred_mesh_cat, 6000, seed=17)[0], dtype=np.float64)

                # 1. Full-scene 3D evaluation (3D-FRONT protocol: full F-score, Chamfer, 3D Box IoU, Canonical Yaw Error)
                res_full = evaluate_scene_reconstruction(
                    scene_id=sid,
                    dataset="3d_front",
                    pred_boxes=pred_boxes,
                    gt_boxes=gt_boxes,
                    pred_points=pred_full_pts,
                    gt_points=gt_full_pts,
                    is_metric_prediction=True,
                    correspondence_indices=corrs,
                )

                # 2. Visible-surface 3D evaluation (Hypersim protocol: visible-surface F-score & Chamfer)
                # Align predicted scene into GT camera space via the same Sim(3) rule before raycasting visible surface!
                from benchmarks.eval_recon import estimate_scene_sim3

                sim3 = estimate_scene_sim3(pred_boxes, gt_boxes, pred_full_pts, gt_full_pts, correspondence_indices=corrs)
                aligned_boxes_for_vis = [sim3.apply_box(b) for b in pred_boxes]
                aligned_tm_scene = _build_predicted_trimesh_scene(aligned_boxes_for_vis, glb_paths)
                pred_vis_pts = sample_visible_surface_from_trimesh(aligned_tm_scene, c2w_gl, proj_gl, width=160, height=160)
                from benchmarks.eval_recon import compute_pointcloud_metrics

                vis_pc = compute_pointcloud_metrics(pred_vis_pts, gt_vis_pts)

                phys_info: dict[str, Any] = {}
                if verify_blender_physics and seed == 0:
                    render_p = out_dir / "shared_room_renders" / f"{sid}__{sys_name}.png"
                    phys_info = _verify_shared_room_physics_in_blender(room_est, pred_boxes, glb_paths, render_out=render_p)

                rec = {
                    **res_full.to_dict(),
                    "vis_fscore_5cm": round(vis_pc["fscore_5cm"], 5),
                    "vis_fscore_10cm": round(vis_pc["fscore_10cm"], 5),
                    "vis_chamfer_l1_m": round(vis_pc["chamfer_l1_m"], 5),
                    "seed": seed,
                    "wall_sec": round(dt_sys, 4),
                    "shared_room_physics": phys_info,
                    "_raw_boxes": pred_boxes,
                }
                per_scene_by_system[sys_name].setdefault(sid, []).append(rec)

        print(
            f"[S1 Eval] {sid} (seed0): "
            + " | ".join(
                f"{sn}: IoU={per_scene_by_system[sn][sid][0]['aligned_mean_box_iou']:.3f}, "
                f"F5={per_scene_by_system[sn][sid][0]['aligned_fscore_5cm']:.3f}, "
                f"VisF5={per_scene_by_system[sn][sid][0]['vis_fscore_5cm']:.3f}, "
                f"YawErr={per_scene_by_system[sn][sid][0]['yaw_error_deg']:.1f}°"
                for sn in active_system_names
            )
        )

    bootstrap_stats = compute_paired_bootstrap_margins(per_scene_by_system)

    # Strip non-JSON `_raw_boxes` and summarize each system
    system_summaries: dict[str, Any] = {}
    for sys_name in active_system_names:
        all_runs = [r for s_runs in per_scene_by_system[sys_name].values() for r in s_runs]
        for r in all_runs:
            r.pop("_raw_boxes", None)
        seed0_phys = [r["shared_room_physics"] for r in all_runs if r.get("shared_room_physics", {}).get("blender_verified")]
        system_summaries[sys_name] = {
            "scenes_evaluated": len(per_scene_by_system[sys_name]),
            "seeds_evaluated": list(seeds),
            "mean_aligned_box_iou": round(float(np.mean([r["aligned_mean_box_iou"] for r in all_runs])), 4),
            "mean_aligned_box_f1_at_25": round(float(np.mean([r["aligned_box_f1_at_25"] for r in all_runs])), 4),
            "mean_full_fscore_5cm": round(float(np.mean([r["aligned_fscore_5cm"] for r in all_runs])), 4),
            "mean_full_fscore_10cm": round(float(np.mean([r["aligned_fscore_10cm"] for r in all_runs])), 4),
            "mean_full_chamfer_l1_m": round(float(np.mean([r["aligned_chamfer_l1_m"] for r in all_runs])), 4),
            "mean_visible_fscore_5cm": round(float(np.mean([r["vis_fscore_5cm"] for r in all_runs])), 4),
            "mean_visible_chamfer_l1_m": round(float(np.mean([r["vis_chamfer_l1_m"] for r in all_runs])), 4),
            "mean_yaw_error_deg": round(float(np.mean([r["yaw_error_deg"] for r in all_runs if r["yaw_error_deg"] is not None])), 2),
            "mean_unaligned_box_iou": round(float(np.mean([r["unaligned_mean_box_iou"] for r in all_runs])), 4),
            "mean_unaligned_scale_error_pct": round(float(np.mean([r["unaligned_scale_error_pct"] for r in all_runs])), 2),
            "mean_solver_sec_per_scene": round(float(np.mean(timings_by_system[sys_name])), 3),
            "zero_collision_rate": round(
                float(np.mean([1.0 if p["collision_pairs"] == 0 else 0.0 for p in seed0_phys])) if seed0_phys else 0.0,
                4,
            ),
            "mean_physics_reward": round(
                float(np.mean([p["physics_reward"] for p in seed0_phys])) if seed0_phys else 0.0,
                4,
            ),
        }

    report = {
        "elapsed_total_sec": round(time.perf_counter() - t0_all, 2),
        "moge2_model_id": moge_model_id,
        "mean_moge2_sec_per_scene": round(float(np.mean(moge_timings)), 3),
        "sam3d_checkpoint_status": {"approved": sam3d_ok, "detail": sam3d_reason},
        "skipped_gpu_32gb_systems": skipped_systems,
        "system_summaries": system_summaries,
        "bootstrap_and_margins": bootstrap_stats,
        "layer1_room_estimates": {sid: est.summary_dict() for sid, est in room_estimates.items()},
        "per_scene_results": per_scene_by_system,
    }

    report_p = out_dir / "s1_local_bakeoff_report.json"
    report_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[S1 Bake-Off] Saved complete report -> {report_p}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase S1 Geometry Bake-Off & Paired-Bootstrap Margin Estimator")
    parser.add_argument("--pilot-dir", type=Path, default=REPO_ROOT / "outputs" / "s1_local_pilot")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "s1_local_pilot" / "results")
    parser.add_argument("--seeds", type=str, default="0,1,2")
    parser.add_argument("--moge-model", type=str, default="microsoft/moge-2-vitb-normal")
    parser.add_argument("--no-blender-verify", action="store_true")
    args = parser.parse_args()

    seed_list = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    run_s1_pilot_bakeoff(
        pilot_dir=args.pilot_dir,
        out_dir=args.out_dir,
        seeds=seed_list,
        moge_model_id=args.moge_model,
        verify_blender_physics=not args.no_blender_verify,
    )


if __name__ == "__main__":
    main()
