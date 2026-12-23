"""Staged verifiable 3D reward evaluator for Image-to-CAD RL (GRPO / RLOO)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional

import numpy as np
from scipy.spatial import cKDTree
import trimesh


@dataclass
class RewardBreakdown:
    total: float
    r_valid: float
    r_coarse: float
    r_iou: float
    r_chamfer: float
    voxel_iou_raw: float
    chamfer_l2: float
    is_watertight: bool

    def to_dict(self) -> dict[str, float | bool]:
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in asdict(self).items()}


def _canonicalize_mesh(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Center bounding box at origin and normalize max bounding-box extent to 1.0.

    Single-view 2D images have inherent global scale & translation ambiguity;
    normalizing centroid + unit max extent makes 3D IoU and Chamfer scale-invariant.
    """
    m = mesh.copy()
    bbox_center = 0.5 * (m.bounds[0] + m.bounds[1])
    m.apply_translation(-bbox_center)
    max_ext = float(np.max(m.extents))
    if max_ext > 1e-9:
        m.apply_scale(1.0 / max_ext)
    return m


def _voxel_occupancy_grid(mesh: trimesh.Trimesh, resolution: int = 40) -> np.ndarray:
    """Compute dense boolean occupancy grid over [-0.52, 0.52]^3."""
    pitch = 1.04 / resolution
    vg = mesh.voxelized(pitch=pitch).fill()
    # Query dense grid centers
    lin = np.linspace(-0.5 + 0.5 / resolution, 0.5 - 0.5 / resolution, resolution)
    gx, gy, gz = np.meshgrid(lin, lin, lin, indexing="ij")
    pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    occ = vg.is_filled(pts)
    return occ.reshape((resolution, resolution, resolution))


def compute_3d_reward(
    pred_mesh: Optional[trimesh.Trimesh],
    gt_mesh: trimesh.Trimesh,
    build_ok: bool,
    voxel_res: int = 36,
    num_surface_samples: int = 4096,
    chamfer_alpha: float = 18.0,
) -> RewardBreakdown:
    """Compute anti-reward-hacking staged 3D reward in [0, 1].

    Weights:
      0.15 * R_valid    (builds & valid watertight/positive-volume solid)
      0.20 * R_coarse   (sorted bounding-box aspect ratio + normalized volume similarity)
      0.40 * R_iou      (3D volumetric voxel IoU)
      0.25 * R_chamfer  (exp(-alpha * bidirectional surface Chamfer L2 distance))
    """
    if not build_ok or pred_mesh is None or len(pred_mesh.faces) == 0:
        return RewardBreakdown(
            total=0.0,
            r_valid=0.0,
            r_coarse=0.0,
            r_iou=0.0,
            r_chamfer=0.0,
            voxel_iou_raw=0.0,
            chamfer_l2=1.0,
            is_watertight=False,
        )

    pred_norm = _canonicalize_mesh(pred_mesh)
    gt_norm = _canonicalize_mesh(gt_mesh)

    # 1. Validity gate (0.15): 0.10 for compiling to non-degenerate 3D solid + 0.05 if watertight
    watertight = bool(pred_mesh.is_watertight)
    has_vol = float(abs(pred_norm.volume)) > 1e-6
    r_valid = (0.75 if has_vol else 0.35) + (0.25 if watertight else 0.0)

    # 2. Coarse geometry match (0.20): sorted aspect ratios + normalized volume match
    pred_ext = np.sort(pred_norm.extents)
    gt_ext = np.sort(gt_norm.extents)
    bbox_err = float(np.mean(np.abs(pred_ext - gt_ext)))
    r_bbox = float(np.exp(-4.0 * bbox_err))

    v_pred = max(float(abs(pred_norm.volume)), 1e-6)
    v_gt = max(float(abs(gt_norm.volume)), 1e-6)
    vol_ratio = min(v_pred, v_gt) / max(v_pred, v_gt)
    r_coarse = 0.6 * r_bbox + 0.4 * vol_ratio

    # 3. 3D Volumetric Voxel IoU (0.40) - try canonical frame and 90-deg Z-rotations if symmetric/rotated?
    # Note: In CAD with labeled Isometric/Front/Top/Right axes, keeping canonical frame enforces correct axes!
    try:
        occ_pred = _voxel_occupancy_grid(pred_norm, resolution=voxel_res)
        occ_gt = _voxel_occupancy_grid(gt_norm, resolution=voxel_res)
        inter = int(np.logical_and(occ_pred, occ_gt).sum())
        union = int(np.logical_or(occ_pred, occ_gt).sum())
        voxel_iou = float(inter / union) if union > 0 else 0.0
    except Exception:  # noqa: BLE001
        voxel_iou = 0.0
    r_iou = voxel_iou

    # 4. Bidirectional Surface Chamfer Distance (0.25) - sensitive to holes, slots, fillets
    pts_pred, _ = trimesh.sample.sample_surface(pred_norm, num_surface_samples, seed=42)
    pts_gt, _ = trimesh.sample.sample_surface(gt_norm, num_surface_samples, seed=42)

    tree_pred = cKDTree(pts_pred)
    tree_gt = cKDTree(pts_gt)
    d_p2g, _ = tree_gt.query(pts_pred, k=1)
    d_g2p, _ = tree_pred.query(pts_gt, k=1)
    chamfer_l2 = 0.5 * (float(np.mean(d_p2g)) + float(np.mean(d_g2p)))
    r_chamfer = float(np.exp(-chamfer_alpha * chamfer_l2))

    total = 0.15 * r_valid + 0.20 * r_coarse + 0.40 * r_iou + 0.25 * r_chamfer

    return RewardBreakdown(
        total=float(np.clip(total, 0.0, 1.0)),
        r_valid=r_valid,
        r_coarse=r_coarse,
        r_iou=r_iou,
        r_chamfer=r_chamfer,
        voxel_iou_raw=voxel_iou,
        chamfer_l2=chamfer_l2,
        is_watertight=watertight,
    )
