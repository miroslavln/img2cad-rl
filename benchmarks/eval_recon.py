"""Phase S0.5 — 3D Scene Reconstruction Benchmark Harness (`Hypersim` + `3D-FRONT` `MIDI` Test Split).

Implements all evaluation protocols required by `docs/SOTA_HYBRID_PLAN.md` §3.1, §3.2, and §4 (S0.5):
  1. Strict Train/Dev/Pilot ID-Disjointness Guard:
     Verifies zero overlap between evaluated scene IDs and:
       - the 600 cached S3 training IDs (`outputs/s0_audit/s3_cached_photo_ids.json`),
       - the 12 `Nano Banana v2` dev scenes,
       - any S1 pilot scene IDs (once registered), and
       - `MIDI`'s `3D-FRONT` training split (enforcing only the last 1,000 IDs of `midi_room_ids.json`).
  2. Shared Similarity Alignment Rule (`Sim(3)` Umeyama: `R in SO(3), t in R^3, single global scale s > 0`):
     Applied identically to every system before computing aligned 3D metrics (since `MIDI` is non-metric),
     while reporting unaligned metric 3D errors separately for metric-predicting systems.
  3. 3D Layout & Geometry Metrics:
     - Symmetry-aware 3D Oriented Bounding Box (OBB) IoU via exact BEV Sutherland-Hodgman polygon clipping × Z overlap
       + optimal Hungarian bipartite matching (`Precision@0.25`, `Recall@0.25`, `F1@0.25`, `Mean GT Box IoU`).
     - Full-scene (`3D-FRONT`) and Camera-Visible-Surface (`Hypersim`, supporting full `4x4` tilt-shift projection
       matrices) Point-Cloud F-score (`@5cm`, `@10cm`) and bidirectional Chamfer-L1 / Chamfer-L2 distance.
     - Canonical `yaw_error_deg` evaluated on `3D-FRONT` (and explicitly disabled by default on `Hypersim` where
       Evermotion semantic front axes are unstandardized).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
import os
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parent.parent

NANO_BANANA_V2_DEV_IDS: frozenset[str] = frozenset(
    {
        "modern_dining_room",
        "stone_courtyard_arch",
        "cozy_living_lounge",
        "gallery_sculpture_hall",
        "scandi_bedroom",
        "modern_home_office",
        "minimalist_kitchen_island",
        "cafe_bistro_corner",
        "japanese_zen_patio",
        "mediterranean_colonnade",
        "industrial_loft_studio",
        "botanical_conservatory",
    }
)

MIDI_TEST_SPLIT_SIZE = 1000


@dataclass
class OrientedBox3D:
    """3D oriented bounding box with vertical gravity axis (+Z up) and yaw around Z in degrees."""

    center: tuple[float, float, float]
    extents: tuple[float, float, float]  # (width_x, depth_y, height_z) in local frame at yaw=0
    yaw_deg: float = 0.0
    label: str = "object"
    symmetry: str = "4way"  # "none" (360°), "2way" (180°), "4way" (90°), or "continuous"
    front_axis_verified: bool = False

    def corners_3d(self, yaw_override_deg: Optional[float] = None) -> np.ndarray:
        """Return `(8, 3)` world-space corners of the oriented box."""
        cx, cy, cz = self.center
        wx, dy, hz = self.extents
        yaw = self.yaw_deg if yaw_override_deg is None else yaw_override_deg
        rad = math.radians(yaw)
        ca, sa = math.cos(rad), math.sin(rad)
        hx, hy, hz2 = 0.5 * wx, 0.5 * dy, 0.5 * hz
        local_xy = [(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)]
        pts = []
        for z_off in (-hz2, hz2):
            for lx, ly in local_xy:
                pts.append([cx + lx * ca - ly * sa, cy + lx * sa + ly * ca, cz + z_off])
        return np.asarray(pts, dtype=np.float64)

    def bev_polygon(self, yaw_override_deg: Optional[float] = None) -> list[tuple[float, float]]:
        """Return 4 counter-clockwise 2D `(x, y)` corners in bird's-eye view."""
        c = self.corners_3d(yaw_override_deg=yaw_override_deg)[:4, :2]
        return [(float(p[0]), float(p[1])) for p in c]


@dataclass
class Sim3Transform:
    """3D similarity transform `x_aligned = scale * (R @ x) + t` (`R in SO(3)`)."""

    scale: float
    rotation: np.ndarray  # (3, 3)
    translation: np.ndarray  # (3,)

    def apply_points(self, pts: np.ndarray) -> np.ndarray:
        p = np.asarray(pts, dtype=np.float64)
        if p.ndim == 1:
            return self.scale * (self.rotation @ p) + self.translation
        return self.scale * (p @ self.rotation.T) + self.translation[None, :]

    def apply_box(self, box: OrientedBox3D) -> OrientedBox3D:
        new_c = self.apply_points(np.asarray(box.center, dtype=np.float64))
        # Extract planar yaw delta around +Z from R
        fwd_local = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        rad0 = math.radians(box.yaw_deg)
        fwd_world = np.array([-math.sin(rad0), math.cos(rad0), 0.0], dtype=np.float64)
        fwd_rot = self.rotation @ fwd_world
        new_yaw = (math.degrees(math.atan2(-fwd_rot[0], fwd_rot[1]))) % 360.0
        s = float(self.scale)
        return OrientedBox3D(
            center=(float(new_c[0]), float(new_c[1]), float(new_c[2])),
            extents=(float(box.extents[0] * s), float(box.extents[1] * s), float(box.extents[2] * s)),
            yaw_deg=new_yaw,
            label=box.label,
            symmetry=box.symmetry,
            front_axis_verified=box.front_axis_verified,
        )


@dataclass
class SceneReconEvalResult:
    scene_id: str
    dataset: str  # "hypersim" or "3d_front"
    aligned_mean_box_iou: float
    aligned_box_f1_at_25: float
    aligned_box_precision_at_25: float
    aligned_box_recall_at_25: float
    aligned_fscore_5cm: float
    aligned_fscore_10cm: float
    aligned_chamfer_l1_m: float
    aligned_chamfer_l2_m2: float
    yaw_error_deg: Optional[float]  # None on Hypersim per plan §3.1
    sim3_scale: float
    unaligned_metric_available: bool = True
    unaligned_mean_box_iou: Optional[float] = None
    unaligned_fscore_5cm: Optional[float] = None
    unaligned_chamfer_l1_m: Optional[float] = None
    unaligned_scale_error_pct: Optional[float] = None
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for k, v in list(d.items()):
            if isinstance(v, float):
                d[k] = round(v, 5)
        return d


# ---------------------------------------------------------------------------
# 1. Disjointness & Dataset Split Guards
# ---------------------------------------------------------------------------
def load_forbidden_train_and_dev_ids(
    s3_ids_path: Path = REPO_ROOT / "outputs" / "s0_audit" / "s3_cached_photo_ids.json",
    pilot_ids_path: Optional[Path] = None,
) -> set[str]:
    """Return all forbidden training, dev (`Nano Banana v2`), and S1 pilot IDs."""
    forbidden: set[str] = set(NANO_BANANA_V2_DEV_IDS)
    for nb_id in NANO_BANANA_V2_DEV_IDS:
        forbidden.add(f"nb2_{nb_id}")
    if s3_ids_path.exists():
        cached_ids = json.loads(s3_ids_path.read_text(encoding="utf-8"))
        for cid in cached_ids:
            forbidden.add(str(cid).strip())
    if pilot_ids_path is not None and pilot_ids_path.exists():
        pilot_ids = json.loads(pilot_ids_path.read_text(encoding="utf-8"))
        for pid in pilot_ids:
            forbidden.add(str(pid).strip())
    return forbidden


def assert_disjoint_scene_ids(
    eval_scene_ids: Iterable[str],
    s3_ids_path: Path = REPO_ROOT / "outputs" / "s0_audit" / "s3_cached_photo_ids.json",
    pilot_ids_path: Optional[Path] = None,
) -> None:
    """Raise `ValueError` if any evaluation scene ID overlaps with S3 train cache, Nano Banana dev set, or S1 pilot."""
    forbidden = load_forbidden_train_and_dev_ids(s3_ids_path=s3_ids_path, pilot_ids_path=pilot_ids_path)
    forbidden_lower = {x.lower() for x in forbidden}
    leaked: list[str] = []
    for sid in eval_scene_ids:
        clean = str(sid).strip()
        stem = Path(clean).stem.lower()
        if clean.lower() in forbidden_lower or stem in forbidden_lower:
            leaked.append(clean)
    if leaked:
        raise ValueError(
            f"Train/Dev/Pilot ID leakage detected! {len(leaked)} eval IDs overlap forbidden set: {leaked[:10]}"
        )


def validate_midi_3dfront_test_ids(
    eval_room_ids: Iterable[str],
    all_midi_room_ids: Sequence[str],
    test_split_tail: int = MIDI_TEST_SPLIT_SIZE,
) -> None:
    """Enforce `docs/SOTA_HYBRID_PLAN.md` §3.1: only the last 1,000 IDs of `midi_room_ids.json` may be evaluated."""
    if len(all_midi_room_ids) < test_split_tail:
        raise ValueError(
            f"midi_room_ids list has only {len(all_midi_room_ids)} entries; expected >= {test_split_tail}."
        )
    allowed = set(str(x).strip() for x in all_midi_room_ids[-test_split_tail:])
    invalid = [str(r).strip() for r in eval_room_ids if str(r).strip() not in allowed]
    if invalid:
        raise ValueError(
            f"3D-FRONT fairness violation: {len(invalid)} room IDs fall outside MIDI's held-out last-{test_split_tail} test split: {invalid[:10]}"
        )


def check_local_benchmark_datasets() -> dict[str, Any]:
    """Check local environment for pre-downloaded `Hypersim` and `3D-FRONT` benchmark directories."""
    hypersim_candidates = [
        Path(os.environ["HYPERSIM_DIR"]) if "HYPERSIM_DIR" in os.environ else None,
        REPO_ROOT / "data" / "hypersim",
        Path("D:/datasets/hypersim"),
    ]
    front_candidates = [
        Path(os.environ["THREED_FRONT_DIR"]) if "THREED_FRONT_DIR" in os.environ else None,
        REPO_ROOT / "data" / "3d_front",
        Path("D:/datasets/3D-FRONT"),
    ]
    hs_found = next((p for p in hypersim_candidates if p is not None and p.exists()), None)
    tf_found = next((p for p in front_candidates if p is not None and p.exists()), None)
    return {
        "hypersim_local_dir": str(hs_found) if hs_found else None,
        "3d_front_local_dir": str(tf_found) if tf_found else None,
        "hypersim_ready": hs_found is not None,
        "3d_front_ready": tf_found is not None,
    }


# ---------------------------------------------------------------------------
# 2. Shared Similarity Alignment (`Sim(3)` Umeyama)
# ---------------------------------------------------------------------------
def umeyama_sim3_align(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    allow_scale: bool = True,
) -> Sim3Transform:
    """Closed-form Kabsch-Umeyama `Sim(3)` alignment minimizing `||s * R @ src + t - dst||_2^2`.

    Requires `N >= 3` non-collinear 3D correspondence points (e.g. matched object centers, camera-frustum
    anchor points, or subsampled surface correspondences via ICP refinement).
    """
    src = np.asarray(src_pts, dtype=np.float64)
    dst = np.asarray(dst_pts, dtype=np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 3 or src.shape[0] < 3:
        raise ValueError(f"Expected matching (N>=3, 3) point arrays, got {src.shape} vs {dst.shape}")

    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    xs = src - mu_s
    xd = dst - mu_d
    var_s = float(np.mean(np.sum(xs * xs, axis=1)))
    if var_s < 1e-12:
        return Sim3Transform(scale=1.0, rotation=np.eye(3, dtype=np.float64), translation=mu_d - mu_s)

    cov = (xd.T @ xs) / float(src.shape[0])
    u, d, vt = np.linalg.svd(cov)
    s_mat = np.eye(3, dtype=np.float64)
    if np.linalg.det(u) * np.linalg.det(vt) < 0.0:
        s_mat[2, 2] = -1.0
    rot = u @ s_mat @ vt
    scale = float(np.sum(d * np.diag(s_mat)) / var_s) if allow_scale else 1.0
    scale = max(scale, 1e-6)
    trans = mu_d - scale * (rot @ mu_s)
    return Sim3Transform(scale=scale, rotation=rot, translation=trans)


def estimate_scene_sim3(
    pred_boxes: Sequence[OrientedBox3D],
    gt_boxes: Sequence[OrientedBox3D],
    pred_pts: Optional[np.ndarray] = None,
    gt_pts: Optional[np.ndarray] = None,
    correspondence_indices: Optional[Sequence[tuple[int, int]]] = None,
    icp_iters: int = 15,
) -> Sim3Transform:
    """Estimate `Sim(3)` alignment uniformly across systems without leaking GT into rendering.

    1. If explicit `(pred_idx, gt_idx)` box correspondences (>=3) are supplied, uses Umeyama on box centers/corners.
    2. Otherwise, initializes isotropic scale + centroid translation from point-cloud bounding spread (or box centers)
       and runs trimmed `Sim(3)` ICP on `(pred_pts, gt_pts)` so non-metric outputs (`MIDI`) and metric outputs are
       aligned by the exact same geometric rule.
    """
    if correspondence_indices is not None and len(correspondence_indices) >= 1:
        p_anchors: list[np.ndarray] = []
        g_anchors: list[np.ndarray] = []
        for pi, gi in correspondence_indices:
            pb = pred_boxes[pi]
            gb = gt_boxes[gi]
            # Center + top/bottom Z centers give >=3 non-collinear points as soon as >=2 boxes exist
            c_p = np.asarray(pb.center, dtype=np.float64)
            c_g = np.asarray(gb.center, dtype=np.float64)
            p_anchors.extend([c_p, c_p + np.array([0.0, 0.0, 0.5 * pb.extents[2]])])
            g_anchors.extend([c_g, c_g + np.array([0.0, 0.0, 0.5 * gb.extents[2]])])
        if len(p_anchors) >= 3:
            pa = np.stack(p_anchors, axis=0)
            ga = np.stack(g_anchors, axis=0)
            if np.linalg.matrix_rank(pa - pa.mean(axis=0)) >= 2:
                return umeyama_sim3_align(pa, ga, allow_scale=True)

    if pred_pts is not None and gt_pts is not None and len(pred_pts) >= 8 and len(gt_pts) >= 8:
        p_sub = np.asarray(pred_pts, dtype=np.float64)
        g_sub = np.asarray(gt_pts, dtype=np.float64)
        if len(p_sub) > 2048:
            rng = np.random.default_rng(0)
            p_sub = p_sub[rng.choice(len(p_sub), size=2048, replace=False)]
        if len(g_sub) > 4096:
            rng = np.random.default_rng(1)
            g_sub = g_sub[rng.choice(len(g_sub), size=4096, replace=False)]

        mu_p = p_sub.mean(axis=0)
        mu_g = g_sub.mean(axis=0)
        rms_p = float(np.sqrt(np.mean(np.sum((p_sub - mu_p) ** 2, axis=1))))
        rms_g = float(np.sqrt(np.mean(np.sum((g_sub - mu_g) ** 2, axis=1))))
        s0 = (rms_g / max(rms_p, 1e-6)) if rms_p > 1e-6 else 1.0
        cur = Sim3Transform(scale=s0, rotation=np.eye(3, dtype=np.float64), translation=mu_g - s0 * mu_p)

        tree = cKDTree(g_sub)
        for _ in range(max(1, icp_iters)):
            warped = cur.apply_points(p_sub)
            dists, nn_idx = tree.query(warped, k=1)
            # Trimmed 80% inliers for robustness to missing/extra objects
            cutoff = float(np.quantile(dists, 0.85)) + 1e-6
            keep = dists <= cutoff
            if int(np.sum(keep)) < 6:
                keep = np.ones(len(p_sub), dtype=bool)
            cur = umeyama_sim3_align(p_sub[keep], g_sub[nn_idx[keep]], allow_scale=True)
        return cur

    return Sim3Transform(scale=1.0, rotation=np.eye(3, dtype=np.float64), translation=np.zeros(3, dtype=np.float64))


# ---------------------------------------------------------------------------
# 3. Exact 3D Oriented Bounding Box IoU & Yaw Error
# ---------------------------------------------------------------------------
def _polygon_area_2d(poly: Sequence[tuple[float, float]]) -> float:
    n = len(poly)
    if n < 3:
        return 0.0
    area = 0.0
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return 0.5 * abs(area)


def _sutherland_hodgman_clip(
    subject: list[tuple[float, float]],
    clipper: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Clip a 2D polygon against a counter-clockwise convex `clipper` polygon."""

    def _inside(pt: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> bool:
        return (b[0] - a[0]) * (pt[1] - a[1]) - (b[1] - a[1]) * (pt[0] - a[0]) >= -1e-10

    def _intersect(
        p1: tuple[float, float],
        p2: tuple[float, float],
        a: tuple[float, float],
        b: tuple[float, float],
    ) -> tuple[float, float]:
        dx1, dy1 = p2[0] - p1[0], p2[1] - p1[1]
        dx2, dy2 = b[0] - a[0], b[1] - a[1]
        denom = dx1 * dy2 - dy1 * dx2
        if abs(denom) < 1e-12:
            return p2
        t = ((a[0] - p1[0]) * dy2 - (a[1] - p1[1]) * dx2) / denom
        return (p1[0] + t * dx1, p1[1] + t * dy1)

    out = list(subject)
    for i in range(len(clipper)):
        a = clipper[i]
        b = clipper[(i + 1) % len(clipper)]
        inp = out
        out = []
        if not inp:
            break
        s = inp[-1]
        for e in inp:
            if _inside(e, a, b):
                if not _inside(s, a, b):
                    out.append(_intersect(s, e, a, b))
                out.append(e)
            elif _inside(s, a, b):
                out.append(_intersect(s, e, a, b))
            s = e
    return out


def _raw_3d_obb_iou(box_a: OrientedBox3D, box_b: OrientedBox3D, yaw_a: float) -> float:
    az0 = box_a.center[2] - 0.5 * box_a.extents[2]
    az1 = box_a.center[2] + 0.5 * box_a.extents[2]
    bz0 = box_b.center[2] - 0.5 * box_b.extents[2]
    bz1 = box_b.center[2] + 0.5 * box_b.extents[2]
    inter_z = max(0.0, min(az1, bz1) - max(az0, bz0))
    if inter_z <= 0.0:
        return 0.0

    poly_a = box_a.bev_polygon(yaw_override_deg=yaw_a)
    poly_b = box_b.bev_polygon()
    clipped = _sutherland_hodgman_clip(poly_a, poly_b)
    inter_xy = _polygon_area_2d(clipped)
    if inter_xy <= 0.0:
        return 0.0

    inter_vol = inter_xy * inter_z
    vol_a = max(0.0, box_a.extents[0] * box_a.extents[1] * box_a.extents[2])
    vol_b = max(0.0, box_b.extents[0] * box_b.extents[1] * box_b.extents[2])
    union_vol = vol_a + vol_b - inter_vol
    return float(inter_vol / union_vol) if union_vol > 1e-12 else 0.0


def compute_3d_obb_iou(pred_box: OrientedBox3D, gt_box: OrientedBox3D, symmetry_aware: bool = True) -> float:
    """Compute 3D oriented bounding box IoU (with optional symmetry awareness on `gt_box.symmetry`)."""
    if not symmetry_aware or gt_box.symmetry == "none":
        return _raw_3d_obb_iou(pred_box, gt_box, pred_box.yaw_deg)
    if gt_box.symmetry == "2way":
        offsets = (0.0, 180.0)
    elif gt_box.symmetry == "continuous":
        offsets = tuple(float(k) for k in range(0, 360, 15))
    else:  # "4way"
        offsets = (0.0, 90.0, 180.0, 270.0)
    return max(_raw_3d_obb_iou(pred_box, gt_box, pred_box.yaw_deg + off) for off in offsets)


def compute_canonical_yaw_error_deg(pred_yaw_deg: float, gt_yaw_deg: float, symmetry: str = "none") -> float:
    """Return shortest angular yaw error in degrees (`[0, 180]` for `none`, `[0, 90]` for `2way`, `[0, 45]` for `4way`)."""
    if symmetry == "continuous":
        return 0.0
    period = 90.0 if symmetry == "4way" else (180.0 if symmetry == "2way" else 360.0)
    half = 0.5 * period
    return abs(((pred_yaw_deg - gt_yaw_deg + half) % period) - half)


def match_and_score_3d_boxes(
    pred_boxes: Sequence[OrientedBox3D],
    gt_boxes: Sequence[OrientedBox3D],
    symmetry_aware: bool = True,
    iou_threshold: float = 0.25,
    evaluate_yaw: bool = False,
) -> dict[str, Any]:
    """Match predicted 3D OBBs to GT OBBs with Hungarian assignment and compute IoU, F1@0.25, and optional yaw error."""
    n_p = len(pred_boxes)
    n_g = len(gt_boxes)
    if n_g == 0:
        return {
            "mean_box_iou": 1.0 if n_p == 0 else 0.0,
            "precision_at_25": 1.0 if n_p == 0 else 0.0,
            "recall_at_25": 1.0,
            "f1_at_25": 1.0 if n_p == 0 else 0.0,
            "yaw_error_deg": 0.0 if (evaluate_yaw and n_p == 0) else None,
            "matches": [],
        }
    if n_p == 0:
        return {
            "mean_box_iou": 0.0,
            "precision_at_25": 0.0,
            "recall_at_25": 0.0,
            "f1_at_25": 0.0,
            "yaw_error_deg": 180.0 if evaluate_yaw else None,
            "matches": [],
        }

    iou_mat = np.zeros((n_p, n_g), dtype=np.float64)
    for i, pb in enumerate(pred_boxes):
        for j, gb in enumerate(gt_boxes):
            iou_mat[i, j] = compute_3d_obb_iou(pb, gb, symmetry_aware=symmetry_aware)

    row_ind, col_ind = linear_sum_assignment(-iou_mat)
    gt_ious = np.zeros(n_g, dtype=np.float64)
    matches: list[dict[str, Any]] = []
    yaw_errors: list[float] = []
    tp = 0
    for r, c in zip(row_ind, col_ind):
        iou_val = float(iou_mat[r, c])
        gt_ious[c] = iou_val
        if iou_val >= iou_threshold:
            tp += 1
        y_err: Optional[float] = None
        if evaluate_yaw:
            # Canonical yaw error evaluates exact front orientation (`symmetry="none"` when front axis is verified)
            sym_for_yaw = "none" if gt_boxes[c].front_axis_verified else gt_boxes[c].symmetry
            y_err = compute_canonical_yaw_error_deg(pred_boxes[r].yaw_deg, gt_boxes[c].yaw_deg, symmetry=sym_for_yaw)
            yaw_errors.append(y_err)
        matches.append(
            {
                "pred_idx": int(r),
                "gt_idx": int(c),
                "pred_label": pred_boxes[r].label,
                "gt_label": gt_boxes[c].label,
                "iou_3d": round(iou_val, 5),
                "yaw_error_deg": round(y_err, 3) if y_err is not None else None,
            }
        )

    prec = tp / float(n_p)
    rec = tp / float(n_g)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "mean_box_iou": float(np.mean(gt_ious)),
        "precision_at_25": float(prec),
        "recall_at_25": float(rec),
        "f1_at_25": float(f1),
        "yaw_error_deg": float(np.mean(yaw_errors)) if (evaluate_yaw and yaw_errors) else None,
        "matches": matches,
    }


# ---------------------------------------------------------------------------
# 4. Point-Cloud F-Score & Chamfer (Full & Hypersim Visible-Surface)
# ---------------------------------------------------------------------------
def compute_pointcloud_metrics(
    pred_pts: np.ndarray,
    gt_pts: np.ndarray,
    thresholds: Sequence[float] = (0.05, 0.10),
) -> dict[str, float]:
    """Compute bidirectional Chamfer-L1 (m), Chamfer-L2 (m^2), and F-scores at `5cm` & `10cm`."""
    p = np.asarray(pred_pts, dtype=np.float64)
    g = np.asarray(gt_pts, dtype=np.float64)
    if p.ndim != 2 or g.ndim != 2 or p.shape[1] != 3 or g.shape[1] != 3 or len(p) == 0 or len(g) == 0:
        res: dict[str, float] = {"chamfer_l1_m": 1e3, "chamfer_l2_m2": 1e6}
        for t in thresholds:
            tag = f"{int(round(t * 100))}cm"
            res[f"fscore_{tag}"] = 0.0
            res[f"precision_{tag}"] = 0.0
            res[f"recall_{tag}"] = 0.0
        return res

    tree_g = cKDTree(g)
    tree_p = cKDTree(p)
    d_p2g, _ = tree_g.query(p, k=1)
    d_g2p, _ = tree_p.query(g, k=1)

    chamfer_l1 = 0.5 * (float(np.mean(d_p2g)) + float(np.mean(d_g2p)))
    chamfer_l2 = 0.5 * (float(np.mean(d_p2g**2)) + float(np.mean(d_g2p**2)))
    out: dict[str, float] = {
        "chamfer_l1_m": chamfer_l1,
        "chamfer_l2_m2": chamfer_l2,
    }
    for t in thresholds:
        tag = f"{int(round(t * 100))}cm"
        prec = float(np.mean(d_p2g <= t))
        rec = float(np.mean(d_g2p <= t))
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
        out[f"precision_{tag}"] = prec
        out[f"recall_{tag}"] = rec
        out[f"fscore_{tag}"] = f1
    return out


def backproject_visible_surface_from_depth(
    depth_z_cam: np.ndarray,
    cam_to_world_4x4: np.ndarray,
    proj_4x4: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    max_points: int = 20000,
) -> np.ndarray:
    """Back-project a camera-space planar Z-depth image (`depth_z_cam > 0`) using a full `4x4` OpenGL/Hypersim
    projection matrix `M_proj` (accurately handling tilt-shift / off-axis frustums) + `cam_to_world_4x4`.

    Convention (`Hypersim` / OpenGL camera space, camera looking down `-Z_cam`, `+X` right, `+Y` up):
      `ndc_x = M[0,0] * X/(-Z) + M[0,2]`, `ndc_y = M[1,1] * Y/(-Z) + M[1,2]`
      => `X_cam = (ndc_x - M[0,2]) / M[0,0] * depth_z`, `Y_cam = (ndc_y - M[1,2]) / M[1,1] * depth_z`, `Z_cam = -depth_z`.
    """
    d = np.asarray(depth_z_cam, dtype=np.float64)
    h, w = d.shape
    mask = (d > 1e-4) & np.isfinite(d)
    if valid_mask is not None:
        mask &= np.asarray(valid_mask, dtype=bool)
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return np.zeros((0, 3), dtype=np.float64)

    if len(xs) > max_points:
        rng = np.random.default_rng(42)
        sel = rng.choice(len(xs), size=max_points, replace=False)
        xs, ys = xs[sel], ys[sel]

    z = d[ys, xs]
    ndc_x = 2.0 * ((xs + 0.5) / float(w)) - 1.0
    ndc_y = 1.0 - 2.0 * ((ys + 0.5) / float(h))
    m = np.asarray(proj_4x4, dtype=np.float64)
    x_cam = ((ndc_x - m[0, 2]) / m[0, 0]) * z
    y_cam = ((ndc_y - m[1, 2]) / m[1, 1]) * z
    z_cam = -z

    pts_cam_h = np.stack([x_cam, y_cam, z_cam, np.ones_like(z)], axis=1)
    c2w = np.asarray(cam_to_world_4x4, dtype=np.float64)
    pts_world = (pts_cam_h @ c2w.T)[:, :3]
    return pts_world


def sample_visible_surface_from_trimesh(
    scene_or_mesh: Any,
    cam_to_world_4x4: np.ndarray,
    proj_4x4: np.ndarray,
    width: int = 160,
    height: int = 120,
) -> np.ndarray:
    """Raycast a predicted `trimesh.Trimesh` / `trimesh.Scene` from the input camera using `proj_4x4`
    (pure NumPy screen-tiled Möller-Trumbore Z-buffer, requiring no external `rtree`/`pyembree` C deps)
    so `Hypersim` F-score & Chamfer compare visible surfaces fairly against visible-surface ground truth.
    """
    import trimesh

    if isinstance(scene_or_mesh, trimesh.Scene):
        mesh = scene_or_mesh.to_geometry() if hasattr(scene_or_mesh, "to_geometry") else scene_or_mesh.dump(concatenate=True)
    else:
        mesh = scene_or_mesh
    if mesh is None or len(mesh.faces) == 0:
        return np.zeros((0, 3), dtype=np.float64)

    c2w = np.asarray(cam_to_world_4x4, dtype=np.float64)
    w2c = np.linalg.inv(c2w)
    m = np.asarray(proj_4x4, dtype=np.float64)

    verts_w = np.asarray(mesh.vertices, dtype=np.float64)
    verts_h = np.hstack([verts_w, np.ones((len(verts_w), 1), dtype=np.float64)])
    verts_c = (verts_h @ w2c.T)[:, :3]
    faces = np.asarray(mesh.faces, dtype=np.int64)
    tris_c = verts_c[faces]  # (F, 3, 3) in OpenGL camera space (-Z forward)

    # Keep triangles with at least one vertex in front of near plane (Z_cam < -0.05)
    valid_f = np.any(tris_c[:, :, 2] < -0.05, axis=1)
    tris_c = tris_c[valid_f]
    if len(tris_c) == 0:
        return np.zeros((0, 3), dtype=np.float64)

    # Precompute camera-space ray directions for every pixel (H, W, 3)
    xs = (2.0 * ((np.arange(width, dtype=np.float64) + 0.5) / float(width)) - 1.0 - m[0, 2]) / m[0, 0]
    ys = (1.0 - 2.0 * ((np.arange(height, dtype=np.float64) + 0.5) / float(height)) - m[1, 2]) / m[1, 1]
    gx, gy = np.meshgrid(xs, ys)
    dirs_c = np.stack([gx, gy, -np.ones_like(gx)], axis=-1)
    dirs_c /= np.linalg.norm(dirs_c, axis=-1, keepdims=True).clip(min=1e-12)

    t_buf = np.full((height, width), np.inf, dtype=np.float64)
    hit_c = np.zeros((height, width, 3), dtype=np.float64)

    # Project triangle vertices (clamping Z_cam <= -0.02 for screen AABB bound) to 2D pixel tiles
    zc_safe = np.minimum(tris_c[:, :, 2], -0.02)
    inv_z = -1.0 / zc_safe
    ndc_tx = m[0, 0] * tris_c[:, :, 0] * inv_z + m[0, 2]
    ndc_ty = m[1, 1] * tris_c[:, :, 1] * inv_z + m[1, 2]
    px = (ndc_tx + 1.0) * 0.5 * width
    py = (1.0 - ndc_ty) * 0.5 * height

    x0s = np.clip(np.floor(px.min(axis=1)).astype(np.int64), 0, width - 1)
    x1s = np.clip(np.ceil(px.max(axis=1)).astype(np.int64) + 1, 0, width)
    y0s = np.clip(np.floor(py.min(axis=1)).astype(np.int64), 0, height - 1)
    y1s = np.clip(np.ceil(py.max(axis=1)).astype(np.int64) + 1, 0, height)

    eps = 1e-9
    valid_box = (x1s > x0s) & (y1s > y0s)
    small_mask = valid_box & ((x1s - x0s) <= 4) & ((y1s - y0s) <= 4)
    large_indices = np.flatnonzero(valid_box & ~small_mask)

    # 1. C-vectorized exact Möller-Trumbore pass for <=4x4 pixel micro-triangles (99.9% of dense meshes)
    if np.any(small_mask):
        s_tris = tris_c[small_mask]
        sx0, sx1 = x0s[small_mask], x1s[small_mask]
        sy0, sy1 = y0s[small_mask], y1s[small_mask]
        sv0 = s_tris[:, 0]
        se1 = s_tris[:, 1] - sv0
        se2 = s_tris[:, 2] - sv0
        sq_all = np.cross(-sv0, se1)
        st_num_all = np.sum(se2 * sq_all, axis=1)

        for dy in range(4):
            iy_all = sy0 + dy
            row_ok = iy_all < sy1
            if not np.any(row_ok):
                continue
            for dx in range(4):
                ix_all = sx0 + dx
                act = np.flatnonzero(row_ok & (ix_all < sx1))
                if len(act) == 0:
                    continue
                iy = iy_all[act]
                ix = ix_all[act]
                d_ray = dirs_c[iy, ix]  # (M, 3)
                e1 = se1[act]
                e2 = se2[act]
                v0 = sv0[act]
                h_vec = np.cross(d_ray, e2)
                a_det = np.sum(h_vec * e1, axis=1)
                ok = np.abs(a_det) > eps
                if not np.any(ok):
                    continue
                sub = np.flatnonzero(ok)
                f_inv = 1.0 / a_det[sub]
                u_bary = -f_inv * np.sum(v0[sub] * h_vec[sub], axis=1)
                ok2 = (u_bary >= -1e-6) & (u_bary <= 1.0 + 1e-6)
                if not np.any(ok2):
                    continue
                sub2 = sub[ok2]
                f_inv2 = f_inv[ok2]
                u_bary2 = u_bary[ok2]
                q_sub = sq_all[act[sub2]]
                v_bary = f_inv2 * np.sum(d_ray[sub2] * q_sub, axis=1)
                ok3 = (v_bary >= -1e-6) & (u_bary2 + v_bary <= 1.0 + 1e-6)
                if not np.any(ok3):
                    continue
                sub3 = sub2[ok3]
                t_ray = f_inv2[ok3] * st_num_all[act[sub3]]
                ok4 = t_ray > 0.05
                if not np.any(ok4):
                    continue
                fin = sub3[ok4]
                t_hit = t_ray[ok4]
                iy_h = iy[fin]
                ix_h = ix[fin]
                # Sort ascending by t_hit so the first occurrence of each pixel is its minimum-depth hit
                order = np.argsort(t_hit)
                iy_s = iy_h[order]
                ix_s = ix_h[order]
                t_s = t_hit[order]
                lin = iy_s * width + ix_s
                _, first_idx = np.unique(lin, return_index=True)
                iy_u = iy_s[first_idx]
                ix_u = ix_s[first_idx]
                t_u = t_s[first_idx]
                closer = t_u < t_buf[iy_u, ix_u]
                if np.any(closer):
                    iy_c, ix_c, t_c = iy_u[closer], ix_u[closer], t_u[closer]
                    t_buf[iy_c, ix_c] = t_c
                    hit_c[iy_c, ix_c] = dirs_c[iy_c, ix_c] * t_c[:, None]

    # 2. Per-triangle tile pass for large (>4px) triangles
    for fi in large_indices:
        ix0, ix1, iy0, iy1 = int(x0s[fi]), int(x1s[fi]), int(y0s[fi]), int(y1s[fi])
        v0, v1, v2 = tris_c[fi, 0], tris_c[fi, 1], tris_c[fi, 2]
        e1 = v1 - v0
        e2 = v2 - v0
        d_tile = dirs_c[iy0:iy1, ix0:ix1]  # (th, tw, 3)
        h_vec = np.cross(d_tile, e2)
        a_det = np.einsum("ijk,k->ij", h_vec, e1)
        mask = np.abs(a_det) > eps
        if not np.any(mask):
            continue
        f_inv = np.zeros_like(a_det)
        f_inv[mask] = 1.0 / a_det[mask]
        s_vec = -v0  # ray origin in camera space is (0, 0, 0)
        u_bary = f_inv * np.dot(s_vec, h_vec.reshape(-1, 3).T).reshape(a_det.shape)
        mask &= (u_bary >= -1e-6) & (u_bary <= 1.0 + 1e-6)
        if not np.any(mask):
            continue
        q_vec = np.cross(s_vec, e1)
        v_bary = f_inv * np.einsum("ijk,k->ij", d_tile, q_vec)
        mask &= (v_bary >= -1e-6) & (u_bary + v_bary <= 1.0 + 1e-6)
        if not np.any(mask):
            continue
        t_ray = f_inv * float(np.dot(e2, q_vec))
        cur_t = t_buf[iy0:iy1, ix0:ix1]
        closer = mask & (t_ray > 0.05) & (t_ray < cur_t)
        if np.any(closer):
            cur_t[closer] = t_ray[closer]
            hit_c[iy0:iy1, ix0:ix1][closer] = d_tile[closer] * t_ray[closer, None]

    valid_px = np.isfinite(t_buf)
    if not np.any(valid_px):
        return np.zeros((0, 3), dtype=np.float64)
    pts_c = hit_c[valid_px]
    pts_c_h = np.hstack([pts_c, np.ones((len(pts_c), 1), dtype=np.float64)])
    return (pts_c_h @ c2w.T)[:, :3]


# ---------------------------------------------------------------------------
# 5. Unified Scene Reconstruction Evaluator
# ---------------------------------------------------------------------------
def evaluate_scene_reconstruction(
    scene_id: str,
    dataset: str,
    pred_boxes: Sequence[OrientedBox3D],
    gt_boxes: Sequence[OrientedBox3D],
    pred_points: np.ndarray,
    gt_points: np.ndarray,
    is_metric_prediction: bool = True,
    correspondence_indices: Optional[Sequence[tuple[int, int]]] = None,
    s3_ids_path: Path = REPO_ROOT / "outputs" / "s0_audit" / "s3_cached_photo_ids.json",
    pilot_ids_path: Optional[Path] = None,
    midi_all_room_ids: Optional[Sequence[str]] = None,
) -> SceneReconEvalResult:
    """Evaluate a reconstructed 3D scene under the shared `Sim(3)` alignment rule + disjointness assertions."""
    assert_disjoint_scene_ids([scene_id], s3_ids_path=s3_ids_path, pilot_ids_path=pilot_ids_path)
    ds_norm = dataset.strip().lower()
    if ds_norm not in ("hypersim", "3d_front"):
        raise ValueError(f"Unsupported dataset '{dataset}'; expected 'hypersim' or '3d_front'.")
    if ds_norm == "3d_front" and midi_all_room_ids is not None:
        validate_midi_3dfront_test_ids([scene_id], midi_all_room_ids)

    eval_yaw = ds_norm == "3d_front"

    # 1. Shared Sim(3) similarity alignment (applied identically to every system!)
    sim3 = estimate_scene_sim3(
        pred_boxes=pred_boxes,
        gt_boxes=gt_boxes,
        pred_pts=pred_points,
        gt_pts=gt_points,
        correspondence_indices=correspondence_indices,
    )
    aligned_boxes = [sim3.apply_box(b) for b in pred_boxes]
    aligned_pts = sim3.apply_points(pred_points) if len(pred_points) > 0 else np.zeros((0, 3), dtype=np.float64)

    box_aligned = match_and_score_3d_boxes(
        aligned_boxes,
        gt_boxes,
        symmetry_aware=True,
        evaluate_yaw=eval_yaw,
    )
    pc_aligned = compute_pointcloud_metrics(aligned_pts, gt_points)

    # 2. Separate unaligned metric evaluation (reported ONLY for metric-predicting systems per §3.2)
    unaligned_box_iou: Optional[float] = None
    unaligned_f5: Optional[float] = None
    unaligned_cd: Optional[float] = None
    unaligned_scale_err: Optional[float] = None
    if is_metric_prediction:
        box_raw = match_and_score_3d_boxes(pred_boxes, gt_boxes, symmetry_aware=True, evaluate_yaw=False)
        pc_raw = compute_pointcloud_metrics(pred_points, gt_points)
        unaligned_box_iou = box_raw["mean_box_iou"]
        unaligned_f5 = pc_raw["fscore_5cm"]
        unaligned_cd = pc_raw["chamfer_l1_m"]
        # Ideal metric prediction needs sim3.scale == 1.0 -> deviation in percent:
        unaligned_scale_err = abs(sim3.scale - 1.0) * 100.0

    return SceneReconEvalResult(
        scene_id=scene_id,
        dataset=ds_norm,
        aligned_mean_box_iou=box_aligned["mean_box_iou"],
        aligned_box_f1_at_25=box_aligned["f1_at_25"],
        aligned_box_precision_at_25=box_aligned["precision_at_25"],
        aligned_box_recall_at_25=box_aligned["recall_at_25"],
        aligned_fscore_5cm=pc_aligned["fscore_5cm"],
        aligned_fscore_10cm=pc_aligned["fscore_10cm"],
        aligned_chamfer_l1_m=pc_aligned["chamfer_l1_m"],
        aligned_chamfer_l2_m2=pc_aligned["chamfer_l2_m2"],
        yaw_error_deg=box_aligned["yaw_error_deg"],
        sim3_scale=sim3.scale,
        unaligned_metric_available=is_metric_prediction,
        unaligned_mean_box_iou=unaligned_box_iou,
        unaligned_fscore_5cm=unaligned_f5,
        unaligned_chamfer_l1_m=unaligned_cd,
        unaligned_scale_error_pct=unaligned_scale_err,
        diagnostics={"box_matches": box_aligned["matches"]},
    )
