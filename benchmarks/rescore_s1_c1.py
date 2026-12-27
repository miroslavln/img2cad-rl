"""Re-score System C1 on the S1 pilot from saved boxes, using the current `cleanup_contact_and_extents`.

CPU only, a few seconds. Needs `outputs/s1_hypersim_pilot/` (manifest + `results/s1_progress_meta.tar.gz`).
Limits: box metrics only (predicted meshes are not stored locally, so visible F-score is not recomputed), and the metric
scale comes from System D's MoGe-2-based object distances instead of the runner's per-mask MoGe-2 distances.

Run: python -m benchmarks.rescore_s1_c1
"""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import tarfile
from typing import Any

import numpy as np

from benchmarks.eval_recon import OrientedBox3D, estimate_scene_sim3, match_and_score_3d_boxes
from blender_env.pose_solver import cleanup_contact_and_extents

PILOT = Path(__file__).resolve().parent.parent / "outputs" / "s1_hypersim_pilot"
SEEDS = (0, 1, 2)


def _boxes(objs: list[dict[str, Any]]) -> list[OrientedBox3D]:
    return [OrientedBox3D(tuple(o["center"]), tuple(o["extents"]), float(o["yaw_deg"]), o["label"]) for o in objs]


def _score(pred: list[OrientedBox3D], gt: list[OrientedBox3D]) -> tuple[float, float, float]:
    sim3 = estimate_scene_sim3(pred, gt, correspondence_indices=[(i, i) for i in range(len(gt))])
    m = match_and_score_3d_boxes([sim3.apply_box(b) for b in pred], gt)
    return m["mean_box_iou"], m["f1_at_25"], abs(sim3.scale - 1.0) * 100.0


def rescore() -> dict[str, Any]:
    manifest = json.loads((PILOT / "pilot_manifest.json").read_text(encoding="utf-8"))
    means: dict[str, list[np.ndarray]] = {k: [] for k in ("C0", "C1", "A_phase13_7b", "B_midi", "D_5dof")}
    with tarfile.open(PILOT / "results" / "s1_progress_meta.tar.gz") as tar:

        def read(name: str) -> dict[str, Any]:
            return json.load(tar.extractfile(name))  # type: ignore[arg-type]

        for sc in manifest["scenes"]:
            sid, gt = sc["scene_id"], _boxes(sc["gt_boxes"])
            cam = np.asarray(read(f"moge_cache/{sid}.json")["cam_location"])
            runs: dict[str, list[tuple[float, float, float]]] = {k: [] for k in means}
            for seed in SEEDS:
                pred = {
                    s: _boxes(read(f"predictions/{s}/seed_{seed}/{sid}.json")["objects"])
                    for s in ("C0_sam3d_raw", "A_phase13_7b", "B_midi", "D_5dof")
                }
                raw = pred["C0_sam3d_raw"]
                dist = lambda b: float(np.linalg.norm(np.asarray(b.center) - cam))  # noqa: E731
                scale = float(np.median([dist(d) / dist(c) for c, d in zip(raw, pred["D_5dof"])]))
                metric = [
                    replace(
                        b,
                        center=tuple(cam + scale * (np.asarray(b.center) - cam)),
                        extents=tuple(scale * e for e in b.extents),
                    )
                    for b in raw
                ]
                # Same arguments as `s1_cloud_runners.run_stage_sam3d`
                c1 = cleanup_contact_and_extents(metric, floor_z=0.0, snap_floor_tol_m=0.04, max_floating_drop_m=0.0)
                runs["C0"].append(_score(raw, gt))
                runs["C1"].append(_score(c1, gt))
                for s in ("A_phase13_7b", "B_midi", "D_5dof"):
                    runs[s].append(_score(pred[s], gt))
            for k, v in runs.items():
                means[k].append(np.mean(v, axis=0))

    arr = {k: np.asarray(v) for k, v in means.items()}
    idx = np.random.default_rng(20261227).integers(0, len(arr["C1"]), size=(5000, len(arr["C1"])))
    out: dict[str, Any] = {
        "c0_box_iou": round(float(arr["C0"][:, 0].mean()), 4),
        "c1_box_iou": round(float(arr["C1"][:, 0].mean()), 4),
        "c1_box_f1_at_25": round(float(arr["C1"][:, 1].mean()), 4),
        "c1_unaligned_scale_error_pct": round(float(arr["C1"][:, 2].mean()), 2),
        "c1_visible_fscore": None,
    }
    for other in ("C0", "A_phase13_7b", "B_midi", "D_5dof"):
        diff = arr["C1"][:, 0] - arr[other][:, 0]
        lo, hi = np.quantile(diff[idx].mean(axis=1), [0.025, 0.975])
        out[f"c1_minus_{other}_box_iou"] = {
            "mean_diff": round(float(diff.mean()), 4),
            "ci95": [round(float(lo), 4), round(float(hi), 4)],
        }
    return out


if __name__ == "__main__":
    print(json.dumps(rescore(), indent=2))
