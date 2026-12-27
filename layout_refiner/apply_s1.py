"""Apply the frozen layout refiner to saved S1 predictions, score it, and check the S1R step 1 pass marks (plan section 4).

`--work-dir` is an S1 working directory holding `predictions/<source>/` (JSON and meshes) and `moge_cache/*.npz`. It is only
read. Refined predictions, scores and `s1r_step1_report.json` go to `--out-dir`:

    python -m layout_refiner.apply_s1 --work-dir <S1 results> --bench-dir outputs/s1_full_benchmark
"""

from __future__ import annotations

import argparse
import hashlib
import json
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image
import torch
import trimesh

from benchmarks.run_s1_bakeoff import compute_paired_bootstrap_margins
from benchmarks.s1_cloud_runners import run_stage_evaluate, run_stage_merge_shards
from layout_refiner.build_pilot_eval import NAMES
from layout_refiner.data import MAX_OBJ, canonical, rot_z
from layout_refiner.model import LayoutRefiner
from layout_refiner.train import ROOT, VARIANTS, refine

# The three models named in the plan before any S1.2 result existed
FROZEN = {
    ROOT / "free_test/joint/joint_s0.pt": "36be8f8bc940a7d5ef70d6f44bc5a53b28c41c13e47be264edd3c0947a91642f",
    ROOT / "free_test/joint_s1/joint_s1.pt": "ee0a50e0d78c7cea5add3c4400c03a550160206d3844e72774806a1aa4b26322",
    ROOT / "free_test/joint_s2/joint_s2.pt": "f8d76c806e3ba7fa8d39b2a00a1dd15366ab4d1dedf19dd49eec93758403961b",
}
SOURCE = "C0_sam3d_raw"
HYPERSIM_VIEWS = 50
MIN_GAIN, MAX_F1_LOSS = 0.02, 0.03
MIN_POINTS = 200  # as in training
DRAWS = 8  # random point samples to average over: on the pilot, a single draw moves the mean gain between 0.030 and 0.044
OTHER_CLASSES = {"stool": "chair", "others": "cabinet"}  # 3D-FRONT labels without a training class


def load_model(path: Path) -> LayoutRefiner:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = LayoutRefiner(**VARIANTS[ck["variant"]])
    model.load_state_dict(ck["state"])
    return model


def scene_inputs(scene: dict[str, Any], bench: Path, moge_npz: Path) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Return the camera position, the rotation from world to refiner frame, and the depth-point and image inputs."""
    z = np.load(moge_npz)
    pw, ok, c2w = z["points_world"].astype(float), z["valid_mask"].astype(bool), z["cam_to_world_4x4"].astype(float)
    ok &= np.isfinite(pw).all(-1)
    h, w = ok.shape
    masks = [np.asarray(Image.open(bench / g["mask_rel"]).convert("L")) > 127 for g in scene["gt_boxes"]]
    if any(m.shape != (h, w) for m in masks):
        raise ValueError(f"{scene['scene_id']}: masks and point map have different sizes")
    fwd = c2w[:3, 2]
    r = rot_z(np.pi / 2 - np.arctan2(fwd[1], fwd[0]))  # horizontal view direction becomes +y
    rng = np.random.default_rng(zlib.crc32(scene["scene_id"].encode()))

    def sample(m: np.ndarray, n: int) -> np.ndarray | None:
        """`(DRAWS, n, 3)` points under the mask, or `None` if too few are valid."""
        idx = np.flatnonzero(m & ok)
        if len(idx) < MIN_POINTS:
            return None
        pick = np.stack([rng.choice(idx, n, replace=len(idx) < n) for _ in range(DRAWS)])
        return (pw.reshape(-1, 3)[pick] - c2w[:3, 3]) @ r.T

    pts = [sample(m, 256) for m in masks]
    use = [i for i, p in enumerate(pts) if p is not None][:MAX_OBJ]
    bg = sample(~np.any(masks, 0), 512)
    if bg is None:
        use = []
    labels = [OTHER_CLASSES.get(g["label"], g["label"]) for g in scene["gt_boxes"]]
    img = [[*(np.array(g["bbox_2d_px"]) / [w, h, w, h]), m.mean()] for g, m in zip(scene["gt_boxes"], masks)]
    return c2w[:3, 3], r, {
        "use": np.array(use, dtype=int),
        "pts": np.array([pts[i] for i in use]),  # (n, DRAWS, 256, 3)
        "bg": bg,
        "cls": np.array([NAMES.index(labels[i]) for i in use], dtype=int),
        "img": np.array([img[i] for i in use]),
    }


def to_frame(boxes: np.ndarray, cam: np.ndarray, r: np.ndarray) -> np.ndarray:
    """World boxes to the refiner frame, with the yaw range used in training."""
    out = boxes.copy()
    out[:, :3] = (boxes[:, :3] - cam) @ r.T
    out[:, 6] += np.degrees(np.arctan2(r[1, 0], r[0, 0]))
    return canonical(out)


def from_frame(boxes: np.ndarray, cam: np.ndarray, r: np.ndarray) -> np.ndarray:
    out = boxes.copy()
    out[:, :3] = boxes[:, :3] @ r + cam
    out[:, 6] -= np.degrees(np.arctan2(r[1, 0], r[0, 0]))
    return out


def move_with_box(points: np.ndarray, old: np.ndarray, new: np.ndarray) -> np.ndarray:
    """Carry points from box `old` to box `new`. Both must list their axes in the same order."""
    local = (points - old[:3]) @ rot_z(np.radians(old[6])) * (new[3:6] / old[3:6])
    return local @ rot_z(np.radians(new[6])).T + new[:3]


def refine_boxes(net: LayoutRefiner, old: np.ndarray, inp: dict[str, np.ndarray], dev: str) -> np.ndarray:
    """Refine boxes given in the refiner frame, averaging over the point draws. Objects without points stay unchanged."""
    new, use = old.copy(), inp["use"]
    if len(use):
        runs = np.stack(refine(net, [(old[use], inp["pts"][:, d], inp["bg"][d], inp["cls"], inp["img"]) for d in range(DRAWS)], dev))
        runs[..., 3:6] = np.log(runs[..., 3:6])
        new[use] = runs.mean(0)
        new[use, 3:6] = np.exp(new[use, 3:6])
    return new


def _seed_dirs(work: Path, source: str) -> list[int]:
    return sorted(int(d.name[5:]) for d in (work / "predictions" / source).glob("seed_*"))


def apply(work: Path, bench: Path, out: Path, source: str, models: Sequence[Path]) -> dict[str, Any]:
    """Write raw (pointing at the original meshes) and refined predictions under `out/predictions`."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    nets = {f"refined_{p.stem}": load_model(p).to(dev) for p in models}
    if len(nets) != len(models):
        raise ValueError("model files need different names")
    scenes = json.loads((bench / "pilot_manifest.json").read_text(encoding="utf-8"))["scenes"]
    notes: dict[str, Any] = {"missing_moge": [], "object_count_mismatch": [], "objects_left_raw": {}}
    for sc in scenes:
        sid = sc["scene_id"]
        runs = {s: p for s in _seed_dirs(work, source) if (p := work / f"predictions/{source}/seed_{s}/{sid}.json").exists()}
        if not runs:
            continue
        moge = work / "moge_cache" / f"{sid}.npz"
        if not moge.exists():
            notes["missing_moge"].append(sid)
            continue
        cam, r, inp = scene_inputs(sc, bench, moge)
        use = inp["use"]
        if len(use) < len(sc["gt_boxes"]):
            notes["objects_left_raw"][sid] = sorted(set(range(len(sc["gt_boxes"]))) - set(use.tolist()))
        for seed, p in runs.items():
            raw = json.loads(p.read_text(encoding="utf-8"))
            objs = raw["objects"]
            if len(objs) != len(sc["gt_boxes"]):  # objects can no longer be matched to their masks
                notes["object_count_mismatch"].append(f"{sid} seed {seed}")
                continue
            for o in objs:
                o["mesh_rel"] = str((work / o["mesh_rel"]).resolve())
            _write(out, source, seed, raw)
            old = to_frame(np.array([[*o["center"], *o["extents"], o["yaw_deg"]] for o in objs], dtype=float), cam, r)
            meshes = [trimesh.load(o["mesh_rel"], force="mesh") for o in objs]
            for name, net in nets.items():
                new = refine_boxes(net, old, inp, dev)
                old_w, new_w = from_frame(old, cam, r), from_frame(new, cam, r)
                pred = {**raw, "system": name, "objects": [], "extra": {**raw.get("extra", {}), "refined_from": source}}
                for i, (o, m) in enumerate(zip(objs, meshes)):
                    rel = f"predictions/{name}/seed_{seed}/meshes/{Path(o['mesh_rel']).name}"
                    (out / rel).parent.mkdir(parents=True, exist_ok=True)
                    moved = m.copy()
                    moved.vertices = move_with_box(np.asarray(m.vertices, dtype=float), old_w[i], new_w[i])
                    moved.export(str(out / rel))
                    b = [round(float(v), 5) for v in new_w[i]]
                    pred["objects"].append({**o, "center": b[:3], "extents": b[3:6], "yaw_deg": b[6], "mesh_rel": rel})
                _write(out, name, seed, pred)
        print(f"[Refine] {sid}: {len(use)}/{len(sc['gt_boxes'])} objects, {len(runs)} seeds", flush=True)
    return {"systems": list(nets), **notes}


def _write(out: Path, system: str, seed: int, pred: dict[str, Any]) -> None:
    p = out / "predictions" / system / f"seed_{seed}" / f"{pred['scene_id']}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(pred, indent=2), encoding="utf-8")


def step1_verdict(records: dict[str, dict[str, list[dict[str, Any]]]], source: str, refined: Sequence[str], frozen: bool, expected: int = HYPERSIM_VIEWS) -> dict[str, Any]:
    """Average the refined models per scene, resample rooms, and compare with raw on Hypersim.

    `passed` is `None` when the test is not the one fixed in the plan or is incomplete, never a pass.
    """
    keep = lambda system: {s: r for s, r in records.get(system, {}).items() if s.startswith("hypersim_")}  # noqa: E731
    raw, by_model = keep(source), {m: keep(m) for m in refined}
    # A scene counts only if every model has a score for each raw run
    full = [s for s in raw if all(sorted(x["seed"] for x in by_model[m].get(s, [])) == sorted(x["seed"] for x in raw[s]) for m in refined)]
    pooled = {"raw": {s: raw[s] for s in full}, "refined": {s: [x for m in refined for x in by_model[m][s]] for s in full}}
    d = compute_paired_bootstrap_margins(pooled)["paired_bootstrap_95ci"].get("refined_minus_raw", {})
    iou, f1 = d.get("aligned_mean_box_iou"), d.get("vis_fscore_5cm")
    problems = []
    if source != SOURCE:
        problems.append(f"source is {source}, the plan names {SOURCE}")
    if not frozen:
        problems.append("the models are not the three frozen ones")
    if len(full) != expected:
        problems.append(f"{len(full)} of {expected} Hypersim views scored for every model")
    if not iou or not f1:
        problems.append("a metric is missing")
    checks = {}
    if iou and f1:
        checks = {
            f"mean Box IoU gain >= {MIN_GAIN}": bool(iou["mean_diff"] >= MIN_GAIN),
            "Box IoU gain lower 95% bound > 0": bool(iou["ci95_low"] > 0),
            f"visible F1@5cm lower 95% bound > -{MAX_F1_LOSS}": bool(f1["ci95_low"] > -MAX_F1_LOSS),
        }
    return {"passed": None if problems else all(checks.values()), "problems": problems, "checks": checks, "box_iou": iou, "visible_f1_5cm": f1, "views": len(full)}


def _evaluate(job: tuple) -> None:
    bench, out, seeds, shard, shards, exclude = job
    run_stage_evaluate(bench, out, seeds, shard_index=shard, num_shards=shards, enforce_pilot_exclusion=exclude)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--bench-dir", type=Path, default=Path("outputs/s1_full_benchmark"))
    ap.add_argument("--out-dir", type=Path, default=ROOT / "s1r_step1")
    ap.add_argument("--source", default=SOURCE)
    ap.add_argument("--models", type=Path, nargs="+", default=list(FROZEN))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--allow-pilot-scenes", action="store_true", help="For trying the script on the S1.1 pilot")
    a = ap.parse_args()
    out = a.out_dir
    if out.resolve() == a.work_dir.resolve():
        ap.error("--out-dir must differ from --work-dir")
    if (out / "predictions").exists():
        ap.error(f"{out} already holds predictions; use a new --out-dir so old and new results cannot mix")
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in a.models}
    frozen = sorted(hashes.values()) == sorted(FROZEN.values())

    notes = apply(a.work_dir, a.bench_dir, out, a.source, a.models)
    seeds = _seed_dirs(out, a.source)
    if not seeds:
        raise SystemExit(f"No usable {a.source} predictions with MoGe points in {a.work_dir}: {notes}")
    shards = max(a.workers, 2)
    with ProcessPoolExecutor(a.workers) as ex:
        list(ex.map(_evaluate, [(a.bench_dir, out, seeds, i, shards, not a.allow_pilot_scenes) for i in range(shards)]))
    full = run_stage_merge_shards(out, seeds, out_report_name="scores.json")

    verdict = step1_verdict(full["per_scene_results"], a.source, notes["systems"], frozen)
    front = full["by_benchmark"]["3d_front"]["system_summaries"]
    report = {"step1": verdict, "source": a.source, "model_sha256": hashes, "notes": notes, "hypersim": full["by_benchmark"]["hypersim"]["system_summaries"], "3d_front_not_decisive": front}
    (out / "s1r_step1_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[S1R step 1] passed={verdict['passed']} on {verdict['views']} Hypersim views")
    for k in ("box_iou", "visible_f1_5cm"):
        if verdict[k]:
            print(f"  {k}: {verdict[k]['mean_diff']:+.4f} [{verdict[k]['ci95_low']:+.4f}, {verdict[k]['ci95_high']:+.4f}] over {verdict[k]['rooms_count']} rooms")
    for k, v in verdict["checks"].items():
        print(f"  {'ok  ' if v else 'FAIL'} {k}")
    for p in verdict["problems"]:
        print(f"  not a valid step 1 result: {p}")
    print({k: v for k, v in notes.items() if k != "systems"})


if __name__ == "__main__":
    main()
