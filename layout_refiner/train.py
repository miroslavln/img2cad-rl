"""Train the scene layout refiner on SAM 3D-like synthetic errors and test it on held-out rooms and real SAM 3D outputs."""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from benchmarks.eval_recon import OrientedBox3D, estimate_scene_sim3, match_and_score_3d_boxes
from layout_refiner.data import MAX_OBJ, Scene, canonical, corrupt, features, load_pilot, load_rooms, mirror
from layout_refiner.model import LayoutRefiner, layout_loss

ROOT = Path("outputs/layout_refiner")
VARIANTS = {"joint": {}, "per_object": {"joint": False}, "no_points": {"use_points": False}}


def collate(items: list[dict], gts: list[np.ndarray] | None, dev: str) -> dict[str, torch.Tensor]:
    n = MAX_OBJ
    pad = lambda a: np.concatenate([a[:n], np.zeros((n - len(a[:n]), *a.shape[1:]), a.dtype)])  # noqa: E731
    out: dict[str, np.ndarray] = {}
    box = np.stack([pad(i["box"]) for i in items])
    box[..., 6] = np.radians(box[..., 6])
    out["mask"] = np.stack([np.arange(n) < len(i["box"]) for i in items])
    box[~out["mask"]] = [0, 1, 0, 1, 1, 1, 0]
    out["box"] = box
    for k in ("obj", "pt", "cls"):
        out[k] = np.stack([pad(i[k]) for i in items])
    out["bg"] = np.stack([i["bg"] for i in items])
    if gts is not None:
        g = np.stack([pad(x) for x in gts])
        g[..., 6] = np.radians(g[..., 6])
        g[~out["mask"]] = [0, 1, 0, 1, 1, 1, 0]
        out["gt"] = g
    return {k: torch.as_tensor(v, dtype=torch.long if k == "cls" else torch.bool if k == "mask" else torch.float32).to(dev) for k, v in out.items()}


def make_batch(scenes: list[Scene], idx: np.ndarray, rng: np.random.Generator, dev: str) -> dict[str, torch.Tensor]:
    items, gts = [], []
    for i in idx:
        s = scenes[i]
        if rng.random() < 0.5:
            s = mirror(s)
        n = len(s.gt)
        keep = np.sort(rng.permutation(n)[: rng.integers(3, n + 1)]) if n > 3 and rng.random() < 0.5 else np.arange(n)
        s = Scene(s.name, s.gt[keep], s.pts[keep], s.bg, s.cls[keep], s.img[keep])
        pred, pts, bg = corrupt(s, rng)
        f = features(pred, pts, bg, s.cls, s.img)
        g = canonical(s.gt, pred[:, 6])
        g[:, :6] /= f["unit"]
        items.append(f)
        gts.append(g)
    return collate(items, gts, dev)


class _Batches(torch.utils.data.IterableDataset):
    """Endless stream of freshly corrupted batches; each worker has its own random stream."""

    def __init__(self, scenes: list[Scene], seed: int, size: int = 48) -> None:
        self.scenes, self.seed, self.size = scenes, seed, size

    def __iter__(self):  # noqa: ANN204
        torch.set_num_threads(1)
        w = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([self.seed, w.id if w else 0])
        while True:
            yield make_batch(self.scenes, rng.integers(0, len(self.scenes), self.size), rng, "cpu")


def refine(model: LayoutRefiner, cases: list[tuple], dev: str) -> list[np.ndarray]:
    """`cases` holds `(pred, pts, bg, cls, img)`; returns refined boxes in the units of `pred`."""
    fs = [features(*c) for c in cases]
    model.eval()
    out = []
    with torch.inference_mode():
        for i in range(0, len(fs), 64):
            o = model(collate(fs[i : i + 64], None, dev)).cpu().numpy().astype(float)
            for f, r in zip(fs[i : i + 64], o):
                r = r[: len(f["box"])]
                out.append(np.concatenate([r[:, :3] * f["unit"], np.exp(r[:, 3:6]) * f["unit"], np.degrees(r[:, 6:7])], 1))
    return out


def fit_to_points(pred: np.ndarray, pts: np.ndarray, *_: np.ndarray, trim: float = 10, grow: bool = False) -> np.ndarray:
    """Non-learned baseline: smallest shift that puts each object's visible points (outliers trimmed) inside its box."""
    pd = np.linalg.norm(np.median(pts, 1), axis=1)
    k = float(np.median(np.linalg.norm(pred[:, :3], axis=1) / pd))
    out = pred.copy()
    for i, b in enumerate(pred):
        a = np.radians(b[6])
        r = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])
        q = (pts[i] * k - b[:3]) @ r
        lo, hi = np.percentile(q, trim, 0), np.percentile(q, 100 - trim, 0)
        e = np.maximum(b[3:6], hi - lo) if grow else b[3:6]
        shift = np.where(hi - lo > e, (hi + lo) / 2, np.maximum(hi - e / 2, 0) + np.minimum(lo + e / 2, 0))
        out[i, :3] += r @ shift
        out[i, 3:6] = e
    return out


def _score(job: tuple[np.ndarray, np.ndarray]) -> tuple[float, float]:
    pb, gb = ([OrientedBox3D(tuple(r[:3]), tuple(r[3:6]), float(r[6]), "x", "4way") for r in a] for a in job)
    t = estimate_scene_sim3(pb, gb, correspondence_indices=[(i, i) for i in range(len(gb))])
    m = match_and_score_3d_boxes([t.apply_box(b) for b in pb], gb)
    return m["mean_box_iou"], m["f1_at_25"]


def train(name: str, scenes: list[Scene], seed: int, seconds: float, dev: str) -> LayoutRefiner:
    torch.manual_seed(seed)
    batches = iter(torch.utils.data.DataLoader(_Batches(scenes, seed), batch_size=None, num_workers=5, prefetch_factor=4))
    first = next(batches)  # wait for the workers before starting the clock
    model = LayoutRefiner(**VARIANTS[name]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=0.03)
    t0, step, run = time.time(), 0, []
    while (el := time.time() - t0) < seconds:
        lr = 1e-3 * min(1, step / 100) * (0.5 + 0.5 * np.cos(np.pi * el / seconds)) + 1e-6
        for g in opt.param_groups:
            g["lr"] = lr
        model.train()
        b = {k: v.to(dev, non_blocking=True) for k, v in (first if step == 0 else next(batches)).items()}
        loss = layout_loss(model(b), b["gt"], b["mask"])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        run.append(loss.item())
        step += 1
        if step % 500 == 0:
            print(f"  [{name} s{seed}] step {step} loss {np.mean(run[-200:]):.4f} {el:.0f}s", flush=True)
    print(f"  [{name} s{seed}] finished {step} steps, loss {np.mean(run[:50]):.4f} -> {np.mean(run[-200:]):.4f}", flush=True)
    return model


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variants", default="joint,per_object,no_points")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--seconds", type=float, default=240, help="Training time per model")
    ap.add_argument("--val-views", type=int, default=200)
    ap.add_argument("--out", type=Path, default=ROOT / "free_test")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tr, va = load_rooms(ROOT / "layouts" / "train"), load_rooms(ROOT / "layouts" / "val")
    print(f"train {len(tr)} views, {sum(len(s.gt) for s in tr)} objects; val {len(va)} views; device {dev}", flush=True)
    rng = np.random.default_rng(123)
    va = [va[i] for i in rng.permutation(len(va))[: a.val_views]]
    syn = [(*corrupt(s, rng), s.cls, s.img) for s in va]
    pilot = load_pilot(ROOT / "pilot_eval.npz")
    real = [(s.pred, s.pts, s.bg, s.cls, s.img) for runs in pilot for s in runs]
    preds = {"raw": ([c[0] for c in syn], [c[0] for c in real]), "fit_to_points": ([fit_to_points(*c) for c in syn], [fit_to_points(*c) for c in real])}
    for v in a.variants.split(","):
        for seed in map(int, a.seeds.split(",")):
            m = train(v, tr, seed, a.seconds, dev)
            torch.save({"variant": v, "state": m.state_dict()}, a.out / f"{v}_s{seed}.pt")
            preds[f"{v}_s{seed}"] = (refine(m, syn, dev), refine(m, real, dev))
    gt_real = [s.gt for runs in pilot for s in runs]
    report: dict = {"train_views": len(tr), "val_views": len(va)}
    with ProcessPoolExecutor(5) as ex:
        for k, (ps, pr) in preds.items():
            s = np.array(list(ex.map(_score, zip(ps, [v.gt for v in va]), chunksize=8)))
            r = np.array(list(ex.map(_score, zip(pr, gt_real), chunksize=2))).reshape(len(pilot), 3, 2).mean(1)
            report[k] = {"synthetic_val_iou": s[:, 0].tolist(), "real_pilot_iou": r[:, 0].tolist(), "synthetic_val_f1": float(s[:, 1].mean()), "real_pilot_f1": float(r[:, 1].mean())}
    (a.out / "report.json").write_text(json.dumps(report))
    boot = np.random.default_rng(0)
    for col in ("synthetic_val_iou", "real_pilot_iou"):
        base = np.array(report["raw"][col])
        print(f"\n{col} (n={len(base)})")
        for k in preds:
            d = np.array(report[k][col]) - base
            ci = np.quantile(d[boot.integers(0, len(d), (4000, len(d)))].mean(1), [0.025, 0.975])
            print(f"  {k:<16} {np.mean(report[k][col]):.3f}  change {d.mean():+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]")


if __name__ == "__main__":
    main()
