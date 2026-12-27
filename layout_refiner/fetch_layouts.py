"""Fetch object boxes, masks and visible points for `Hypersim` train/val rooms, for training the scene layout refiner.

Reads only the needed members of each remote room archive with HTTP range requests (about 0.3 MB per view). Official
`test` rooms are never read, so the S1 pilot and the full benchmark stay unseen.
"""

from __future__ import annotations

import argparse
import csv
import io
import math
import time
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import h5py
import numpy as np

from benchmarks.stage_hypersim_pilot import NYU40_FURNITURE, SCENE_ZIP_URL_TPL, SPLIT_CSV_URL, _fetch_text, _load_camera_proj_map

POINTS_PER_OBJECT = 256
POINTS_BACKGROUND = 512
MAX_OBJECTS = 12


def _get(url: str, start: int, end: int) -> bytes:
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=90) as r:
                data = r.read()
            if len(data) == end - start + 1:
                return data
        except OSError:
            pass
        time.sleep(1.5 * (attempt + 1))
    raise OSError(f"range request failed: {url} {start}-{end}")


class _RemoteZip(io.RawIOBase):
    """Remote archive whose directory is fetched exactly once; members are fetched one request each."""

    def __init__(self, url: str) -> None:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"Range": "bytes=0-0"}), timeout=40) as r:
            self.size = int(r.headers["Content-Range"].split("/")[-1])
        end = _get(url, self.size - 65536, self.size - 1)
        i = end.rfind(b"PK\x05\x06")
        start = int.from_bytes(end[i + 16 : i + 20], "little")
        if start == 0xFFFFFFFF:  # large archive: the real directory offset is in the zip64 record
            j = end.rfind(b"PK\x06\x06")
            start = int.from_bytes(end[j + 48 : j + 56], "little")
        self.url, self.pos, self.lo = url, 0, min(start, self.size - 65536)
        self.buf = (_get(url, self.lo, self.size - 65537) if self.lo < self.size - 65536 else b"") + end

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, off: int, whence: int = 0) -> int:
        self.pos = off + (0 if whence == 0 else self.pos if whence == 1 else self.size)
        return self.pos

    def read(self, n: int = -1) -> bytes:
        end = self.size if n < 0 else min(self.size, self.pos + n)
        if end <= self.pos:
            return b""
        if self.pos < self.lo or end > self.lo + len(self.buf):
            self.lo = self.pos
            self.buf = _get(self.url, self.pos, max(end, min(self.size, self.pos + 4096)) - 1)
        out = self.buf[self.pos - self.lo : end - self.lo]
        self.pos = end
        return out


def _h5(z: zipfile.ZipFile, name: str) -> np.ndarray:
    info = z.getinfo(name)
    z.fp.seek(info.header_offset)
    z.fp.read(info.compress_size + 1024 if info.header_offset + info.compress_size + 1024 < z.fp.size else info.compress_size)
    with h5py.File(io.BytesIO(z.read(name)), "r") as f:
        return f["dataset"][:]


def fetch_room(room: str, frames: list[tuple[str, int]], m_per_unit: float, proj: list, out: Path, views: int) -> int:
    dst = out / f"{room}.npz"
    if dst.exists():
        return -1
    rng = np.random.default_rng(int(room.replace("ai_", "").replace("_", "")))
    z = zipfile.ZipFile(_RemoteZip(SCENE_ZIP_URL_TPL.format(scene_name=room)))
    names = set(z.namelist())
    pre = f"{room}/_detail/mesh/metadata_semantic_instance_bounding_box_object_aligned_2d_"
    if pre + "positions.hdf5" not in names:
        return 0
    bpos = _h5(z, pre + "positions.hdf5").astype(float) * m_per_unit
    bext = _h5(z, pre + "extents.hdf5").astype(float) * m_per_unit
    bori = _h5(z, pre + "orientations.hdf5").astype(float)
    p = np.asarray(proj)
    order = rng.permutation(len(frames))
    recs: dict[str, np.ndarray] = {}
    cams: dict[str, tuple] = {}
    got = 0
    for fi in order[: views * 3]:
        if got >= views:
            break
        cam, fid = frames[fi]
        g = f"{room}/images/scene_{cam}_geometry_hdf5/frame.{fid:04d}."
        if not {g + "depth_meters.hdf5", g + "semantic.hdf5", g + "semantic_instance.hdf5"} <= names:
            continue
        if cam not in cams:
            d = f"{room}/_detail/{cam}/camera_keyframe_"
            cams[cam] = tuple(_h5(z, d + s + ".hdf5") for s in ("frame_indices", "positions", "orientations"))
        kf, cpos, cori = cams[cam]
        k = np.flatnonzero(kf.ravel() == fid)
        if not len(k):
            continue
        t, r = cpos[k[0]].astype(float) * m_per_unit, cori[k[0]].astype(float)
        inst, sem = _h5(z, g + "semantic_instance.hdf5"), _h5(z, g + "semantic.hdf5")
        h, w = inst.shape
        # Same whole-object rules as the S1 benchmark stager, except a smaller minimum size in pixels
        objs = []
        for iid in np.unique(inst):
            if iid <= 0 or iid >= len(bext) or not (np.isfinite(bext[iid]).all() and np.isfinite(bpos[iid]).all() and np.isfinite(bori[iid]).all()):
                continue
            e = bext[iid]
            if e.max() > 3.35 or e.max() < 0.25 or e.min() < 0.06:
                continue
            m = inst == iid
            n = int(m.sum())
            if n < 1500:
                continue
            cls = int(np.median(sem[m]))
            if cls not in NYU40_FURNITURE:
                continue
            ys, xs = np.nonzero(m)
            box = (xs.min() / w, ys.min() / h, xs.max() / w, ys.max() / h)
            if int(xs.min() <= 4) + int(xs.max() >= w - 5) + int(ys.min() <= 4) + int(ys.max() >= h - 5) >= 2:
                continue
            objs.append((n, iid, cls, box, m))
        if len(objs) < 3:
            continue
        objs = sorted(objs, key=lambda o: -o[0])[:MAX_OBJECTS]
        depth = _h5(z, g + "depth_meters.hdf5").astype(float)
        yy, xx = np.mgrid[0:h, 0:w]
        rays = np.stack([(2 * (xx + 0.5) / w - 1) / p[0, 0], (1 - 2 * (yy + 0.5) / h) / p[1, 1], -np.ones((h, w))], -1)
        cam_pts = rays / np.linalg.norm(rays, axis=-1, keepdims=True) * depth[..., None]  # depth is distance to the camera
        ok = np.isfinite(depth) & (depth > 0)

        def sample(mask: np.ndarray, n: int) -> np.ndarray | None:
            idx = np.flatnonzero(mask & ok)
            return cam_pts.reshape(-1, 3)[rng.choice(idx, n, replace=len(idx) < n)] if len(idx) >= 200 else None

        rows, pts, fg = [], [], np.zeros((h, w), bool)
        for n, iid, cls, box, m in objs:
            fg |= m
            s = sample(m, POINTS_PER_OBJECT)
            if s is None or np.linalg.norm(np.median(s @ r.T + t, 0) - bpos[iid]) > np.linalg.norm(bext[iid]) * 0.85:
                continue
            yaw = math.degrees(math.atan2(bori[iid][1, 0], bori[iid][0, 0])) % 360
            rows.append([*bpos[iid], *bext[iid], yaw, cls, *box, n / (h * w)])
            pts.append(s)
        bg = sample(~fg, POINTS_BACKGROUND)
        if len(rows) < 3 or bg is None:
            continue
        v = f"{cam}_f{fid:04d}"
        recs[f"{v}|obj"], recs[f"{v}|pts"] = np.array(rows, np.float32), np.array(pts, np.float32)
        recs[f"{v}|bg"], recs[f"{v}|c2w"] = bg.astype(np.float32), np.concatenate([r, t[:, None]], 1).astype(np.float32)
        got += 1
    tmp = dst.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **recs)
    tmp.replace(dst)
    return got


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("outputs/layout_refiner/layouts"))
    ap.add_argument("--views", type=int, default=5)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    cams = _load_camera_proj_map()
    rooms: dict[str, dict[str, list]] = {"train": {}, "val": {}}
    for row in csv.DictReader(io.StringIO(_fetch_text(SPLIT_CSV_URL))):
        sp, sn = row["split_partition_name"].strip(), row["scene_name"].strip()
        if sp in rooms and row["included_in_public_release"].strip() == "True" and sn in cams:
            rooms[sp].setdefault(sn, []).append((row["camera_name"].strip(), int(row["frame_id"])))
    t0, total, failed = time.time(), 0, []
    with ProcessPoolExecutor(a.workers) as ex:
        jobs = {}
        for sp, by in reversed(rooms.items()):
            (a.out / sp).mkdir(parents=True, exist_ok=True)
            # Shuffled so that a partial download still covers many different houses; validation rooms go first
            names = np.random.default_rng(0).permutation(sorted(by)).tolist()
            for sn in names[: a.limit or None]:
                jobs[ex.submit(fetch_room, sn, by[sn], cams[sn][0], cams[sn][1], a.out / sp, a.views)] = sn
        for i, f in enumerate(as_completed(jobs), 1):
            try:
                total += max(0, f.result())
            except Exception as e:  # noqa: BLE001 - one bad room must not end the run; failures are listed below
                failed.append(f"{jobs[f]}: {e!r}"[:200])
            if i % 20 == 0:
                print(f"{i}/{len(jobs)} rooms, {total} new views, {len(failed)} failed, {time.time() - t0:.0f}s", flush=True)
    print(f"DONE {total} new views in {time.time() - t0:.0f}s; failed: {failed}")


if __name__ == "__main__":
    main()
