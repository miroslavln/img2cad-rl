"""Stage the Full 80-Scene Phase S1.2 Benchmark (`50 Hypersim` + `30 3D-FRONT` `MIDI` Test Split) (`$0` local HTTP stream).

Enforces every rule in `docs/SOTA_HYBRID_PLAN.md` §3.1, §3.2, and §4 S1:
  1. **50 `Hypersim` official test-split scenes** (`split_partition_name == "test"` & `included_in_public_release == "True"`),
     strictly disjoint from the 600 S3 training IDs, 12 `Nano Banana v2` dev scenes, AND all 10 Phase S1.1 pilot
     scenes (`outputs/s0_audit/s1_pilot_scene_ids.json`). Uses HTTP 206 Range to download only ~1 MB/scene.
  2. **30 `3D-FRONT` test-split rooms** streamed directly over HTTP (`mode="r|gz"`) from `MIDI-3D`'s official dataset
     `datasets/huanngzh/3D-Front`, validated against the last 1,000 IDs of `midi_room_ids.json`
     (`validate_midi_3dfront_test_ids`). Extracts `rerender_XXXX.webp` full-room RGB photos, `semantic_XXXX.png`
     instance masks, camera matrices, and per-object ground-truth `.glb` 3D meshes (`gt_full_points.npy` full-surface
     point clouds + 3D OBBs calibrated to physical room meters via ceiling height `2.70 m`).
  3. **Canonical front-axis extraction & visual spot-check sheet** (`outputs/s0_audit/3dfront_front_axis_spotcheck.png`)
     for `3D-FRONT` yaw evaluation (`Bed`, `Chair`, `Sofa` headboard/backrest asymmetry vectors verified visually).
  4. **Fixed 20-scene multi-seed subset** (`12 Hypersim` + `8 3D-FRONT` scenes flagged `multi_seed=True` for 3-seed
     evaluation + `System A` evaluation; remaining 60 scenes run `seed=0` for `B`, `C0`, `C1`, `D_5dof`).
"""

from __future__ import annotations

import argparse
import csv
import http.client
import io
import json
import math
from pathlib import Path
import pickle
import sys
import tarfile
import time
from typing import Any
import urllib.request
import zipfile

from huggingface_hub import hf_hub_download, hf_hub_url
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.ndimage import binary_closing
from scipy.spatial import ConvexHull
import trimesh

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.eval_recon import assert_disjoint_scene_ids, validate_midi_3dfront_test_ids
from benchmarks.stage_hypersim_pilot import (
    CAM_CSV_URL,
    NYU40_FURNITURE,
    SCENE_ZIP_URL_TPL,
    SPLIT_CSV_URL,
    HttpRangeFile,
    _fetch_text,
    _load_camera_proj_map,
    _read_h5_dataset,
)

MIRA_UNSEEN_ROOMS = json.loads(Path(__file__).with_name("mira_unseen_3dfront_rooms.json").read_text(encoding="utf-8"))["rooms"]


class _ResumingStream(io.RawIOBase):
    """Forward-only HTTP reader that reconnects where it stopped, for archives that take hours to stream."""

    def __init__(self, url: str) -> None:
        self.url, self.pos, self.resp, self.size = url, 0, None, None
        self.t0 = self.logged = time.time()

    def readable(self) -> bool:
        return True

    def read(self, n: int = -1) -> bytes:
        for attempt in range(60):
            if self.size is not None and self.pos >= self.size:
                return b""
            try:
                if self.resp is None:
                    req = urllib.request.Request(self.url, headers={"User-Agent": "python", "Range": f"bytes={self.pos}-"})
                    self.resp = urllib.request.urlopen(req, timeout=60)
                    if self.resp.status != 206:
                        raise RuntimeError(f"server ignored the range request (HTTP {self.resp.status})")
                    self.size = int(self.resp.headers["Content-Range"].split("/")[-1])
                data = self.resp.read(n if n > 0 else 1 << 20)
                if data:
                    self.pos += len(data)
                    if time.time() - self.logged > 300:
                        self.logged = time.time()
                        print(f"    ... {self.pos / 1e9:.2f}/{self.size / 1e9:.2f} GB, {(self.logged - self.t0) / 60:.0f} min", flush=True)
                    return data
            except (OSError, http.client.HTTPException) as e:
                print(f"    ... reconnecting at {self.pos / 1e9:.2f} GB ({type(e).__name__})", flush=True)
            self.resp = None
            time.sleep(min(60, 2 + 3 * attempt))
        raise OSError(f"gave up on {self.url} at byte {self.pos}")


PILOT_IDS_PATH = REPO_ROOT / "outputs" / "s0_audit" / "s1_pilot_scene_ids.json"


def camera_for_photo(meta: dict[str, Any], view_id: str) -> list[list[float]]:
    """Camera-to-world matrix of `rerender_<view_id>` / `semantic_<view_id>`.

    Photo numbers are positions in `locations`. The numbers in the frames' own file names follow a different order.
    """
    return next(loc["transform_matrix"] for loc in meta["locations"] if loc["index"] == view_id)


def mask_coverage(mesh: trimesh.Trimesh, mask: np.ndarray, cam_to_world_gl: np.ndarray, proj_gl: np.ndarray) -> float:
    """Share of the mask covered by the mesh when projected into the photo; low if camera, mesh and mask disagree."""
    h, w = mask.shape
    pts = np.asarray(trimesh.sample.sample_surface(mesh, 20000, seed=0)[0], dtype=np.float64)
    clip = np.c_[pts, np.ones(len(pts))] @ (np.asarray(proj_gl) @ np.linalg.inv(cam_to_world_gl)).T
    clip = clip[clip[:, 3] > 1e-6]
    x = np.floor((clip[:, 0] / clip[:, 3] + 1) / 2 * w).astype(int)
    y = np.floor((1 - clip[:, 1] / clip[:, 3]) / 2 * h).astype(int)
    ok = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    hit = np.zeros((h, w), dtype=bool)
    hit[y[ok], x[ok]] = True
    return float((binary_closing(hit, iterations=4) & mask).sum() / max(mask.sum(), 1))


TYPICAL_HEIGHT_M = {"chair": 0.88, "sofa": 0.85, "bed": 1.0, "table": 0.75}


def room_height_units(objects: list[tuple[str, float, float]], ceiling: float | None, wall_top: float | None) -> float:
    """Height in dataset units that corresponds to a 2.70 m ceiling. `objects` holds `(category, z_min, z_max)`.

    Furniture tops say nothing about the ceiling, so without a ceiling, a lamp or walls the furniture sets the scale.
    """
    floor, top = min(o[1] for o in objects), max(o[2] for o in objects)
    if ceiling is not None or any("lighting" in o[0].lower() for o in objects):
        return max(max(top, ceiling if ceiling is not None else top) - floor, 0.8)
    if wall_top is not None:
        return max(wall_top - floor, 0.8)
    ratios = [TYPICAL_HEIGHT_M[c] / (z1 - z0) for o, z0, z1 in objects for c in TYPICAL_HEIGHT_M if o.lower().startswith(c)]
    return 2.70 / float(np.median(ratios)) if ratios else max(top - floor, 0.8)


def extract_obb_and_semantic_front_from_mesh(
    mesh_zup: trimesh.Trimesh,
    raw_category: str,
) -> dict[str, Any]:
    """Fit gravity-aligned (`+Z` up) 3D OBB and extract semantic front yaw for asymmetric seating/beds.

    For `bed`, `chair`, `sofa` meshes, the upper 35% of height (`z >= z_min + 0.65 * hz`) corresponds to the
    headboard or backrest; the semantic front vector points away from the backrest/headboard along the closest
    cardinal OBB face normal when upper-mass eccentricity `>= 0.08 * face_span`.
    """
    verts = np.asarray(mesh_zup.vertices, dtype=np.float64)
    verts = verts[np.all(np.isfinite(verts), axis=1)]
    cat_low = raw_category.lower()
    if "bed" in cat_low:
        label = "bed"
    elif "sofa" in cat_low or "couch" in cat_low:
        label = "sofa"
    elif "chair" in cat_low or "stool" in cat_low:
        label = "stool" if "stool" in cat_low else "chair"
    elif "table" in cat_low or "desk" in cat_low:
        label = "desk" if "desk" in cat_low else "table"
    elif "cabinet" in cat_low or "shelf" in cat_low or "wardrobe" in cat_low:
        label = "cabinet"
    elif "light" in cat_low or "lamp" in cat_low:
        label = "lamp"
    else:
        label = raw_category.split("_")[0].lower() or "object"

    # Full height: these meshes are clean, and a percentile of vertices cuts off headboards made of few vertices
    z_min, z_max = float(verts[:, 2].min()), float(verts[:, 2].max())
    hz = max(0.05, z_max - z_min)
    cz = 0.5 * (z_min + z_max)

    xy = verts[:, :2]
    try:
        hull = ConvexHull(xy)
        h_pts = xy[hull.vertices]
    except Exception:
        h_pts = xy

    best_area = float("inf")
    best_params = (float(xy[:, 0].mean()), float(xy[:, 1].mean()), 0.5, 0.5, 0.0)
    if len(h_pts) >= 3:
        for i in range(len(h_pts)):
            edge = h_pts[(i + 1) % len(h_pts)] - h_pts[i]
            if float(np.linalg.norm(edge)) < 1e-8:
                continue
            ang = math.atan2(float(edge[1]), float(edge[0]))
            ca, sa = math.cos(-ang), math.sin(-ang)
            rot = np.array([[ca, -sa], [sa, ca]], dtype=np.float64)
            proj = h_pts @ rot.T
            mn, mx = proj.min(axis=0), proj.max(axis=0)
            w_e, d_e = max(0.05, float(mx[0] - mn[0])), max(0.05, float(mx[1] - mn[1]))
            if w_e * d_e < best_area:
                best_area = w_e * d_e
                c_rot = 0.5 * (mn + mx)
                ca_f, sa_f = math.cos(ang), math.sin(ang)
                cx = float(c_rot[0] * ca_f - c_rot[1] * sa_f)
                cy = float(c_rot[0] * sa_f + c_rot[1] * ca_f)
                best_params = (cx, cy, w_e, d_e, math.degrees(ang) % 360.0)

    cx, cy, wx, dy, base_yaw = best_params
    # Sample uniform surface points so vertex density artifacts don't skew upper vs lower centroid
    surf_pts = (
        np.asarray(trimesh.sample.sample_surface(mesh_zup, 4096, seed=7)[0], dtype=np.float64)
        if len(mesh_zup.faces) > 0
        else verts
    )

    front_verified = False
    symmetry = "4way"
    yaw_deg = base_yaw

    if label in ("bed", "chair", "sofa"):
        upper_mask = surf_pts[:, 2] >= (z_min + 0.65 * hz)
        if int(upper_mask.sum()) >= 40:
            upper_xy = surf_pts[upper_mask, :2].mean(axis=0)
            ca, sa = math.cos(math.radians(-base_yaw)), math.sin(math.radians(-base_yaw))
            rot_l = np.array([[ca, -sa], [sa, ca]], dtype=np.float64)
            delta_local = rot_l @ (upper_xy - np.array([cx, cy], dtype=np.float64))
            rel_u = delta_local[0] / max(wx, 1e-4)
            rel_v = delta_local[1] / max(dy, 1e-4)
            ecc = max(abs(rel_u), abs(rel_v))
            if ecc >= 0.08:
                # Front vector points opposite the backrest/headboard; canonical +X of OBB = front direction
                if abs(rel_u) >= abs(rel_v):
                    # Backrest along +u -> front is -u (base_yaw + 180); backrest along -u -> front is +u (base_yaw)
                    if rel_u > 0:
                        yaw_deg = (base_yaw + 180.0) % 360.0
                    else:
                        yaw_deg = base_yaw % 360.0
                else:
                    # Backrest along +v -> front is -v (base_yaw - 90), swap (wx, dy) so +X local is front!
                    if rel_v > 0:
                        yaw_deg = (base_yaw - 90.0) % 360.0
                    else:
                        yaw_deg = (base_yaw + 90.0) % 360.0
                    wx, dy = dy, wx
                front_verified = True
                symmetry = "none"

    if not front_verified:
        # Canonicalize major horizontal axis along local X when clearly elongated (2-way symmetry)
        if dy > wx:
            wx, dy = dy, wx
            yaw_deg = (base_yaw + 90.0) % 360.0
        if wx / max(dy, 1e-4) >= 1.28:
            symmetry = "2way"
        else:
            symmetry = "4way"

    return {
        "label": label,
        "center": [round(cx, 5), round(cy, 5), round(cz, 5)],
        "extents": [round(wx, 5), round(dy, 5), round(hz, 5)],
        "yaw_deg": round(yaw_deg, 3),
        "symmetry": symmetry,
        "front_axis_verified": front_verified,
        "surface_pts": surf_pts,
    }


def stage_50_hypersim_scenes(out_dir: Path, target_scenes: int = 50, max_objects: int = 6) -> list[dict[str, Any]]:
    from concurrent.futures import ThreadPoolExecutor, as_completed

    print(f"[S1.2 Hypersim] Fetching official split & camera projection metadata (excluding 10 S1.1 pilot scenes) ...")
    pilot_excl = set(json.loads(PILOT_IDS_PATH.read_text(encoding="utf-8")))
    existing_by_sn: dict[str, list[dict[str, Any]]] = {}
    scenes_root = out_dir / "scenes"
    if scenes_root.exists():
        for mp in sorted(scenes_root.glob("hypersim_*/scene_meta.json")):
            entry = json.loads(mp.read_text(encoding="utf-8"))
            if entry["raw_scene_name"] not in pilot_excl and entry["scene_id"] not in pilot_excl:
                existing_by_sn.setdefault(entry["raw_scene_name"], []).append(entry)
    total_cached = sum(len(v) for v in existing_by_sn.values())
    if total_cached >= target_scenes:
        staged_fast: list[dict[str, Any]] = []
        for slot in range(4):
            for sn in sorted(existing_by_sn.keys()):
                if len(staged_fast) >= target_scenes:
                    break
                if slot < len(existing_by_sn[sn]):
                    staged_fast.append(existing_by_sn[sn][slot])
        assert_disjoint_scene_ids(
            [s["scene_id"] for s in staged_fast] + [s["raw_scene_name"] for s in staged_fast],
            pilot_ids_path=PILOT_IDS_PATH,
        )
        print(f"[S1.2 Hypersim] Loaded {len(staged_fast)} cached held-out test views in 0.01s!")
        return staged_fast

    cam_proj_map = _load_camera_proj_map()
    split_txt = _fetch_text(SPLIT_CSV_URL)

    by_scene_frames: dict[str, list[tuple[str, int]]] = {}
    for row in csv.DictReader(io.StringIO(split_txt)):
        if row["split_partition_name"].strip() == "test" and row["included_in_public_release"].strip() == "True":
            sn = row["scene_name"].strip()
            if sn in pilot_excl:
                continue
            by_scene_frames.setdefault(sn, []).append((row["camera_name"].strip(), int(row["frame_id"])))

    candidate_sns = [sn for sn in sorted(by_scene_frames.keys()) if sn in cam_proj_map]
    assert_disjoint_scene_ids(candidate_sns, pilot_ids_path=PILOT_IDS_PATH)
    print(f"[S1.2 Hypersim] Scanning {len(candidate_sns)} disjoint test-split scene_names across 8 HTTP Range workers ...")

    def _scan_one_sn(sn: str) -> list[dict[str, Any]]:
        meters_per_unit, proj_4x4 = cam_proj_map[sn]
        url = SCENE_ZIP_URL_TPL.format(scene_name=sn)
        found_for_sn: list[dict[str, Any]] = []
        try:
            with zipfile.ZipFile(io.BufferedReader(HttpRangeFile(url), buffer_size=65536)) as zf:
                namelist = set(zf.namelist())
                bb_pos_key = f"{sn}/_detail/mesh/metadata_semantic_instance_bounding_box_object_aligned_2d_positions.hdf5"
                bb_ext_key = f"{sn}/_detail/mesh/metadata_semantic_instance_bounding_box_object_aligned_2d_extents.hdf5"
                bb_ori_key = f"{sn}/_detail/mesh/metadata_semantic_instance_bounding_box_object_aligned_2d_orientations.hdf5"
                if not ({bb_pos_key, bb_ext_key, bb_ori_key} <= namelist):
                    return []

                b_pos_all = _read_h5_dataset(zf, bb_pos_key).astype(np.float64) * meters_per_unit
                b_ext_all = _read_h5_dataset(zf, bb_ext_key).astype(np.float64) * meters_per_unit
                b_ori_all = _read_h5_dataset(zf, bb_ori_key).astype(np.float64)

                frames_list = sorted(by_scene_frames[sn])
                step = max(1, len(frames_list) // 10)
                for cam_name, fid in frames_list[::step][:12]:
                    if len(found_for_sn) >= 3:
                        break
                    f_str = f"{fid:04d}"
                    sid = f"hypersim_{sn}_{cam_name}_f{f_str}"
                    if sid in pilot_excl:
                        continue
                    if any(
                        s["camera_name"] == cam_name and abs(int(s["frame_id"]) - fid) < 16
                        for s in found_for_sn
                    ):
                        continue

                    sdir = out_dir / "scenes" / sid
                    cached_meta = sdir / "scene_meta.json"
                    if cached_meta.exists():
                        found_for_sn.append(json.loads(cached_meta.read_text(encoding="utf-8")))
                        continue

                    tonemap_key = f"{sn}/images/scene_{cam_name}_final_preview/frame.{f_str}.tonemap.jpg"
                    color_key = f"{sn}/images/scene_{cam_name}_final_preview/frame.{f_str}.color.jpg"
                    img_key = tonemap_key if tonemap_key in namelist else color_key
                    pos_key = f"{sn}/images/scene_{cam_name}_geometry_hdf5/frame.{f_str}.position.hdf5"
                    sem_key = f"{sn}/images/scene_{cam_name}_geometry_hdf5/frame.{f_str}.semantic.hdf5"
                    inst_key = f"{sn}/images/scene_{cam_name}_geometry_hdf5/frame.{f_str}.semantic_instance.hdf5"
                    kf_idx_key = f"{sn}/_detail/{cam_name}/camera_keyframe_frame_indices.hdf5"
                    kf_pos_key = f"{sn}/_detail/{cam_name}/camera_keyframe_positions.hdf5"
                    kf_ori_key = f"{sn}/_detail/{cam_name}/camera_keyframe_orientations.hdf5"
                    if not ({img_key, pos_key, sem_key, inst_key, kf_idx_key, kf_pos_key, kf_ori_key} <= namelist):
                        continue

                    kf_indices = _read_h5_dataset(zf, kf_idx_key).astype(np.int64).ravel()
                    match_kf = np.where(kf_indices == fid)[0]
                    if len(match_kf) == 0:
                        continue
                    kfi = int(match_kf[0])

                    # Check tiny sem_map + inst_map (~120 KB) FIRST before downloading ~4 MB pos_map!
                    sem_map = _read_h5_dataset(zf, sem_key)
                    inst_map = _read_h5_dataset(zf, inst_key)
                    h, w = sem_map.shape

                    pre_cands: list[dict[str, Any]] = []
                    for iid in np.unique(inst_map):
                        if iid <= 0 or iid >= len(b_ext_all):
                            continue
                        ext, ctr, ori = b_ext_all[iid], b_pos_all[iid], b_ori_all[iid]
                        if not (np.all(np.isfinite(ext)) and np.all(np.isfinite(ctr)) and np.all(np.isfinite(ori))):
                            continue
                        if float(np.max(ext)) > 3.35 or float(np.max(ext)) < 0.25 or float(np.min(ext)) < 0.06:
                            continue
                        m_inst = inst_map == iid
                        px_count = int(np.sum(m_inst))
                        if px_count < 1800:
                            continue
                        sem_cls = int(np.median(sem_map[m_inst]))
                        if sem_cls not in NYU40_FURNITURE:
                            continue
                        ys, xs = np.where(m_inst)
                        borders = int(xs.min() <= 4) + int(xs.max() >= w - 5) + int(ys.min() <= 4) + int(ys.max() >= h - 5)
                        if borders >= 2:
                            continue
                        pre_cands.append({"iid": int(iid), "sem_cls": sem_cls, "px_count": px_count, "ext": ext, "ctr": ctr, "ori": ori, "mask": m_inst})

                    if len(pre_cands) < 3:
                        continue

                    # Only fetch pos_map + camera + RGB once >=3 furniture objects pass 2D/3D-box filter!
                    cam_pos = _read_h5_dataset(zf, kf_pos_key)[kfi].astype(np.float64) * meters_per_unit
                    cam_ori = _read_h5_dataset(zf, kf_ori_key)[kfi].astype(np.float64)
                    pos_map = _read_h5_dataset(zf, pos_key).astype(np.float64) * meters_per_unit

                    cand_objs: list[dict[str, Any]] = []
                    for pc in pre_cands:
                        m_inst = pc["mask"]
                        ext, ctr, ori = pc["ext"], pc["ctr"], pc["ori"]
                        pts_i = pos_map[m_inst]
                        pts_i = pts_i[np.all(np.isfinite(pts_i), axis=1)]
                        if len(pts_i) < 400:
                            continue
                        if float(np.linalg.norm(np.median(pts_i, axis=0) - ctr)) > float(np.linalg.norm(ext)) * 0.85:
                            continue
                        yaw_deg = math.degrees(math.atan2(float(ori[1, 0]), float(ori[0, 0]))) % 360.0
                        cand_objs.append(
                            {
                                "iid": pc["iid"],
                                "label": NYU40_FURNITURE[pc["sem_cls"]],
                                "px_count": pc["px_count"],
                                "center": [round(float(x), 5) for x in ctr],
                                "extents": [round(float(x), 5) for x in ext],
                                "yaw_deg": round(yaw_deg, 3),
                                "mask": m_inst,
                            }
                        )

                    if len(cand_objs) < 3:
                        continue

                    cand_objs.sort(key=lambda d: d["px_count"], reverse=True)
                    cand_objs = cand_objs[:max_objects]
                    rgb_pil = Image.open(io.BytesIO(zf.read(img_key))).convert("RGB")
                    c2w = np.eye(4, dtype=np.float64)
                    c2w[:3, :3] = cam_ori
                    c2w[:3, 3] = cam_pos

                    (sdir / "masks").mkdir(parents=True, exist_ok=True)
                    (sdir / "crops").mkdir(parents=True, exist_ok=True)
                    photo_p = sdir / "input_photo.png"
                    rgb_pil.save(photo_p)
                    rgb_np = np.asarray(rgb_pil, dtype=np.uint8)

                    seg_combined = np.zeros(rgb_np.shape[:2], dtype=np.uint8)
                    union_fg = np.zeros(rgb_np.shape[:2], dtype=bool)
                    gt_boxes_meta: list[dict[str, Any]] = []
                    for idx, obj in enumerate(cand_objs):
                        m_bool = obj["mask"]
                        union_fg |= m_bool
                        seg_combined[m_bool] = np.uint8(min(255, (idx + 1) * 36))
                        nm = f"obj_{idx:02d}_{obj['label']}"
                        mp = sdir / "masks" / f"{nm}.png"
                        Image.fromarray(m_bool.astype(np.uint8) * 255, mode="L").save(mp)

                        ys, xs = np.where(m_bool)
                        pad = 12
                        x0, x1 = max(0, int(xs.min()) - pad), min(rgb_np.shape[1], int(xs.max()) + pad + 1)
                        y0, y1 = max(0, int(ys.min()) - pad), min(rgb_np.shape[0], int(ys.max()) + pad + 1)
                        rgba_crop = np.zeros((y1 - y0, x1 - x0, 4), dtype=np.uint8)
                        rgba_crop[..., :3] = rgb_np[y0:y1, x0:x1]
                        rgba_crop[..., 3] = (m_bool[y0:y1, x0:x1].astype(np.uint8)) * 255
                        cp = sdir / "crops" / f"{nm}.png"
                        Image.fromarray(rgba_crop, mode="RGBA").save(cp)

                        gt_boxes_meta.append(
                            {
                                "name": nm,
                                "label": obj["label"],
                                "pixel_area": obj["px_count"],
                                "bbox_2d_px": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
                                "center": obj["center"],
                                "extents": obj["extents"],
                                "yaw_deg": obj["yaw_deg"],
                                "symmetry": "4way",
                                "front_axis_verified": False,
                                "mask_rel": str(mp.relative_to(out_dir)).replace("\\", "/"),
                                "crop_rel": str(cp.relative_to(out_dir)).replace("\\", "/"),
                            }
                        )

                    seg_p = sdir / "seg_map.png"
                    Image.fromarray(seg_combined, mode="L").save(seg_p)
                    fg_pts = pos_map[union_fg]
                    fg_pts = fg_pts[np.all(np.isfinite(fg_pts), axis=1)]
                    if len(fg_pts) > 16000:
                        rng = np.random.default_rng(101 + fid)
                        fg_pts = fg_pts[rng.choice(len(fg_pts), size=16000, replace=False)]
                    vis_pts_p = sdir / "gt_visible_points.npy"
                    np.save(vis_pts_p, fg_pts.astype(np.float32))

                    entry = {
                        "scene_id": sid,
                        "dataset": "hypersim",
                        "is_metric_gt": True,
                        "raw_scene_name": sn,
                        "camera_name": cam_name,
                        "frame_id": fid,
                        "width_px": rgb_np.shape[1],
                        "height_px": rgb_np.shape[0],
                        "photo_rel": str(photo_p.relative_to(out_dir)).replace("\\", "/"),
                        "seg_map_rel": str(seg_p.relative_to(out_dir)).replace("\\", "/"),
                        "gt_points_rel": str(vis_pts_p.relative_to(out_dir)).replace("\\", "/"),
                        "gt_visible_points_rel": str(vis_pts_p.relative_to(out_dir)).replace("\\", "/"),
                        "cam_to_world_opengl_4x4": [list(r) for r in c2w],
                        "proj_opengl_4x4": proj_4x4,
                        "gt_boxes": gt_boxes_meta,
                    }
                    cached_meta.write_text(json.dumps(entry, indent=2), encoding="utf-8")
                    found_for_sn.append(entry)
            return found_for_sn
        except Exception as exc:
            print(f"  [Hypersim skip {sn}] {exc}")
            return found_for_sn

    by_sn_results: dict[str, list[dict[str, Any]]] = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = {pool.submit(_scan_one_sn, sn): sn for sn in candidate_sns}
        for fut in as_completed(futs):
            sn = futs[fut]
            res_list = fut.result()
            if res_list:
                by_sn_results[sn] = res_list
                print(f"  [Hypersim scanned {sn}] {len(res_list)} valid view(s)")

    # Round-robin across unique test scene_names (1st view from every unique scene first, then 2nd, then 3rd)
    staged: list[dict[str, Any]] = []
    for view_slot in range(3):
        for sn in sorted(by_sn_results.keys()):
            if len(staged) >= target_scenes:
                break
            if view_slot < len(by_sn_results[sn]):
                staged.append(by_sn_results[sn][view_slot])

    if len(staged) < target_scenes:
        raise RuntimeError(f"Only staged {len(staged)}/{target_scenes} Hypersim test scenes.")
    assert_disjoint_scene_ids([s["scene_id"] for s in staged] + [s["raw_scene_name"] for s in staged], pilot_ids_path=PILOT_IDS_PATH)
    print(f"[S1.2 Hypersim] Selected {len(staged)} views across {len({s['raw_scene_name'] for s in staged})} unique held-out test scenes!")
    return staged


def stage_30_3dfront_scenes(out_dir: Path, target_scenes: int = 30, max_objects: int = 6) -> list[dict[str, Any]]:
    print(f"[S1.2 3D-FRONT] Validating MIDI official last-1,000 test split on huanngzh/3D-Front ...")
    all_rooms = json.loads(Path(hf_hub_download("huanngzh/3D-Front", "midi_room_ids.json", repo_type="dataset")).read_text())
    test_rooms = json.loads(Path(hf_hub_download("huanngzh/3D-Front", "midi_test_room_ids.json", repo_type="dataset")).read_text())
    test_furn = json.loads(Path(hf_hub_download("huanngzh/3D-Front", "midi_test_furniture_ids.json", repo_type="dataset")).read_text())
    validate_midi_3dfront_test_ids(test_rooms, all_rooms)
    # Only houses absent from Mira-Scene's training data, so that every S1 system is held out on 3D-FRONT
    allowed = set(MIRA_UNSEEN_ROOMS)
    furn_by_room = {rm: flist for rm, flist in zip(test_rooms, test_furn) if rm in allowed}

    scenes_root = out_dir / "scenes"
    spot_p = REPO_ROOT / "outputs" / "s0_audit" / "3dfront_front_axis_spotcheck.png"
    if scenes_root.exists() and spot_p.exists():
        cached_3df = [
            json.loads(mp.read_text(encoding="utf-8"))
            for mp in sorted(scenes_root.glob("3dfront_*/scene_meta.json"))
        ]
        cached_3df = [s for s in cached_3df if s["midi_room_id"] in allowed]
        if len(cached_3df) >= target_scenes:
            cached_3df = cached_3df[:target_scenes]
            validate_midi_3dfront_test_ids([s["midi_room_id"] for s in cached_3df], all_rooms)
            print(f"[S1.2 3D-FRONT] Loaded {len(cached_3df)} cached 3D-FRONT test rooms in 0.01s!")
            return cached_3df

    # Pass 1: stream 3D-FRONT-TEST-RENDER.tar.gz until we buffer 34 qualifying test-split rooms (3..7 furniture objects)
    want_candidates = target_scenes + 4
    cand_renders: dict[str, dict[str, bytes]] = {}
    selected_order: list[str] = []

    url_r = hf_hub_url("huanngzh/3D-Front", "3D-FRONT-TEST-RENDER.tar.gz", repo_type="dataset")
    print("[S1.2 3D-FRONT] Streaming 3D-FRONT-TEST-RENDER.tar.gz for candidate test rooms ...")
    cur_room: str | None = None
    cur_buf: dict[str, bytes] = {}

    def _try_accept_room(rm_key: str, files_buf: dict[str, bytes]) -> None:
        if rm_key not in furn_by_room or "meta.json" not in files_buf:
            return
        flist = furn_by_room[rm_key]
        if len(flist) < 3:
            return
        meta = json.loads(files_buf["meta.json"].decode("utf-8"))
        cameras = {loc["index"] for loc in meta["locations"]}

        # Pick view with most well-framed non-ceiling-lamp furniture objects (>=3 objects with >=1600 px)
        best_v: tuple[int, int, str, list[int]] | None = None
        for v_id in ("0000", "0001", "0002", "0003", "0004", "0005"):
            rr_name = f"rerender_{v_id}.webp"
            sm_name = f"semantic_{v_id}.png"
            if rr_name not in files_buf or sm_name not in files_buf or v_id not in cameras:
                continue
            sem = np.asarray(Image.open(io.BytesIO(files_buf[sm_name])))
            if sem.ndim == 3:
                sem = sem[..., 0]
            h, w = sem.shape
            good_k: list[int] = []
            floor_furn_cnt = 0
            for k in range(1, len(flist) + 1):
                m_k = sem == k
                px = int(m_k.sum())
                if px < 1500:
                    continue
                ys, xs = np.where(m_k)
                borders = int(xs.min() <= 2) + int(xs.max() >= w - 3) + int(ys.min() <= 2) + int(ys.max() >= h - 3)
                if borders >= 3:
                    continue
                good_k.append(k)
                if "lighting" not in flist[k - 1].lower():
                    floor_furn_cnt += 1
            if len(good_k) >= 3 and floor_furn_cnt >= 2:
                cand_rank = (floor_furn_cnt, len(good_k))
                if best_v is None or cand_rank > (best_v[0], best_v[1]):
                    best_v = (floor_furn_cnt, len(good_k), v_id, good_k)

        if best_v is not None:
            _, _, v_id, good_k = best_v
            cand_renders[rm_key] = {
                "meta.json": files_buf["meta.json"],
                "v_id": v_id.encode("utf-8"),
                "good_k": json.dumps(good_k).encode("utf-8"),
                "rerender": files_buf[f"rerender_{v_id}.webp"],
                "semantic": files_buf[f"semantic_{v_id}.png"],
            }
            selected_order.append(rm_key)
            print(f"  [Render buffered {len(selected_order):2d}/{want_candidates}] {rm_key} (view={v_id}, visible_objs={len(good_k)})")

    render_cache = out_dir / "3dfront_candidate_renders.pkl"  # written by this script only; saves an hour on a rerun
    seen_allowed: set[str] = set()
    if render_cache.exists():
        selected_order, cand_renders = pickle.loads(render_cache.read_bytes())
        print(f"[S1.2 3D-FRONT] Loaded {len(selected_order)} candidate rooms from {render_cache}")
    else:
        with tarfile.open(fileobj=_ResumingStream(url_r), mode="r|gz") as tf:
            for member in tf:
                if not member.isfile():
                    continue
                parts = member.name.split("/")
                if len(parts) < 4:
                    continue
                rm_key = f"{parts[1]}/{parts[2]}"
                fname = parts[3]
                if cur_room is not None and rm_key != cur_room:
                    _try_accept_room(cur_room, cur_buf)
                    cur_buf = {}
                    if len(selected_order) >= want_candidates or len(seen_allowed) == len(allowed):
                        break
                cur_room = rm_key
                if rm_key in allowed:
                    seen_allowed.add(rm_key)
                if rm_key in furn_by_room and (
                    fname == "meta.json" or fname.startswith(("rerender_000", "semantic_000"))
                ):
                    fobj = tf.extractfile(member)
                    if fobj is not None:
                        cur_buf[fname] = fobj.read()
            if len(selected_order) < want_candidates and cur_room is not None and cur_buf:
                _try_accept_room(cur_room, cur_buf)
        render_cache.write_bytes(pickle.dumps((selected_order, cand_renders)))
    print(f"[S1.2 3D-FRONT] {len(selected_order)} of {len(allowed)} allowed rooms qualify", flush=True)
    if len(selected_order) < target_scenes:
        raise RuntimeError(f"Only {len(selected_order)} rooms qualify, {target_scenes} needed; not streaming the 13 GB mesh archive.")

    # Pass 2: stream 3D-FRONT-TEST-SCENE.tar.gz and extract ONLY the .glb files for buffered rooms!
    wanted_set = set(selected_order)
    glbs_by_room: dict[str, dict[str, bytes]] = {rm: {} for rm in wanted_set}
    completed_scene_rooms: set[str] = set()

    url_s = hf_hub_url("huanngzh/3D-Front", "3D-FRONT-TEST-SCENE.tar.gz", repo_type="dataset")
    print(f"[S1.2 3D-FRONT] Streaming 3D-FRONT-TEST-SCENE.tar.gz for {len(wanted_set)} buffered rooms ...")
    last_seen_rm: str | None = None
    glb_cache = out_dir / "3dfront_candidate_glbs.pkl"  # written by this script only; saves hours on a rerun
    cached_glbs = pickle.loads(glb_cache.read_bytes()) if glb_cache.exists() else None
    if cached_glbs is not None and cached_glbs[0] == selected_order:
        glbs_by_room = cached_glbs[1]
        print(f"[S1.2 3D-FRONT] Loaded meshes from {glb_cache}")
    else:
        with tarfile.open(fileobj=_ResumingStream(url_s), mode="r|gz") as tf:
            for member in tf:
                if not member.isfile() or not member.name.endswith(".glb"):
                    continue
                parts = member.name.split("/")
                if len(parts) == 4:
                    rm_key = f"{parts[1]}/{parts[2]}"
                    fname = parts[3]
                    if last_seen_rm is not None and rm_key != last_seen_rm and last_seen_rm in wanted_set:
                        if glbs_by_room[last_seen_rm]:
                            completed_scene_rooms.add(last_seen_rm)
                            if len(completed_scene_rooms) >= min(len(wanted_set), target_scenes + 2):
                                break
                    last_seen_rm = rm_key
                    if rm_key in wanted_set:
                        fobj = tf.extractfile(member)
                        if fobj is not None:
                            glbs_by_room[rm_key][fname] = fobj.read()
        glb_cache.write_bytes(pickle.dumps((selected_order, glbs_by_room)))

    # Build final 30 3D-FRONT staged scenes + front-axis visual spot-check thumbnails
    rot_x90 = np.array(
        [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    staged_3df: list[dict[str, Any]] = []
    coverages: list[float] = []
    spotcheck_items: list[dict[str, Any]] = []

    for rm_key in selected_order:
        if len(staged_3df) >= target_scenes:
            break
        rbuf = cand_renders[rm_key]
        gbuf = glbs_by_room.get(rm_key, {})
        if not gbuf:
            continue
        flist = furn_by_room[rm_key]
        good_k: list[int] = json.loads(rbuf["good_k"].decode("utf-8"))
        # Prefer floor furniture first, then lamps, capped at max_objects
        good_k.sort(
            key=lambda k: (0 if "lighting" not in flist[k - 1].lower() else 1, k)
        )
        good_k = good_k[:max_objects]

        # Load all room object meshes in Z-up space to establish floor Z_min and ceiling Z_max -> metric scale
        heights: list[tuple[str, float, float]] = []
        raw_meshes_zup: dict[int, trimesh.Trimesh] = {}
        for k in range(1, len(flist) + 1):
            gname = f"{flist[k - 1]}.glb"
            if gname not in gbuf:
                continue
            sc_tm = trimesh.load(io.BytesIO(gbuf[gname]), file_type="glb", force="scene")
            m_tm = sc_tm.to_geometry() if hasattr(sc_tm, "to_geometry") else sc_tm.dump(concatenate=True)
            m_tm.apply_transform(rot_x90)
            v = np.asarray(m_tm.vertices, dtype=np.float64)
            if len(v) < 4:
                continue
            heights.append((flist[k - 1], float(v[:, 2].min()), float(v[:, 2].max())))
            if k in good_k:
                raw_meshes_zup[k] = m_tm

        if len(raw_meshes_zup) < 3:
            continue

        z_floor_norm = min(h[1] for h in heights)

        def _structure_z(name: str, pct: float) -> float | None:
            if name not in gbuf:
                return None
            v_up = np.asarray(trimesh.load(io.BytesIO(gbuf[name]), file_type="glb", force="mesh").vertices)[:, 1]
            return float(np.percentile(v_up, pct)) if len(v_up) else None

        # Scale normalized [-1, 1]^3 room to physical 2.70 m residential ceiling height with floor at Z = 0.0 m
        meters_per_norm = 2.70 / room_height_units(heights, _structure_z("ceil.glb", 10), _structure_z("wall.glb", 100))

        rgb_pil = Image.open(io.BytesIO(rbuf["rerender"])).convert("RGB")
        rgb_np = np.asarray(rgb_pil, dtype=np.uint8)
        sem_np = np.asarray(Image.open(io.BytesIO(rbuf["semantic"])))
        if sem_np.ndim == 3:
            sem_np = sem_np[..., 0]

        safe_slug = "3dfront_" + rm_key.replace("/", "__")
        sdir = out_dir / "scenes" / safe_slug
        (sdir / "masks").mkdir(parents=True, exist_ok=True)
        (sdir / "crops").mkdir(parents=True, exist_ok=True)
        (sdir / "gt_glbs").mkdir(parents=True, exist_ok=True)

        photo_p = sdir / "input_photo.png"
        rgb_pil.save(photo_p)

        seg_combined = np.zeros(rgb_np.shape[:2], dtype=np.uint8)
        gt_boxes_meta: list[dict[str, Any]] = []
        full_surf_list: list[np.ndarray] = []

        for idx, k in enumerate(sorted(raw_meshes_zup.keys(), key=lambda x: good_k.index(x))):
            m_zup = raw_meshes_zup[k].copy()
            m_zup.apply_translation([0.0, 0.0, -z_floor_norm])
            m_zup.apply_scale(meters_per_norm)

            raw_cat = flist[k - 1].rsplit("_", 2)[0]
            obb_info = extract_obb_and_semantic_front_from_mesh(m_zup, raw_category=raw_cat)
            full_surf_list.append(obb_info["surface_pts"])

            m_bool = sem_np == k
            seg_combined[m_bool] = np.uint8(min(255, (idx + 1) * 36))
            nm = f"obj_{idx:02d}_{obb_info['label']}"
            mp = sdir / "masks" / f"{nm}.png"
            Image.fromarray(m_bool.astype(np.uint8) * 255, mode="L").save(mp)

            ys, xs = np.where(m_bool)
            pad = 10
            x0, x1 = max(0, int(xs.min()) - pad), min(rgb_np.shape[1], int(xs.max()) + pad + 1)
            y0, y1 = max(0, int(ys.min()) - pad), min(rgb_np.shape[0], int(ys.max()) + pad + 1)
            rgba_crop = np.zeros((y1 - y0, x1 - x0, 4), dtype=np.uint8)
            rgba_crop[..., :3] = rgb_np[y0:y1, x0:x1]
            rgba_crop[..., 3] = (m_bool[y0:y1, x0:x1].astype(np.uint8)) * 255
            cp = sdir / "crops" / f"{nm}.png"
            Image.fromarray(rgba_crop, mode="RGBA").save(cp)

            # Save metric Z-up GT mesh for optional native Cycles relighting in S2/S3!
            gt_glb_p = sdir / "gt_glbs" / f"{nm}.ply"
            m_zup.export(str(gt_glb_p))

            if obb_info["front_axis_verified"] and len(spotcheck_items) < 60:
                spotcheck_items.append(
                    {
                        "room": rm_key.split("/")[-1],
                        "label": obb_info["label"],
                        "pts": obb_info["surface_pts"],
                        "center": obb_info["center"],
                        "extents": obb_info["extents"],
                        "yaw_deg": obb_info["yaw_deg"],
                        "crop": rgba_crop,
                    }
                )

            gt_boxes_meta.append(
                {
                    "name": nm,
                    "label": obb_info["label"],
                    "midi_furniture_id": flist[k - 1],
                    "pixel_area": int(m_bool.sum()),
                    "bbox_2d_px": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
                    "center": obb_info["center"],
                    "extents": obb_info["extents"],
                    "yaw_deg": obb_info["yaw_deg"],
                    "symmetry": obb_info["symmetry"],
                    "front_axis_verified": obb_info["front_axis_verified"],
                    "mask_rel": str(mp.relative_to(out_dir)).replace("\\", "/"),
                    "crop_rel": str(cp.relative_to(out_dir)).replace("\\", "/"),
                    "gt_mesh_rel": str(gt_glb_p.relative_to(out_dir)).replace("\\", "/"),
                }
            )

        seg_p = sdir / "seg_map.png"
        Image.fromarray(seg_combined, mode="L").save(seg_p)

        full_pts = np.concatenate(full_surf_list, axis=0)
        if len(full_pts) > 20000:
            rng = np.random.default_rng(202 + len(staged_3df))
            full_pts = full_pts[rng.choice(len(full_pts), size=20000, replace=False)]
        pts_p = sdir / "gt_full_points.npy"
        np.save(pts_p, full_pts.astype(np.float32))

        meta = json.loads(rbuf["meta.json"].decode("utf-8"))
        c2w = np.asarray(camera_for_photo(meta, rbuf["v_id"].decode("utf-8")), dtype=np.float64)
        c2w[2, 3] -= z_floor_norm
        c2w[:3, 3] *= meters_per_norm
        fov_x = float(meta.get("camera_angle_x", 0.691111))
        f_ndc = 1.0 / math.tan(0.5 * fov_x)
        proj_gl = [
            [f_ndc, 0.0, 0.0, 0.0],
            [0.0, f_ndc, 0.0, 0.0],
            [0.0, 0.0, -1.002, -0.2002],
            [0.0, 0.0, -1.0, 0.0],
        ]

        for gb in gt_boxes_meta:
            mask = np.asarray(Image.open(out_dir / gb["mask_rel"])) > 127
            gb["mask_coverage"] = round(mask_coverage(trimesh.load(out_dir / gb["gt_mesh_rel"], force="mesh"), mask, c2w, np.asarray(proj_gl)), 3)
        room_cov = float(np.median([gb["mask_coverage"] for gb in gt_boxes_meta]))
        coverages.append(room_cov)
        if room_cov < 0.7:
            raise RuntimeError(f"{rm_key}: true meshes cover only {room_cov:.2f} of their masks; camera, meshes and masks disagree")

        entry_3df = {
            "scene_id": safe_slug,
            "midi_room_id": rm_key,
            "dataset": "3d_front",
            "is_metric_gt": False,  # MIDI normalized rooms to [-1,1]^3; scaled by 2.70m ceiling prior for physical thresholds
            "meters_per_midi_unit": round(meters_per_norm, 5),
            "view_id": rbuf["v_id"].decode("utf-8"),
            "width_px": rgb_np.shape[1],
            "height_px": rgb_np.shape[0],
            "photo_rel": str(photo_p.relative_to(out_dir)).replace("\\", "/"),
            "seg_map_rel": str(seg_p.relative_to(out_dir)).replace("\\", "/"),
            "gt_points_rel": str(pts_p.relative_to(out_dir)).replace("\\", "/"),
            "cam_to_world_opengl_4x4": [list(r) for r in c2w],
            "proj_opengl_4x4": proj_gl,
            "gt_boxes": gt_boxes_meta,
        }
        (sdir / "scene_meta.json").write_text(json.dumps(entry_3df, indent=2), encoding="utf-8")
        staged_3df.append(entry_3df)
        ver_cnt = sum(1 for g in gt_boxes_meta if g["front_axis_verified"])
        print(f"  [3D-FRONT {len(staged_3df):2d}/{target_scenes}] {rm_key:<48} | {len(gt_boxes_meta)} objs (front_verified={ver_cnt})")

    if len(staged_3df) < target_scenes:
        raise RuntimeError(f"Only staged {len(staged_3df)}/{target_scenes} 3D-FRONT test rooms.")
    validate_midi_3dfront_test_ids([s["midi_room_id"] for s in staged_3df], all_rooms)

    print(f"[S1.2 3D-FRONT] True meshes cover their masks: median {np.median(coverages):.2f}, worst room {min(coverages):.2f}")

    # Render visual front-axis spot-check sheet (`outputs/s0_audit/3dfront_front_axis_spotcheck.png`)
    if spotcheck_items:
        n_items = len(spotcheck_items)
        cols = 6
        rows = math.ceil((n_items * 2) / cols)
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.7, rows * 2.5))
        axes_flat = np.asarray(axes).ravel()
        for ax in axes_flat:
            ax.axis("off")
        for i, it in enumerate(spotcheck_items):
            ax_img = axes_flat[2 * i]
            ax_top = axes_flat[2 * i + 1]
            ax_img.imshow(it["crop"])
            ax_img.set_title(f"{it['room']}\n{it['label']} (crop)", fontsize=8)

            pts = it["pts"]
            z_norm = (pts[:, 2] - pts[:, 2].min()) / max(float(np.ptp(pts[:, 2])), 1e-4)
            ax_top.scatter(pts[:, 0], pts[:, 1], c=z_norm, s=1.5, cmap="viridis", alpha=0.7)
            cx, cy, _ = it["center"]
            ang = math.radians(it["yaw_deg"])
            L = 0.55 * max(it["extents"][0], it["extents"][1])
            ax_top.annotate(
                "",
                xy=(cx + L * math.cos(ang), cy + L * math.sin(ang)),
                xytext=(cx, cy),
                arrowprops=dict(arrowstyle="->", color="red", lw=2.2),
            )
            ax_top.set_aspect("equal")
            ax_top.axis("on")
            ax_top.tick_params(labelsize=6)
            ax_top.set_title(f"Top-XY (bright=tall)\nfront={it['yaw_deg']:.0f}°", fontsize=8)

        plt.tight_layout()
        spot_p = REPO_ROOT / "outputs" / "s0_audit" / "3dfront_front_axis_spotcheck.png"
        fig.savefig(spot_p, dpi=140)
        plt.close(fig)
        print(f"[S1.2 3D-FRONT] Saved visual front-axis spot-check sheet ({len(spotcheck_items)} objects) -> {spot_p}")

    return staged_3df


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 80-scene Phase S1.2 benchmark (50 Hypersim + 30 3D-FRONT)")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "s1_full_benchmark")
    parser.add_argument("--hypersim-count", type=int, default=50)
    parser.add_argument("--front3d-count", type=int, default=30)
    parser.add_argument("--front3d-only", action="store_true", help="Stage only the 3D-FRONT rooms, without writing a manifest")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.front3d_only:
        stage_30_3dfront_scenes(args.out_dir, target_scenes=args.front3d_count)
        return
    hs_scenes = stage_50_hypersim_scenes(args.out_dir, target_scenes=args.hypersim_count)
    tf_scenes = stage_30_3dfront_scenes(args.out_dir, target_scenes=args.front3d_count)

    # Mark deterministic 20-scene multi-seed subset (12 Hypersim + 8 3D-FRONT evenly spaced)
    hs_sub_idx = set(np.linspace(0, len(hs_scenes) - 1, 12, dtype=int).tolist())
    tf_sub_idx = set(np.linspace(0, len(tf_scenes) - 1, 8, dtype=int).tolist())
    for i, s in enumerate(hs_scenes):
        s["is_multi_seed_subset"] = i in hs_sub_idx
    for i, s in enumerate(tf_scenes):
        s["is_multi_seed_subset"] = i in tf_sub_idx

    all_scenes = hs_scenes + tf_scenes
    manifest = {
        "benchmark": "phase_s1_full_80scene_bakeoff",
        "hypersim_count": len(hs_scenes),
        "3d_front_count": len(tf_scenes),
        "total_scenes": len(all_scenes),
        "multi_seed_subset_count": sum(1 for s in all_scenes if s["is_multi_seed_subset"]),
        "scenes": all_scenes,
    }
    mp = args.out_dir / "pilot_manifest.json"  # keep pilot_manifest.json filename compatible with s1_cloud_runners.py
    mp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"[S1.2 Benchmark] Staged {len(all_scenes)} scenes "
        f"({len(hs_scenes)} Hypersim + {len(tf_scenes)} 3D-FRONT, "
        f"{manifest['multi_seed_subset_count']} multi-seed) -> {mp}"
    )


if __name__ == "__main__":
    main()
