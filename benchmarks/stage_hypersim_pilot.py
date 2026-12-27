"""Stage 10 Official Held-Out `Hypersim` Test-Split Pilot Scenes via HTTP Range (`$0`, <120 MB download).

Follows `docs/SOTA_HYBRID_PLAN.md` §3.1 & §4 S1:
  1. Reads official `apple/ml-hypersim` `metadata_images_split_scene_v1.csv` and `metadata_camera_parameters.csv`.
  2. Filters strictly to `split_partition_name == "test"` AND `included_in_public_release == "True"`, and enforces
     zero ID overlap against all 600 cached S3 training IDs and 12 `Nano Banana v2` dev IDs.
  3. Uses HTTP `Range` (`206 Partial Content`) against `docs-assets.developer.apple.com` to extract ONLY the ~8 MB of
     needed files per scene (tone-mapped RGB, metric 3D world positions `frame.XXXX.position.hdf5`, NYU40 semantics,
     instance masks, camera keyframes, and gravity-aligned 3D oriented bounding boxes) instead of 4.5 GB full zips.
  4. Applies whole-object movable-furniture filtering (`3..8` freestanding whole objects per scene: chairs, sofas,
     tables, beds, desks, cabinets, counters/islands, bookshelves, dressers, nightstands, refrigerators, lamps).
  5. Writes `outputs/s1_hypersim_pilot/pilot_manifest.json` AND registers the 10 chosen pilot scene IDs into
     `outputs/s0_audit/s1_pilot_scene_ids.json` so they are permanently excluded from all final reported benchmarks.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
from pathlib import Path
import sys
from typing import Any
import urllib.request
import zipfile

import h5py
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.eval_recon import assert_disjoint_scene_ids

SPLIT_CSV_URL = "https://raw.githubusercontent.com/apple/ml-hypersim/main/evermotion_dataset/analysis/metadata_images_split_scene_v1.csv"
CAM_CSV_URL = "https://raw.githubusercontent.com/apple/ml-hypersim/main/contrib/mikeroberts3000/metadata_camera_parameters.csv"
SCENE_ZIP_URL_TPL = "https://docs-assets.developer.apple.com/ml-research/datasets/hypersim/v1/scenes/{scene_name}.zip"

# NYU40 movable / freestanding furniture classes
NYU40_FURNITURE: dict[int, str] = {
    3: "cabinet",
    4: "bed",
    5: "chair",
    6: "sofa",
    7: "table",
    10: "bookshelf",
    12: "counter",
    14: "desk",
    15: "shelf",
    17: "dresser",
    24: "refrigerator",
    25: "television",
    32: "nightstand",
    35: "lamp",
    36: "bathtub",
}


class HttpRangeFile(io.RawIOBase):
    """Seekable HTTP Range reader for extracting single files from multi-GB remote ZIP archives."""

    def __init__(self, url: str) -> None:
        self.url = url
        req = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            cr = resp.headers.get("Content-Range", "")
            self.size = int(cr.split("/")[-1]) if "/" in cr else int(resp.headers["Content-Length"])
        self.pos = 0

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        self.pos = max(0, min(self.size, self.pos))
        return self.pos

    def tell(self) -> int:
        return self.pos

    def readinto(self, b: bytearray | memoryview) -> int:  # type: ignore[override]
        if self.pos >= self.size or len(b) == 0:
            return 0
        end = min(self.size - 1, self.pos + len(b) - 1)
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        with urllib.request.urlopen(req, timeout=25) as resp:
            data = resp.read()
        n = len(data)
        b[:n] = data
        self.pos += n
        return n


def _fetch_text(url: str) -> str:
    with urllib.request.urlopen(url, timeout=20) as resp:
        return resp.read().decode("utf-8")


def _load_camera_proj_map() -> dict[str, tuple[float, list[list[float]]]]:
    txt = _fetch_text(CAM_CSV_URL)
    out: dict[str, tuple[float, list[list[float]]]] = {}
    for row in csv.DictReader(io.StringIO(txt)):
        sn = row["scene_name"].strip()
        m_scale = float(row["settings_units_info_meters_scale"])
        proj = [
            [float(row[f"M_proj_{r}{c}"]) for c in range(4)]
            for r in range(4)
        ]
        out[sn] = (m_scale, proj)
    return out


def _read_h5_dataset(zf: zipfile.ZipFile, member: str) -> np.ndarray:
    raw = zf.read(member)
    with h5py.File(io.BytesIO(raw), "r") as f:
        return f["dataset"][:]


def stage_hypersim_pilot(
    out_dir: Path,
    target_scenes: int = 10,
    max_objects_per_scene: int = 6,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    print("[Hypersim Pilot] Fetching official split & camera projection metadata ...")
    cam_proj_map = _load_camera_proj_map()
    split_txt = _fetch_text(SPLIT_CSV_URL)

    # Gather candidate (scene_name, camera_name, frame_id) strictly from official 'test' split
    by_scene_frames: dict[str, list[tuple[str, int]]] = {}
    for row in csv.DictReader(io.StringIO(split_txt)):
        if row["split_partition_name"].strip() == "test" and row["included_in_public_release"].strip() == "True":
            sn = row["scene_name"].strip()
            by_scene_frames.setdefault(sn, []).append((row["camera_name"].strip(), int(row["frame_id"])))

    # Assert disjointness on all candidate IDs upfront (never pass pilot_ids_path here since we are creating the pilot)
    candidate_scene_names = sorted(by_scene_frames.keys())
    assert_disjoint_scene_ids(candidate_scene_names)
    print(f"[Hypersim Pilot] Found {len(candidate_scene_names)} official public test-split scenes; scanning for {target_scenes} clean whole-object scenes...")

    staged_scenes: list[dict[str, Any]] = []
    for sn in candidate_scene_names:
        if len(staged_scenes) >= target_scenes:
            break
        if sn not in cam_proj_map:
            continue
        meters_per_unit, proj_4x4 = cam_proj_map[sn]
        url = SCENE_ZIP_URL_TPL.format(scene_name=sn)

        try:
            with zipfile.ZipFile(io.BufferedReader(HttpRangeFile(url), buffer_size=262144)) as zf:
                namelist = set(zf.namelist())
                bb_pos_key = f"{sn}/_detail/mesh/metadata_semantic_instance_bounding_box_object_aligned_2d_positions.hdf5"
                bb_ext_key = f"{sn}/_detail/mesh/metadata_semantic_instance_bounding_box_object_aligned_2d_extents.hdf5"
                bb_ori_key = f"{sn}/_detail/mesh/metadata_semantic_instance_bounding_box_object_aligned_2d_orientations.hdf5"
                if not ({bb_pos_key, bb_ext_key, bb_ori_key} <= namelist):
                    continue

                b_pos_all = _read_h5_dataset(zf, bb_pos_key).astype(np.float64) * meters_per_unit
                b_ext_all = _read_h5_dataset(zf, bb_ext_key).astype(np.float64) * meters_per_unit
                b_ori_all = _read_h5_dataset(zf, bb_ori_key).astype(np.float64)

                # Try up to 3 candidate frames in this test scene to find a well-framed view with >=3 whole objects
                chosen_bundle: dict[str, Any] | None = None
                frames_list = by_scene_frames[sn]
                step = max(1, len(frames_list) // 3)
                for cam_name, fid in frames_list[::step][:3]:
                    f_str = f"{fid:04d}"
                    tonemap_key = f"{sn}/images/scene_{cam_name}_final_preview/frame.{f_str}.tonemap.jpg"
                    color_key = f"{sn}/images/scene_{cam_name}_final_preview/frame.{f_str}.color.jpg"
                    img_key = tonemap_key if tonemap_key in namelist else color_key
                    pos_key = f"{sn}/images/scene_{cam_name}_geometry_hdf5/frame.{f_str}.position.hdf5"
                    sem_key = f"{sn}/images/scene_{cam_name}_geometry_hdf5/frame.{f_str}.semantic.hdf5"
                    inst_key = f"{sn}/images/scene_{cam_name}_geometry_hdf5/frame.{f_str}.semantic_instance.hdf5"
                    kf_idx_key = f"{sn}/_detail/{cam_name}/camera_keyframe_frame_indices.hdf5"
                    kf_pos_key = f"{sn}/_detail/{cam_name}/camera_keyframe_positions.hdf5"
                    kf_ori_key = f"{sn}/_detail/{cam_name}/camera_keyframe_orientations.hdf5"

                    req_keys = {img_key, pos_key, sem_key, inst_key, kf_idx_key, kf_pos_key, kf_ori_key}
                    if not (req_keys <= namelist):
                        continue

                    kf_indices = _read_h5_dataset(zf, kf_idx_key).astype(np.int64).ravel()
                    match_kf = np.where(kf_indices == fid)[0]
                    if len(match_kf) == 0:
                        continue
                    kfi = int(match_kf[0])
                    cam_pos = _read_h5_dataset(zf, kf_pos_key)[kfi].astype(np.float64) * meters_per_unit
                    cam_ori = _read_h5_dataset(zf, kf_ori_key)[kfi].astype(np.float64)

                    sem_map = _read_h5_dataset(zf, sem_key)
                    inst_map = _read_h5_dataset(zf, inst_key)
                    pos_map = _read_h5_dataset(zf, pos_key).astype(np.float64) * meters_per_unit
                    h, w = sem_map.shape

                    # Whole-object filter: freestanding NYU40 furniture, finite 0.25..3.3m extent, >=2200 px, <=2 borders touched
                    cand_objs: list[dict[str, Any]] = []
                    for iid in np.unique(inst_map):
                        if iid <= 0 or iid >= len(b_ext_all):
                            continue
                        ext = b_ext_all[iid]
                        ctr = b_pos_all[iid]
                        ori = b_ori_all[iid]
                        if not (np.all(np.isfinite(ext)) and np.all(np.isfinite(ctr)) and np.all(np.isfinite(ori))):
                            continue
                        if float(np.max(ext)) > 3.35 or float(np.max(ext)) < 0.25 or float(np.min(ext)) < 0.06:
                            continue

                        m_inst = inst_map == iid
                        px_count = int(np.sum(m_inst))
                        if px_count < 2200:
                            continue
                        sem_cls = int(np.median(sem_map[m_inst]))
                        if sem_cls not in NYU40_FURNITURE:
                            continue

                        ys, xs = np.where(m_inst)
                        borders_touched = (
                            int(xs.min() <= 4)
                            + int(xs.max() >= w - 5)
                            + int(ys.min() <= 4)
                            + int(ys.max() >= h - 5)
                        )
                        if borders_touched >= 2:
                            continue

                        # Confirm visible surface points actually lie inside/near the 3D OBB (guards noisy Evermotion groups)
                        pts_i = pos_map[m_inst]
                        pts_i = pts_i[np.all(np.isfinite(pts_i), axis=1)]
                        if len(pts_i) < 500:
                            continue
                        med_pt = np.median(pts_i, axis=0)
                        if float(np.linalg.norm(med_pt - ctr)) > float(np.linalg.norm(ext)) * 0.85:
                            continue

                        # Extract planar yaw around +Z from ori[:, 0] (local +X axis in world XY)
                        yaw_deg = math.degrees(math.atan2(float(ori[1, 0]), float(ori[0, 0]))) % 360.0
                        cand_objs.append(
                            {
                                "iid": int(iid),
                                "label": NYU40_FURNITURE[sem_cls],
                                "px_count": px_count,
                                "center": [round(float(x), 5) for x in ctr],
                                "extents": [round(float(x), 5) for x in ext],
                                "yaw_deg": round(yaw_deg, 3),
                                "mask": m_inst,
                            }
                        )

                    if len(cand_objs) >= 3:
                        # Sort largest visible pixel area first, cap at max_objects_per_scene
                        cand_objs.sort(key=lambda d: d["px_count"], reverse=True)
                        cand_objs = cand_objs[:max_objects_per_scene]
                        rgb_pil = Image.open(io.BytesIO(zf.read(img_key))).convert("RGB")
                        c2w = np.eye(4, dtype=np.float64)
                        c2w[:3, :3] = cam_ori
                        c2w[:3, 3] = cam_pos
                        chosen_bundle = {
                            "scene_id": f"hypersim_{sn}_{cam_name}_f{f_str}",
                            "raw_scene_name": sn,
                            "camera_name": cam_name,
                            "frame_id": fid,
                            "rgb_pil": rgb_pil,
                            "pos_map": pos_map,
                            "c2w_gl": c2w,
                            "proj_gl": proj_4x4,
                            "objects": cand_objs,
                        }
                        break

                if chosen_bundle is None:
                    continue

                sid = chosen_bundle["scene_id"]
                sdir = out_dir / "scenes" / sid
                (sdir / "masks").mkdir(parents=True, exist_ok=True)
                (sdir / "crops").mkdir(parents=True, exist_ok=True)

                rgb_pil: Image.Image = chosen_bundle["rgb_pil"]
                photo_p = sdir / "input_photo.png"
                rgb_pil.save(photo_p)
                rgb_np = np.asarray(rgb_pil, dtype=np.uint8)
                pos_map = chosen_bundle["pos_map"]

                # Combined grayscale instance segmentation map for MIDI-3D (distinct nonzero gray levels 1..N * 35)
                seg_combined = np.zeros(rgb_np.shape[:2], dtype=np.uint8)
                union_fg_mask = np.zeros(rgb_np.shape[:2], dtype=bool)
                gt_boxes_meta: list[dict[str, Any]] = []

                for idx, obj in enumerate(chosen_bundle["objects"]):
                    m_bool: np.ndarray = obj["mask"]
                    union_fg_mask |= m_bool
                    seg_combined[m_bool] = np.uint8(min(255, (idx + 1) * 36))

                    nm = f"obj_{idx:02d}_{obj['label']}"
                    mp = sdir / "masks" / f"{nm}.png"
                    Image.fromarray(m_bool.astype(np.uint8) * 255, mode="L").save(mp)

                    # Save tight padded RGBA cutout for Hunyuan3D-2 & Orient Anything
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
                            "hypersim_instance_id": obj["iid"],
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

                # Save exact GT visible-surface 3D world points inside the evaluated foreground object masks
                fg_pts = pos_map[union_fg_mask]
                fg_pts = fg_pts[np.all(np.isfinite(fg_pts), axis=1)]
                if len(fg_pts) > 16000:
                    rng = np.random.default_rng(101)
                    fg_pts = fg_pts[rng.choice(len(fg_pts), size=16000, replace=False)]
                vis_pts_p = sdir / "gt_visible_points.npy"
                np.save(vis_pts_p, fg_pts.astype(np.float32))

                staged_scenes.append(
                    {
                        "scene_id": sid,
                        "dataset": "hypersim",
                        "raw_scene_name": sn,
                        "camera_name": chosen_bundle["camera_name"],
                        "frame_id": chosen_bundle["frame_id"],
                        "width_px": rgb_np.shape[1],
                        "height_px": rgb_np.shape[0],
                        "photo_rel": str(photo_p.relative_to(out_dir)).replace("\\", "/"),
                        "seg_map_rel": str(seg_p.relative_to(out_dir)).replace("\\", "/"),
                        "gt_visible_points_rel": str(vis_pts_p.relative_to(out_dir)).replace("\\", "/"),
                        "cam_to_world_opengl_4x4": [list(r) for r in chosen_bundle["c2w_gl"]],
                        "proj_opengl_4x4": chosen_bundle["proj_gl"],
                        "gt_boxes": gt_boxes_meta,
                    }
                )
                lbls = [g["label"] for g in gt_boxes_meta]
                print(f"  [Staged {len(staged_scenes):2d}/{target_scenes}] {sid:<30} | {len(gt_boxes_meta)} objs {lbls} | vis_pts={len(fg_pts)}")
        except Exception as exc:
            print(f"  [Skip {sn}] {exc}")
            continue

    if len(staged_scenes) < target_scenes:
        raise RuntimeError(f"Only found {len(staged_scenes)}/{target_scenes} qualifying Hypersim test scenes.")

    manifest_p = out_dir / "pilot_manifest.json"
    manifest_p.write_text(
        json.dumps({"dataset": "hypersim_official_test_split", "scene_count": len(staged_scenes), "scenes": staged_scenes}, indent=2),
        encoding="utf-8",
    )

    # Record pilot IDs (both full ID and raw Hypersim scene name) so they are excluded from all final reported benchmarks!
    pilot_excl: list[str] = []
    for s in staged_scenes:
        pilot_excl.append(s["scene_id"])
        pilot_excl.append(s["raw_scene_name"])
    excl_p = REPO_ROOT / "outputs" / "s0_audit" / "s1_pilot_scene_ids.json"
    excl_p.parent.mkdir(parents=True, exist_ok=True)
    excl_p.write_text(json.dumps(sorted(set(pilot_excl)), indent=2), encoding="utf-8")

    print(f"[Hypersim Pilot] Staged {len(staged_scenes)} official test-split scenes -> {manifest_p}")
    print(f"[Hypersim Pilot] Registered pilot exclusion IDs -> {excl_p}")
    return manifest_p


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 10 held-out Hypersim test-split pilot scenes via HTTP Range")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "s1_hypersim_pilot")
    parser.add_argument("--target-scenes", type=int, default=10)
    args = parser.parse_args()
    stage_hypersim_pilot(out_dir=args.out_dir, target_scenes=args.target_scenes)


if __name__ == "__main__":
    main()
