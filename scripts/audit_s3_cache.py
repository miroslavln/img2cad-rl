"""Phase S0.1 — Complete S3 Asset Cache Auditor (`s3://img2cad-hy3d-cache-211125529762/img2cad-hy3d-1500/`).

Audits every `items/<photo_id>/` prefix and `meta.json` in S3:
  1. Counts actual S3 binary objects (`.glb`s, masks, crops, depth, photo) and byte sizes per `photo_id`.
  2. Downloads and parses all `meta.json` files concurrently (32 threads) to check:
       - items with `0` actual `.glb`s in S3 (e.g. committed before `354b869`),
       - mismatch between `meta.json` object entries and uploaded `.glb` keys,
       - tiny/corrupt `.glb` files (`< 2048` bytes),
       - `canonical_yaw_deg` / `best_yaw_deg` distribution (`0°` vs non-zero vs unset),
       - dataset source breakdown (`interior-design`, `ade20k_indoor`, `ade20k_outdoor_arch`),
       - `packed/` shard tarball status.
  3. Saves:
       - `outputs/s0_audit/s3_cache_audit.json` (full report + `bad_photo_ids` list for `--force` repair),
       - `outputs/s0_audit/s3_cached_photo_ids.json` (sorted ID set used by `benchmarks/eval_recon.py` to enforce ID disjointness).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from blender_env.s3_cache import DEFAULT_S3_BUCKET, DEFAULT_S3_PREFIX, S3AssetCache


def audit_s3_cache(
    bucket: str = DEFAULT_S3_BUCKET,
    prefix: str = DEFAULT_S3_PREFIX,
    profile: str | None = "img2cad-vast",
    out_dir: Path = REPO_ROOT / "outputs" / "s0_audit",
    max_workers: int = 32,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    cache = S3AssetCache(bucket=bucket, prefix=prefix, profile_name=profile)
    out_dir.mkdir(parents=True, exist_ok=True)

    items_prefix = cache._key("items/")
    packed_prefix = cache._key("packed/")
    paginator = cache._s3.get_paginator("list_objects_v2")

    by_photo: dict[str, list[tuple[str, int, Any]]] = defaultdict(list)
    total_bytes = 0
    for page in paginator.paginate(Bucket=cache.bucket, Prefix=items_prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            rel = key[len(items_prefix) :]
            if "/" not in rel:
                continue
            pid, sub = rel.split("/", 1)
            size = int(obj["Size"])
            total_bytes += size
            by_photo[pid].append((sub, size, obj.get("LastModified")))

    packed_objects: list[dict[str, Any]] = []
    for page in paginator.paginate(Bucket=cache.bucket, Prefix=packed_prefix):
        for obj in page.get("Contents", []):
            packed_objects.append({"key": obj["Key"], "size_mb": round(int(obj["Size"]) / (1024 * 1024), 2)})

    completed_ids = sorted(
        pid for pid, files in by_photo.items() if any(sub == "meta.json" for sub, _, _ in files)
    )
    orphan_ids = sorted(
        pid for pid, files in by_photo.items() if not any(sub == "meta.json" for sub, _, _ in files)
    )

    print(f"[S0 Audit] Found {len(completed_ids)} completed items (meta.json present) and {len(orphan_ids)} partial/orphan prefixes.")
    print(f"[S0 Audit] Fetching {len(completed_ids)} meta.json files with {max_workers} threads ...")

    metas: dict[str, dict[str, Any]] = {}
    meta_errors: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        fut_map = {pool.submit(cache.get_photo_meta, pid): pid for pid in completed_ids}
        for fut in as_completed(fut_map):
            pid = fut_map[fut]
            try:
                metas[pid] = fut.result()
            except Exception as exc:
                meta_errors[pid] = str(exc)

    source_counts: Counter[str] = Counter()
    glb_count_hist: Counter[int] = Counter()
    yaw_hist: Counter[str] = Counter()

    zero_glb_ids: list[str] = []
    corrupt_glb_ids: list[str] = []
    missing_mask_ids: list[str] = []
    missing_depth_ids: list[str] = []
    meta_mismatch_ids: list[str] = []

    total_s3_glbs = 0
    total_s3_masks = 0
    total_meta_objs = 0
    sample_healthy_ids: list[str] = []

    for pid in completed_ids:
        files = by_photo[pid]
        glbs = [(sub, sz) for sub, sz, _ in files if sub.endswith(".glb")]
        masks = [(sub, sz) for sub, sz, _ in files if "mask" in sub and sub.endswith(".png")]
        crops = [(sub, sz) for sub, sz, _ in files if sub.startswith("crops/") and sub.endswith(".png")]
        has_depth = any("depth" in sub and sub.endswith(".png") for sub, _, _ in files)

        n_glbs = len(glbs)
        total_s3_glbs += n_glbs
        total_s3_masks += len(masks)
        glb_count_hist[n_glbs] += 1

        if n_glbs == 0:
            zero_glb_ids.append(pid)
        if any(sz < 2048 for _, sz in glbs):
            corrupt_glb_ids.append(pid)
        if n_glbs > 0 and len(masks) == 0 and len(crops) == 0:
            missing_mask_ids.append(pid)
        if not has_depth:
            missing_depth_ids.append(pid)

        meta = metas.get(pid) or {}
        src = str(meta.get("source") or pid.split("_")[0])
        source_counts[src] += 1

        # Inspect object entries inside meta.json (check all possible schema keys)
        obj_list = (
            meta.get("objects")
            or meta.get("detections")
            or (meta.get("priors") or {}).get("objects_3d")
            or meta.get("objects_3d")
            or []
        )
        total_meta_objs += len(obj_list)
        if len(obj_list) != n_glbs:
            meta_mismatch_ids.append(pid)

        for o in obj_list:
            if not isinstance(o, dict):
                continue
            yv = o.get("canonical_yaw_deg", o.get("best_yaw_deg", None))
            if yv is None:
                yaw_hist["unset"] += 1
            else:
                yaw_hist[f"{float(yv):.1f}"] += 1

        if n_glbs >= 2 and has_depth and pid not in corrupt_glb_ids and len(sample_healthy_ids) < 30:
            sample_healthy_ids.append(pid)

    bad_ids = sorted(set(zero_glb_ids) | set(corrupt_glb_ids) | set(meta_errors.keys()))

    report = {
        "s3_uri": f"s3://{cache.bucket}/{cache.prefix}/",
        "audit_runtime_s": round(time.perf_counter() - t0, 2),
        "completed_items_count": len(completed_ids),
        "orphan_prefixes_count": len(orphan_ids),
        "total_items_storage_gb": round(total_bytes / (1024**3), 3),
        "packed_shards_count": len(packed_objects),
        "packed_objects": packed_objects,
        "source_breakdown": dict(source_counts),
        "total_s3_glbs": total_s3_glbs,
        "total_s3_masks": total_s3_masks,
        "total_meta_objects": total_meta_objs,
        "glb_count_histogram": {str(k): v for k, v in sorted(glb_count_hist.items())},
        "yaw_value_histogram": dict(yaw_hist),
        "health_summary": {
            "healthy_with_ge_1_glb": len(completed_ids) - len(bad_ids),
            "zero_glb_items_count": len(zero_glb_ids),
            "corrupt_glb_items_count": len(corrupt_glb_ids),
            "missing_mask_and_crop_count": len(missing_mask_ids),
            "missing_depth_count": len(missing_depth_ids),
            "meta_vs_s3_glb_count_mismatch": len(meta_mismatch_ids),
            "meta_read_errors": len(meta_errors),
            "total_bad_items_needing_regen": len(bad_ids),
        },
        "sample_healthy_ids": sample_healthy_ids[:25],
        "zero_glb_photo_ids": zero_glb_ids,
        "corrupt_glb_photo_ids": corrupt_glb_ids,
        "bad_photo_ids": bad_ids,
        "orphan_photo_ids": orphan_ids,
    }

    audit_path = out_dir / "s3_cache_audit.json"
    ids_path = out_dir / "s3_cached_photo_ids.json"
    audit_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    ids_path.write_text(json.dumps(completed_ids, indent=2), encoding="utf-8")

    # Also dump one sample meta.json structure so downstream scripts match exact field names
    if completed_ids:
        sample_pid = sample_healthy_ids[0] if sample_healthy_ids else completed_ids[0]
        (out_dir / "sample_item_meta.json").write_text(
            json.dumps({"photo_id": sample_pid, "s3_files": [(s, sz) for s, sz, _ in by_photo[sample_pid]], "meta": metas.get(sample_pid)}, indent=2),
            encoding="utf-8",
        )

    print(json.dumps({k: v for k, v in report.items() if not k.endswith("_ids")}, indent=2))
    print(f"[S0 Audit] Saved full report -> {audit_path}")
    print(f"[S0 Audit] Saved {len(completed_ids)} cached IDs -> {ids_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit S3 Hunyuan3D-2 600-photo cache")
    parser.add_argument("--bucket", default=DEFAULT_S3_BUCKET)
    parser.add_argument("--prefix", default=DEFAULT_S3_PREFIX)
    parser.add_argument("--profile", default="img2cad-vast")
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "outputs" / "s0_audit"))
    args = parser.parse_args()
    audit_s3_cache(bucket=args.bucket, prefix=args.prefix, profile=args.profile, out_dir=Path(args.out_dir))


if __name__ == "__main__":
    main()
