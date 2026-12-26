"""S3-backed offline asset cache for Hunyuan3D-2 `.glb` meshes, masks, metric depth, and manifests.

Supports two storage tiers under `s3://<bucket>/<prefix>/`:
  1. `items/<photo_id>/...`  — Per-photo atomic checkpoints written live by sharded Vast.ai prep workers
                               (`meta.json` is uploaded LAST so interrupted workers resume cleanly with zero partial items).
  2. `packed/shard_XX.tar.gz` + `packed/manifest_XX.json`
                             — Bulk shard archives pulled in ~10-20s onto 32B SFT/GRPO training nodes
                               (uses `s5cmd` automatically when installed, with multi-threaded `boto3` fallback).

Also provides `sync_glbs_cache_dir(...)` to push/pull standard `--glbs-cache-dir` folders (such as the 12-scene
`Nano Banana v2` `crops/` + `glbs/` cache) so evaluation instances can restore cached `.glb`s in seconds.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
from typing import Any, Optional

DEFAULT_S3_BUCKET = "img2cad-hy3d-cache-211125529762"
DEFAULT_S3_PREFIX = "img2cad-hy3d-1500"
DEFAULT_S3_REGION = "us-east-1"


class S3AssetCache:
    """Thread-safe S3 client wrapper for sharded Hunyuan3D-2 offline dataset caching."""

    def __init__(
        self,
        bucket: Optional[str] = None,
        prefix: Optional[str] = None,
        region: Optional[str] = None,
        profile_name: Optional[str] = None,
        endpoint_url: Optional[str] = None,
    ) -> None:
        import boto3
        from botocore.config import Config

        self.bucket = (bucket or os.environ.get("IMG2CAD_S3_BUCKET") or DEFAULT_S3_BUCKET).strip()
        self.prefix = (prefix or os.environ.get("IMG2CAD_S3_PREFIX") or DEFAULT_S3_PREFIX).strip("/")
        self.region = (
            region
            or os.environ.get("AWS_DEFAULT_REGION")
            or os.environ.get("AWS_REGION")
            or DEFAULT_S3_REGION
        ).strip()
        self.profile_name = profile_name or os.environ.get("AWS_PROFILE") or None
        self.endpoint_url = endpoint_url or os.environ.get("AWS_ENDPOINT_URL") or None

        session_kwargs: dict[str, Any] = {"region_name": self.region}
        if self.profile_name and not os.environ.get("AWS_ACCESS_KEY_ID"):
            session_kwargs["profile_name"] = self.profile_name

        self._session = boto3.Session(**session_kwargs)
        self._s3 = self._session.client(
            "s3",
            endpoint_url=self.endpoint_url,
            config=Config(max_pool_connections=32, retries={"max_attempts": 5, "mode": "standard"}),
        )

    def _key(self, rel_path: str) -> str:
        rel = rel_path.lstrip("/")
        return f"{self.prefix}/{rel}" if self.prefix else rel

    # ------------------------------------------------------------------
    # Tier 1: Per-Photo Atomic Checkpoints (`items/<photo_id>/...`)
    # ------------------------------------------------------------------
    def has_photo_item(self, photo_id: str) -> bool:
        """Return True iff `items/<photo_id>/meta.json` exists in S3 (atomic completion marker)."""
        from botocore.exceptions import ClientError

        key = self._key(f"items/{photo_id}/meta.json")
        try:
            self._s3.head_object(Bucket=self.bucket, Key=key)
            return True
        except ClientError as exc:
            code = str(exc.response.get("Error", {}).get("Code", ""))
            if code in ("404", "NoSuchKey", "NotFound"):
                return False
            raise

    def upload_photo_item(
        self,
        photo_id: str,
        meta: dict[str, Any],
        files: dict[str, Path],
        max_workers: int = 8,
    ) -> str:
        """Upload all binary assets for `photo_id`, then commit `meta.json` last for crash-safe atomicity.

        Args:
            photo_id: Unique stable identifier (e.g. `ade20k_000412` or `nb2_stone_courtyard_arch`).
            meta: JSON-serializable metadata dict (camera/depth priors, detections, canonical yaws, rel paths).
            files: Mapping from relative path inside `items/<photo_id>/` (e.g. `glbs/0_chair.glb`) to local `Path`.
        """
        upload_jobs: list[tuple[Path, str]] = []
        for rel_name, local_path in files.items():
            lp = Path(local_path)
            if not lp.exists():
                raise FileNotFoundError(f"Missing local asset for {photo_id}: {lp}")
            clean_rel = rel_name.replace("\\", "/").lstrip("/")
            upload_jobs.append((lp, self._key(f"items/{photo_id}/{clean_rel}")))

        if upload_jobs:
            with ThreadPoolExecutor(max_workers=min(max_workers, len(upload_jobs))) as pool:
                futs = [pool.submit(self._s3.upload_file, str(lp), self.bucket, skey) for lp, skey in upload_jobs]
                for f in as_completed(futs):
                    f.result()

        meta_payload = dict(meta)
        meta_payload["photo_id"] = photo_id
        meta_payload["s3_bucket"] = self.bucket
        meta_payload["s3_item_prefix"] = self._key(f"items/{photo_id}")
        meta_key = self._key(f"items/{photo_id}/meta.json")
        self._s3.put_object(
            Bucket=self.bucket,
            Key=meta_key,
            Body=json.dumps(meta_payload, indent=2).encode("utf-8"),
            ContentType="application/json",
        )
        return f"s3://{self.bucket}/{meta_key}"

    def get_photo_meta(self, photo_id: str) -> dict[str, Any]:
        """Fetch and parse `items/<photo_id>/meta.json` from S3."""
        key = self._key(f"items/{photo_id}/meta.json")
        resp = self._s3.get_object(Bucket=self.bucket, Key=key)
        return json.loads(resp["Body"].read().decode("utf-8"))

    def download_photo_item(self, photo_id: str, local_root: Path, max_workers: int = 8) -> dict[str, Any]:
        """Download `items/<photo_id>/...` into `local_root / items / <photo_id>` and bind local paths."""
        item_prefix = self._key(f"items/{photo_id}/")
        dest_dir = Path(local_root) / "items" / photo_id
        dest_dir.mkdir(parents=True, exist_ok=True)

        paginator = self._s3.get_paginator("list_objects_v2")
        dl_jobs: list[tuple[str, Path]] = []
        for page in paginator.paginate(Bucket=self.bucket, Prefix=item_prefix):
            for obj in page.get("Contents", []):
                skey = obj["Key"]
                rel = skey[len(item_prefix) :]
                if not rel:
                    continue
                target = dest_dir / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                dl_jobs.append((skey, target))

        if not dl_jobs:
            raise FileNotFoundError(f"No objects found at s3://{self.bucket}/{item_prefix}")

        with ThreadPoolExecutor(max_workers=min(max_workers, len(dl_jobs))) as pool:
            futs = [pool.submit(self._s3.download_file, self.bucket, skey, str(target)) for skey, target in dl_jobs]
            for f in as_completed(futs):
                f.result()

        meta = json.loads((dest_dir / "meta.json").read_text(encoding="utf-8"))
        return self._bind_local_paths(meta, dest_dir)

    def list_completed_photo_ids(self) -> set[str]:
        """Scan `<prefix>/items/*/meta.json` in S3 and return all completed `photo_id`s."""
        base_prefix = self._key("items/")
        done: set[str] = set()
        paginator = self._s3.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=self.bucket, Prefix=base_prefix):
            for obj in page.get("Contents", []):
                skey = obj["Key"]
                if skey.endswith("/meta.json"):
                    tail = skey[len(base_prefix) : -len("/meta.json")]
                    if tail and "/" not in tail:
                        done.add(tail)
        return done

    # ------------------------------------------------------------------
    # Tier 2: Bulk Packed Shards (`packed/shard_XX.tar.gz` + `manifest_XX.json`)
    # ------------------------------------------------------------------
    def pack_and_upload_shard(
        self,
        shard_id: int,
        local_items_dir: Path,
        shard_manifest: list[dict[str, Any]],
    ) -> dict[str, str]:
        """Pack a worker shard's local `items/<photo_id>/` folders into one archive and upload to `packed/`."""
        local_items_dir = Path(local_items_dir)
        tar_name = f"shard_{shard_id:02d}.tar.gz"
        man_name = f"manifest_{shard_id:02d}.json"
        tar_local = local_items_dir.parent / tar_name
        man_local = local_items_dir.parent / man_name

        man_local.write_text(json.dumps(shard_manifest, indent=2), encoding="utf-8")
        with tarfile.open(tar_local, "w:gz", compresslevel=4) as tf:
            for entry in shard_manifest:
                pid = entry["photo_id"]
                pdir = local_items_dir / pid
                if pdir.exists():
                    tf.add(pdir, arcname=f"items/{pid}")

        tar_key = self._key(f"packed/{tar_name}")
        man_key = self._key(f"packed/{man_name}")
        self._fast_upload(tar_local, tar_key)
        self._s3.upload_file(str(man_local), self.bucket, man_key)
        return {
            "shard_tar_s3": f"s3://{self.bucket}/{tar_key}",
            "manifest_s3": f"s3://{self.bucket}/{man_key}",
        }

    def pull_packed_shards(
        self,
        local_cache_dir: Path,
        shard_ids: Optional[list[int]] = None,
    ) -> list[dict[str, Any]]:
        """Download and extract all `packed/shard_*.tar.gz` archives into `local_cache_dir` for 32B training."""
        local_cache_dir = Path(local_cache_dir)
        local_cache_dir.mkdir(parents=True, exist_ok=True)
        packed_prefix = self._key("packed/")

        paginator = self._s3.get_paginator("list_objects_v2")
        available_keys: list[str] = []
        for page in paginator.paginate(Bucket=self.bucket, Prefix=packed_prefix):
            for obj in page.get("Contents", []):
                available_keys.append(obj["Key"])

        manifest_keys = sorted(k for k in available_keys if k.endswith(".json") and "/manifest_" in f"/{k}")
        if shard_ids is not None:
            wanted = {f"manifest_{sid:02d}.json" for sid in shard_ids}
            manifest_keys = [k for k in manifest_keys if Path(k).name in wanted]

        all_entries: list[dict[str, Any]] = []
        for mkey in manifest_keys:
            stem = Path(mkey).stem.replace("manifest_", "shard_")
            tkey = self._key(f"packed/{stem}.tar.gz")
            local_man = local_cache_dir / Path(mkey).name
            self._s3.download_file(self.bucket, mkey, str(local_man))

            if tkey in available_keys:
                local_tar = local_cache_dir / f"{stem}.tar.gz"
                self._fast_download(tkey, local_tar)
                with tarfile.open(local_tar, "r:gz") as tf:
                    tf.extractall(path=local_cache_dir)
                local_tar.unlink(missing_ok=True)

            entries = json.loads(local_man.read_text(encoding="utf-8"))
            for entry in entries:
                pid = entry["photo_id"]
                all_entries.append(self._bind_local_paths(entry, local_cache_dir / "items" / pid))

        return all_entries

    # ------------------------------------------------------------------
    # Compatibility Helper: Push / Pull Existing `--glbs-cache-dir` Folders
    # ------------------------------------------------------------------
    def sync_glbs_cache_dir(
        self,
        local_cache_dir: Path,
        cache_tag: str = "nano_banana_v2_p13",
        direction: str = "push",
    ) -> str:
        """Archive & push (or pull & unpack) a standard `--glbs-cache-dir` (`crops/` + `glbs/`) in one tarball."""
        local_cache_dir = Path(local_cache_dir)
        tar_key = self._key(f"eval_caches/{cache_tag}.tar.gz")
        s3_uri = f"s3://{self.bucket}/{tar_key}"

        if direction == "push":
            buf = io.BytesIO()
            with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=4) as tf:
                for sub in ("crops", "glbs"):
                    sp = local_cache_dir / sub
                    if sp.exists():
                        tf.add(sp, arcname=sub)
            buf.seek(0)
            self._s3.upload_fileobj(buf, self.bucket, tar_key)
            return s3_uri

        if direction == "pull":
            local_cache_dir.mkdir(parents=True, exist_ok=True)
            tmp_tar = local_cache_dir / f"_{cache_tag}.tar.gz"
            self._fast_download(tar_key, tmp_tar)
            with tarfile.open(tmp_tar, "r:gz") as tf:
                tf.extractall(path=local_cache_dir)
            tmp_tar.unlink(missing_ok=True)
            return s3_uri

        raise ValueError(f"Unsupported direction={direction!r}; expected 'push' or 'pull'")

    # ------------------------------------------------------------------
    # Internal helpers (`s5cmd` fast-path + local path binding)
    # ------------------------------------------------------------------
    def _fast_upload(self, local_path: Path, s3_key: str) -> None:
        s5 = shutil.which("s5cmd")
        if s5 and not self.profile_name:
            cmd = [s5]
            if self.endpoint_url:
                cmd += ["--endpoint-url", self.endpoint_url]
            cmd += ["cp", str(local_path), f"s3://{self.bucket}/{s3_key}"]
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if res.returncode == 0:
                return
        self._s3.upload_file(str(local_path), self.bucket, s3_key)

    def _fast_download(self, s3_key: str, local_path: Path) -> None:
        s5 = shutil.which("s5cmd")
        if s5 and not self.profile_name:
            cmd = [s5]
            if self.endpoint_url:
                cmd += ["--endpoint-url", self.endpoint_url]
            cmd += ["cp", f"s3://{self.bucket}/{s3_key}", str(local_path)]
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if res.returncode == 0 and local_path.exists():
                return
        self._s3.download_file(self.bucket, s3_key, str(local_path))

    @staticmethod
    def _bind_local_paths(meta: dict[str, Any], item_dir: Path) -> dict[str, Any]:
        bound = dict(meta)
        if bound.get("image_rel"):
            bound["image_path"] = str(item_dir / bound["image_rel"])
        if bound.get("depth_rel"):
            bound["depth_path"] = str(item_dir / bound["depth_rel"])
        new_objs: list[dict[str, Any]] = []
        for obj in bound.get("objects", []):
            o = dict(obj)
            if o.get("glb_rel"):
                o["glb_path"] = str(item_dir / o["glb_rel"])
            if o.get("crop_rel"):
                o["crop_path"] = str(item_dir / o["crop_rel"])
            if o.get("mask_rel"):
                o["mask_path"] = str(item_dir / o["mask_rel"])
            new_objs.append(o)
        bound["objects"] = new_objs
        return bound


def match_cached_glb_by_bbox(
    cached_objects: list[dict[str, Any]],
    query_bbox_2d: list[float],
    query_label: str = "",
    min_iou: float = 0.40,
) -> Optional[dict[str, Any]]:
    """Fast `<1 ms` lookup used during 32B GRPO training when the VLM calls `generate_3d_asset(bbox_2d=...)`."""
    if not cached_objects or len(query_bbox_2d) != 4:
        return None
    qx1, qy1, qx2, qy2 = [float(v) for v in query_bbox_2d]
    q_area = max(0.0, qx2 - qx1) * max(0.0, qy2 - qy1)
    q_lbl = query_label.lower().strip()

    best_obj: Optional[dict[str, Any]] = None
    best_score = -1.0
    for obj in cached_objects:
        cb = obj.get("bbox_2d")
        if not isinstance(cb, (list, tuple)) or len(cb) != 4:
            continue
        cx1, cy1, cx2, cy2 = [float(v) for v in cb]
        ix1, iy1 = max(qx1, cx1), max(qy1, cy1)
        ix2, iy2 = min(qx2, cx2), min(qy2, cy2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        c_area = max(0.0, cx2 - cx1) * max(0.0, cy2 - cy1)
        iou = inter / max(q_area + c_area - inter, 1e-5)
        if iou < min_iou:
            continue
        c_lbl = str(obj.get("label", "")).lower()
        lbl_bonus = 0.12 if (q_lbl and (q_lbl in c_lbl or c_lbl in q_lbl)) else 0.0
        score = iou + lbl_bonus
        if score > best_score:
            best_score = score
            best_obj = obj
    return best_obj


def _cli() -> None:
    import argparse

    p = argparse.ArgumentParser(description="CLI utility for S3AssetCache (status, push-eval, pull-eval, pull-shards)")
    p.add_argument("action", choices=("status", "push-eval", "pull-eval", "pull-shards"))
    p.add_argument("--bucket", default=None)
    p.add_argument("--prefix", default=None)
    p.add_argument("--profile", default=None, help="Optional AWS CLI profile (e.g. img2cad-vast)")
    p.add_argument("--dir", default="/workspace/hy3d_cache", help="Local cache directory")
    p.add_argument("--tag", default="nano_banana_v2_p13", help="Eval cache tag for push-eval / pull-eval")
    args = p.parse_args()

    cache = S3AssetCache(bucket=args.bucket, prefix=args.prefix, profile_name=args.profile)
    if args.action == "status":
        done = cache.list_completed_photo_ids()
        print(f"s3://{cache.bucket}/{cache.prefix}/ -> {len(done)} completed photo items")
    elif args.action == "push-eval":
        uri = cache.sync_glbs_cache_dir(Path(args.dir), cache_tag=args.tag, direction="push")
        print(f"Pushed {args.dir} -> {uri}")
    elif args.action == "pull-eval":
        uri = cache.sync_glbs_cache_dir(Path(args.dir), cache_tag=args.tag, direction="pull")
        print(f"Pulled {uri} -> {args.dir}")
    elif args.action == "pull-shards":
        entries = cache.pull_packed_shards(Path(args.dir))
        print(f"Pulled {len(entries)} packed photo entries into {args.dir}")


if __name__ == "__main__":
    _cli()

