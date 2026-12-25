"""Hunyuan3D-2 (`tencent/Hunyuan3D-2` / `2mini`) Image-to-3D custom hero asset generator for Blender `scene_lib`.

Generates textured `.glb` 3D meshes from cropped hero objects in a target photograph, with a write-through
local SSD cache (`~/.cache/blender_rl_assets/hunyuan3d/`) so each unique crop is generated only once.

Supports three execution modes (selected automatically):
  1. Remote Hunyuan3D-2 HTTP server (`HUNYUAN3D_API_URL`, e.g. `http://127.0.0.1:8080/generate`) — recommended
     during GRPO so vLLM and Hunyuan3D-2 do not compete for VRAM.
  2. Local GPU `hy3dgen` pipeline (`tencent/Hunyuan3D-2mini` shape + optional paint texture pipeline) when
     `hy3dgen` is installed and `HUNYUAN3D_LOCAL=1`.
  3. Clean exception/None return when disabled (`HUNYUAN3D_ENABLED=0`) or unavailable, allowing
     `scene_lib.place_hunyuan_asset(...)` to fall back gracefully to the CC0 Poly Haven catalog.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
from pathlib import Path
from typing import Any, Optional
import urllib.request

from PIL import Image

DEFAULT_HUNYUAN_CACHE = Path(
    os.environ.get("BLENDER_ASSET_CACHE", Path.home() / ".cache" / "blender_rl_assets")
) / "hunyuan3d"

_LOCAL_SHAPE_PIPE: Any = None
_LOCAL_TEX_PIPE: Any = None


def crop_hero_object(
    image_path: str | Path,
    box_norm: tuple[float, float, float, float] = (0.15, 0.15, 0.85, 0.85),
    out_path: Optional[str | Path] = None,
    remove_bg: bool = True,
) -> Path:
    """Crop a normalized `(x0, y0, x1, y1)` hero object region from a target photo for Hunyuan3D-2."""
    src = Path(image_path)
    img = Image.open(src).convert("RGB")
    w, h = img.size
    x0 = int(max(0.0, min(1.0, box_norm[0])) * w)
    y0 = int(max(0.0, min(1.0, box_norm[1])) * h)
    x1 = int(max(0.0, min(1.0, box_norm[2])) * w)
    y1 = int(max(0.0, min(1.0, box_norm[3])) * h)
    if x1 <= x0 + 8 or y1 <= y0 + 8:
        crop = img
    else:
        crop = img.crop((x0, y0, x1, y1))

    if remove_bg:
        try:
            from rembg import remove  # type: ignore

            crop = remove(crop)
        except Exception:
            pass

    if out_path is None:
        key = hashlib.sha256(f"{src.resolve()}:{box_norm}:{remove_bg}".encode("utf-8")).hexdigest()[:16]
        dest = DEFAULT_HUNYUAN_CACHE / "crops" / f"crop_{key}.png"
    else:
        dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    crop.save(dest)
    return dest


def _cache_key(image_path: Path, model_id: str, textured: bool, steps: int) -> str:
    h = hashlib.sha256()
    h.update(image_path.read_bytes())
    h.update(f"|{model_id}|tex={textured}|steps={steps}".encode("utf-8"))
    return h.hexdigest()[:20]


def _generate_via_http(
    image_path: Path,
    out_glb: Path,
    api_url: str,
    textured: bool = True,
    steps: int = 30,
    timeout_s: float = 180.0,
) -> Path:
    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    payload = json.dumps(
        {
            "image": b64,
            "texture": bool(textured),
            "num_inference_steps": int(steps),
            "type": "glb",
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        api_url,
        data=payload,
        headers={"Content-Type": "application/json", "User-Agent": "img2cad-rl/1.0"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read()
    if len(raw) < 512:
        raise RuntimeError(f"Hunyuan3D-2 HTTP endpoint returned unexpectedly small payload ({len(raw)} bytes).")
    out_glb.parent.mkdir(parents=True, exist_ok=True)
    out_glb.write_bytes(raw)
    return out_glb


def _generate_via_local_hy3dgen(
    image_path: Path,
    out_glb: Path,
    model_id: str = "tencent/Hunyuan3D-2mini",
    textured: bool = True,
    steps: int = 30,
    octree_resolution: int = 256,
) -> Path:
    global _LOCAL_SHAPE_PIPE, _LOCAL_TEX_PIPE
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline  # type: ignore

    if _LOCAL_SHAPE_PIPE is None:
        _LOCAL_SHAPE_PIPE = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(model_id)

    img = Image.open(image_path).convert("RGBA")
    mesh = _LOCAL_SHAPE_PIPE(
        image=img,
        num_inference_steps=steps,
        octree_resolution=octree_resolution,
    )[0]

    if textured:
        try:
            from hy3dgen.texgen import Hunyuan3DPaintPipeline  # type: ignore

            if _LOCAL_TEX_PIPE is None:
                _LOCAL_TEX_PIPE = Hunyuan3DPaintPipeline.from_pretrained("tencent/Hunyuan3D-2")
            mesh = _LOCAL_TEX_PIPE(mesh, image=img)
        except Exception:
            # Keep untextured high-res geometry mesh if paint pipeline isn't installed
            pass

    out_glb.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(out_glb))
    return out_glb


def generate_hunyuan3d_glb(
    image_path: str | Path,
    model_id: str = "tencent/Hunyuan3D-2mini",
    textured: bool = True,
    steps: int = 30,
    cache_dir: Path = DEFAULT_HUNYUAN_CACHE,
) -> Path:
    """Generate (or fetch from SSD cache) a textured `.glb` 3D mesh from a reference image using Hunyuan3D-2."""
    if os.environ.get("HUNYUAN3D_ENABLED", "1") == "0":
        raise RuntimeError("Hunyuan3D-2 disabled via HUNYUAN3D_ENABLED=0.")

    src = Path(image_path)
    if not src.exists():
        raise FileNotFoundError(f"Hunyuan3D-2 input image not found: {src}")

    key = _cache_key(src, model_id=model_id, textured=textured, steps=steps)
    out_glb = cache_dir / "meshes" / f"hy3d_{key}.glb"
    if out_glb.exists() and out_glb.stat().st_size > 1024:
        return out_glb

    api_url = os.environ.get("HUNYUAN3D_API_URL", "").strip()
    if api_url:
        return _generate_via_http(src, out_glb, api_url=api_url, textured=textured, steps=steps)

    return _generate_via_local_hy3dgen(src, out_glb, model_id=model_id, textured=textured, steps=steps)
