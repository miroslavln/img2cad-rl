"""Mode B On-Demand Hunyuan3D-2 Hero Asset Generator with write-through SSD cache.

Generates arbitrary bespoke textured `.glb` 3D assets from a text prompt or cropped reference image
for `scene_lib.generate_asset(...)`, with 3 clean backends:
  1. Remote/sidecar Hunyuan3D-2 HTTP API (`HUNYUAN3D_API_URL`, e.g. `http://127.0.0.1:8080/generate`) —
     keeps Hunyuan3D-2 VRAM isolated from the VLM/vLLM process.
  2. Local `hy3dgen` Python package (`tencent/Hunyuan3D-2mini` or `tencent/Hunyuan3D-2` + optional PBR Paint).
  3. Graceful fallback (`None`) when offline or `HUNYUAN3D_ENABLED=0` (e.g. fast inner-loop GRPO),
     allowing `scene_lib.generate_asset(...)` to fall back seamlessly to Poly Haven CC0 models.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Optional
import urllib.request

DEFAULT_HY3D_CACHE = Path(
    os.environ.get("BLENDER_ASSET_CACHE", Path.home() / ".cache" / "blender_rl_assets")
) / "hunyuan3d"

_LOCAL_SHAPES_PIPE: Any = None
_LOCAL_PAINT_PIPE: Any = None


def _cache_key(prompt: str, image_path: Optional[str | Path] = None) -> str:
    h = hashlib.sha256()
    h.update(prompt.strip().lower().encode("utf-8"))
    if image_path and Path(image_path).exists():
        h.update(Path(image_path).read_bytes()[:65536])
    return h.hexdigest()[:16]


def _generate_via_http(
    prompt: str,
    out_glb: Path,
    api_url: str,
    image_path: Optional[str | Path] = None,
    timeout_s: float = 120.0,
) -> Path:
    payload: dict[str, Any] = {"prompt": prompt, "texture": True}
    if image_path and Path(image_path).exists():
        payload["image"] = base64.b64encode(Path(image_path).read_bytes()).decode("ascii")
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        api_url,
        data=body,
        headers={"Content-Type": "application/json", "User-Agent": "img2cad-rl/1.0"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = resp.read()
    if len(data) < 256:
        raise RuntimeError(f"Hunyuan3D-2 HTTP API returned empty/invalid GLB ({len(data)} bytes).")
    out_glb.parent.mkdir(parents=True, exist_ok=True)
    out_glb.write_bytes(data)
    return out_glb


def _generate_via_local_hy3dgen(
    prompt: str,
    out_glb: Path,
    image_path: Optional[str | Path] = None,
    model_id: str = "tencent/Hunyuan3D-2mini",
    paint_textures: bool = True,
) -> Path:
    global _LOCAL_SHAPES_PIPE, _LOCAL_PAINT_PIPE
    from PIL import Image
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

    if _LOCAL_SHAPES_PIPE is None:
        _LOCAL_SHAPES_PIPE = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(model_id)

    if image_path and Path(image_path).exists():
        cond_img = Image.open(image_path).convert("RGBA")
        mesh = _LOCAL_SHAPES_PIPE(image=cond_img)[0]
    else:
        # Text-to-3D via Hunyuan3D-2 (or prompt-conditioned pipeline if supported)
        mesh = _LOCAL_SHAPES_PIPE(prompt=prompt)[0]

    if paint_textures and image_path and Path(image_path).exists():
        try:
            from hy3dgen.texgen import Hunyuan3DPaintPipeline

            if _LOCAL_PAINT_PIPE is None:
                _LOCAL_PAINT_PIPE = Hunyuan3DPaintPipeline.from_pretrained("tencent/Hunyuan3D-2")
            mesh = _LOCAL_PAINT_PIPE(mesh, image=Image.open(image_path).convert("RGB"))
        except Exception:
            pass

    out_glb.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(out_glb))
    return out_glb


def generate_or_fetch_glb(
    prompt: str,
    image_path: Optional[str | Path] = None,
    cache_dir: Path = DEFAULT_HY3D_CACHE,
    model_id: Optional[str] = None,
) -> Optional[Path]:
    """Return a cached or newly generated Hunyuan3D-2 `.glb` path, or `None` if disabled/unavailable."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_glb = cache_dir / f"{_cache_key(prompt, image_path)}.glb"
    if out_glb.exists() and out_glb.stat().st_size > 256:
        return out_glb

    # Allow fast inner-loop GRPO rollouts to disable live generation (`HUNYUAN3D_ENABLED=0`)
    if os.environ.get("HUNYUAN3D_ENABLED", "1") == "0" or os.environ.get("BLENDER_OFFLINE", "0") == "1":
        return None

    # 1. Preferred: Isolated HTTP sidecar (`HUNYUAN3D_API_URL=http://127.0.0.1:8080/generate`)
    api_url = os.environ.get("HUNYUAN3D_API_URL", "").strip()
    if api_url:
        try:
            return _generate_via_http(prompt=prompt, out_glb=out_glb, api_url=api_url, image_path=image_path)
        except Exception:
            return None

    # 2. Local `hy3dgen` Python package if installed
    try:
        return _generate_via_local_hy3dgen(
            prompt=prompt,
            out_glb=out_glb,
            image_path=image_path,
            model_id=model_id or os.environ.get("HUNYUAN3D_MODEL", "tencent/Hunyuan3D-2mini"),
        )
    except Exception:
        return None
