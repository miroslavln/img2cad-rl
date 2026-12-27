"""Anti-reward-hacking staged Blender environment reward evaluator (Physics + Completeness + Camera/Exposure + Visual).

Combines four orthogonal gates in [0, 1] so single-cube hacks, floating/colliding furniture, occluded cameras,
and unlit/blown-out renders are all strictly penalized:
  - 0.30 * R_physics       (script compiles + renders, gravity floor/stack support, zero BVH mesh penetrations)
  - 0.20 * R_completeness  (target object count, PBR material diversity, and required semantic categories)
  - 0.20 * R_camera_light  (camera frustum framing, raycast line-of-sight unoccluded ratio, pixel exposure/contrast)
  - 0.30 * R_visual        (perceptual SSIM + Sobel edge + color similarity against target image, and/or CLIP/rubric match)
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import os
from pathlib import Path
import re
import threading
from typing import Any, Optional, Sequence

import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter

from .headless_blender import BlenderSceneResult, execute_headless_blender

_CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*(.*?)```", re.DOTALL)
_UNCLOSED_BLOCK_RE = re.compile(r"```(?:python)?\s*(.*)\Z", re.DOTALL)


def _extract_python_code(text: str) -> str:
    matches = _CODE_BLOCK_RE.findall(text)
    if matches:
        return matches[-1].strip()
    unclosed = _UNCLOSED_BLOCK_RE.search(text)
    if unclosed:
        return unclosed.group(1).strip()
    return text.strip()


@dataclass
class BlenderSceneSpec:
    """Target specification for evaluating a generated Blender environment."""

    prompt: str = ""
    min_objects: int = 4
    min_materials: int = 3
    required_keywords: tuple[str, ...] = ()
    target_image: Optional[Image.Image] = None
    target_depth_image: Optional[Image.Image] = None


@dataclass
class BlenderRewardBreakdown:
    total: float
    r_physics: float
    r_completeness: float
    r_camera_light: float
    r_visual: float
    r_quality: float
    r_lpips: float
    r_exposure: float
    r_ssim: float
    r_edge: float
    r_depth: float
    mesh_count: int
    material_count: int
    floating_ratio: float
    collision_pairs: int
    camera_visible_ratio: float
    camera_unoccluded_ratio: float
    mean_luminance: float
    contrast_std: float

    def to_dict(self) -> dict[str, float | int]:
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in asdict(self).items()}


_CLIP_CACHE: dict[str, tuple[Any, Any, str]] = {}
_CLIP_LOCK = threading.Lock()
_SIGLIP_CACHE: dict[str, tuple[Any, Any, str]] = {}
_SIGLIP_LOCK = threading.Lock()
_DINO_CACHE: dict[str, tuple[Any, Any, str]] = {}
_DINO_LOCK = threading.Lock()
_DEPTH_CACHE: dict[str, tuple[Any, Any, str]] = {}
_DEPTH_IMG_CACHE: dict[str, Image.Image] = {}
_DEPTH_LOCK = threading.Lock()
_LPIPS_CACHE: dict[str, tuple[Any, str]] = {}
_LPIPS_LOCK = threading.Lock()


def compute_exposure_score(img: Image.Image) -> tuple[float, float, float]:
    """Score rendered image exposure/contrast in [0, 1]; rejects pitch-black or white-clipped renders."""
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    lum = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
    mean_lum = float(np.mean(lum))
    std_lum = float(np.std(lum))
    dark_frac = float(np.mean(lum < 0.025))
    clipped_frac = float(np.mean(lum > 0.985))

    # Hard decay when pitch-black (mean_lum < 0.04) or completely blown out (mean_lum > 0.94)
    if mean_lum < 0.03:
        r_brightness = mean_lum / 0.03 * 0.15
    elif mean_lum > 0.95:
        r_brightness = max(0.0, (1.0 - mean_lum) / 0.05) * 0.25
    else:
        # Ideal studio/environment mean luminance sits broadly in [0.14, 0.75]
        if 0.14 <= mean_lum <= 0.75:
            r_brightness = 1.0
        elif mean_lum < 0.14:
            r_brightness = 0.25 + 0.75 * ((mean_lum - 0.03) / 0.11)
        else:
            r_brightness = 0.25 + 0.75 * ((0.95 - mean_lum) / 0.20)

    # Dynamic range / non-flat frame check (solid flat color has std_lum == 0)
    r_contrast = float(np.clip(std_lum / 0.09, 0.0, 1.0))
    clip_penalty = max(0.0, 1.0 - 0.7 * max(0.0, dark_frac - 0.75) - 0.9 * max(0.0, clipped_frac - 0.65))
    score = float(np.clip((0.55 * r_brightness + 0.45 * r_contrast) * clip_penalty, 0.0, 1.0))
    return score, mean_lum, std_lum


def compute_image_similarity(render_img: Image.Image, target_img: Image.Image, size: int = 256) -> tuple[float, float, float]:
    """Compute foreground-weighted perceptual image alignment (SSIM + Sobel silhouette + foreground RGB color)."""
    a = np.asarray(render_img.convert("RGB").resize((size, size), Image.Resampling.BILINEAR), dtype=np.float64) / 255.0
    b = np.asarray(target_img.convert("RGB").resize((size, size), Image.Resampling.BILINEAR), dtype=np.float64) / 255.0

    # Build a target foreground weight mask so matching flat gray floor/sky alone cannot inflate visual score
    bg_rgb = np.median(b.reshape(-1, 3), axis=0)
    fg_dist = np.linalg.norm(b - bg_rgb, axis=-1)
    lum_b = 0.2126 * b[..., 0] + 0.7152 * b[..., 1] + 0.0722 * b[..., 2]
    gb = np.hypot(np.gradient(lum_b, axis=0), np.gradient(lum_b, axis=1))
    fg_mask = (fg_dist > 0.08) | (gb > 0.025)
    weights = np.where(fg_mask, 5.0, 1.0)
    weights = weights / np.mean(weights)

    # 1. Foreground-weighted luminance + chroma SSIM
    c1, c2 = 0.01**2, 0.03**2
    ssim_channels = []
    for ch in range(3):
        x, y = a[..., ch], b[..., ch]
        mu_x = uniform_filter(x, size=11)
        mu_y = uniform_filter(y, size=11)
        sig_x2 = np.maximum(uniform_filter(x * x, size=11) - mu_x * mu_x, 0.0)
        sig_y2 = np.maximum(uniform_filter(y * y, size=11) - mu_y * mu_y, 0.0)
        sig_xy = uniform_filter(x * y, size=11) - mu_x * mu_y
        num = (2.0 * mu_x * mu_y + c1) * (2.0 * sig_xy + c2)
        den = (mu_x * mu_x + mu_y * mu_y + c1) * (sig_x2 + sig_y2 + c2)
        ssim_map = num / den
        ssim_channels.append(float(np.mean(ssim_map * weights)))
    mean_ssim = float(np.mean(ssim_channels))
    r_ssim = float(np.clip(0.5 * (mean_ssim + 1.0) if mean_ssim < 0 else mean_ssim, 0.0, 1.0))

    # 2. Gradient / silhouette edge map cosine similarity (captures 3D layout & geometry silhouettes)
    lum_a = 0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]
    ga = np.hypot(np.gradient(lum_a, axis=0), np.gradient(lum_a, axis=1))
    # Downsample edge energy to 32x32 spatial grid for slight camera/jitter tolerance
    ga_grid = ga.reshape(32, size // 32, 32, size // 32).mean(axis=(1, 3)).ravel()
    gb_grid = gb.reshape(32, size // 32, 32, size // 32).mean(axis=(1, 3)).ravel()
    denom = float(np.linalg.norm(ga_grid) * np.linalg.norm(gb_grid))
    r_edge = float(np.clip(np.dot(ga_grid, gb_grid) / denom, 0.0, 1.0)) if denom > 1e-8 else 0.0

    # 3. Foreground-weighted spatial RGB color similarity
    pixel_err = np.mean(np.abs(a - b), axis=-1)
    fg_color_err = float(np.mean(pixel_err * weights))
    r_color = float(np.exp(-7.0 * fg_color_err))

    # Sharpen SSIM (`ssim^3.0`) so matching empty background alone yields low credit
    r_ssim_sharp = float(r_ssim**3.0)
    total_vis = float(np.clip(0.35 * r_ssim_sharp + 0.40 * r_edge + 0.25 * r_color, 0.0, 1.0))
    return total_vis, r_ssim, r_edge


def compute_depth_similarity(render_depth: Image.Image, target_depth: Image.Image, size: int = 256) -> float:
    """Scale-and-shift invariant relative depth consistency in [0, 1] (CodingDINO-style 3D layout alignment)."""
    a = np.asarray(render_depth.convert("L").resize((size, size), Image.Resampling.BILINEAR), dtype=np.float64) / 255.0
    b = np.asarray(target_depth.convert("L").resize((size, size), Image.Resampling.BILINEAR), dtype=np.float64) / 255.0

    # Focus on valid foreground geometry (far background sky normalizes near 1.0)
    mask = (b < 0.985) | (a < 0.985)
    if int(np.sum(mask)) < 64:
        mask = np.ones_like(b, dtype=bool)
    va = a[mask]
    vb = b[mask]

    std_a = float(np.std(va))
    std_b = float(np.std(vb))
    if std_a < 1e-6 or std_b < 1e-6:
        return 0.0

    # Scale- and shift-invariant standardized depth maps (sharpened so floor-only similarity doesn't inflate score)
    za = (va - float(np.mean(va))) / std_a
    zb = (vb - float(np.mean(vb))) / std_b
    corr = float(np.clip(np.mean(za * zb), -1.0, 1.0))
    r_corr = float(max(0.0, corr) ** 1.5)
    r_l1 = float(np.exp(-2.0 * float(np.mean(np.abs(za - zb)))))
    return float(np.clip(0.55 * r_corr + 0.45 * r_l1, 0.0, 1.0))


def _get_clip_model(clip_model_id: str = "openai/clip-vit-base-patch32") -> tuple[Any, Any, str]:
    import torch
    from transformers import CLIPModel, CLIPProcessor

    clip_model_id = os.environ.get("BLENDER_CLIP_MODEL", clip_model_id)
    with _CLIP_LOCK:
        if clip_model_id not in _CLIP_CACHE:
            proc = CLIPProcessor.from_pretrained(clip_model_id)
            mdl = CLIPModel.from_pretrained(clip_model_id)
            device = "cuda" if torch.cuda.is_available() else "cpu"
            mdl = mdl.to(device)
            mdl.eval()
            _CLIP_CACHE[clip_model_id] = (proc, mdl, device)
        return _CLIP_CACHE[clip_model_id]


def compute_clip_image_similarity(
    render_img: Image.Image,
    target_img: Image.Image,
    clip_model_id: str = "openai/clip-vit-base-patch32",
) -> Optional[float]:
    """Compute CLIP image-to-image perceptual cosine similarity between rendered and target PNG in [0, 1]."""
    try:
        import torch

        proc, mdl, device = _get_clip_model(clip_model_id)
        inputs = proc(
            images=[render_img.convert("RGB"), target_img.convert("RGB")],
            return_tensors="pt",
        )
        pixel_values = inputs["pixel_values"].to(device)
        with _CLIP_LOCK, torch.inference_mode():
            feats = mdl.get_image_features(pixel_values=pixel_values)
            if not isinstance(feats, torch.Tensor):
                feats = getattr(feats, "pooler_output", feats[0])
            feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            cos = float((feats[0] * feats[1]).sum().item())
        # Map typical same-domain CLIP img2img cosine [0.55, 1.0] -> sharpened [0, 1]
        norm = float(np.clip((cos - 0.55) / 0.45, 0.0, 1.0))
        return float(norm**1.5)
    except Exception:
        return None


def _get_siglip_model(siglip_model_id: str = "google/siglip-so400m-patch14-384") -> tuple[Any, Any, str]:
    import torch
    from transformers import AutoModel, AutoProcessor

    with _SIGLIP_LOCK:
        if siglip_model_id not in _SIGLIP_CACHE:
            proc = AutoProcessor.from_pretrained(siglip_model_id)
            mdl = AutoModel.from_pretrained(siglip_model_id)
            device = "cuda" if torch.cuda.is_available() else "cpu"
            if device == "cuda":
                mdl = mdl.to(device=device, dtype=torch.float16)
            else:
                mdl = mdl.to(device)
            mdl.eval()
            _SIGLIP_CACHE[siglip_model_id] = (proc, mdl, device)
        return _SIGLIP_CACHE[siglip_model_id]


def compute_siglip_image_similarity(
    render_img: Image.Image,
    target_img: Image.Image,
    siglip_model_id: Optional[str] = None,
) -> Optional[float]:
    """Compute SigLIP-SO400M (384px) image-to-image cosine similarity in [0, 1]."""
    try:
        import torch

        mid = siglip_model_id or os.environ.get("BLENDER_SIGLIP_MODEL", "google/siglip-so400m-patch14-384")
        proc, mdl, device = _get_siglip_model(mid)
        inputs = proc(
            images=[render_img.convert("RGB"), target_img.convert("RGB")],
            return_tensors="pt",
        )
        pv = inputs["pixel_values"].to(device=device, dtype=next(mdl.parameters()).dtype)
        with _SIGLIP_LOCK, torch.inference_mode():
            feats = mdl.get_image_features(pixel_values=pv)
            if not isinstance(feats, torch.Tensor):
                feats = getattr(feats, "pooler_output", feats[0])
            feats = feats.float()
            feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            cos = float((feats[0] * feats[1]).sum().item())
        norm = float(np.clip((cos - 0.45) / 0.50, 0.0, 1.0))
        return float(norm**1.4)
    except Exception:
        return None


_ARCH_CHECKLIST_TERMS: tuple[tuple[str, str], ...] = (
    ("window", "a room with a bright sunlit window"),
    ("curtain", "sheer curtains or drapes framing a window"),
    ("drape", "sheer curtains or drapes framing a window"),
    ("rug", "a woven area rug on the floor"),
    ("sofa", "a modern upholstered sofa"),
    ("bed", "a wooden platform bed with white bedding"),
    ("table", "a dining or coffee table"),
    ("desk", "a wooden office desk"),
    ("chair", "chairs placed neatly around furniture"),
    ("barstool", "barstools lined up at a kitchen island"),
    ("island", "a marble kitchen island"),
    ("lamp", "a glowing floor, desk, or pendant lamp"),
    ("pendant", "hanging pendant lamps from the ceiling"),
    ("shelf", "a wooden bookshelf against the wall"),
    ("plant", "potted green indoor plants"),
    ("bonsai", "a potted bonsai tree"),
    ("arch", "a classical stone architectural arch or colonnade"),
    ("colonnade", "repeating sandstone colonnade arches"),
    ("brick", "an exposed red brick wall"),
    ("art", "a framed artwork hanging on the wall"),
    ("lantern", "a stone garden lantern"),
    ("bench", "a garden bench"),
)


def compute_siglip_checklist_score(
    render_img: Image.Image,
    target_img: Image.Image,
    prompt: str,
    siglip_model_id: Optional[str] = None,
) -> Optional[float]:
    """Architectural feature-presence checklist via SigLIP: penalizes missing windows, drapes, rugs, or hero furniture."""
    if not prompt or not prompt.strip():
        return None
    pl = prompt.lower()
    checks: list[str] = []
    seen: set[str] = set()
    for kw, desc in _ARCH_CHECKLIST_TERMS:
        if kw in pl and desc not in seen:
            seen.add(desc)
            checks.append(desc)
    if not checks:
        return None
    checks = checks[:8]
    try:
        import torch

        mid = siglip_model_id or os.environ.get("BLENDER_SIGLIP_MODEL", "google/siglip-so400m-patch14-384")
        proc, mdl, device = _get_siglip_model(mid)
        inputs = proc(
            text=checks,
            images=[render_img.convert("RGB"), target_img.convert("RGB")],
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        dtype = next(mdl.parameters()).dtype
        inputs = {
            k: (v.to(device=device, dtype=dtype) if k == "pixel_values" else v.to(device))
            for k, v in inputs.items()
        }
        with _SIGLIP_LOCK, torch.inference_mode():
            logits = mdl(**inputs).logits_per_image.float()
            probs = torch.sigmoid(logits)  # [2, num_checks]
            p_ren = probs[0].cpu().numpy()
            p_tgt = probs[1].cpu().numpy()
        # Score how well the render matches each feature that is genuinely present in the target photo
        ratios = [float(np.clip(pr / max(pt, 0.15), 0.0, 1.0)) for pr, pt in zip(p_ren, p_tgt)]
        return float(np.mean(ratios))
    except Exception:
        return None


def compute_depth_anything_map(
    img: Image.Image,
    model_id: Optional[str] = None,
) -> Optional[Image.Image]:
    """Estimate a relative depth map for any RGB target photo via Depth Anything V2 (cached per image)."""
    try:
        import hashlib
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        rgb = img.convert("RGB")
        key = hashlib.md5(rgb.resize((64, 64)).tobytes()).hexdigest()
        with _DEPTH_LOCK:
            if key in _DEPTH_IMG_CACHE:
                return _DEPTH_IMG_CACHE[key]

        mid = model_id or os.environ.get("BLENDER_DEPTH_MODEL", "depth-anything/Depth-Anything-V2-Small-hf")
        with _DEPTH_LOCK:
            if mid not in _DEPTH_CACHE:
                proc = AutoImageProcessor.from_pretrained(mid)
                mdl = AutoModelForDepthEstimation.from_pretrained(mid)
                device = "cuda" if torch.cuda.is_available() else "cpu"
                if device == "cuda":
                    mdl = mdl.to(device=device, dtype=torch.float16)
                else:
                    mdl = mdl.to(device)
                mdl.eval()
                _DEPTH_CACHE[mid] = (proc, mdl, device)
            proc, mdl, device = _DEPTH_CACHE[mid]

        inputs = proc(images=rgb, return_tensors="pt")
        pv = inputs["pixel_values"].to(device=device, dtype=next(mdl.parameters()).dtype)
        with _DEPTH_LOCK, torch.inference_mode():
            pred = mdl(pixel_values=pv).predicted_depth  # [1, H, W] (disparity: closer = higher)
            arr = pred[0].float().cpu().numpy()
        lo, hi = float(np.min(arr)), float(np.max(arr))
        norm = (arr - lo) / max(hi - lo, 1e-6)
        # Invert disparity -> Blender Z-depth convention (farther = brighter)
        depth_u8 = np.clip((1.0 - norm) * 255.0, 0, 255).astype(np.uint8)
        depth_im = Image.fromarray(depth_u8, mode="L").resize((256, 256), Image.Resampling.BILINEAR)
        with _DEPTH_LOCK:
            if len(_DEPTH_IMG_CACHE) > 256:
                _DEPTH_IMG_CACHE.clear()
            _DEPTH_IMG_CACHE[key] = depth_im
        return depth_im
    except Exception:
        return None


def _get_dinov2_model(dino_model_id: str = "facebook/dinov2-large") -> tuple[Any, Any, str]:
    import torch
    from transformers import AutoImageProcessor, AutoModel

    with _DINO_LOCK:
        if dino_model_id not in _DINO_CACHE:
            try:
                proc = AutoImageProcessor.from_pretrained(dino_model_id)
                mdl = AutoModel.from_pretrained(dino_model_id)
            except Exception:
                fallback_id = "facebook/dinov2-base"
                proc = AutoImageProcessor.from_pretrained(fallback_id)
                mdl = AutoModel.from_pretrained(fallback_id)
            device = "cuda" if torch.cuda.is_available() else "cpu"
            if device == "cuda":
                mdl = mdl.to(device=device, dtype=torch.float16)
            else:
                mdl = mdl.to(device)
            mdl.eval()
            _DINO_CACHE[dino_model_id] = (proc, mdl, device)
        return _DINO_CACHE[dino_model_id]


def compute_dinov2_similarity(
    render_img: Image.Image,
    target_img: Image.Image,
    dino_model_id: Optional[str] = None,
) -> Optional[float]:
    """Compute DINOv2 global CLS + spatial patch-grid cosine similarity between render and target in [0, 1]."""
    try:
        import torch

        mid = dino_model_id or os.environ.get("BLENDER_DINO_MODEL", "facebook/dinov2-large")
        proc, mdl, device = _get_dinov2_model(mid)
        inputs = proc(
            images=[render_img.convert("RGB"), target_img.convert("RGB")],
            return_tensors="pt",
        )
        pv = inputs["pixel_values"].to(device=device, dtype=next(mdl.parameters()).dtype)
        with _DINO_LOCK, torch.inference_mode():
            out = mdl(pixel_values=pv)
            tokens = out.last_hidden_state.float()  # [2, 1 + N_patches, D]
            tokens = tokens / tokens.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            cls_cos = float((tokens[0, 0] * tokens[1, 0]).sum().item())
            patch_cos = float((tokens[0, 1:] * tokens[1, 1:]).sum(dim=-1).mean().item())
        raw = 0.45 * cls_cos + 0.55 * patch_cos
        # Map typical cross-render DINOv2 similarity [0.30, 0.92] -> sharpened [0, 1]
        norm = float(np.clip((raw - 0.30) / 0.62, 0.0, 1.0))
        return float(norm**1.3)
    except Exception:
        return None


def compute_lpips_similarity(
    render_img: Image.Image,
    target_img: Image.Image,
    size: int = 256,
) -> Optional[float]:
    """Compute perceptual LPIPS similarity in [0, 1] (`1 - lpips_dist`) using `lpips` if installed."""
    try:
        import lpips  # type: ignore
        import torch

        with _LPIPS_LOCK:
            if "alex" not in _LPIPS_CACHE:
                device = "cuda" if torch.cuda.is_available() else "cpu"
                net = lpips.LPIPS(net="alex").to(device)
                net.eval()
                _LPIPS_CACHE["alex"] = (net, device)
            net, device = _LPIPS_CACHE["alex"]

        a = np.asarray(render_img.convert("RGB").resize((size, size), Image.Resampling.BILINEAR), dtype=np.float32) / 127.5 - 1.0
        b = np.asarray(target_img.convert("RGB").resize((size, size), Image.Resampling.BILINEAR), dtype=np.float32) / 127.5 - 1.0
        ta = torch.from_numpy(a).permute(2, 0, 1).unsqueeze(0).to(device)
        tb = torch.from_numpy(b).permute(2, 0, 1).unsqueeze(0).to(device)
        with _LPIPS_LOCK, torch.inference_mode():
            dist = float(net(ta, tb).item())
        return float(np.clip(1.0 - dist, 0.0, 1.0))
    except Exception:
        return None


_CLIP_IQA_PAIRS: tuple[tuple[str, str], ...] = (
    ("a photorealistic architectural photograph", "a crude low-poly 3D render"),
    ("realistic natural lighting, soft shadows, and PBR materials", "flat plastic CGI shading"),
    ("a clean, sharp, high-quality professional interior photo", "a blurry noisy amateur render"),
)


def compute_clip_iqa_quality(
    render_img: Image.Image,
    target_img: Optional[Image.Image] = None,
    clip_model_id: str = "openai/clip-vit-base-patch32",
) -> Optional[float]:
    """No-reference CLIP-IQA photorealism scorer in [0, 1], normalized against target quality when provided."""
    try:
        import torch

        proc, mdl, device = _get_clip_model(clip_model_id)
        prompts = [p for pair in _CLIP_IQA_PAIRS for p in pair]
        imgs = [render_img.convert("RGB")]
        if target_img is not None:
            imgs.append(target_img.convert("RGB"))

        inputs = proc(text=prompts, images=imgs, return_tensors="pt", padding=True, truncation=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with _CLIP_LOCK, torch.inference_mode():
            logits = mdl(**inputs).logits_per_image.float()
            probs = []
            for i in range(len(_CLIP_IQA_PAIRS)):
                pair_logits = logits[:, 2 * i : 2 * i + 2]
                pair_prob = torch.softmax(pair_logits, dim=-1)[:, 0]
                probs.append(pair_prob)
            qual = torch.stack(probs, dim=-1).mean(dim=-1)
            q_render = float(qual[0].item())
            if target_img is not None and qual.shape[0] >= 2:
                q_target = max(float(qual[1].item()), 0.35)
                return float(np.clip(q_render / q_target, 0.0, 1.0))
            return float(np.clip(q_render, 0.0, 1.0))
    except Exception:
        return None


def compute_optional_clip_score(
    render_img: Image.Image,
    prompt: str,
    clip_model_id: str = "openai/clip-vit-base-patch32",
) -> Optional[float]:
    """Compute CLIP image-text cosine similarity mapped to [0, 1] when `use_clip=True`."""
    if not prompt.strip():
        return None
    import torch

    proc, mdl, device = _get_clip_model(clip_model_id)
    inputs = proc(text=[prompt], images=[render_img.convert("RGB")], return_tensors="pt", padding=True, truncation=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.inference_mode():
        out = mdl(**inputs)
        cos = float(out.logits_per_image[0, 0].item() / 100.0)
    # Typical CLIP image-text cosine spans [0.16, 0.34] -> normalize linearly into [0, 1]
    return float(np.clip((cos - 0.16) / 0.18, 0.0, 1.0))


def evaluate_blender_scene_result(
    scene_res: BlenderSceneResult,
    spec: Optional[BlenderSceneSpec] = None,
    render_image: Optional[Image.Image] = None,
    use_clip: bool = False,
    use_image_embed: bool = True,
    use_dinov2: bool = True,
    use_quality: bool = True,
) -> BlenderRewardBreakdown:
    """Compute anti-reward-hacking total reward in [0, 1] from a `BlenderSceneResult` + rendered image."""
    spec = spec or BlenderSceneSpec()

    if not scene_res.ok or scene_res.mesh_count == 0:
        return BlenderRewardBreakdown(
            total=0.0,
            r_physics=0.0,
            r_completeness=0.0,
            r_camera_light=0.0,
            r_visual=0.0,
            r_quality=0.0,
            r_lpips=0.0,
            r_exposure=0.0,
            r_ssim=0.0,
            r_edge=0.0,
            r_depth=0.0,
            mesh_count=0,
            material_count=0,
            floating_ratio=1.0,
            collision_pairs=0,
            camera_visible_ratio=0.0,
            camera_unoccluded_ratio=0.0,
            mean_luminance=0.0,
            contrast_std=0.0,
        )

    img = render_image
    if img is None and scene_res.render_path and Path(scene_res.render_path).exists():
        img = Image.open(scene_res.render_path).convert("RGB")

    # Gate 1: 3D Physics (0.30) — compile/render + gravity support + BVH zero-collision
    r_physics = float(np.clip(scene_res.physics_reward, 0.0, 1.0))

    # Gate 2: Completeness & Anti-Single-Cube Gate (0.20)
    obj_ratio = min(1.0, scene_res.mesh_count / max(1, spec.min_objects))
    mat_ratio = min(1.0, scene_res.material_count / max(1, spec.min_materials))
    if spec.required_keywords:
        corpus = " ".join(scene_res.object_names + scene_res.material_names).lower()
        matched = sum(1 for kw in spec.required_keywords if kw.lower() in corpus)
        kw_ratio = matched / len(spec.required_keywords)
        r_completeness = 0.45 * obj_ratio + 0.25 * mat_ratio + 0.30 * kw_ratio
    else:
        r_completeness = 0.60 * obj_ratio + 0.40 * mat_ratio

    # Gate 3: Camera Framing, Line-of-Sight & Lighting Exposure (0.20)
    r_exposure, mean_lum, std_lum = compute_exposure_score(img) if img is not None else (0.0, 0.0, 0.0)
    r_cam_framing = 0.35 * scene_res.camera_visible_ratio + 0.65 * scene_res.camera_unoccluded_ratio
    r_camera_light = 0.55 * r_cam_framing + 0.45 * r_exposure

    # Gate 4: Visual / Perceptual, Image-to-Image & Relative Depth Alignment (0.37) + Photorealism Quality (0.08)
    r_ssim = 0.0
    r_edge = 0.0
    r_depth = 0.0
    r_lpips = 0.0
    r_quality = r_exposure
    visual_terms: list[float] = []
    if img is not None and spec.target_image is not None:
        r_img_sim, r_ssim, r_edge = compute_image_similarity(img, spec.target_image)
        visual_terms.append(r_img_sim)
        if use_image_embed and os.environ.get("BLENDER_NO_CLIP_EMBED", "0") != "1":
            siglip_sim = None
            if os.environ.get("BLENDER_NO_SIGLIP", "0") != "1":
                siglip_sim = compute_siglip_image_similarity(img, spec.target_image)
            if siglip_sim is not None:
                visual_terms.append(siglip_sim)
            else:
                clip_img_sim = compute_clip_image_similarity(img, spec.target_image)
                if clip_img_sim is not None:
                    visual_terms.append(clip_img_sim)
            if spec.prompt and os.environ.get("BLENDER_NO_SIGLIP", "0") != "1":
                chk_s = compute_siglip_checklist_score(img, spec.target_image, spec.prompt)
                if chk_s is not None:
                    visual_terms.append(chk_s)
        if use_dinov2 and os.environ.get("BLENDER_NO_DINOV2", "0") != "1" and os.environ.get("BLENDER_NO_CLIP_EMBED", "0") != "1":
            dino_sim = compute_dinov2_similarity(img, spec.target_image)
            if dino_sim is not None:
                visual_terms.append(dino_sim)
        if use_quality and os.environ.get("BLENDER_NO_CLIP_EMBED", "0") != "1":
            lp = compute_lpips_similarity(img, spec.target_image)
            if lp is not None:
                r_lpips = lp
                visual_terms.append(lp)
            q_iqa = compute_clip_iqa_quality(img, spec.target_image)
            if q_iqa is not None:
                r_quality = q_iqa
    if scene_res.depth_render_path and Path(scene_res.depth_render_path).exists():
        tgt_depth = spec.target_depth_image
        if (
            tgt_depth is None
            and spec.target_image is not None
            and os.environ.get("BLENDER_NO_DEPTH_ANYTHING", "0") != "1"
            and os.environ.get("BLENDER_NO_CLIP_EMBED", "0") != "1"
        ):
            tgt_depth = compute_depth_anything_map(spec.target_image)
        if tgt_depth is not None:
            render_depth_img = Image.open(scene_res.depth_render_path).convert("L")
            r_depth = compute_depth_similarity(render_depth_img, tgt_depth)
            visual_terms.append(r_depth)
    if use_clip and img is not None and spec.prompt:
        clip_s = compute_optional_clip_score(img, spec.prompt)
        if clip_s is not None:
            visual_terms.append(clip_s)

    if visual_terms:
        r_visual = float(np.mean(visual_terms))
    else:
        # Prompt-only offline fallback: combine completeness, unoccluded framing, and exposure richness
        r_visual = float(np.clip(0.45 * r_completeness + 0.30 * scene_res.camera_unoccluded_ratio + 0.25 * r_exposure, 0.0, 1.0))

    # Multiplicative anti-reward-hacking guards:
    #   - Physics guard: dumping colliding/floating meshes cannot farm completeness points over a clean partial blockout
    #   - Exposure guard: pitch-black / blown-out renders cannot bank 3D geometry credit
    #   - Occlusion guard: wall-blocked or off-frustum cameras cannot bank hidden geometry credit
    #   - Completeness guard: single-cube minimal hacks cannot bank high physics/background-sky credit
    #   - Visual guard: shrinking objects or zooming camera out to cheat physics cannot beat a visually faithful render
    physics_guard = 0.30 + 0.70 * float(r_physics**1.6)
    exposure_guard = 0.25 + 0.75 * min(1.0, r_exposure / 0.35)
    occlusion_guard = 0.35 + 0.65 * min(1.0, (0.3 * scene_res.camera_visible_ratio + 0.7 * scene_res.camera_unoccluded_ratio) / 0.50)
    completeness_guard = 0.55 + 0.45 * float(np.clip(r_completeness, 0.0, 1.0))
    visual_guard = 0.20 + 0.80 * float(np.clip(r_visual, 0.0, 1.0) ** 1.3)

    raw_total = (
        0.23 * r_physics
        + 0.14 * r_completeness
        + 0.18 * r_camera_light
        + 0.37 * r_visual
        + 0.08 * r_quality
    )
    total = float(
        np.clip(
            raw_total * physics_guard * exposure_guard * occlusion_guard * completeness_guard * visual_guard,
            0.0,
            1.0,
        )
    )

    # Hard lighting gate: prevent GRPO from reward-hacking by omitting/commenting out lighting & rendering pitch black
    if scene_res.light_count == 0 and not scene_res.has_world_lighting:
        total = min(total, 0.02)

    return BlenderRewardBreakdown(
        total=total,
        r_physics=r_physics,
        r_completeness=float(np.clip(r_completeness, 0.0, 1.0)),
        r_camera_light=float(np.clip(r_camera_light, 0.0, 1.0)),
        r_visual=float(np.clip(r_visual, 0.0, 1.0)),
        r_quality=float(np.clip(r_quality, 0.0, 1.0)),
        r_lpips=float(np.clip(r_lpips, 0.0, 1.0)),
        r_exposure=r_exposure,
        r_ssim=r_ssim,
        r_edge=r_edge,
        r_depth=r_depth,
        mesh_count=scene_res.mesh_count,
        material_count=scene_res.material_count,
        floating_ratio=scene_res.floating_ratio,
        collision_pairs=scene_res.collision_pairs,
        camera_visible_ratio=scene_res.camera_visible_ratio,
        camera_unoccluded_ratio=scene_res.camera_unoccluded_ratio,
        mean_luminance=mean_lum,
        contrast_std=std_lum,
    )


def trl_grpo_blender_reward_fn(
    completions: Sequence[str | list[dict[str, Any]]],
    prompts_text: Optional[Sequence[str]] = None,
    min_objects: int | Sequence[int] = 4,
    min_materials: int | Sequence[int] = 2,
    samples: int = 12,
    resolution: int = 256,
    use_clip: bool = False,
    **kwargs: Any,
) -> list[float]:
    """Drop-in `GRPOTrainer` reward function evaluating `bpy` completions in headless Blender.

    Accepts per-example Arrow dataset columns automatically forwarded by TRL `GRPOTrainer`:
      - `target_png_bytes`: list[bytes] of rendered target PNGs
      - `scene_prompt`: list[str]
      - `min_objects`: int or list[int]
      - `min_materials`: int or list[int]
      - `required_keywords`: list[list[str]]
      - `auto_light`: bool or list[bool]
    """
    import io

    target_images: Optional[Sequence[Image.Image]] = kwargs.get("target_images")
    target_png_bytes: Optional[Sequence[bytes]] = kwargs.get("target_png_bytes")
    target_depth_png_bytes: Optional[Sequence[bytes]] = kwargs.get("target_depth_png_bytes")
    scene_prompts: Optional[Sequence[str]] = kwargs.get("scene_prompt") or prompts_text
    required_keywords_list: Optional[Sequence[Sequence[str]]] = kwargs.get("required_keywords")
    auto_light_arg = kwargs.get("auto_light", False)
    prev_rewards_arg: Optional[Sequence[float]] = kwargs.get("prev_reward")
    log_metric = kwargs.get("log_metric")

    rewards: list[float] = []
    compile_flags: list[float] = []
    phys_scores: list[float] = []
    vis_scores: list[float] = []
    cam_scores: list[float] = []
    exp_scores: list[float] = []
    depth_scores: list[float] = []
    light_flags: list[float] = []

    def _eval_one(idx_comp: tuple[int, str | list[dict[str, Any]]], tmp_dir: Path) -> tuple[float, float, float, float, float, float, float, float]:
        idx, comp = idx_comp
        if isinstance(comp, list):
            last = comp[-1] if comp else {}
            content = last.get("content", "") if isinstance(last, dict) else str(last)
            text = (
                "\n".join(p.get("text", "") for p in content if isinstance(p, dict))
                if isinstance(content, list)
                else str(content)
            )
        else:
            text = str(comp)

        bpy_code = _extract_python_code(text)
        out_png = tmp_dir / f"rollout_{idx}.png"
        need_depth = bool(target_depth_png_bytes) or (
            bool(target_png_bytes)
            and os.environ.get("BLENDER_NO_DEPTH_ANYTHING", "0") != "1"
            and os.environ.get("BLENDER_NO_CLIP_EMBED", "0") != "1"
        )
        out_depth_png = tmp_dir / f"rollout_{idx}_depth.png" if need_depth else None
        use_auto_light = (
            bool(auto_light_arg[idx])
            if isinstance(auto_light_arg, (list, tuple)) and idx < len(auto_light_arg)
            else bool(auto_light_arg)
        )
        scene_res = execute_headless_blender(
            bpy_code,
            render_out_path=out_png,
            depth_render_out_path=out_depth_png,
            samples=samples,
            resolution=resolution,
            auto_light=use_auto_light,
        )

        tgt_img: Optional[Image.Image] = None
        if target_images and idx < len(target_images) and target_images[idx] is not None:
            tgt_img = target_images[idx]
        elif target_png_bytes and idx < len(target_png_bytes) and target_png_bytes[idx]:
            tgt_img = Image.open(io.BytesIO(target_png_bytes[idx])).convert("RGB")

        tgt_depth_img: Optional[Image.Image] = None
        if target_depth_png_bytes and idx < len(target_depth_png_bytes) and target_depth_png_bytes[idx]:
            tgt_depth_img = Image.open(io.BytesIO(target_depth_png_bytes[idx])).convert("L")

        min_obj_i = (
            int(min_objects[idx])
            if isinstance(min_objects, (list, tuple)) and idx < len(min_objects)
            else int(min_objects)
        )
        min_mat_i = (
            int(min_materials[idx])
            if isinstance(min_materials, (list, tuple)) and idx < len(min_materials)
            else int(min_materials)
        )

        spec = BlenderSceneSpec(
            prompt=scene_prompts[idx] if scene_prompts and idx < len(scene_prompts) else "",
            min_objects=min_obj_i,
            min_materials=min_mat_i,
            required_keywords=tuple(required_keywords_list[idx])
            if required_keywords_list and idx < len(required_keywords_list)
            else (),
            target_image=tgt_img,
            target_depth_image=tgt_depth_img,
        )
        rb = evaluate_blender_scene_result(scene_res, spec=spec, use_clip=use_clip)
        final_r = rb.total
        if prev_rewards_arg is not None and idx < len(prev_rewards_arg) and prev_rewards_arg[idx] is not None:
            prev_r = float(prev_rewards_arg[idx])
            if prev_r >= 0.0:
                delta = rb.total - prev_r
                final_r = float(np.clip(rb.total + 0.30 * max(0.0, delta) - 0.15 * max(0.0, -delta), 0.0, 1.0))
        return (
            final_r,
            1.0 if scene_res.ok else 0.0,
            rb.r_physics,
            rb.r_visual,
            rb.r_camera_light,
            rb.r_exposure,
            rb.r_depth,
            1.0 if (scene_res.light_count > 0 or scene_res.has_world_lighting) else 0.0,
        )

    max_workers = max(1, min(len(completions), int(os.environ.get("BLENDER_REWARD_WORKERS", "4"))))
    with tempfile_render_dir() as tmp_dir:
        if max_workers > 1:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                results = list(pool.map(lambda ic: _eval_one(ic, tmp_dir), enumerate(completions)))
        else:
            results = [_eval_one(ic, tmp_dir) for ic in enumerate(completions)]

        for tot, cmp_f, phys, vis, cam, exp, dep, lgt in results:
            rewards.append(tot)
            compile_flags.append(cmp_f)
            phys_scores.append(phys)
            vis_scores.append(vis)
            cam_scores.append(cam)
            exp_scores.append(exp)
            depth_scores.append(dep)
            light_flags.append(lgt)

    if callable(log_metric) and rewards:
        n = float(len(rewards))
        log_metric("blender/compile_rate", sum(compile_flags) / n)
        log_metric("blender/r_physics", sum(phys_scores) / n)
        log_metric("blender/r_visual", sum(vis_scores) / n)
        log_metric("blender/r_camera_light", sum(cam_scores) / n)
        log_metric("blender/r_exposure", sum(exp_scores) / n)
        if target_depth_png_bytes:
            log_metric("blender/r_depth", sum(depth_scores) / n)
        log_metric("blender/has_lighting_rate", sum(light_flags) / n)

    return rewards


def trl_blender_format_reward_fn(
    completions: Sequence[str | list[dict[str, Any]]],
    **kwargs: Any,
) -> list[float]:
    """Dense syntax/format shaping reward in [0, 1] for Blender `bpy` scripts (includes lighting gate)."""
    rewards: list[float] = []
    for comp in completions:
        if isinstance(comp, list):
            last = comp[-1] if comp else {}
            content = last.get("content", "") if isinstance(last, dict) else str(last)
            text = (
                "\n".join(p.get("text", "") for p in content if isinstance(p, dict))
                if isinstance(content, list)
                else str(content)
            )
        else:
            text = str(comp)
        has_fence = bool(_CODE_BLOCK_RE.search(text))
        code = _extract_python_code(text)
        has_import = ("import bpy" in code) or ("import scene_lib" in code) or ("sl." in code)
        has_mesh_op = (
            ("primitive_" in code)
            or ("bpy.data.meshes" in code)
            or ("bpy.ops.import_" in code)
            or ("sl.add_" in code)
            or ("sl.place_polyhaven_model" in code)
            or ("sl.place_asset" in code)
            or ("sl.place_glb" in code)
            or ("sl.generate_asset" in code)
            or ("sl.place_hunyuan_asset" in code)
        )
        has_mat = (
            ("materials.new" in code)
            or ("Principled BSDF" in code)
            or ("diffuse_color" in code)
            or ("sl.pbr_mat" in code)
        )
        has_light = (
            ("lights.new" in code)
            or ("light_add" in code)
            or ("worlds.new" in code)
            or ("world.use_nodes" in code)
            or ("sl.set_hdri" in code)
        )
        score = (
            (0.20 if has_fence else 0.0)
            + (0.20 if has_import else 0.0)
            + (0.20 if has_mesh_op else 0.0)
            + (0.20 if has_mat else 0.0)
            + (0.20 if has_light else 0.0)
        )
        rewards.append(score)
    return rewards


class tempfile_render_dir:
    """Context manager creating a temporary folder for rollout renders."""

    def __init__(self) -> None:
        import tempfile

        self._tmp = tempfile.TemporaryDirectory(prefix="grpo_blender_")

    def __enter__(self) -> Path:
        return Path(self._tmp.name)

    def __exit__(self, *exc: Any) -> None:
        self._tmp.cleanup()
