"""Phase 10 Vision 3D Geometry Priors (`Depth-Anything-V2-Metric` + Pinhole Back-Projection).

Estimates metric depth, room dimensions, sunlit window direction, dominant floor/wall albedo,
camera pose (`location`, `target`, `lens`), and back-projected 3D `(x, y)` coordinates in meters
for detected 2D object bounding boxes so the 7B VLM refines grounded 3D anchors instead of guessing blind.
"""

from __future__ import annotations

import gc
import math
from typing import Any, Optional

import numpy as np
from PIL import Image


class MetricDepthPriorExtractor:
    """Lazy wrapper around `Depth-Anything-V2-Metric-{Indoor,Outdoor}-Small-hf` with CPU offload & geometric fallback."""

    INDOOR_MODEL_ID = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"
    OUTDOOR_MODEL_ID = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf"

    def __init__(self, mock_mode: bool = False) -> None:
        self.mock_mode = mock_mode
        self._pipes: dict[str, Any] = {}
        self._failed: set[str] = set()

    def _predict_depth_m(self, image: Image.Image, is_outdoor: bool = False) -> np.ndarray:
        w, h = image.size
        model_id = self.OUTDOOR_MODEL_ID if is_outdoor else self.INDOOR_MODEL_ID
        if not self.mock_mode and model_id not in self._failed:
            try:
                import torch
                from transformers import pipeline

                if model_id not in self._pipes:
                    device = 0 if torch.cuda.is_available() else -1
                    self._pipes[model_id] = pipeline(
                        task="depth-estimation",
                        model=model_id,
                        device=device,
                    )
                out = self._pipes[model_id](image.convert("RGB"))
                pred = out.get("predicted_depth")
                if pred is not None:
                    if hasattr(pred, "detach"):
                        arr = pred.detach().float().cpu().numpy()
                    else:
                        arr = np.asarray(pred, dtype=np.float32)
                    if arr.ndim == 3:
                        arr = arr[0]
                    depth_im = Image.fromarray(arr).resize((w, h), Image.Resampling.BILINEAR)
                    d = np.asarray(depth_im, dtype=np.float32)
                    max_clip = 22.0 if is_outdoor else 11.0
                    if float(np.nanmax(d)) > 60.0 or float(np.nanmedian(d)) < 0.2:
                        d_min, d_max = float(np.nanpercentile(d, 5)), float(np.nanpercentile(d, 95))
                        norm = np.clip((d - d_min) / max(d_max - d_min, 1e-4), 0.0, 1.0)
                        d = (2.1 + norm * 4.8) if is_outdoor else (1.4 + norm * 4.4)
                    elif is_outdoor:
                        # Depth-Anything-V2-Metric-Outdoor is calibrated on 80m street scenes (KITTI), which can
                        # overestimate 3-6m architectural courtyards by ~2x. Preserve exact relative depth ordering
                        # while affine-calibrating foreground/midground quantiles to architectural courtyard meters.
                        p12, p88 = float(np.nanpercentile(d, 12)), float(np.nanpercentile(d, 88))
                        if p88 > 7.6 or p12 > 3.5:
                            norm = np.clip((d - p12) / max(p88 - p12, 1e-4), -0.15, 1.25)
                            d = 2.25 + norm * 4.20
                    return np.clip(d, 0.8, max_clip)
            except Exception as exc:
                print(f"[MetricDepthPrior] Falling back from {model_id} to perspective depth prior ({exc})")
                self._failed.add(model_id)

        yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
        xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
        far_base = 7.4 if is_outdoor else 5.2
        floor_d = far_base - 3.6 * np.clip((yy - 0.45) / 0.55, 0.0, 1.0)
        wall_curve = 0.35 * (1.0 - xx**2)
        return np.clip(floor_d + wall_curve, 1.2, 12.0).astype(np.float32)

    def offload(self) -> None:
        if self._pipes:
            self._pipes.clear()
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    def analyze_photo(
        self,
        image: Image.Image,
        detections: Optional[list[dict[str, Any]]] = None,
        prompt_hint: str = "",
    ) -> dict[str, Any]:
        """Compute metric 3D camera, room, lighting, color, and per-object `(x, y)` priors from a photo."""
        rgb = image.convert("RGB")
        w, h = rgb.size
        arr = np.asarray(rgb, dtype=np.float32) / 255.0

        low_prompt = prompt_hint.lower()
        is_conservatory = any(k in low_prompt for k in ("conservatory", "greenhouse", "glasshouse"))
        is_colonnade = any(k in low_prompt for k in ("colonnade", "limestone arches", "three arches", "three-bay"))
        is_zen_patio = any(k in low_prompt for k in ("shoji", "zen", "tatami", "japanese"))
        is_outdoor = is_colonnade or is_zen_patio or any(
            k in low_prompt for k in ("courtyard", "patio", "garden", "outdoor", "plaza")
        )
        depth = self._predict_depth_m(rgb, is_outdoor=is_outdoor)
        if is_conservatory:
            env_kind = "conservatory"
        elif is_colonnade:
            env_kind = "colonnade"
        elif is_zen_patio:
            env_kind = "zen_patio"
        elif is_outdoor:
            env_kind = "outdoor"
        else:
            env_kind = "room"

        if any(k in low_prompt for k in ("factory", "industrial", "loft", "steel-grid", "steel grid")):
            window_style = "factory"
        elif any(k in low_prompt for k in ("arched window", "bistro", "parisian", "cafe")):
            window_style = "arched"
        else:
            window_style = "modern"
        has_curtains = any(k in low_prompt for k in ("curtain", "drape", "sheer"))

        # Estimate room dimensions from metric depth quantiles
        far_d = float(np.percentile(depth, 88))
        near_d = float(np.percentile(depth, 15))
        room_depth = round(float(np.clip(far_d * 1.12, 4.8, 8.2)), 2)
        room_width = round(float(np.clip(room_depth * (w / max(h, 1)) * 1.08, 5.2, 8.6)), 2)
        room_height = 3.6 if is_conservatory else 3.1

        # Detect sunlit window direction from left vs right border luminance
        lum = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
        left_lum = float(np.mean(lum[: int(h * 0.75), : max(1, int(w * 0.16))]))
        right_lum = float(np.mean(lum[: int(h * 0.75), int(w * 0.84) :]))
        if is_outdoor or is_conservatory:
            window_side = "none"
        elif left_lum > right_lum + 0.07:
            window_side = "left"
        elif right_lum > left_lum + 0.07:
            window_side = "right"
        else:
            window_side = "right"

        # Sample dominant wall (upper-mid) and floor (bottom-center) RGBs (gamma-corrected mildly for PBR albedo)
        wall_patch = arr[int(h * 0.12) : int(h * 0.36), int(w * 0.28) : int(w * 0.72)]
        floor_patch = arr[int(h * 0.80) : int(h * 0.96), int(w * 0.25) : int(w * 0.75)]
        wall_rgb = [round(float(np.clip(c, 0.08, 0.95)), 2) for c in np.median(wall_patch.reshape(-1, 3), axis=0)]
        floor_rgb = [round(float(np.clip(c, 0.06, 0.92)), 2) for c in np.median(floor_patch.reshape(-1, 3), axis=0)]

        # Pinhole camera estimate in Blender world coords (room centered at (0, 0), floor z=0)
        lens_mm = 40 if not is_outdoor else 42
        fov_x = 2.0 * math.atan(36.0 / (2.0 * lens_mm))
        cam_dist = round(float(np.clip(near_d + 1.45, 2.75, 4.35)), 2)
        # Slight horizontal offset away from bright window wall for natural architectural framing
        cam_x = 0.35 if window_side == "left" else (-0.35 if window_side == "right" else 0.45)
        cam_loc = [round(cam_x, 2), round(-cam_dist, 2), 1.48 if not is_outdoor else 1.58]
        cam_target = [0.0, 0.25, 0.78 if not is_outdoor else 1.05]

        # Back-project 2D detections [x1, y1, x2, y2] (0..1000) -> 3D world xy & est_height_m
        fx = (w * 0.5) / math.tan(fov_x * 0.5)
        fy = fx
        anchored_objs: list[dict[str, Any]] = []
        for idx, det in enumerate(detections or []):
            bbox = det.get("bbox_2d", [350, 400, 650, 800])
            if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
                continue
            x1, y1, x2, y2 = [float(v) for v in bbox]
            px1 = max(0, min(w - 2, int(x1 / 1000.0 * w)))
            py1 = max(0, min(h - 2, int(y1 / 1000.0 * h)))
            px2 = max(px1 + 2, min(w, int(x2 / 1000.0 * w)))
            py2 = max(py1 + 2, min(h, int(y2 / 1000.0 * h)))

            obj_patch = depth[py1:py2, px1:px2]
            # Use 35th percentile depth of crop so foreground object isn't skewed by background wall pixels
            z_cam = float(np.percentile(obj_patch, 35)) if obj_patch.size > 0 else 3.2
            z_cam = float(np.clip(z_cam, 1.5, room_depth * 0.92))

            u_c = 0.5 * (px1 + px2)
            x_cam = ((u_c - 0.5 * w) / max(fx, 1.0)) * z_cam
            world_x = round(float(np.clip(cam_loc[0] + x_cam, -room_width * 0.38, room_width * 0.38)), 2)
            world_y = round(float(np.clip(cam_loc[1] + z_cam, -room_depth * 0.32, room_depth * 0.38)), 2)

            metric_h = ((py2 - py1) / max(fy, 1.0)) * z_cam
            raw_h = float(det.get("est_height_m", 0.0) or 0.0)
            blended_h = float(np.clip(0.55 * metric_h + 0.45 * (raw_h if raw_h > 0.15 else metric_h), 0.25, 2.50))
            lbl_low = str(det.get("label", "")).lower()
            if any(k in lbl_low for k in ("plant", "fern", "bonsai", "pot", "flower", "shrub")):
                blended_h = float(np.clip(blended_h, 0.45, 1.32))
            elif "stool" in lbl_low:
                blended_h = float(np.clip(blended_h, 0.58, 0.78))
            elif "chair" in lbl_low:
                blended_h = float(np.clip(blended_h, 0.74, 0.96))
            elif "lantern" in lbl_low:
                blended_h = float(np.clip(blended_h, 0.55, 1.05))
            elif "coffee_table" in lbl_low:
                blended_h = float(np.clip(blended_h, 0.36, 0.54))
            blended_h = round(blended_h, 2)

            crop_rgb = arr[py1:py2, px1:px2]
            med_rgb = (
                [round(float(c), 2) for c in np.median(crop_rgb.reshape(-1, 3), axis=0)]
                if crop_rgb.size > 0
                else [0.55, 0.50, 0.45]
            )
            entry = dict(det)
            entry.update(
                {
                    "est_xy_m": [world_x, world_y],
                    "est_depth_m": round(z_cam, 2),
                    "est_height_m": blended_h,
                    "dominant_rgb": med_rgb,
                }
            )
            anchored_objs.append(entry)

        return {
            "env_kind": env_kind,
            "room_size_m": [room_width, room_depth, room_height],
            "window_side": window_side,
            "window_style": window_style,
            "curtains": has_curtains,
            "floor_rgb": floor_rgb,
            "wall_rgb": wall_rgb,
            "camera_loc": cam_loc,
            "camera_target": cam_target,
            "lens_mm": lens_mm,
            "mean_luminance": round(float(np.mean(lum)), 2),
            "objects_3d": anchored_objs,
        }


def format_geometry_prior_for_prompt(prior: dict[str, Any]) -> str:
    """Format metric 3D priors into a compact prompt block for Turn 1."""
    w, d, h = prior["room_size_m"]
    wstyle = prior.get("window_style", "modern")
    curt = prior.get("curtains", False)
    lines = [
        "Metric 3D Vision Prior (`analyze_photo_geometry`):",
        f"- Suggested environment: kind='{prior['env_kind']}', width={w}, depth={d}, height={h}, window_side='{prior['window_side']}', window_style='{wstyle}', curtains={curt}",
        f"- Suggested camera: cam_loc={prior['camera_loc']}, cam_target={prior['camera_target']}, lens={prior['lens_mm']}",
        f"- Sampled surface colors: floor_rgb={prior['floor_rgb']}, wall_rgb={prior['wall_rgb']}, target_luminance={prior['mean_luminance']}",
    ]
    objs = prior.get("objects_3d") or []
    if objs:
        lines.append("- Detected hero objects with back-projected 3D anchors:")
        for o in objs:
            glb_info = f', glb_path="{o["glb_path"]}"' if o.get("glb_path") else ""
            lines.append(
                f"  * {o.get('label', 'obj')}: bbox_2d={o.get('bbox_2d')}, est_xy={o.get('est_xy_m')}, "
                f"target_height_m={o.get('est_height_m')}, rgb={o.get('dominant_rgb')}{glb_info}"
            )
    return "\n".join(lines)
