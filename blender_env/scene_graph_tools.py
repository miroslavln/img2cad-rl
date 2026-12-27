"""Phase 10 Crash-Proof Atomic Scene-Graph Tools + VRAM-Isolated Hunyuan3D-2 + 3-Panel Top-Down Feedback.

Eliminates ALL Python-in-JSON syntax crashes (`100%` compile rate by construction) and ALL single-GPU
Cycles CUDA OOMs (by offloading Hunyuan3D-2 to CPU RAM before `blender -b` Cycles executes).

Atomic JSON Tools exposed to the VLM (`<tool_call>{"name": ..., "arguments": {...}}</tool_call>`):
  1. `set_environment(...)`  -> Configures room/outdoor/conservatory/zen/colonnade, sunlit windows, drapes, PBR floor/wall, HDRI & camera.
  2. `generate_3d_asset(...)`-> Crops `bbox_2d` + runs PBR-painted Hunyuan3D-2 `.glb` (cached on SSD, CPU-offloaded before Cycles).
  3. `upsert_object(...)`    -> Adds or surgically updates a single 3D object (`glb`, `polyhaven`, `arch`, `pedestal`, `sphere`, `bed`, `kitchen_island`, `floor_lamp`, `pendant_lamp`, `rug`, `wall_art`, `box`) in ~30 tokens!
  4. `remove_object(...)`    -> Deletes an object by name.
  5. `render_and_critique()` -> Deterministically compiles `DeclarativeSceneGraph` -> `scene_lib` Python, renders
                                `[TARGET | CAMERA RENDER | TOP-DOWN FLOORPLAN]` + physics collision pairs & reward.
  6. `finish_scene(summary)` -> Finalizes episode and renders 512px AgX Cycles output.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import gc
import json
from pathlib import Path
import re
import time
from typing import Any, Callable, Optional

from PIL import Image, ImageDraw

from .headless_blender import BlenderSceneResult, execute_headless_blender
from .refiner import compute_visual_diff_diagnostics
from .reward import BlenderRewardBreakdown, BlenderSceneSpec, evaluate_blender_scene_result
from .scene_lib import POLYHAVEN_HDRIS, POLYHAVEN_TEXTURES
from .tool_agent import Hunyuan3DToolBackend, resolve_polyhaven_texture
from .vision_priors import format_geometry_prior_for_prompt

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def make_three_panel_feedback_image(
    target_img: Image.Image,
    camera_render_img: Image.Image,
    top_render_img: Optional[Image.Image] = None,
    tile_size: int = 256,
) -> Image.Image:
    """Compose `[TARGET PHOTO | CAMERA RENDER | TOP-DOWN FLOORPLAN]` for unambiguous spatial & rotation refinement."""
    ncols = 3 if top_render_img is not None else 2
    header_h = 24
    canvas = Image.new("RGB", (tile_size * ncols, tile_size + header_h), (15, 23, 42))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 5), "1. TARGET PHOTO", fill=(248, 250, 252))
    draw.text((tile_size + 8, 5), "2. YOUR CAMERA RENDER", fill=(250, 204, 21))
    canvas.paste(target_img.convert("RGB").resize((tile_size, tile_size), Image.Resampling.LANCZOS), (0, header_h))
    canvas.paste(camera_render_img.convert("RGB").resize((tile_size, tile_size), Image.Resampling.LANCZOS), (tile_size, header_h))
    if top_render_img is not None:
        draw.text((tile_size * 2 + 8, 5), "3. TOP-DOWN BLUEPRINT", fill=(56, 189, 248))
        canvas.paste(top_render_img.convert("RGB").resize((tile_size, tile_size), Image.Resampling.LANCZOS), (tile_size * 2, header_h))
    return canvas


def offload_hunyuan_to_cpu(backend: Optional[Hunyuan3DToolBackend]) -> None:
    """Move Hunyuan3D-2 shape & paint pipelines off GPU VRAM before launching external Blender Cycles CUDA."""
    if backend is None or not getattr(backend, "_loaded", False):
        return
    try:
        import torch

        if getattr(backend, "_shape_pipe", None) is not None and hasattr(backend._shape_pipe, "to"):
            backend._shape_pipe.to("cpu")
        if getattr(backend, "_paint_pipe", None) is not None:
            if hasattr(backend._paint_pipe, "to"):
                backend._paint_pipe.to("cpu")
            # Also offload inner diffusion pipeline inside Hunyuan3DPaintPipeline if present
            for attr in ("pipe", "pipeline", "delight_pipe", "multiview_pipe"):
                sub = getattr(backend._paint_pipe, attr, None)
                if sub is not None and hasattr(sub, "to"):
                    sub.to("cpu")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception as exc:
        print(f"[VRAM Offload] Warning: {exc}")


def reload_hunyuan_to_gpu(backend: Optional[Hunyuan3DToolBackend]) -> None:
    """Restore Hunyuan3D-2 pipelines to CUDA only when a live uncached `generate_3d_asset` call needs GPU."""
    if backend is None or not getattr(backend, "_loaded", False):
        return
    try:
        import torch

        if not torch.cuda.is_available():
            return
        if getattr(backend, "_shape_pipe", None) is not None and hasattr(backend._shape_pipe, "to"):
            backend._shape_pipe.to("cuda")
        if getattr(backend, "_paint_pipe", None) is not None:
            if hasattr(backend._paint_pipe, "to"):
                backend._paint_pipe.to("cuda")
            for attr in ("pipe", "pipeline", "delight_pipe", "multiview_pipe"):
                sub = getattr(backend._paint_pipe, attr, None)
                if sub is not None and hasattr(sub, "to"):
                    sub.to("cuda")
    except Exception as exc:
        print(f"[VRAM Reload] Warning: {exc}")


def _clamp_rgb(val: Any, default: tuple[float, float, float] = (0.75, 0.72, 0.68)) -> tuple[float, float, float]:
    if isinstance(val, (list, tuple)) and len(val) >= 3:
        try:
            vals = [float(val[0]), float(val[1]), float(val[2])]
            if max(vals) > 1.5:
                vals = [v / 255.0 for v in vals]
            return (
                round(max(0.02, min(0.98, vals[0])), 3),
                round(max(0.02, min(0.98, vals[1])), 3),
                round(max(0.02, min(0.98, vals[2])), 3),
            )
        except Exception:
            pass
    return default


def _clamp_xy(val: Any, default: tuple[float, float] = (0.0, 0.2)) -> tuple[float, float]:
    if isinstance(val, (list, tuple)) and len(val) >= 2:
        try:
            return (round(max(-8.0, min(8.0, float(val[0]))), 3), round(max(-8.0, min(8.0, float(val[1]))), 3))
        except Exception:
            pass
    return default


def _clamp_xyz(val: Any, default: tuple[float, float, float]) -> tuple[float, float, float]:
    if isinstance(val, (list, tuple)) and len(val) >= 3:
        try:
            return (
                round(max(-12.0, min(12.0, float(val[0]))), 3),
                round(max(-12.0, min(12.0, float(val[1]))), 3),
                round(max(-2.0, min(12.0, float(val[2]))), 3),
            )
        except Exception:
            pass
    return default


def _first_float(val: Any, default: float) -> float:
    if isinstance(val, (list, tuple)) and val:
        val = val[0]
    try:
        return float(val)
    except Exception:
        return default


def compute_reprojection_alignment(
    projected_boxes_2d: list[dict[str, Any]],
    target_detections: list[dict[str, Any]],
) -> tuple[float, list[str]]:
    """Match rendered 3D objects' projected 2D boxes against target photo `bbox_2d`s (`[0..1000]`).

    Returns `(mean_alignment_score_in_0_1, actionable_coordinate_nudge_hints)`.
    """
    if not target_detections:
        return (0.5 if projected_boxes_2d else 0.0), []
    if not projected_boxes_2d:
        return 0.0, ["- SCREEN ALIGNMENT: No foreground objects visible in camera view; check `xy` and `cam_target`."]

    used_proj: set[int] = set()
    pair_scores: list[float] = []
    hints: list[str] = []

    for det in target_detections:
        tb = det.get("bbox_2d")
        if not isinstance(tb, (list, tuple)) or len(tb) != 4:
            continue
        tx1, ty1, tx2, ty2 = [float(v) for v in tb]
        tw = max(10.0, tx2 - tx1)
        th = max(10.0, ty2 - ty1)
        tcx, tcy = 0.5 * (tx1 + tx2), 0.5 * (ty1 + ty2)
        t_label = str(det.get("label", "object")).lower()
        t_tokens = {tok for tok in re.split(r"[^a-z0-9]+", t_label) if len(tok) >= 3}

        best_j = -1
        best_val = -1.0
        best_iou = 0.0
        for j, pb_entry in enumerate(projected_boxes_2d):
            if j in used_proj:
                continue
            pb = pb_entry.get("bbox_2d", [0, 0, 0, 0])
            px1, py1, px2, py2 = [float(v) for v in pb]
            ix1, iy1 = max(tx1, px1), max(ty1, py1)
            ix2, iy2 = min(tx2, px2), min(ty2, py2)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            area_t = tw * th
            area_p = max(10.0, px2 - px1) * max(10.0, py2 - py1)
            iou = inter / max(area_t + area_p - inter, 1.0)

            pcx, pcy = 0.5 * (px1 + px2), 0.5 * (py1 + py2)
            center_dist = ((tcx - pcx) ** 2 + (tcy - pcy) ** 2) ** 0.5 / 1414.0
            prox = max(0.0, 1.0 - 2.0 * center_dist)
            p_tokens = {tok for tok in re.split(r"[^a-z0-9]+", str(pb_entry.get("name", "")).lower()) if len(tok) >= 3}
            sem_bonus = 0.15 if (t_tokens & p_tokens) else 0.0
            score = 0.65 * iou + 0.35 * prox + sem_bonus
            if score > best_val:
                best_val = score
                best_iou = iou
                best_j = j

        if best_j >= 0:
            used_proj.add(best_j)
            pb_entry = projected_boxes_2d[best_j]
            pb = pb_entry["bbox_2d"]
            px1, py1, px2, py2 = [float(v) for v in pb]
            pcx, pcy = 0.5 * (px1 + px2), 0.5 * (py1 + py2)
            ph = max(10.0, py2 - py1)
            center_dist = ((tcx - pcx) ** 2 + (tcy - pcy) ** 2) ** 0.5 / 1414.0
            # Smooth alignment score combining strict 2D BBox IoU + smooth screen-center proximity
            align_s = min(1.0, 0.60 * best_iou + 0.40 * max(0.0, 1.0 - 2.2 * center_dist))
            pair_scores.append(align_s)

            dx_screen = tcx - pcx
            scale_ratio = ph / th
            cur_xy = pb_entry.get("xy", [0.0, 0.2])
            if abs(dx_screen) > 85.0 and len(hints) < 3:
                nudge_x = round(cur_xy[0] + (dx_screen / 1000.0) * 2.4, 2)
                hints.append(
                    f"- 2D ALIGNMENT (`{pb_entry['name']}` vs `{det.get('label')}`): rendered at screen x={int(pcx)} "
                    f"(target x={int(tcx)}). Try `upsert_object(name='{pb_entry['name']}', xy=[{nudge_x}, {cur_xy[1]}])`."
                )
            elif (scale_ratio < 0.62 or scale_ratio > 1.55) and len(hints) < 3:
                nudge_y = round(cur_xy[1] + (-0.55 if scale_ratio < 0.62 else 0.55), 2)
                hints.append(
                    f"- 2D SCALE/DEPTH (`{pb_entry['name']}`): projects {scale_ratio:.2f}x target height. "
                    f"Adjust depth `xy=[{cur_xy[0]}, {nudge_y}]` or `target_height_m`."
                )
        else:
            pair_scores.append(0.0)
            if len(hints) < 3:
                hints.append(
                    f"- MISSING HERO OBJECT: `{det.get('label')}` (target bbox={det.get('bbox_2d')}, est_xy={det.get('est_xy_m')}) "
                    "is missing from camera view; add it with `upsert_object`."
                )

    mean_score = round(sum(pair_scores) / max(len(pair_scores), 1), 4)
    return mean_score, hints


def _safe_ident(name: str, prefix: str = "Obj") -> str:
    s = re.sub(r"[^a-zA-Z0-9_]+", "_", str(name or prefix)).strip("_")
    if not s or s[0].isdigit():
        s = f"{prefix}_{s}" if s else prefix
    return s[:40]


@dataclass
class DeclarativeSceneGraph:
    """Crash-proof declarative 3D scene representation that compiles deterministically to `scene_lib` Python."""

    env: dict[str, Any] = field(
        default_factory=lambda: {
            "kind": "room",
            "width": 6.2,
            "depth": 5.6,
            "height": 3.1,
            "floor_tex": "wood_floor",
            "floor_rgb": (0.52, 0.38, 0.24),
            "floor_roughness": 0.42,
            "wall_tex": "plastered_wall",
            "wall_rgb": (0.90, 0.87, 0.82),
            "wall_roughness": 0.78,
            "window_side": "right",
            "window_style": "modern",
            "window_light_energy": 280.0,
            "curtains": False,
            "ceiling_spots": 0,
            "hdri": "brown_photostudio_02",
            "hdri_strength": 0.45,
            "sun_energy": 1.5,
            "cam_loc": (2.0, -3.2, 1.48),
            "cam_target": (0.0, 0.25, 0.78),
            "lens": 38,
        }
    )
    objects: dict[str, dict[str, Any]] = field(default_factory=dict)
    glb_registry: dict[str, str] = field(default_factory=dict)
    glb_entries: list[dict[str, Any]] = field(default_factory=list)
    prior_floor_rgb: Optional[tuple[float, float, float]] = None
    prior_wall_rgb: Optional[tuple[float, float, float]] = None
    auto_resolve_collisions: bool = True

    def _match_registered_glb_entry(self, obj_name: str, source_str: str, cur_kind: str) -> Optional[dict[str, Any]]:
        """Fuzzy-match an object against the scene's bespoke PBR-painted Hunyuan3D-2 `.glb` entries.

        Strictly excludes hollow architectural portals (`arch`, `lintel`, `colonnade`, `shoji`, `wall`) and ceiling
        pendants so hollow openings are never filled with solid Hunyuan3D-2 meshes and pendants hang from the ceiling.
        """
        low_all = f"{obj_name} {source_str} {cur_kind}".lower()
        if cur_kind in ("rug", "wall_art", "pendant_lamp", "arch", "kitchen_island", "cabinet_wall"):
            return None
        if any(k in low_all for k in ("arch", "lintel", "colonnade", "pillar", "column", "shoji", "pendant", "chandelier", "wall_art", "cabinet_wall")):
            return None
        if source_str.endswith(".glb") and Path(source_str).exists():
            for e in self.glb_entries:
                if str(e.get("glb_path", "")) == source_str:
                    return e
            return {"glb_path": source_str}
        if not self.glb_entries and not self.glb_registry:
            return None

        low_n = obj_name.lower()
        low_s = source_str.lower()
        for key_q in (low_s, low_n):
            if key_q in self.glb_registry and Path(self.glb_registry[key_q]).exists():
                gp = self.glb_registry[key_q]
                for e in self.glb_entries:
                    if str(e.get("glb_path", "")) == gp:
                        return e
                return {"glb_path": gp}

        camel_split = re.sub(r"([a-z])([A-Z])", r"\1_\2", obj_name).lower()
        q_tokens = {t for t in re.split(r"[^a-z0-9]+", f"{camel_split} {low_s}") if len(t) >= 3}
        already_used = {o.get("source") for n, o in self.objects.items() if n != obj_name and o.get("kind") == "glb"}

        best_entry: Optional[dict[str, Any]] = None
        best_rank = (0, 0)
        for entry in self.glb_entries:
            gp = str(entry.get("glb_path", ""))
            if not gp or not Path(gp).exists():
                continue
            elabel = str(entry.get("label", "")).lower()
            etokens = {t for t in re.split(r"[^a-z0-9]+", elabel) if len(t) >= 3}
            overlap = len(q_tokens & etokens)
            substr = 1 if (elabel in low_n or low_n in elabel) else 0
            if overlap == 0 and substr == 0:
                continue
            unused_bonus = 1 if gp not in already_used else 0
            rank = (overlap + substr, unused_bonus)
            if rank > best_rank:
                best_rank = rank
                best_entry = entry
        return best_entry

    def apply_set_environment(self, args: dict[str, Any]) -> dict[str, Any]:
        e = self.env
        if "kind" in args:
            k = str(args["kind"]).lower().strip()
            if k in ("room", "indoor", "enclosed"):
                e["kind"] = "room"
            elif k in ("outdoor", "courtyard", "exterior", "garden"):
                e["kind"] = "outdoor"
            elif k in ("conservatory", "greenhouse", "glass"):
                e["kind"] = "conservatory"
            elif k in ("zen_patio", "shoji", "japanese"):
                e["kind"] = "zen_patio"
            elif k in ("colonnade", "arches", "mediterranean"):
                e["kind"] = "colonnade"
        for dim_k, lo, hi in (("width", 3.5, 14.0), ("depth", 3.5, 14.0), ("height", 2.4, 6.0)):
            if dim_k in args:
                try:
                    e[dim_k] = round(max(lo, min(hi, float(args[dim_k]))), 2)
                except Exception:
                    pass
        if "floor_tex" in args:
            e["floor_tex"] = resolve_polyhaven_texture(str(args["floor_tex"]))
        if "wall_tex" in args:
            e["wall_tex"] = resolve_polyhaven_texture(str(args["wall_tex"]))
        if "floor_rgb" in args:
            raw_f = _clamp_rgb(args["floor_rgb"], e["floor_rgb"])
            if self.prior_floor_rgb is not None:
                raw_f = tuple(round(0.60 * raw_f[i] + 0.40 * self.prior_floor_rgb[i], 3) for i in range(3))  # type: ignore[assignment]
            e["floor_rgb"] = raw_f
        if "wall_rgb" in args:
            raw_w = _clamp_rgb(args["wall_rgb"], e["wall_rgb"])
            if self.prior_wall_rgb is not None:
                raw_w = tuple(round(0.60 * raw_w[i] + 0.40 * self.prior_wall_rgb[i], 3) for i in range(3))  # type: ignore[assignment]
            e["wall_rgb"] = raw_w
        if "floor_roughness" in args:
            try:
                e["floor_roughness"] = round(max(0.08, min(0.95, float(args["floor_roughness"]))), 2)
            except Exception:
                pass
        if "window_side" in args:
            ws = str(args["window_side"]).lower().strip()
            e["window_side"] = ws if ws in ("left", "right", "none") else "right"
        if "window_style" in args:
            wst = str(args["window_style"]).lower().strip()
            e["window_style"] = wst if wst in ("modern", "factory", "arched") else "modern"
        if "window_light_energy" in args:
            try:
                e["window_light_energy"] = round(max(0.0, min(900.0, float(args["window_light_energy"]))), 1)
            except Exception:
                pass
        if "curtains" in args:
            e["curtains"] = bool(args["curtains"])
        if "ceiling_spots" in args:
            try:
                e["ceiling_spots"] = max(0, min(6, int(args["ceiling_spots"])))
            except Exception:
                pass
        if "hdri" in args:
            h_in = str(args["hdri"]).strip()
            if h_in in POLYHAVEN_HDRIS:
                e["hdri"] = h_in
            elif "sky" in h_in.lower() or "outdoor" in h_in.lower() or e["kind"] in ("outdoor", "zen_patio", "colonnade", "conservatory"):
                e["hdri"] = "kloofendal_48d_partly_cloudy_puresky"
            elif "loft" in h_in.lower():
                e["hdri"] = "photo_studio_loft_hall"
            else:
                e["hdri"] = "brown_photostudio_02"
        elif e["kind"] in ("outdoor", "zen_patio", "colonnade", "conservatory"):
            e["hdri"] = "kloofendal_48d_partly_cloudy_puresky"
            e["hdri_strength"] = 1.0
            e["sun_energy"] = 4.0
        if "hdri_strength" in args:
            try:
                e["hdri_strength"] = round(max(0.1, min(3.0, float(args["hdri_strength"]))), 2)
            except Exception:
                pass
        if "sun_energy" in args:
            try:
                e["sun_energy"] = round(max(0.0, min(10.0, float(args["sun_energy"]))), 2)
            except Exception:
                pass
        if "cam_loc" in args:
            e["cam_loc"] = _clamp_xyz(args["cam_loc"], e["cam_loc"])
        if "cam_target" in args:
            e["cam_target"] = _clamp_xyz(args["cam_target"], e["cam_target"])
        if "lens" in args:
            raw_lens = _first_float(args["lens"], float(e["lens"]))
            if 1.5 <= raw_lens <= 9.5:
                raw_lens *= 10.0  # Auto-correct typo e.g. `4.2` -> `42` mm
            e["lens"] = int(max(24, min(75, raw_lens)))
        return {"ok": True, "env": e}

    def apply_upsert_object(self, args: dict[str, Any]) -> dict[str, Any]:
        raw_name = str(args.get("name", f"Obj_{len(self.objects) + 1}"))
        name = _safe_ident(raw_name)
        cur = dict(
            self.objects.get(
                name,
                {
                    "name": name,
                    "kind": "polyhaven",
                    "source": "WoodenTable_01",
                    "xy": (0.0, 0.2),
                    "z_base": 0.0,
                    "on_top_of": None,
                    "target_height_m": 0.80,
                    "size": (1.2, 0.8, 0.76),
                    "rot_z_deg": 0.0,
                    "color_rgb": None,
                    "metallic": 0.0,
                    "roughness": 0.42,
                },
            )
        )
        if "kind" in args:
            cur["kind"] = str(args["kind"]).lower().strip()
        if "source" in args and args["source"] is not None:
            cur["source"] = str(args["source"]).strip()

        # Guard against mismatched Poly Haven IDs & auto-route hollow arches and ceiling pendants!
        low_nm = name.lower()
        low_src = str(cur.get("source", "")).lower()
        if "desk" in low_nm and "lamp" not in low_nm and "lamp" in low_src:
            cur["source"] = "metal_office_desk"
        if any(k in low_nm or k in low_src for k in ("pendant", "chandelier")):
            cur["kind"] = "pendant_lamp"
        elif any(k in low_nm for k in ("arch_lintel", "stone_arch", "limestone_arch")) or low_nm == "arch":
            cur["kind"] = "arch"
            if cur["size"][0] < 1.6:
                cur["size"] = (2.1, 0.5, max(2.2, cur["target_height_m"]))
        elif "cabinet" in low_nm and (
            cur["kind"] == "cabinet_wall"
            or any(k in low_nm for k in ("back", "wall", "kitchen", "tall"))
            or (isinstance(args.get("xy"), (list, tuple)) and len(args["xy"]) >= 2 and float(args["xy"][1]) >= 1.25)
        ):
            cur["kind"] = "cabinet_wall"

        is_new_obj = name not in self.objects
        # Priority auto-bind to the scene's bespoke PBR-painted Hunyuan3D-2 `.glb` whenever a hero match exists!
        matched_entry = self._match_registered_glb_entry(name, str(cur.get("source", "")), cur["kind"])
        if matched_entry:
            cur["kind"] = "glb"
            cur["source"] = str(matched_entry["glb_path"])
            if "best_yaw_deg" in matched_entry:
                cur["calibrated_yaw_deg"] = float(matched_entry["best_yaw_deg"])

        if "xy" in args:
            cur["xy"] = _clamp_xy(args["xy"], cur["xy"])
            # Keep central conservatory/colonnade walkways open when placing flanking potted plants
            if (
                self.env.get("kind") in ("conservatory", "colonnade")
                and any(k in low_nm for k in ("plant", "fern", "palm", "olive", "foliage"))
                and not args.get("on_top_of")
                and abs(cur["xy"][0]) < 1.18
                and cur["xy"][1] < 1.75
            ):
                sgn_x = -1.0 if (cur["xy"][0] < 0.0 or (cur["xy"][0] == 0.0 and len(self.objects) % 2 == 0)) else 1.0
                cur["xy"] = (round(sgn_x * 1.35, 2), cur["xy"][1])
        if "z_base" in args and args["z_base"] is not None:
            if isinstance(args["z_base"], str) and not args["z_base"].replace(".", "", 1).isdigit():
                cur["on_top_of"] = _safe_ident(args["z_base"])
            else:
                try:
                    cur["z_base"] = round(max(0.0, min(4.0, float(args["z_base"]))), 3)
                    cur["on_top_of"] = None
                except Exception:
                    pass
        if "on_top_of" in args:
            cur["on_top_of"] = _safe_ident(str(args["on_top_of"])) if args["on_top_of"] else None
        if "target_height_m" in args:
            cur["target_height_m"] = round(max(0.08, min(4.0, _first_float(args["target_height_m"], cur["target_height_m"]))), 2)
        if "size" in args and isinstance(args["size"], (list, tuple)) and len(args["size"]) >= 2:
            try:
                sx = round(max(0.08, min(8.0, _first_float(args["size"][0], 1.0))), 2)
                sy = round(max(0.08, min(8.0, _first_float(args["size"][1], 1.0))), 2)
                sz = round(max(0.05, min(5.0, _first_float(args["size"][2], cur["target_height_m"]))), 2) if len(args["size"]) >= 3 else cur["target_height_m"]
                cur["size"] = (sx, sy, sz)
            except Exception:
                pass
        if "rot_z_deg" in args:
            cur["rot_z_deg"] = round(_first_float(args["rot_z_deg"], cur["rot_z_deg"]) % 360.0, 1)
        # On first placement of a calibrated Hunyuan3D-2 `.glb`, use its photo-aligned 4-yaw angle directly!
        # (On subsequent refinement turns, any explicit `rot_z_deg` update from the VLM is respected.)
        if is_new_obj and "calibrated_yaw_deg" in cur:
            cur["rot_z_deg"] = round(float(cur["calibrated_yaw_deg"]) % 360.0, 1)
        if "color_rgb" in args and args["color_rgb"] is not None:
            cur["color_rgb"] = _clamp_rgb(args["color_rgb"])
        if "metallic" in args:
            cur["metallic"] = round(max(0.0, min(1.0, _first_float(args["metallic"], cur["metallic"]))), 2)
        if "roughness" in args:
            cur["roughness"] = round(max(0.05, min(0.95, _first_float(args["roughness"], cur["roughness"]))), 2)

        self.objects[name] = cur
        return {"ok": True, "object": cur, "total_objects": len(self.objects)}

    def apply_place_array(self, args: dict[str, Any]) -> dict[str, Any]:
        """Place `count` (`2..8`) evenly spaced instances along `start_xy -> end_xy` (e.g. bar stools, chairs, pendants, planters)."""
        base_name = _safe_ident(str(args.get("name", "RowItem")))
        count = max(2, min(8, int(_first_float(args.get("count", 3), 3))))
        s_xy = _clamp_xy(args.get("start_xy", [-0.8, 0.0]), (-0.8, 0.0))
        e_xy = _clamp_xy(args.get("end_xy", [0.8, 0.0]), (0.8, 0.0))
        placed: list[str] = []
        for idx in range(count):
            t = idx / max(count - 1, 1)
            ix = round(s_xy[0] + t * (e_xy[0] - s_xy[0]), 3)
            iy = round(s_xy[1] + t * (e_xy[1] - s_xy[1]), 3)
            sub_args = dict(args)
            sub_args["name"] = f"{base_name}_{idx + 1}"
            sub_args["xy"] = [ix, iy]
            self.apply_upsert_object(sub_args)
            placed.append(sub_args["name"])
        return {"ok": True, "placed": placed, "total_objects": len(self.objects)}

    def apply_scatter_foliage(self, args: dict[str, Any]) -> dict[str, Any]:
        """Populate lush flanking plant borders or garden greenery in 1 call while keeping central walkways clear."""
        base_name = _safe_ident(str(args.get("name", "FoliagePlant")))
        count = max(2, min(12, int(_first_float(args.get("count", 6), 6))))
        zone = str(args.get("zone", "aisle_borders")).lower()
        base_h = max(0.45, min(1.45, _first_float(args.get("target_height_m", 1.05), 1.05)))
        aisle_hw = max(1.25, min(2.4, _first_float(args.get("aisle_half_width", 1.40), 1.40)))
        catalog = ("potted_plant_01", "fern_02", "calathea_orbifolia_01", "potted_plant_02")
        w = float(self.env.get("width", 6.4))
        d = float(self.env.get("depth", 5.8))
        placed: list[str] = []
        for i in range(count):
            if "back" in zone:
                px = round(-0.40 * w + (i / max(count - 1, 1)) * (0.80 * w), 2)
                py = round(0.35 * d + (0.18 if i % 2 == 0 else -0.10), 2)
            else:
                side = -1.0 if i % 2 == 0 else 1.0
                row = i // 2
                rows = max(1, (count + 1) // 2)
                outer_x = max(aisle_hw + 0.15, min(0.36 * w, 2.15))
                px = round(side * (aisle_hw + (outer_x - aisle_hw) * (0.25 if row % 2 == 0 else 0.85)), 2)
                py = round(-0.24 * d + (row / max(rows - 1, 1)) * (0.58 * d), 2)
            sub_args = {
                "name": f"{base_name}_{i + 1}",
                "kind": "polyhaven",
                "source": str(args.get("source") or catalog[i % len(catalog)]),
                "xy": [px, py],
                "z_base": 0.0,
                "target_height_m": round(base_h * (0.86 + 0.12 * (i % 3)), 2),
                "rot_z_deg": float((i * 67) % 360),
            }
            self.apply_upsert_object(sub_args)
            placed.append(sub_args["name"])
        return {"ok": True, "placed": placed, "total_objects": len(self.objects)}

    def apply_remove_object(self, name: str) -> dict[str, Any]:
        key = _safe_ident(name)
        removed = self.objects.pop(key, None) is not None
        return {"ok": True, "removed": removed, "name": key, "total_objects": len(self.objects)}

    def compile_to_python(self) -> str:
        """Deterministically emit clean, guaranteed-syntactically-valid `scene_lib` Python code."""
        e = self.env
        is_ext = e["kind"] in ("outdoor", "zen_patio", "colonnade", "conservatory")
        sun_rot_arg = ", sun_rot_deg=(48, -18, 26)" if is_ext else ""
        lines = [
            "import scene_lib as sl",
            "",
            f'sl.set_hdri("{e["hdri"]}", strength={e["hdri_strength"]}, sun_energy={e["sun_energy"]}{sun_rot_arg})',
            f"sl.set_camera(location={tuple(e['cam_loc'])}, target={tuple(e['cam_target'])}, lens={e['lens']}, dof_fstop=5.6)",
            "",
            f'm_floor = sl.pbr_mat("FloorMat", color={tuple(e["floor_rgb"])}, roughness={e["floor_roughness"]}, polyhaven_tex="{e["floor_tex"]}", uv_scale=1.0, tint_strength=0.40)',
            f'm_wall = sl.pbr_mat("WallMat", color={tuple(e["wall_rgb"])}, roughness={e["wall_roughness"]}, polyhaven_tex="{e["wall_tex"]}", uv_scale=0.9, tint_strength=0.40)',
        ]

        kind = e["kind"]
        w, d, h = e["width"], e["depth"], e["height"]
        if kind == "conservatory":
            lines.append(f'sl.add_glass_conservatory(name="Conservatory", width={w}, depth={d}, height={h}, floor_mat=m_floor)')
        elif kind == "zen_patio":
            lines.append(f'm_gravel = sl.make_raked_gravel_mat("ZenGravelMat", color={tuple(e["floor_rgb"])})')
            lines.append(f'sl.add_floor("PatioGround", size=({max(24.0, w * 3.0)}, {max(24.0, d * 3.0)}), mat=m_gravel)')
            lines.append(f'sl.mark_structural(sl.add_box("WoodenDeck", xy=(-1.85, -0.15), size=(1.85, {round(d * 0.88, 2)}, 0.22), z_base=0.0, mat=sl.pbr_mat("DeckWood", color=(0.48, 0.31, 0.18), roughness=0.48, polyhaven_tex="wood_floor_deck")), is_floor_like=True)')
            lines.append(f'sl.add_shoji_wall(name="ShojiWall", xy=(0.0, {round(d * 0.40, 2)}), width={round(w * 0.92, 2)}, height=2.55)')
        elif kind == "colonnade":
            lines.append(f'sl.add_floor("CourtyardFloor", size=({max(28.0, w * 3.2)}, {max(28.0, d * 3.2)}), mat=m_floor)')
            lines.append(f'sl.add_colonnade(name="StoneColonnade", xy=(0.0, 1.05), count=3, span=1.90, pillar_h=2.20, mat=m_wall)')
        elif kind == "outdoor":
            lines.append(f'sl.add_floor("OutdoorGround", size=({max(32.0, w * 3.5)}, {max(32.0, d * 3.5)}), mat=m_floor)')
            lines.append(f'sl.mark_structural(sl.add_box("BackdropWall", xy=(0.0, {round(d * 0.65, 2)}), size=({max(24.0, w * 2.6)}, 0.35, 1.25), z_base=0.0, mat=m_wall, bevel=0.02))')
        else:
            lines.append(
                f'sl.add_room(width={w}, depth={d}, height={h}, floor_mat=m_floor, wall_mat=m_wall, '
                f'window_side="{e["window_side"]}", window_light_energy={e["window_light_energy"]}, '
                f'window_style="{e["window_style"]}", curtains={bool(e["curtains"])}, ceiling_spots={int(e["ceiling_spots"])})'
            )

        lines.append("")
        lines.append("_objs = {}")

        # Emit support objects (on_top_of is None) before supported tabletop/pedestal props
        ordered = sorted(self.objects.values(), key=lambda o: (1 if o.get("on_top_of") else 0))
        for obj in ordered:
            nm = obj["name"]
            okind = obj["kind"]
            xy = tuple(obj["xy"])
            th = obj["target_height_m"]
            rot = obj["rot_z_deg"]
            rgb = obj["color_rgb"]
            sup = obj.get("on_top_of")
            if sup and sup in self.objects:
                z_expr = f'(sl.bounds(_objs["{sup}"])["max_z"] if "{sup}" in _objs and _objs["{sup}"] is not None else {obj["z_base"]})'
            else:
                z_expr = str(obj["z_base"])

            mat_var = f"m_{nm}"
            c_rgb = rgb if rgb is not None else (0.72, 0.68, 0.62)
            mat_line = f'{mat_var} = sl.pbr_mat("Mat_{nm}", color={tuple(c_rgb)}, metallic={obj["metallic"]}, roughness={obj["roughness"]})'

            if okind == "glb":
                lines.append(
                    f'_objs["{nm}"] = sl.place_glb({json.dumps(str(obj["source"]))}, name="{nm}", xy={xy}, '
                    f"z_base={z_expr}, target_height={th}, rot_z_deg={rot})"
                )
            elif okind == "arch":
                lines.append(mat_line)
                lines.append(f'_objs["{nm}"] = sl.add_arch("{nm}", xy={xy}, span={max(1.4, obj["size"][0])}, pillar_h={max(1.8, th)}, rot_z_deg={rot}, mat={mat_var})')
            elif okind in ("pedestal", "cyl", "cylinder"):
                lines.append(mat_line)
                rad = round(max(0.12, obj["size"][0] * 0.5), 3)
                lines.append(f'_objs["{nm}"] = sl.add_cyl("{nm}", xy={xy}, radius={rad}, height={th}, z_base={z_expr}, mat={mat_var}, bevel=0.01)')
            elif okind == "sphere":
                lines.append(mat_line)
                rad = round(max(0.08, th * 0.5), 3)
                lines.append(f'_objs["{nm}"] = sl.add_sphere("{nm}", xy={xy}, radius={rad}, z_base={z_expr}, mat={mat_var})')
            elif okind == "box":
                lines.append(mat_line)
                sz = (obj["size"][0], obj["size"][1], th)
                lines.append(f'_objs["{nm}"] = sl.add_box("{nm}", xy={xy}, size={sz}, z_base={z_expr}, rot_z_deg={rot}, mat={mat_var}, bevel=0.01)')
            elif okind == "bed":
                lines.append(f'_objs["{nm}"] = sl.add_bed("{nm}", xy={xy}, size=(1.75, 2.05, {max(0.45, min(0.75, th))}), rot_z_deg={rot})')
            elif okind == "kitchen_island":
                lines.append(f'_objs["{nm}"] = sl.add_kitchen_island("{nm}", xy={xy}, size=(2.25, 0.95, {max(0.85, min(1.05, th))}), rot_z_deg={rot})')
            elif okind == "cabinet_wall":
                cw = max(3.4, min(float(w) * 0.82, obj["size"][0] if obj["size"][0] > 2.0 else 4.2))
                cy = max(1.85, min(float(d) * 0.43, xy[1] if xy[1] > 1.2 else float(d) * 0.40))
                lines.append(f'_objs["{nm}"] = sl.add_cabinet_wall("{nm}", xy=({xy[0]}, {round(cy, 2)}), width={round(cw, 2)}, height={max(2.15, min(2.65, th if th > 1.6 else 2.38))}, rot_z_deg={rot})')
            elif okind == "floor_lamp":
                lines.append(f'_objs["{nm}"] = sl.add_floor_lamp("{nm}", xy={xy}, height={max(1.35, th)})')
            elif okind == "pendant_lamp":
                lines.append(f'_objs["{nm}"] = sl.add_pendant_lamp("{nm}", xy={xy}, ceiling_z={h}, drop={max(0.55, min(1.5, th))})')
            elif okind == "rug":
                lines.append(f'_objs["{nm}"] = sl.add_rug("{nm}", xy={xy}, size=({obj["size"][0]}, {obj["size"][1]}), rot_z_deg={rot})')
            elif okind == "wall_art":
                lines.append(f'_objs["{nm}"] = sl.add_wall_art("{nm}", xy={xy}, width={obj["size"][0]}, height={th}, z_center=1.65, rot_z_deg={rot})')
            else:
                tint_arg = f", tint_color={tuple(rgb)}, tint_strength=0.78" if rgb is not None else ""
                lines.append(
                    f'_objs["{nm}"] = sl.place_asset({json.dumps(str(obj["source"]))}, name="{nm}", xy={xy}, '
                    f"z_base={z_expr}, target_height={th}, rot_z_deg={rot}{tint_arg})"
                )

        if self.auto_resolve_collisions:
            lines.append("sl.resolve_collisions()")
        return "\n".join(lines) + "\n"


ATOMIC_TOOL_SYSTEM_PROMPT = """You are an autonomous 3D Technical Artist Agent that reconstructs photorealistic Blender 4.2 scenes from a target photograph and metric 3D geometry priors using crash-proof atomic JSON tools.

Emit one or more tool calls per turn using exact `<tool_call>` blocks:
<tool_call>
{"name": "tool_name", "arguments": {...}}
</tool_call>

Available Atomic Tools:
1. `set_environment(kind, width, depth, height, floor_tex, floor_rgb, wall_tex, wall_rgb, window_side, window_style, window_light_energy, curtains, ceiling_spots, hdri, hdri_strength, sun_energy, cam_loc, cam_target, lens)`
   - `kind`: `"room"`, `"outdoor"`, `"conservatory"`, `"zen_patio"`, or `"colonnade"`.
   - `window_side`: `"left"`, `"right"`, or `"none"`. `window_style`: `"modern"`, `"factory"`, or `"arched"`. `curtains`: `true`/`false`.
   - `floor_tex` / `wall_tex`: `"wood_floor"`, `"wood_floor_deck"`, `"patterned_slate_tiles"`, `"monastery_stone_floor"`, `"concrete_floor_02"`, `"terracotta_floor_tiles"`, `"marble_01"`, `"granite_tile"`, `"brick_4"`, `"plastered_wall"`, `"clay_plaster"`, `"grey_plaster"`.
   - `hdri`: `"brown_photostudio_02"`, `"studio_small_09"`, `"photo_studio_loft_hall"`, or `"kloofendal_48d_partly_cloudy_puresky"`.
2. `generate_3d_asset(name, bbox_2d, target_height_m)`
   - Crops `bbox_2d` `[x1, y1, x2, y2]` (`0..1000`) from the photo and generates/loads a PBR-painted Hunyuan3D-2 `.glb` mesh.
3. `upsert_object(name, kind, source, xy, z_base, on_top_of, target_height_m, size, rot_z_deg, color_rgb, metallic, roughness)`
   - Adds a new object OR updates an existing object by `name` (only pass the fields you want to change on Turn 2+!).
   - `kind`:
     * `"glb"` (`source` = `.glb` path or asset `name` from `generate_3d_asset`)
     * `"polyhaven"` (`source` in `"WoodenTable_01"`, `"round_wooden_table_01"`, `"CoffeeTable_01"`, `"industrial_coffee_table"`, `"metal_office_desk"`, `"ClassicNightstand_01"`, `"GreenChair_01"`, `"dining_chair_02"`, `"ArmChair_01"`, `"bar_chair_round_01"`, `"painted_wooden_bench"`, `"sofa_02"`, `"Shelf_01"`, `"modern_wooden_cabinet"`, `"desk_lamp_arm_01"`, `"brass_vase_03"`, `"ceramic_vase_01"`, `"potted_plant_01"`, `"calathea_orbifolia_01"`, `"fern_02"`, `"Lantern_01"`)
     * Architectural/primitives: `"arch"`, `"pedestal"`, `"sphere"`, `"box"`, `"bed"`, `"kitchen_island"`, `"cabinet_wall"`, `"floor_lamp"`, `"pendant_lamp"`, `"rug"`, `"wall_art"`.
   - For tabletop/pedestal props, set `on_top_of="TableName"` so `z_base` snaps flush to the top surface with zero floating!
4. `place_array(name, kind, source, start_xy, end_xy, count, target_height_m, rot_z_deg, color_rgb)`
   - Places `count` (`2..8`) evenly spaced instances along a line (ideal for rows of bar stools, dining chairs, ceiling pendant lamps, gallery pedestals, or courtyard planters).
5. `scatter_foliage(name, zone, count, aisle_half_width, target_height_m)`
   - Populates `count` (`4..12`) lush potted plants/shrubs along `"aisle_borders"` (keeping the central `[-aisle_half_width, +aisle_half_width]` walkway clear!) or `"backdrop_trees"` for dense conservatories and outdoor gardens.
6. `remove_object(name)`
7. `render_and_critique()`
   - Compiles the scene graph, renders `[1. TARGET PHOTO | 2. YOUR CAMERA RENDER | 3. TOP-DOWN BLUEPRINT]`, and reports exact colliding object pairs + visual diagnostics. Always call at the end of Turn 1 and after any layout edits!
8. `finish_scene(summary)`
   - Call once collisions are 0 and camera framing, lighting, and furniture match the target photo.
"""


def parse_atomic_tool_calls(text: str) -> list[dict[str, Any]]:
    """Parse `<tool_call>{...}</tool_call>` blocks (plus tolerant recovery for raw JSON objects if tags omitted)."""
    calls: list[dict[str, Any]] = []
    for m in _TOOL_CALL_RE.finditer(text):
        raw = m.group(1).strip()
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict) and "name" in obj:
                args = obj.get("arguments", {})
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except Exception:
                        args = {}
                calls.append({"name": str(obj["name"]), "arguments": args if isinstance(args, dict) else {}})
        except Exception:
            continue

    if not calls:
        # Fallback: scan line-by-line or brace-balanced JSON tool dicts
        for m in re.finditer(r'\{\s*"name"\s*:\s*"([a-z0-9_]+)"\s*,\s*"arguments"\s*:\s*(\{.*?\})\s*\}', text, re.DOTALL):
            try:
                args = json.loads(m.group(2))
                calls.append({"name": m.group(1), "arguments": args if isinstance(args, dict) else {}})
            except Exception:
                pass
    return calls


@dataclass
class AtomicEpisodeResult:
    scene_id: str
    finished: bool = False
    num_turns: int = 0
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    best_code: str = ""
    best_score: float = -1.0
    turn1_score: float = 0.0
    best_turn: int = 1
    best_result: Optional[BlenderSceneResult] = None
    best_reward: Optional[BlenderRewardBreakdown] = None
    best_render_path: Optional[Path] = None
    runtime_s: float = 0.0


class AtomicSceneSession:
    """Stateful Phase 10 tool session with VRAM-isolated Hunyuan3D-2 and 3-panel top-down feedback."""

    def __init__(
        self,
        scene_id: str,
        target_image: Image.Image,
        spec: BlenderSceneSpec,
        out_dir: Path,
        hunyuan_backend: Optional[Hunyuan3DToolBackend] = None,
        preloaded_glbs: Optional[list[dict[str, Any]]] = None,
        render_samples: int = 14,
        render_resolution: int = 384,
        use_image_embed: bool = True,
        use_dinov2: bool = True,
    ) -> None:
        self.scene_id = scene_id
        self.target_image = target_image.convert("RGB")
        self.spec = spec
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.hunyuan_backend = hunyuan_backend
        self.render_samples = render_samples
        self.render_resolution = render_resolution
        self.use_image_embed = use_image_embed
        self.use_dinov2 = use_dinov2
        self.graph = DeclarativeSceneGraph()
        self.render_count = 0
        self.current_turn = 1
        self.seen_names_in_turn: set[str] = set()
        self.episode = AtomicEpisodeResult(scene_id=scene_id)

        self.target_detections: list[dict[str, Any]] = list(preloaded_glbs or [])
        for g in preloaded_glbs or []:
            if g.get("glb_path") and g.get("label"):
                lbl = _safe_ident(g["label"]).lower()
                self.graph.glb_registry[lbl] = str(g["glb_path"])
                self.graph.glb_entries.append(dict(g))

    def execute_call(self, call: dict[str, Any]) -> tuple[dict[str, Any], Optional[Image.Image]]:
        name = str(call.get("name", "")).strip()
        args = call.get("arguments", {}) or {}
        vis_panel: Optional[Image.Image] = None

        if name == "set_environment":
            res = self.graph.apply_set_environment(args)

        elif name == "generate_3d_asset":
            asset_name = _safe_ident(str(args.get("name", "hero_asset"))).lower()
            if asset_name in self.graph.glb_registry and Path(self.graph.glb_registry[asset_name]).exists():
                glb_p = self.graph.glb_registry[asset_name]
                res = {
                    "ok": True,
                    "cached": True,
                    "name": asset_name,
                    "glb_path": glb_p,
                    "target_height_m": float(args.get("target_height_m", 0.85)),
                }
            elif self.hunyuan_backend is not None:
                reload_hunyuan_to_gpu(self.hunyuan_backend)
                res = self.hunyuan_backend.generate_glb_from_bbox(
                    scene_id=self.scene_id,
                    target_image=self.target_image,
                    name=asset_name,
                    bbox_2d=args.get("bbox_2d", [300, 350, 700, 850]),
                    target_height_m=float(args.get("target_height_m", 0.85)),
                    paint_texture=bool(args.get("paint_texture", True)),
                )
                if res.get("ok") and res.get("glb_path"):
                    self.graph.glb_registry[asset_name] = str(res["glb_path"])
            else:
                res = {"ok": False, "error": "Hunyuan3D backend disabled; use kind='polyhaven' in upsert_object."}

        elif name == "upsert_object":
            # Prevent same-turn duplicate object names (e.g. two `pendant_lamps` calls on Turn 1) from overwriting each other!
            raw_nm = _safe_ident(str(args.get("name", f"Obj_{len(self.graph.objects) + 1}")))
            if raw_nm in self.seen_names_in_turn:
                k_idx = 2
                while f"{raw_nm}_{k_idx}" in self.seen_names_in_turn or f"{raw_nm}_{k_idx}" in self.graph.objects:
                    k_idx += 1
                args = dict(args)
                args["name"] = f"{raw_nm}_{k_idx}"
                raw_nm = args["name"]
            self.seen_names_in_turn.add(raw_nm)
            res = self.graph.apply_upsert_object(args)

        elif name == "place_array":
            res = self.graph.apply_place_array(args)

        elif name == "scatter_foliage":
            res = self.graph.apply_scatter_foliage(args)

        elif name == "remove_object":
            res = self.graph.apply_remove_object(str(args.get("name", "")))

        elif name == "render_and_critique":
            # Offload Hunyuan3D-2 to CPU RAM BEFORE spawning Blender Cycles so GPU VRAM never OOMs!
            offload_hunyuan_to_cpu(self.hunyuan_backend)
            self.render_count += 1
            code = self.graph.compile_to_python()
            cam_png = self.out_dir / f"{self.scene_id}_t{self.current_turn}_r{self.render_count}.png"
            top_png = self.out_dir / f"{self.scene_id}_t{self.current_turn}_r{self.render_count}_top.png"
            depth_png = self.out_dir / f"{self.scene_id}_t{self.current_turn}_r{self.render_count}_depth.png"
            bres = execute_headless_blender(
                code,
                render_out_path=cam_png,
                top_render_out_path=top_png,
                depth_render_out_path=depth_png,
                samples=self.render_samples,
                resolution=self.render_resolution,
                auto_light=False,
                timeout_s=90.0,
            )
            rb = evaluate_blender_scene_result(
                bres,
                spec=self.spec,
                use_image_embed=self.use_image_embed,
                use_dinov2=self.use_dinov2,
            )
            if self.render_count == 1:
                self.episode.turn1_score = rb.total
            if rb.total > self.episode.best_score or self.episode.best_result is None:
                self.episode.best_score = rb.total
                self.episode.best_turn = self.current_turn
                self.episode.best_code = code
                self.episode.best_result = bres
                self.episode.best_reward = rb
                self.episode.best_render_path = cam_png if bres.ok and cam_png.exists() else None

            colliding_pairs = (bres.diagnostics or {}).get("colliding_object_pairs", []) if bres.ok else []
            proj_boxes = (bres.diagnostics or {}).get("projected_boxes_2d", []) if bres.ok else []
            r_reproj, align_hints = compute_reprojection_alignment(proj_boxes, self.target_detections)
            notes: list[str] = list(align_hints)
            if bres.ok and cam_png.exists():
                cam_im = Image.open(cam_png).convert("RGB")
                top_im = Image.open(top_png).convert("RGB") if top_png.exists() else None
                vis_panel = make_three_panel_feedback_image(self.target_image, cam_im, top_im)
                notes.extend(compute_visual_diff_diagnostics(self.target_image, cam_im))

            res = {
                "ok": bres.ok,
                "error": bres.error[:200] if bres.error else None,
                "reward_total": round(rb.total, 4),
                "r_physics": round(rb.r_physics, 3),
                "r_camera_light": round(rb.r_camera_light, 3),
                "r_visual": round(rb.r_visual, 3),
                "r_reproj_2d": r_reproj,
                "collision_pairs_count": rb.collision_pairs,
                "colliding_object_pairs": colliding_pairs,
                "floating_ratio": round(rb.floating_ratio, 3),
                "camera_visible_ratio": round(rb.camera_visible_ratio, 3),
                "visual_notes": notes[:4],
            }

        elif name == "finish_scene":
            self.episode.finished = True
            res = {"ok": True, "status": "finished", "summary": str(args.get("summary", "Done"))}

        else:
            res = {"ok": False, "error": f"Unknown tool '{name}'."}

        self.episode.tool_calls.append({"turn": self.current_turn, "tool": name, "arguments": args, "result": res})
        return res, vis_panel


def run_atomic_agent_episode(
    generate_fn: Callable[[list[dict[str, Any]], list[Image.Image], int], str],
    session: AtomicSceneSession,
    instruction: str,
    geometry_prior: dict[str, Any],
    max_turns: int = 3,
    final_samples: int = 24,
    final_resolution: int = 512,
) -> AtomicEpisodeResult:
    """Run a multi-turn atomic-tool episode with metric 3D priors & 3-panel top-down visual refinement."""
    t0 = time.perf_counter()
    if geometry_prior.get("floor_rgb"):
        session.graph.prior_floor_rgb = _clamp_rgb(geometry_prior["floor_rgb"])
    if geometry_prior.get("wall_rgb"):
        session.graph.prior_wall_rgb = _clamp_rgb(geometry_prior["wall_rgb"])
    prior_text = format_geometry_prior_for_prompt(geometry_prior)

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": [{"type": "text", "text": ATOMIC_TOOL_SYSTEM_PROMPT}]},
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {
                    "type": "text",
                    "text": (
                        f"Scene description: {instruction}\n\n"
                        f"{prior_text}\n\n"
                        "Build the complete 3D scene using `set_environment`, `upsert_object` (use the pre-generated "
                        "`glb_path`s where listed, plus supporting furniture/lamps/props), and end Turn 1 with `render_and_critique`."
                    ),
                },
            ],
        },
    ]
    images: list[Image.Image] = [session.target_image]

    for turn in range(1, max_turns + 1):
        session.current_turn = turn
        session.seen_names_in_turn.clear()
        session.episode.num_turns = turn
        assistant_text = generate_fn(messages, images, turn)
        messages.append({"role": "assistant", "content": [{"type": "text", "text": assistant_text}]})

        calls = parse_atomic_tool_calls(assistant_text)
        if not calls:
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "Emit valid `<tool_call>` JSON blocks (`set_environment`, `upsert_object`, `render_and_critique`).",
                        }
                    ],
                }
            )
            continue

        # Auto-append `render_and_critique` if the agent modified the scene graph but forgot to render
        mutated = any(
            c["name"] in ("set_environment", "upsert_object", "place_array", "scatter_foliage", "remove_object")
            for c in calls
        )
        has_render_or_finish = any(c["name"] in ("render_and_critique", "finish_scene") for c in calls)
        if mutated and not has_render_or_finish:
            calls.append({"name": "render_and_critique", "arguments": {}})

        resp_blocks: list[str] = []
        latest_panel: Optional[Image.Image] = None
        for call in calls[:18]:
            res, panel = session.execute_call(call)
            resp_blocks.append(f"<tool_response>\n{json.dumps({'name': call['name'], 'result': res})}\n</tool_response>")
            if panel is not None:
                latest_panel = panel
            if session.episode.finished:
                break

        if session.episode.finished:
            break

        user_content: list[dict[str, Any]] = []
        if latest_panel is not None:
            user_content.append({"type": "image"})
            images.append(latest_panel)
            prompt_next = (
                "\n\nInspect `[1. TARGET PHOTO | 2. YOUR CAMERA RENDER | 3. TOP-DOWN BLUEPRINT]` and the metrics above. "
                "If `colliding_object_pairs` is non-empty, separate those objects in `xy` using `upsert_object`. "
                "Also refine `rot_z_deg`, `cam_loc`/`cam_target`, or lighting via `upsert_object` / `set_environment` "
                "followed by `render_and_critique`, or call `finish_scene` if well-aligned."
            )
        else:
            prompt_next = "\n\nNow place objects with `upsert_object` and call `render_and_critique`."
        user_content.append({"type": "text", "text": "\n".join(resp_blocks) + prompt_next})
        messages.append({"role": "user", "content": user_content})

    # Guarantee at least one render even if model never triggered render_and_critique
    if session.episode.best_result is None and session.graph.objects:
        session.execute_call({"name": "render_and_critique", "arguments": {}})

    # Final 512px render of the best-scoring scene graph state
    if session.episode.best_code and session.episode.best_result is not None and session.episode.best_result.ok:
        offload_hunyuan_to_cpu(session.hunyuan_backend)
        final_png = session.out_dir / f"{session.scene_id}_final_512.png"
        final_depth = session.out_dir / f"{session.scene_id}_final_512_depth.png"
        (session.out_dir / f"{session.scene_id}_best.py").write_text(session.episode.best_code, encoding="utf-8")
        fres = execute_headless_blender(
            session.episode.best_code,
            render_out_path=final_png,
            depth_render_out_path=final_depth,
            samples=final_samples,
            resolution=final_resolution,
            auto_light=False,
            timeout_s=90.0,
        )
        if fres.ok and final_png.exists():
            session.episode.best_result = fres
            session.episode.best_reward = evaluate_blender_scene_result(
                fres,
                spec=session.spec,
                use_image_embed=session.use_image_embed,
                use_dinov2=session.use_dinov2,
            )
            session.episode.best_score = session.episode.best_reward.total
            session.episode.best_render_path = final_png

    session.episode.runtime_s = round(time.perf_counter() - t0, 2)
    return session.episode
