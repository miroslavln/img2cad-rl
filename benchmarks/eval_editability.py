"""Phase S0.5 — Native Blender 4.2 Cycles Relighting & Scripted Editability Evaluation Suite.

Implements `docs/SOTA_HYBRID_PLAN.md` §3.3 and §4 (S0.5):
  1. Native Blender Cycles Two-Rig Relighting Evaluator (`evaluate_relighting_case`):
     - Renders Ground-Truth scene under Lighting Setup A (input view) and Held-Out Lighting Setup B (relit target).
     - Renders BOTH:
         (a) `end_to_end`: the reconstructed scene as-is with Lighting Setup B applied, and
         (b) `materials_only`: predicted materials applied onto Ground-Truth geometry under Lighting Setup B,
             isolating PBR material/albedo/roughness fidelity from 3D layout errors.
     - Computes CIE76 $L^*a^*b^*$ $\\Delta E^*_{ab}$, SSIM, and LPIPS distance (`0 = identical`).
  2. Scripted Single-Target Edit Verifier (`evaluate_scripted_edits`):
     - Executes 5 canonical single-target edits on a `DeclarativeSceneGraph`:
         `move_object`, `delete_object`, `recolor_object`, `swap_floor_material`, `change_sun_angle`.
     - Passes each edit iff:
         (i) the intended target object/region changes as expected,
         (ii) unrelated objects / out-of-target regions remain invariant, and
         (iii) 3D physics remains strictly valid (`collision_pairs == 0` and `floating_ratio == 0.0`).
  3. Scene Structure & Instancing Metric (`compute_structure_metrics`):
     - Measures share of expected objects represented as separate meshes (penalizing monolithic fused meshes),
       share of semantically named objects, and dimensional consistency across repeated-instance groups.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from pathlib import Path
import tempfile
from typing import Any, Optional, Sequence

import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter

from blender_env.headless_blender import BlenderSceneResult, execute_headless_blender
from blender_env.reward import compute_lpips_similarity
from blender_env.scene_graph_tools import DeclarativeSceneGraph


@dataclass
class LightingRigSpec:
    """Declarative Blender Cycles lighting rig (applied uniformly to GT and reconstructed scenes)."""

    hdri: str = "studio_small_09"
    hdri_strength: float = 0.75
    hdri_rot_z_deg: float = 0.0
    sun_energy: float = 3.5
    sun_rot_deg: tuple[float, float, float] = (48.0, -24.0, 32.0)
    sun_color: tuple[float, float, float] = (1.0, 0.96, 0.90)

    def to_override_python(self) -> str:
        """Emit Blender Python code overriding world HDRI, sun lamp, and disabling interior area/point fills
        so Setup B cleanly tests directional relighting & material BRDF response.
        """
        return (
            "\n# --- Relighting Rig Override ---\n"
            "import bpy, scene_lib as _sl_relight\n"
            "for _lo in list(bpy.data.objects):\n"
            "    if _lo.type == 'LIGHT':\n"
            "        bpy.data.objects.remove(_lo, do_unlink=True)\n"
            f"_sl_relight.set_hdri({self.hdri!r}, strength={self.hdri_strength}, "
            f"rotation_z_deg={self.hdri_rot_z_deg}, sun_energy={self.sun_energy}, "
            f"sun_rot_deg={self.sun_rot_deg})\n"
            "for _lo in bpy.data.objects:\n"
            "    if _lo.type == 'LIGHT' and _lo.data.type == 'SUN':\n"
            f"        _lo.data.color = {self.sun_color}\n"
        )


@dataclass
class RelightingMetrics:
    cie_delta_e: float
    ssim: float
    lpips_dist: Optional[float]

    def to_dict(self) -> dict[str, Optional[float]]:
        return {
            "cie_delta_e": round(self.cie_delta_e, 4),
            "ssim": round(self.ssim, 4),
            "lpips_dist": round(self.lpips_dist, 4) if self.lpips_dist is not None else None,
        }


def _srgb_to_cie_lab(img: Image.Image) -> np.ndarray:
    """Convert an sRGB PIL image to CIE 1976 `L*a*b*` (D65 whitepoint)."""
    srgb = np.asarray(img.convert("RGB"), dtype=np.float64) / 255.0
    lin = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    # sRGB (D65) -> XYZ
    m = np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ],
        dtype=np.float64,
    )
    xyz = lin @ m.T
    # Normalize by D65 reference white
    xyz_n = xyz / np.array([0.95047, 1.00000, 1.08883], dtype=np.float64)
    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0
    f = np.where(xyz_n > eps, np.cbrt(np.maximum(xyz_n, 0.0)), (kappa * xyz_n + 16.0) / 116.0)
    l_star = 116.0 * f[..., 1] - 16.0
    a_star = 500.0 * (f[..., 0] - f[..., 1])
    b_star = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([l_star, a_star, b_star], axis=-1)


def compute_relighting_image_metrics(render_img: Image.Image, gt_img: Image.Image, size: int = 256) -> RelightingMetrics:
    """Compute CIE $\\Delta E^*_{ab}$ (lower is better), SSIM (higher is better), and LPIPS distance (lower is better)."""
    a_pil = render_img.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
    b_pil = gt_img.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)

    lab_a = _srgb_to_cie_lab(a_pil)
    lab_b = _srgb_to_cie_lab(b_pil)
    delta_e = float(np.mean(np.linalg.norm(lab_a - lab_b, axis=-1)))

    a = np.asarray(a_pil, dtype=np.float64) / 255.0
    b = np.asarray(b_pil, dtype=np.float64) / 255.0
    c1, c2 = 0.01**2, 0.03**2
    ssim_chs = []
    for ch in range(3):
        x, y = a[..., ch], b[..., ch]
        mu_x = uniform_filter(x, size=11)
        mu_y = uniform_filter(y, size=11)
        sig_x2 = np.maximum(uniform_filter(x * x, size=11) - mu_x * mu_x, 0.0)
        sig_y2 = np.maximum(uniform_filter(y * y, size=11) - mu_y * mu_y, 0.0)
        sig_xy = uniform_filter(x * y, size=11) - mu_x * mu_y
        ssim_map = ((2.0 * mu_x * mu_y + c1) * (2.0 * sig_xy + c2)) / (
            (mu_x * mu_x + mu_y * mu_y + c1) * (sig_x2 + sig_y2 + c2)
        )
        ssim_chs.append(float(np.mean(ssim_map)))
    ssim_val = float(np.clip(np.mean(ssim_chs), 0.0, 1.0))

    lp_sim = compute_lpips_similarity(a_pil, b_pil, size=size)
    lp_dist = (1.0 - float(lp_sim)) if lp_sim is not None else None
    return RelightingMetrics(cie_delta_e=delta_e, ssim=ssim_val, lpips_dist=lp_dist)


def evaluate_relighting_case(
    gt_scene_script: str,
    pred_end_to_end_script: str,
    pred_materials_on_gt_geom_script: Optional[str] = None,
    setup_a: Optional[LightingRigSpec] = None,
    setup_b: Optional[LightingRigSpec] = None,
    out_dir: Optional[Path] = None,
    resolution: int = 256,
    samples: int = 16,
) -> dict[str, Any]:
    """Render GT under Setup A & Setup B, then evaluate both End-to-End and Materials-Only under Setup B."""
    rig_a = setup_a or LightingRigSpec(
        hdri="studio_small_09",
        hdri_strength=0.80,
        sun_energy=4.0,
        sun_rot_deg=(52.0, -28.0, 35.0),
        sun_color=(1.0, 0.97, 0.92),
    )
    rig_b = setup_b or LightingRigSpec(
        hdri="studio_small_09",
        hdri_strength=0.45,
        hdri_rot_z_deg=135.0,
        sun_energy=5.5,
        sun_rot_deg=(34.0, 42.0, -68.0),
        sun_color=(1.0, 0.86, 0.70),
    )

    with tempfile.TemporaryDirectory(prefix="eval_relight_") as td:
        work = Path(out_dir) if out_dir is not None else Path(td)
        work.mkdir(parents=True, exist_ok=True)

        gt_a_png = work / "gt_setup_a.png"
        gt_b_png = work / "gt_setup_b.png"
        e2e_b_png = work / "pred_e2e_setup_b.png"
        mat_b_png = work / "pred_mat_only_setup_b.png"

        res_gt_a = execute_headless_blender(
            bpy_code=gt_scene_script + rig_a.to_override_python(),
            render_out_path=gt_a_png,
            samples=samples,
            resolution=resolution,
        )
        res_gt_b = execute_headless_blender(
            bpy_code=gt_scene_script + rig_b.to_override_python(),
            render_out_path=gt_b_png,
            samples=samples,
            resolution=resolution,
        )
        if not res_gt_a.ok or not res_gt_b.ok:
            raise RuntimeError(f"GT relighting render failed: A={res_gt_a.error}, B={res_gt_b.error}")

        res_e2e_b = execute_headless_blender(
            bpy_code=pred_end_to_end_script + rig_b.to_override_python(),
            render_out_path=e2e_b_png,
            samples=samples,
            resolution=resolution,
        )
        if not res_e2e_b.ok:
            return {
                "ok": False,
                "error": res_e2e_b.error,
                "end_to_end": {"cie_delta_e": 100.0, "ssim": 0.0, "lpips_dist": 1.0},
                "materials_only": None,
            }

        gt_b_img = Image.open(gt_b_png).convert("RGB")
        e2e_metrics = compute_relighting_image_metrics(Image.open(e2e_b_png), gt_b_img, size=resolution)

        mat_metrics_dict: Optional[dict[str, Optional[float]]] = None
        if pred_materials_on_gt_geom_script is not None:
            res_mat_b = execute_headless_blender(
                bpy_code=pred_materials_on_gt_geom_script + rig_b.to_override_python(),
                render_out_path=mat_b_png,
                samples=samples,
                resolution=resolution,
            )
            if res_mat_b.ok:
                mat_m = compute_relighting_image_metrics(Image.open(mat_b_png), gt_b_img, size=resolution)
                mat_metrics_dict = mat_m.to_dict()

        return {
            "ok": True,
            "end_to_end": e2e_metrics.to_dict(),
            "materials_only": mat_metrics_dict,
            "input_photo_path": str(gt_a_png) if out_dir is not None else None,
            "gt_relit_path": str(gt_b_png) if out_dir is not None else None,
        }


# ---------------------------------------------------------------------------
# 2. Scripted Single-Target Edit Verifier (5 canonical edits)
# ---------------------------------------------------------------------------
def _boxes_by_name(res: BlenderSceneResult) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for entry in res.diagnostics.get("projected_boxes_2d", []):
        out[str(entry["name"])] = entry
    return out


def _mask_from_bbox_2d(bbox_2d: Sequence[int], h: int, w: int, pad_px: int = 6) -> np.ndarray:
    x1, y1, x2, y2 = bbox_2d
    px1 = max(0, int(round(x1 / 1000.0 * w)) - pad_px)
    py1 = max(0, int(round(y1 / 1000.0 * h)) - pad_px)
    px2 = min(w, int(round(x2 / 1000.0 * w)) + pad_px)
    py2 = min(h, int(round(y2 / 1000.0 * h)) + pad_px)
    m = np.zeros((h, w), dtype=bool)
    if px2 > px1 and py2 > py1:
        m[py1:py2, px1:px2] = True
    return m


def evaluate_scripted_edits(
    base_graph: DeclarativeSceneGraph,
    target_object_name: str,
    move_delta_xy: tuple[float, float] = (0.45, 0.0),
    recolor_rgb: tuple[float, float, float] = (0.85, 0.12, 0.15),
    new_floor_rgb: tuple[float, float, float] = (0.18, 0.22, 0.28),
    resolution: int = 192,
    samples: int = 8,
) -> dict[str, Any]:
    """Run all 5 single-target edits (`move`, `delete`, `recolor`, `swap_floor_material`, `change_sun_angle`)
    and verify target specificity, non-target invariance, and post-edit 3D physics validity.
    """
    if target_object_name not in base_graph.objects:
        raise KeyError(f"Target object '{target_object_name}' not found in DeclarativeSceneGraph: {list(base_graph.objects)}")

    with tempfile.TemporaryDirectory(prefix="eval_edits_") as td:
        work = Path(td)
        base_png = work / "base.png"
        base_res = execute_headless_blender(
            bpy_code=base_graph.compile_to_python(),
            render_out_path=base_png,
            samples=samples,
            resolution=resolution,
        )
        if not base_res.ok:
            return {"ok": False, "edit_pass_rate": 0.0, "error": base_res.error, "edits": {}}

        base_arr = np.asarray(Image.open(base_png).convert("RGB"), dtype=np.float32) / 255.0
        base_boxes = _boxes_by_name(base_res)
        other_names = [nm for nm in base_boxes if not (nm == target_object_name or nm.startswith(target_object_name + "_"))]
        tgt_box_entries = [b for nm, b in base_boxes.items() if nm == target_object_name or nm.startswith(target_object_name + "_")]

        h, w = base_arr.shape[:2]
        tgt_mask = np.zeros((h, w), dtype=bool)
        for tb in tgt_box_entries:
            tgt_mask |= _mask_from_bbox_2d(tb["bbox_2d"], h, w, pad_px=8)
        far_mask = np.ones((h, w), dtype=bool)
        for tb in tgt_box_entries:
            far_mask &= ~_mask_from_bbox_2d(tb["bbox_2d"], h, w, pad_px=24)

        edits_out: dict[str, dict[str, Any]] = {}

        def _physics_valid(r: BlenderSceneResult) -> bool:
            return r.ok and r.collision_pairs == 0 and r.floating_ratio == 0.0

        def _others_unmoved(r: BlenderSceneResult) -> bool:
            cur_b = _boxes_by_name(r)
            for onm in other_names:
                if onm not in cur_b:
                    return False
                ox0, oy0 = base_boxes[onm]["xy"]
                ox1, oy1 = cur_b[onm]["xy"]
                if abs(ox1 - ox0) > 1e-2 or abs(oy1 - oy0) > 1e-2:
                    return False
            return True

        # Edit 1: Move target object (disable auto_resolve_collisions so colliding edits cannot silently hide!)
        g_move = copy.deepcopy(base_graph)
        g_move.auto_resolve_collisions = False
        orig_xy = g_move.objects[target_object_name]["xy"]
        g_move.apply_upsert_object(
            {
                "name": target_object_name,
                "xy": [orig_xy[0] + move_delta_xy[0], orig_xy[1] + move_delta_xy[1]],
            }
        )
        p_move = work / "move.png"
        r_move = execute_headless_blender(g_move.compile_to_python(), render_out_path=p_move, samples=samples, resolution=resolution)
        move_boxes = _boxes_by_name(r_move) if r_move.ok else {}
        t_after = [b for nm, b in move_boxes.items() if nm == target_object_name or nm.startswith(target_object_name + "_")]
        moved_dist = 0.0
        if tgt_box_entries and t_after:
            moved_dist = float(
                np.hypot(
                    t_after[0]["xy"][0] - tgt_box_entries[0]["xy"][0],
                    t_after[0]["xy"][1] - tgt_box_entries[0]["xy"][1],
                )
            )
        move_pass = _physics_valid(r_move) and _others_unmoved(r_move) and (moved_dist >= 0.5 * np.hypot(*move_delta_xy))
        edits_out["move_object"] = {
            "passed": bool(move_pass),
            "moved_dist_m": round(moved_dist, 4),
            "physics_valid": _physics_valid(r_move),
            "others_unmoved": _others_unmoved(r_move) if r_move.ok else False,
        }

        # Edit 2: Delete target object
        g_del = copy.deepcopy(base_graph)
        g_del.auto_resolve_collisions = False
        g_del.apply_remove_object(target_object_name)
        p_del = work / "delete.png"
        r_del = execute_headless_blender(g_del.compile_to_python(), render_out_path=p_del, samples=samples, resolution=resolution)
        del_arr = np.asarray(Image.open(p_del).convert("RGB"), dtype=np.float32) / 255.0 if r_del.ok else base_arr
        del_inside = float(np.mean(np.abs(del_arr[tgt_mask] - base_arr[tgt_mask]))) if np.any(tgt_mask) else 0.0
        del_outside = float(np.mean(np.abs(del_arr[far_mask] - base_arr[far_mask]))) if np.any(far_mask) else 1.0
        still_present = any(
            nm == target_object_name or nm.startswith(target_object_name + "_") for nm in r_del.object_names
        )
        del_pass = _physics_valid(r_del) and (not still_present) and _others_unmoved(r_del) and (del_inside > del_outside + 0.015)
        edits_out["delete_object"] = {
            "passed": bool(del_pass),
            "inside_diff": round(del_inside, 4),
            "outside_diff": round(del_outside, 4),
            "physics_valid": _physics_valid(r_del),
        }

        # Edit 3: Recolor target object
        g_col = copy.deepcopy(base_graph)
        g_col.auto_resolve_collisions = False
        g_col.apply_upsert_object({"name": target_object_name, "color_rgb": list(recolor_rgb)})
        p_col = work / "recolor.png"
        r_col = execute_headless_blender(g_col.compile_to_python(), render_out_path=p_col, samples=samples, resolution=resolution)
        col_arr = np.asarray(Image.open(p_col).convert("RGB"), dtype=np.float32) / 255.0 if r_col.ok else base_arr
        col_inside = float(np.mean(np.abs(col_arr[tgt_mask] - base_arr[tgt_mask]))) if np.any(tgt_mask) else 0.0
        col_outside = float(np.mean(np.abs(col_arr[far_mask] - base_arr[far_mask]))) if np.any(far_mask) else 1.0
        col_pass = _physics_valid(r_col) and _others_unmoved(r_col) and (col_inside > 0.025) and (col_outside < min(0.03, col_inside * 0.5))
        edits_out["recolor_object"] = {
            "passed": bool(col_pass),
            "inside_diff": round(col_inside, 4),
            "outside_diff": round(col_outside, 4),
            "physics_valid": _physics_valid(r_col),
        }

        # Edit 4: Swap floor material
        g_flr = copy.deepcopy(base_graph)
        g_flr.auto_resolve_collisions = False
        g_flr.apply_set_environment({"floor_tex": "patterned_slate_tiles", "floor_rgb": list(new_floor_rgb)})
        p_flr = work / "floor.png"
        r_flr = execute_headless_blender(g_flr.compile_to_python(), render_out_path=p_flr, samples=samples, resolution=resolution)
        flr_arr = np.asarray(Image.open(p_flr).convert("RGB"), dtype=np.float32) / 255.0 if r_flr.ok else base_arr
        flr_diff = float(np.mean(np.abs(flr_arr - base_arr)))
        flr_pass = _physics_valid(r_flr) and _others_unmoved(r_flr) and (flr_diff > 0.015)
        edits_out["swap_floor_material"] = {
            "passed": bool(flr_pass),
            "global_rgb_diff": round(flr_diff, 4),
            "physics_valid": _physics_valid(r_flr),
        }

        # Edit 5: Change sun / directional lighting
        g_sun = copy.deepcopy(base_graph)
        g_sun.auto_resolve_collisions = False
        g_sun.apply_set_environment({"sun_energy": 6.5, "hdri_strength": 0.15, "window_light_energy": 40.0})
        sun_code = g_sun.compile_to_python() + "\nimport scene_lib as _sl_sun\n_sl_sun.set_hdri('studio_small_09', strength=0.15, sun_energy=7.5, sun_rot_deg=(28, 52, -75))\n"
        p_sun = work / "sun.png"
        r_sun = execute_headless_blender(sun_code, render_out_path=p_sun, samples=samples, resolution=resolution)
        sun_arr = np.asarray(Image.open(p_sun).convert("RGB"), dtype=np.float32) / 255.0 if r_sun.ok else base_arr
        sun_diff = float(np.mean(np.abs(sun_arr - base_arr)))
        sun_pass = _physics_valid(r_sun) and _others_unmoved(r_sun) and (sun_diff > 0.015)
        edits_out["change_sun_angle"] = {
            "passed": bool(sun_pass),
            "global_rgb_diff": round(sun_diff, 4),
            "physics_valid": _physics_valid(r_sun),
        }

        pass_rate = sum(1 for v in edits_out.values() if v["passed"]) / float(len(edits_out))
        return {
            "ok": True,
            "edit_pass_rate": round(pass_rate, 4),
            "passed_count": sum(1 for v in edits_out.values() if v["passed"]),
            "total_edits": len(edits_out),
            "edits": edits_out,
        }


# ---------------------------------------------------------------------------
# 3. Structure & Instancing Share
# ---------------------------------------------------------------------------
def compute_structure_metrics(
    non_structural_object_names: Sequence[str],
    expected_object_count: int,
    instance_groups: Optional[dict[str, Sequence[tuple[str, float]]]] = None,
) -> dict[str, float]:
    """Evaluate scene modularity (`separate_object_share`, `named_semantic_share`, `instance_consistency`).

    Args:
        non_structural_object_names: List of distinct movable object/assembly root names in the Blender scene.
        expected_object_count: Ground-truth number of movable foreground objects.
        instance_groups: Optional mapping `group_id -> [(source_id, height_m), ...]` for repeated chairs/stools.
    """
    roots = sorted({nm.split("_", 1)[0] for nm in non_structural_object_names if nm.strip()})
    n_roots = len(roots)
    if expected_object_count <= 0:
        sep_share = 1.0 if n_roots == 0 else 0.0
    elif n_roots <= 1 and expected_object_count > 1:
        # Monolithic fused single-mesh soup gets strict penalty
        sep_share = 1.0 / float(expected_object_count)
    else:
        sep_share = min(1.0, n_roots / float(expected_object_count))

    generic_prefixes = ("mesh", "cube", "cylinder", "sphere", "object", "part", "node", "geom")
    if n_roots == 0:
        named_share = 0.0 if expected_object_count > 0 else 1.0
    else:
        named_ok = sum(
            1
            for r in roots
            if not any(r.lower() == gp or r.lower().startswith(gp + ".") or r.lower().startswith(gp + "0") for gp in generic_prefixes)
        )
        named_share = named_ok / float(n_roots)

    inst_score = 1.0
    if instance_groups:
        g_scores: list[float] = []
        for _gid, members in instance_groups.items():
            if len(members) < 2:
                continue
            sources = [m[0] for m in members]
            heights = np.asarray([float(m[1]) for m in members], dtype=np.float64)
            dominant_src_frac = max(sources.count(s) for s in set(sources)) / float(len(sources))
            cv_h = float(np.std(heights) / max(float(np.mean(heights)), 1e-4))
            size_consistency = float(np.clip(1.0 - 5.0 * cv_h, 0.0, 1.0))
            g_scores.append(0.6 * dominant_src_frac + 0.4 * size_consistency)
        if g_scores:
            inst_score = float(np.mean(g_scores))

    return {
        "separate_object_share": round(float(sep_share), 4),
        "named_semantic_share": round(float(named_share), 4),
        "instance_consistency_score": round(float(inst_score), 4),
    }
