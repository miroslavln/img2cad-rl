"""Phase 9: True Tool-Calling VLM Agent Runtime (Image -> Hunyuan3D-2 + PBR Textures + Blender 4.2).

The VLM autonomously orchestrates 3D scene reconstruction via native Qwen2.5-VL `<tool_call>` blocks:
  1. `generate_3d_asset(name, bbox_2d, target_height_m, paint_texture=True)`
     -> Crops the target photo at `bbox_2d` (0..1000), removes background via `rembg`, and runs
        real `Tencent/Hunyuan3D-2` (+ PBR texture painting) to produce a cached `.glb` mesh.
  2. `generate_pbr_texture(name, material_prompt, base_color_rgb, roughness=0.45, metallic=0.0)`
     -> Resolves/caches a matching CC0 Poly Haven PBR texture set (albedo/roughness/normal) and
        returns exact `sl.pbr_mat(...)` parameters.
  3. `render_blender_scene(python_code, resolution=384, samples=16)`
     -> Executes the agent's `scene_lib` Blender 4.2 AgX Cycles script, scores physics/camera/visual
        fidelity against the target image, and feeds the side-by-side `[Target | Render]` image back
        into the agent's next turn for visual self-refinement.
  4. `finish_scene(summary)`
     -> Ends the episode and triggers the final 512px AgX Cycles render.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import re
import time
from typing import Any, Callable, Optional

from PIL import Image

from .dataset import BLENDER_SYSTEM_PROMPT
from .headless_blender import BlenderSceneResult, execute_headless_blender
from .refiner import make_side_by_side_image
from .reward import BlenderRewardBreakdown, BlenderSceneSpec, _extract_python_code, evaluate_blender_scene_result
from .scene_lib import POLYHAVEN_TEXTURES

# ---------------------------------------------------------------------------
# Tool Schemas & System Prompt (Qwen2.5-VL native `<tool_call>` JSON format)
# ---------------------------------------------------------------------------

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "generate_3d_asset",
            "description": (
                "Crop a freestanding hero object (furniture, sculpture, lamp, plant, table, chair, sofa, bed) "
                "from the target photo using its 2D bounding box and generate a textured 3D `.glb` mesh with Hunyuan3D-2."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Short snake_case asset name, e.g. 'oak_dining_table'."},
                    "bbox_2d": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "minItems": 4,
                        "maxItems": 4,
                        "description": "[x1, y1, x2, y2] integer coordinates in [0, 1000] (top-left to bottom-right).",
                    },
                    "target_height_m": {
                        "type": "number",
                        "description": "Estimated real-world height of the object in meters (e.g. 0.76 for table, 0.85 for chair).",
                    },
                    "paint_texture": {
                        "type": "boolean",
                        "description": "Whether to run Hunyuan3D-2 PBR texture painting (default true).",
                    },
                },
                "required": ["name", "bbox_2d", "target_height_m"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_pbr_texture",
            "description": (
                "Fetch/configure a photorealistic PBR material (albedo, roughness, normal map) matching a surface "
                "in the target photo (floor, wall, stone, wood, fabric, brick, concrete, terracotta, marble, leather)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Material variable name, e.g. 'slate_floor' or 'warm_plaster'."},
                    "material_prompt": {"type": "string", "description": "Short description of the surface, e.g. 'dark grey slate floor tiles'."},
                    "base_color_rgb": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 3,
                        "maxItems": 3,
                        "description": "Normalized RGB color [r, g, b] in [0.0, 1.0].",
                    },
                    "roughness": {"type": "number", "description": "Surface roughness in [0.05, 0.95]."},
                    "metallic": {"type": "number", "description": "Metallic factor in [0.0, 1.0]."},
                },
                "required": ["name", "material_prompt", "base_color_rgb"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "render_blender_scene",
            "description": (
                "Execute a complete Blender 4.2 `scene_lib` Python script (`import scene_lib as sl`) using the "
                "generated `.glb` assets (`sl.place_glb`) and PBR materials (`sl.pbr_mat`), render with AgX Cycles, "
                "and inspect the resulting render alongside physics/camera/visual feedback."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "python_code": {
                        "type": "string",
                        "description": "Complete executable Python script starting with `import scene_lib as sl`.",
                    },
                },
                "required": ["python_code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish_scene",
            "description": "Call when the rendered Blender scene closely matches the target photo with zero collisions.",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {"type": "string", "description": "Brief summary of the reconstructed 3D scene."},
                },
                "required": ["summary"],
            },
        },
    },
]

TOOL_AGENT_SYSTEM_PROMPT = (
    "You are an autonomous 3D Technical Artist Agent that reconstructs photorealistic 3D Blender 4.2 scenes "
    "from a target photograph by calling external 3D/PBR/Blender tools.\n\n"
    "Available Tools:\n"
    + "\n".join(
        f"- `{t['function']['name']}({', '.join(t['function']['parameters']['properties'].keys())})`: "
        f"{t['function']['description']}"
        for t in TOOL_SCHEMAS
    )
    + "\n\nTo call one or more tools, output one or more XML blocks in this exact format:\n"
    "<tool_call>\n"
    '{"name": "tool_name", "arguments": {...}}\n'
    "</tool_call>\n\n"
    "Workflow:\n"
    "1. First turn: Inspect the target photo and emit `generate_3d_asset` calls for the 2-4 most prominent "
    "freestanding hero objects (with accurate `bbox_2d` in 0..1000 and `target_height_m`), plus `generate_pbr_texture` "
    "calls for the main floor and wall materials.\n"
    "2. Second turn: Once tool responses return the exact `.glb` paths and PBR texture IDs, call "
    "`render_blender_scene` with a clean `import scene_lib as sl` script that places the generated `.glb`s via "
    "`sl.place_glb(...)`, builds the room/windows/drapes/lighting, and matches the camera framing.\n"
    "3. Refinement turn(s): Inspect the side-by-side `[TARGET | RENDER]` image and physics/camera metrics. "
    "Fix any collisions, framing, lighting, or missing props via `render_blender_scene` (or generate additional "
    "assets), then call `finish_scene`.\n\n"
    "Blender `scene_lib` (`sl`) Reference:\n"
    + BLENDER_SYSTEM_PROMPT.split("Available `scene_lib` (`sl`) API:\n", 1)[-1]
)

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)

# Semantic keyword -> verified Poly Haven PBR texture lookup
_PBR_KEYWORD_MAP: tuple[tuple[tuple[str, ...], str], ...] = (
    (("slate", "dark tile", "flagstone"), "patterned_slate_tiles"),
    (("stone", "limestone", "courtyard", "cobble", "plaza"), "monastery_stone_floor"),
    (("brick", "masonry", "loft"), "brick_4"),
    (("terracotta", "clay tile", "mediterranean", "spanish"), "terracotta_floor_tiles"),
    (("marble", "quartz", "countertop"), "marble_01"),
    (("granite", "plinth", "basalt"), "granite_tile"),
    (("concrete", "cement", "industrial", "gallery"), "concrete_floor_02"),
    (("walnut", "dark wood", "mahogany"), "dark_wood"),
    (("deck", "patio", "cedar", "planks"), "wood_floor_deck"),
    (("wood", "oak", "hardwood", "parquet", "timber"), "wood_floor"),
    (("leather", "cognac"), "fabric_leather_01"),
    (("fabric", "linen", "upholster", "rug", "carpet", "velvet"), "fabric_pattern_07"),
    (("grey plaster", "gray plaster", "stucco"), "grey_plaster"),
    (("clay plaster", "warm plaster", "beige plaster", "earth"), "clay_plaster"),
    (("plaster", "wall", "paint", "drywall"), "plastered_wall"),
)


def resolve_polyhaven_texture(material_prompt: str) -> str:
    """Deterministically map a natural-language surface description to a verified CC0 Poly Haven PBR texture."""
    low = material_prompt.lower()
    for tex in POLYHAVEN_TEXTURES:
        if tex in low:
            return tex
    for keywords, tex in _PBR_KEYWORD_MAP:
        if any(kw in low for kw in keywords):
            return tex
    return "plastered_wall"


def _clean_extracted_code(code: str) -> str:
    """Unescape JSON-encoded Python code and strip wrapper tags like `<code>` or markdown fences."""
    s = code.strip()
    if "\\n" in s and "\n" not in s:
        s = s.replace("\\n", "\n").replace('\\"', '"').replace("\\'", "'").replace("\\\\", "\\")
    else:
        s = s.replace("\\n", "\n").replace('\\"', '"')
    s = re.sub(r"^<code>\s*", "", s)
    s = re.sub(r"\s*</code>$", "", s)
    if "```" in s:
        s = _extract_python_code(s)
    # Trim any trailing JSON closing tokens if truncated
    s = re.sub(r'"\s*\}\s*\}\s*(?:</tool_call>)?\s*$', "", s).strip()
    return s


def parse_tool_calls(text: str) -> list[dict[str, Any]]:
    """Extract structured `<tool_call>{...}</tool_call>` calls from VLM output (with tolerant JSON fallback)."""
    calls: list[dict[str, Any]] = []
    for m in _TOOL_CALL_RE.finditer(text):
        raw_json = m.group(1).strip()
        try:
            obj = json.loads(raw_json)
            if isinstance(obj, dict) and "name" in obj:
                args = obj.get("arguments", {})
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except Exception:
                        args = {}
                if obj["name"] == "render_blender_scene" and isinstance(args, dict) and "python_code" in args:
                    args["python_code"] = _clean_extracted_code(str(args["python_code"]))
                calls.append({"name": str(obj["name"]), "arguments": args if isinstance(args, dict) else {}})
                continue
        except Exception:
            pass
        # Tolerant recovery for unescaped newlines / quotes inside `python_code` in `render_blender_scene`
        if '"render_blender_scene"' in raw_json:
            code_m = re.search(r'"python_code"\s*:\s*"(.*)', raw_json, re.DOTALL)
            if code_m:
                calls.append(
                    {"name": "render_blender_scene", "arguments": {"python_code": _clean_extracted_code(code_m.group(1))}}
                )

    # Fallback 1: unclosed `<tool_call>` containing `render_blender_scene` + `"python_code"`
    if not calls and '"render_blender_scene"' in text:
        code_m = re.search(r'"python_code"\s*:\s*"(.*)', text, re.DOTALL)
        if code_m:
            calls.append(
                {"name": "render_blender_scene", "arguments": {"python_code": _clean_extracted_code(code_m.group(1))}}
            )

    # Fallback 2: fenced ```python ... ``` block (never pass raw `<tool_call>` XML into Blender!)
    if not calls and "import scene_lib" in text and "<tool_call>" not in text:
        code = _extract_python_code(text)
        if code.strip():
            calls.append({"name": "render_blender_scene", "arguments": {"python_code": code}})
    return calls


# ---------------------------------------------------------------------------
# Lazy Hunyuan3D-2 Backend (stays loaded in VRAM alongside 4-bit 7B VLM!)
# ---------------------------------------------------------------------------

class Hunyuan3DToolBackend:
    """Lazy-loading wrapper around Tencent/Hunyuan3D-2 + `rembg` with SSD caching and mock fallback."""

    def __init__(self, cache_dir: Path, use_mini: bool = False, mock_mode: bool = False) -> None:
        self.cache_dir = Path(cache_dir)
        self.crops_dir = self.cache_dir / "crops"
        self.glbs_dir = self.cache_dir / "glbs"
        self.crops_dir.mkdir(parents=True, exist_ok=True)
        self.glbs_dir.mkdir(parents=True, exist_ok=True)
        self.use_mini = use_mini
        self.mock_mode = mock_mode
        self._rembg_session: Any = None
        self._rembg_remove: Any = None
        self._shape_pipe: Any = None
        self._paint_pipe: Any = None
        self._loaded = False

    def _ensure_loaded(self, need_paint: bool = True) -> None:
        if self.mock_mode or self._loaded:
            return
        try:
            from rembg import new_session, remove as _rm

            self._rembg_session = new_session("u2net")
            self._rembg_remove = _rm
        except Exception:
            self._rembg_remove = None

        from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

        order = (
            (("tencent/Hunyuan3D-2mini", "hunyuan3d-dit-v2-mini-turbo"), ("tencent/Hunyuan3D-2", "hunyuan3d-dit-v2-0"))
            if self.use_mini
            else (("tencent/Hunyuan3D-2", "hunyuan3d-dit-v2-0"), ("tencent/Hunyuan3D-2mini", "hunyuan3d-dit-v2-mini-turbo"))
        )
        for mid, sub in order:
            try:
                self._shape_pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(mid, subfolder=sub)
                break
            except Exception:
                continue
        if self._shape_pipe is None:
            self._shape_pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained("tencent/Hunyuan3D-2")

        if need_paint:
            try:
                from hy3dgen.texgen import Hunyuan3DPaintPipeline

                self._paint_pipe = Hunyuan3DPaintPipeline.from_pretrained("tencent/Hunyuan3D-2")
            except Exception as exc:
                print(f"[Hunyuan3DToolBackend] Paint pipeline unavailable ({exc}); using shape-only.")
                self._paint_pipe = None
        self._loaded = True

    def generate_glb_from_bbox(
        self,
        scene_id: str,
        target_image: Image.Image,
        name: str,
        bbox_2d: list[int],
        target_height_m: float,
        paint_texture: bool = True,
    ) -> dict[str, Any]:
        safe_name = re.sub(r"[^a-zA-Z0-9_]+", "_", name).strip("_") or "asset"
        if not isinstance(bbox_2d, (list, tuple)) or len(bbox_2d) != 4:
            return {"ok": False, "error": f"Invalid bbox_2d={bbox_2d}; expected 4 integers in [0, 1000]."}
        x1, y1, x2, y2 = [max(0, min(1000, int(v))) for v in bbox_2d]
        if x2 <= x1 + 10 or y2 <= y1 + 10:
            return {"ok": False, "error": f"Degenerate bbox_2d={[x1, y1, x2, y2]}."}

        sig = hashlib.md5(f"{scene_id}:{safe_name}:{x1},{y1},{x2},{y2}:{paint_texture}".encode()).hexdigest()[:8]
        crop_path = self.crops_dir / f"{scene_id}_{safe_name}_{sig}.png"
        glb_path = self.glbs_dir / f"{scene_id}_{safe_name}_{sig}.glb"

        # Fast path: reuse cached GLB if already generated
        if glb_path.exists() and glb_path.stat().st_size > 1024:
            return {
                "ok": True,
                "cached": True,
                "name": safe_name,
                "glb_path": str(glb_path),
                "target_height_m": round(float(target_height_m), 2),
                "bbox_2d": [x1, y1, x2, y2],
                "usage_hint": (
                    f'sl.place_glb("{glb_path}", name="{safe_name.title()}", '
                    f"xy=(x, y), z_base=0.0, target_height={round(float(target_height_m), 2)}, rot_z_deg=0)"
                ),
            }

        # Crop target image with 3% padding
        w, h = target_image.size
        px1 = max(0, int((x1 / 1000.0 - 0.03) * w))
        py1 = max(0, int((y1 / 1000.0 - 0.03) * h))
        px2 = min(w, int((x2 / 1000.0 + 0.03) * w))
        py2 = min(h, int((y2 / 1000.0 + 0.03) * h))
        crop = target_image.convert("RGB").crop((px1, py1, px2, py2))

        if self.mock_mode:
            # Lightweight unit-test mode: write a valid minimal glTF/GLB placeholder or return mock path
            crop.convert("RGBA").save(crop_path)
            glb_path.write_bytes(b"glTF" + b"\x00" * 2048)
            return {
                "ok": True,
                "mock": True,
                "name": safe_name,
                "glb_path": str(glb_path),
                "target_height_m": round(float(target_height_m), 2),
                "bbox_2d": [x1, y1, x2, y2],
                "usage_hint": (
                    f'sl.place_glb("{glb_path}", name="{safe_name.title()}", '
                    f"xy=(x, y), z_base=0.0, target_height={round(float(target_height_m), 2)}, rot_z_deg=0)"
                ),
            }

        self._ensure_loaded(need_paint=paint_texture)
        if self._rembg_remove is not None:
            try:
                crop = self._rembg_remove(crop, session=self._rembg_session).convert("RGBA")
            except Exception:
                crop = crop.convert("RGBA")
        else:
            crop = crop.convert("RGBA")
        crop.save(crop_path)

        t0 = time.perf_counter()
        mesh = self._shape_pipe(image=crop, num_inference_steps=20)[0]
        try:
            from hy3dgen.shapegen import DegenerateFaceRemover, FaceReducer, FloaterRemover

            mesh = FloaterRemover()(mesh)
            mesh = DegenerateFaceRemover()(mesh)
            mesh = FaceReducer()(mesh, max_facenum=20000)
        except Exception:
            pass
        painted = False
        if paint_texture and self._paint_pipe is not None:
            try:
                mesh = self._paint_pipe(mesh, image=crop.convert("RGB"))
                painted = True
            except Exception as exc:
                print(f"[Hunyuan3DToolBackend] Paint warn on {safe_name}: {exc}")
        mesh.export(str(glb_path))
        dt = round(time.perf_counter() - t0, 1)
        return {
            "ok": True,
            "painted": painted,
            "runtime_s": dt,
            "name": safe_name,
            "glb_path": str(glb_path),
            "target_height_m": round(float(target_height_m), 2),
            "bbox_2d": [x1, y1, x2, y2],
            "usage_hint": (
                f'sl.place_glb("{glb_path}", name="{safe_name.title()}", '
                f"xy=(x, y), z_base=0.0, target_height={round(float(target_height_m), 2)}, rot_z_deg=0)"
            ),
        }


# ---------------------------------------------------------------------------
# Episode State & Tool Dispatcher
# ---------------------------------------------------------------------------

@dataclass
class ToolEpisodeResult:
    scene_id: str
    finished: bool = False
    summary: str = ""
    num_turns: int = 0
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    generated_glbs: list[dict[str, Any]] = field(default_factory=list)
    generated_materials: list[dict[str, Any]] = field(default_factory=list)
    best_code: str = ""
    best_score: float = -1.0
    best_result: Optional[BlenderSceneResult] = None
    best_reward: Optional[BlenderRewardBreakdown] = None
    best_render_path: Optional[Path] = None
    turn1_score: float = 0.0
    runtime_s: float = 0.0


class SceneToolSession:
    """Stateful tool-execution sandbox for a single Image -> Blender scene episode."""

    def __init__(
        self,
        scene_id: str,
        target_image: Image.Image,
        spec: BlenderSceneSpec,
        out_dir: Path,
        hunyuan_backend: Hunyuan3DToolBackend,
        render_samples: int = 16,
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
        self.render_step = 0
        self.episode = ToolEpisodeResult(scene_id=scene_id)

    def execute_call(self, call: dict[str, Any]) -> tuple[dict[str, Any], Optional[Image.Image]]:
        """Execute one parsed tool call. Returns `(json_result, optional_visual_feedback_image)`."""
        name = str(call.get("name", ""))
        args = call.get("arguments", {}) or {}
        visual_img: Optional[Image.Image] = None

        if name == "generate_3d_asset":
            res = self.hunyuan_backend.generate_glb_from_bbox(
                scene_id=self.scene_id,
                target_image=self.target_image,
                name=str(args.get("name", "hero_asset")),
                bbox_2d=args.get("bbox_2d", [250, 250, 750, 750]),
                target_height_m=float(args.get("target_height_m", 0.85)),
                paint_texture=bool(args.get("paint_texture", True)),
            )
            if res.get("ok"):
                self.episode.generated_glbs.append(res)

        elif name == "generate_pbr_texture":
            mat_name = re.sub(r"[^a-zA-Z0-9_]+", "_", str(args.get("name", "surface_mat"))).strip("_") or "surface_mat"
            mat_prompt = str(args.get("material_prompt", "plaster wall"))
            rgb = args.get("base_color_rgb", [0.8, 0.78, 0.74])
            if not isinstance(rgb, (list, tuple)) or len(rgb) != 3:
                rgb = [0.8, 0.78, 0.74]
            rgb_clean = [round(max(0.02, min(0.98, float(c))), 3) for c in rgb]
            rough = round(max(0.05, min(0.95, float(args.get("roughness", 0.45)))), 2)
            metal = round(max(0.0, min(1.0, float(args.get("metallic", 0.0)))), 2)
            tex_id = resolve_polyhaven_texture(mat_prompt)
            res = {
                "ok": True,
                "name": mat_name,
                "polyhaven_tex": tex_id,
                "base_color_rgb": rgb_clean,
                "roughness": rough,
                "metallic": metal,
                "usage_hint": (
                    f'm_{mat_name} = sl.pbr_mat("{mat_name}", color={tuple(rgb_clean)}, '
                    f'metallic={metal}, roughness={rough}, polyhaven_tex="{tex_id}", uv_scale=1.0, tint_strength=0.35)'
                ),
            }
            self.episode.generated_materials.append(res)

        elif name == "render_blender_scene":
            self.render_step += 1
            raw_code = str(args.get("python_code", ""))
            code = _extract_python_code(raw_code) if "```" in raw_code else raw_code
            png_path = self.out_dir / f"{self.scene_id}_render_{self.render_step}.png"
            depth_path = self.out_dir / f"{self.scene_id}_render_{self.render_step}_depth.png"
            bres = execute_headless_blender(
                code,
                render_out_path=png_path,
                depth_render_out_path=depth_path,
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
            if self.render_step == 1:
                self.episode.turn1_score = rb.total
            if rb.total > self.episode.best_score or self.episode.best_result is None:
                self.episode.best_score = rb.total
                self.episode.best_code = code
                self.episode.best_result = bres
                self.episode.best_reward = rb
                self.episode.best_render_path = png_path if bres.ok and png_path.exists() else None
            if bres.ok and png_path.exists():
                rendered_im = Image.open(png_path).convert("RGB")
                visual_img = make_side_by_side_image(self.target_image, rendered_im)
            res = {
                "ok": bres.ok,
                "error": (bres.error[:240] if bres.error else None),
                "reward_total": round(rb.total, 4),
                "r_physics": round(rb.r_physics, 3),
                "r_camera_light": round(rb.r_camera_light, 3),
                "r_visual": round(rb.r_visual, 3),
                "collision_pairs": rb.collision_pairs,
                "floating_ratio": round(rb.floating_ratio, 3),
                "camera_visible_ratio": round(rb.camera_visible_ratio, 3),
                "render_path": str(png_path) if bres.ok and png_path.exists() else None,
            }

        elif name == "finish_scene":
            self.episode.finished = True
            self.episode.summary = str(args.get("summary", "Scene complete."))
            res = {"ok": True, "status": "finished", "summary": self.episode.summary}

        else:
            res = {"ok": False, "error": f"Unknown tool '{name}'. Use generate_3d_asset, generate_pbr_texture, render_blender_scene, or finish_scene."}

        self.episode.tool_calls.append({"tool": name, "arguments": args, "result": res})
        return res, visual_img


def run_tool_agent_episode(
    generate_fn: Callable[[list[dict[str, Any]], list[Image.Image]], str],
    session: SceneToolSession,
    instruction: str,
    max_turns: int = 4,
    final_samples: int = 24,
    final_resolution: int = 512,
) -> ToolEpisodeResult:
    """Run a full multi-turn tool-calling episode where the VLM drives Hunyuan3D-2 + PBR + Blender."""
    t0 = time.perf_counter()
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": [{"type": "text", "text": TOOL_AGENT_SYSTEM_PROMPT}]},
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {
                    "type": "text",
                    "text": (
                        f"Target scene description: {instruction}\n\n"
                        "Reconstruct this photograph as a 3D Blender scene using your tools. "
                        "Start by calling `generate_3d_asset` for the 2-4 main freestanding hero objects and "
                        "`generate_pbr_texture` for the primary floor/wall materials."
                    ),
                },
            ],
        },
    ]
    images: list[Image.Image] = [session.target_image]

    for turn in range(1, max_turns + 1):
        session.episode.num_turns = turn
        assistant_text = generate_fn(messages, images)
        messages.append({"role": "assistant", "content": [{"type": "text", "text": assistant_text}]})

        calls = parse_tool_calls(assistant_text)
        if not calls:
            # Nudge once if model produced prose without tool calls
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "No `<tool_call>` was detected. Please emit a `<tool_call>` block for "
                                "`render_blender_scene` (or `generate_3d_asset` / `finish_scene`)."
                            ),
                        }
                    ],
                }
            )
            continue

        resp_blocks: list[str] = []
        latest_visual: Optional[Image.Image] = None
        for call in calls[:6]:
            res, vis_im = session.execute_call(call)
            resp_blocks.append(f"<tool_response>\n{json.dumps({'name': call['name'], 'result': res})}\n</tool_response>")
            if vis_im is not None:
                latest_visual = vis_im
            if session.episode.finished:
                break

        if session.episode.finished:
            break

        user_content: list[dict[str, Any]] = []
        if latest_visual is not None:
            user_content.append({"type": "image"})
            images.append(latest_visual)
            follow_up = (
                "\n\nInspect the `[TARGET (left) | YOUR RENDER (right)]` image and the metrics above. "
                "If there are collisions, bad camera framing, missing objects, or wrong lighting/colors, "
                "call `render_blender_scene` with an improved script. Otherwise call `finish_scene`."
            )
        else:
            follow_up = (
                "\n\nAssets & PBR materials are ready. Now call `render_blender_scene` with a complete "
                "`import scene_lib as sl` script placing all generated `.glb` assets via `sl.place_glb(...)`."
            )
        user_content.append({"type": "text", "text": "\n".join(resp_blocks) + follow_up})
        messages.append({"role": "user", "content": user_content})

    # Final high-resolution 512px render of the best scene produced during the episode
    if session.episode.best_code and session.episode.best_result is not None and session.episode.best_result.ok:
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
