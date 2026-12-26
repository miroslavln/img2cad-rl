"""Phase 9 Tool-Calling SFT Trainer: Teach Qwen2.5-VL-7B to drive Hunyuan3D-2 + PBR + Blender via `<tool_call>`.

Builds multi-turn tool-calling trajectories from:
  1. Rendered `PROCEDURAL_BLENDER_SCENES` (synthetic PBR rooms/exteriors with synthetic hero bboxes + PBR calls).
  2. Optional real-photo distillation from `--distill-dir` (e.g. Phase 8 Step 450 winning scripts + detections)
     or `--real-images-dataset` (e.g. `ellljoy/interior-design`).

Trains with Unsloth `FastVisionModel` LoRA (warm-starting from `--init-lora` if provided) so the VLM keeps
its Phase 8 collision-free 3D layout skills while mastering native `<tool_call>` JSON tool use.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import re
from typing import Any

from PIL import Image

from blender_env.dataset import PROCEDURAL_BLENDER_SCENES
from blender_env.headless_blender import execute_headless_blender
from blender_env.tool_agent import TOOL_AGENT_SYSTEM_PROMPT, resolve_polyhaven_texture


def _fmt_tool_call(name: str, arguments: dict[str, Any]) -> str:
    return f"<tool_call>\n{json.dumps({'name': name, 'arguments': arguments}, ensure_ascii=False)}\n</tool_call>"


def _fmt_tool_response(name: str, result: dict[str, Any]) -> str:
    return f"<tool_response>\n{json.dumps({'name': name, 'result': result}, ensure_ascii=False)}\n</tool_response>"


def _extract_pbr_calls_from_script(script: str) -> list[dict[str, Any]]:
    """Parse `sl.pbr_mat(...)` lines from a reference script into `generate_pbr_texture` tool calls."""
    calls: list[dict[str, Any]] = []
    for m in re.finditer(
        r'sl\.pbr_mat\(\s*"([^"]+)"\s*,\s*color=\(([^)]+)\).*?(?:roughness=([0-9.]+))?.*?(?:polyhaven_tex="([^"]+)")?',
        script,
    ):
        name = re.sub(r"[^a-zA-Z0-9_]+", "_", m.group(1)).lower()
        try:
            rgb = [round(float(x.strip()), 3) for x in m.group(2).split(",")[:3]]
        except Exception:
            rgb = [0.75, 0.72, 0.68]
        rough = float(m.group(3)) if m.group(3) else 0.45
        tex = m.group(4) or resolve_polyhaven_texture(name)
        calls.append(
            {
                "name": name,
                "material_prompt": tex.replace("_", " "),
                "base_color_rgb": rgb,
                "roughness": rough,
                "metallic": 0.0,
                "polyhaven_tex": tex,
            }
        )
    return calls[:2]


def _extract_asset_calls_from_script(script: str, scene_id: str) -> list[dict[str, Any]]:
    """Create realistic `generate_3d_asset` tool calls matching `place_asset`/`place_glb` lines in a script."""
    calls: list[dict[str, Any]] = []
    rng = random.Random(scene_id)
    for idx, m in enumerate(
        re.finditer(r'sl\.(?:place_asset|place_glb)\([^,]+,\s*name="([^"]+)"[^)]*?target_height=([0-9.]+)', script)
    ):
        obj_name = re.sub(r"[^a-zA-Z0-9_]+", "_", m.group(1)).lower()
        h_m = round(float(m.group(2)), 2)
        # Plausible non-overlapping 0..1000 bbox spread across frame
        cx = 260 + (idx % 3) * 240 + rng.randint(-30, 30)
        cy = 560 + rng.randint(-60, 60)
        bw, bh = rng.randint(180, 280), rng.randint(200, 320)
        bbox = [max(40, cx - bw // 2), max(120, cy - bh // 2), min(960, cx + bw // 2), min(940, cy + bh // 2)]
        calls.append(
            {
                "name": obj_name,
                "bbox_2d": bbox,
                "target_height_m": h_m,
                "paint_texture": True,
                "glb_path": f"/workspace/hy3d_cache/glbs/{scene_id}_{idx}_{obj_name}.glb",
            }
        )
    return calls[:3]


def build_tool_sft_conversations(
    render_cache_dir: Path,
    resolution: int = 320,
    samples: int = 12,
    repeats: int = 4,
) -> list[dict[str, Any]]:
    """Build multi-turn multimodal tool-calling SFT examples (`messages` + `images`)."""
    render_cache_dir.mkdir(parents=True, exist_ok=True)
    examples: list[dict[str, Any]] = []

    for scene in PROCEDURAL_BLENDER_SCENES:
        sid = scene["scene_id"]
        png_path = render_cache_dir / f"{sid}.png"
        if not png_path.exists():
            res = execute_headless_blender(
                scene["script"],
                render_out_path=png_path,
                samples=samples,
                resolution=resolution,
                auto_light=False,
                timeout_s=60.0,
            )
            if not res.ok or not png_path.exists():
                continue

        img = Image.open(png_path).convert("RGB")
        asset_calls = _extract_asset_calls_from_script(scene["script"], sid)
        pbr_calls = _extract_pbr_calls_from_script(scene["script"])

        # Turn 1 Assistant: emit generate_3d_asset + generate_pbr_texture tool calls
        t1_blocks: list[str] = []
        t1_resps: list[str] = []
        for ac in asset_calls:
            args = {
                "name": ac["name"],
                "bbox_2d": ac["bbox_2d"],
                "target_height_m": ac["target_height_m"],
                "paint_texture": True,
            }
            t1_blocks.append(_fmt_tool_call("generate_3d_asset", args))
            t1_resps.append(
                _fmt_tool_response(
                    "generate_3d_asset",
                    {
                        "ok": True,
                        "painted": True,
                        "name": ac["name"],
                        "glb_path": ac["glb_path"],
                        "target_height_m": ac["target_height_m"],
                        "bbox_2d": ac["bbox_2d"],
                    },
                )
            )
        for pc in pbr_calls:
            args = {
                "name": pc["name"],
                "material_prompt": pc["material_prompt"],
                "base_color_rgb": pc["base_color_rgb"],
                "roughness": pc["roughness"],
                "metallic": pc["metallic"],
            }
            t1_blocks.append(_fmt_tool_call("generate_pbr_texture", args))
            t1_resps.append(
                _fmt_tool_response(
                    "generate_pbr_texture",
                    {
                        "ok": True,
                        "name": pc["name"],
                        "polyhaven_tex": pc["polyhaven_tex"],
                        "base_color_rgb": pc["base_color_rgb"],
                        "roughness": pc["roughness"],
                        "metallic": pc["metallic"],
                    },
                )
            )

        # Turn 2 Assistant: emit render_blender_scene with clean scene_lib code
        t2_call = _fmt_tool_call("render_blender_scene", {"python_code": scene["script"].strip()})
        t2_resp = _fmt_tool_response(
            "render_blender_scene",
            {
                "ok": True,
                "error": None,
                "reward_total": 0.42,
                "r_physics": 1.0,
                "r_camera_light": 1.0,
                "r_visual": 0.65,
                "collision_pairs": 0,
                "floating_ratio": 0.0,
                "camera_visible_ratio": 1.0,
            },
        )
        t3_call = _fmt_tool_call(
            "finish_scene",
            {"summary": f"Reconstructed {sid} with grounded PBR materials, matching lighting, and zero collisions."},
        )

        # Conversation sample A: Full 3-turn tool trajectory (planning -> assembly -> finish)
        conv_full = [
            {"role": "system", "content": [{"type": "text", "text": TOOL_AGENT_SYSTEM_PROMPT}]},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img},
                    {
                        "type": "text",
                        "text": (
                            f"Target scene description: {scene['instruction']}\n\n"
                            "Reconstruct this photograph as a 3D Blender scene using your tools. "
                            "Start by calling `generate_3d_asset` for the 2-4 main freestanding hero objects and "
                            "`generate_pbr_texture` for the primary floor/wall materials."
                        ),
                    },
                ],
            },
            {"role": "assistant", "content": [{"type": "text", "text": "\n".join(t1_blocks)}]},
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "\n".join(t1_resps)
                            + "\n\nAssets & PBR materials are ready. Now call `render_blender_scene` with a complete "
                            "`import scene_lib as sl` script placing all generated `.glb` assets via `sl.place_glb(...)`."
                        ),
                    }
                ],
            },
            {"role": "assistant", "content": [{"type": "text", "text": t2_call}]},
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            t2_resp
                            + "\n\nInspect the metrics above. If there are collisions, bad camera framing, or wrong "
                            "lighting, call `render_blender_scene` again. Otherwise call `finish_scene`."
                        ),
                    }
                ],
            },
            {"role": "assistant", "content": [{"type": "text", "text": t3_call}]},
        ]
        for _ in range(repeats):
            examples.append({"messages": conv_full})

    random.Random(42).shuffle(examples)
    return examples


def train_tool_sft(
    model_id: str,
    out_dir: Path,
    init_lora: str | None = None,
    steps: int = 120,
    lr: float = 1e-4,
    batch_size: int = 1,
    grad_accum: int = 4,
) -> Path:
    from unsloth import FastVisionModel
    from unsloth.trainer import UnslothVisionDataCollator
    import torch
    from trl import SFTConfig, SFTTrainer

    out_dir.mkdir(parents=True, exist_ok=True)
    examples = build_tool_sft_conversations(out_dir / "sft_renders")
    print(f"[Phase 9 Tool SFT] Built {len(examples)} multi-turn tool-calling trajectories.")

    load_target = init_lora if init_lora else model_id
    print(f"[Phase 9 Tool SFT] Loading {load_target} (4-bit Unsloth FastVisionModel) ...")
    model, tokenizer = FastVisionModel.from_pretrained(
        model_name=load_target,
        load_in_4bit=True,
        use_gradient_checkpointing="unsloth",
    )
    if not init_lora:
        model = FastVisionModel.get_peft_model(
            model,
            finetune_vision_layers=True,
            finetune_language_layers=True,
            finetune_attention_modules=True,
            finetune_mlp_modules=True,
            r=32,
            lora_alpha=32,
            lora_dropout=0.0,
            bias="none",
            random_state=42,
        )
    FastVisionModel.for_training(model)

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        data_collator=UnslothVisionDataCollator(model, tokenizer),
        train_dataset=examples,
        args=SFTConfig(
            per_device_train_batch_size=batch_size,
            gradient_accumulation_steps=grad_accum,
            warmup_steps=10,
            max_steps=steps,
            learning_rate=lr,
            bf16=torch.cuda.is_bf16_supported(),
            fp16=not torch.cuda.is_bf16_supported(),
            logging_steps=10,
            optim="adamw_8bit",
            weight_decay=0.01,
            lr_scheduler_type="cosine",
            seed=42,
            output_dir=str(out_dir / "checkpoints"),
            report_to="none",
            remove_unused_columns=False,
            dataset_text_field="",
            dataset_kwargs={"skip_prepare_dataset": True},
            max_length=3072,
        ),
    )
    trainer.train()

    adapter_out = out_dir / "final_tool_lora_adapter"
    model.save_pretrained(str(adapter_out))
    tokenizer.save_pretrained(str(adapter_out))
    print(f"[Phase 9 Tool SFT] Saved tool-calling LoRA adapter -> {adapter_out}")
    return adapter_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 9 SFT Trainer for Tool-Calling Image->Blender VLM Agent")
    parser.add_argument("--model", default="unsloth/Qwen2.5-VL-7B-Instruct-bnb-4bit")
    parser.add_argument("--init-lora", default=None, help="Optional Phase 8 LoRA adapter to warm-start from")
    parser.add_argument("--out-dir", default="outputs/phase9_tool_sft")
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()

    train_tool_sft(
        model_id=args.model,
        out_dir=Path(args.out_dir),
        init_lora=args.init_lora,
        steps=args.steps,
        lr=args.lr,
    )


if __name__ == "__main__":
    main()
