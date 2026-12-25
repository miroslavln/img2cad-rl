"""Single-turn Multimodal GRPO Sampler + QLoRA Trainer for Image-to-CAD (`Unsloth` / `TRL` + `Qwen2.5-VL`).

Supports three execution profiles:
  1. `--unsloth` (Recommended in WSL2 / Linux on 10 GB RTX 3080): `FastVisionModel` + `UNSLOTH_VLLM_STANDBY=1`
     + `vLLM` fast rollouts + `"unsloth"` CPU-offloaded gradient checkpointing and fused Triton GRPO kernels.
  2. Default local QLoRA (Windows or Linux, 10 GB VRAM): 4-bit NF4 `BitsAndBytesConfig` + `peft` `LoraConfig`
     + `paged_adamw_8bit` + non-reentrant gradient checkpointing.
  3. Vast.ai / multi-tens-of-GB GPU (`--no-4bit --use-vllm --push-to-hub ...`): full `bf16` LoRA with co-located
     `TRL` vLLM weight sync and automatic Hugging Face Hub checkpoint syncing.
"""

from __future__ import annotations

import argparse
import importlib.util
import inspect
import os
from pathlib import Path
import sys
from typing import Any

# Unsloth MUST be imported before `trl`, `transformers`, or `peft` so its kernel patches apply cleanly.
if "--unsloth" in sys.argv or "--use-unsloth" in sys.argv:
    os.environ.setdefault("UNSLOTH_VLLM_STANDBY", "1")
    import unsloth  # noqa: F401

from datasets import Dataset
from PIL import Image

try:
    import torch
except ImportError:  # pragma: no cover - allows `--validate-pipeline` in lightweight non-PyTorch envs
    torch = None  # type: ignore[assignment]

DEFAULT_HF_MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
UNSLOTH_4BIT_MODEL_MAP: dict[str, str] = {
    "Qwen/Qwen2.5-VL-3B-Instruct": "unsloth/Qwen2.5-VL-3B-Instruct-bnb-4bit",
    "Qwen/Qwen2.5-VL-7B-Instruct": "unsloth/Qwen2.5-VL-7B-Instruct-bnb-4bit",
}

USER_PROMPT = (
    "Reconstruct the 3D mechanical CAD solid shown in this image using Python `cadquery`. "
    "Output a single ```python ... ``` block starting with `import cadquery as cq` and "
    "assigning the final solid to `result`."
)

SYNTHETIC_SEED_PARTS: list[tuple[str, str]] = [
    (
        "seed_l_bracket",
        """import cadquery as cq
base = cq.Workplane("XY").box(60, 44, 8, centered=(True, True, False)).edges("|Z").fillet(6.0)
wall = cq.Workplane("XY").workplane(offset=8.0).center(-25.0, 0.0).box(10, 44, 34, centered=(True, True, False)).edges("|X and >Z").fillet(8.0)
holes = cq.Workplane("XY").workplane(offset=-5.0).pushPoints([(10.0, -12.0), (10.0, 12.0)]).circle(4.5).extrude(25.0)
bore = cq.Workplane("YZ").workplane(offset=-40.0).center(0.0, 25.0).circle(7.5).extrude(30.0)
result = base.union(wall).cut(holes).cut(bore)
""",
    ),
    (
        "seed_flanged_bushing",
        """import cadquery as cq
flange = cq.Workplane("XY").cylinder(8.0, 32.0, centered=(True, True, False))
hub = cq.Workplane("XY").workplane(offset=8.0).cylinder(26.0, 18.0, centered=(True, True, False))
bore = cq.Workplane("XY").workplane(offset=-5.0).cylinder(50.0, 9.0, centered=(True, True, False))
bolt_holes = cq.Workplane("XY").workplane(offset=-5.0).polarArray(24.0, 0, 360, 4).circle(3.2).extrude(20.0)
result = flange.union(hub).cut(bore).cut(bolt_holes)
""",
    ),
    (
        "seed_u_channel",
        """import cadquery as cq
outer = cq.Workplane("XY").box(56, 40, 32, centered=(True, True, False))
slot = cq.Workplane("XY").workplane(offset=8.0).box(40, 48, 30, centered=(True, True, False))
hole = cq.Workplane("XY").workplane(offset=-4.0).circle(6.0).extrude(20.0)
result = outer.cut(slot).cut(hole)
""",
    ),
    (
        "seed_stepped_block",
        """import cadquery as cq
lower = cq.Workplane("XY").box(60, 40, 12, centered=(True, True, False))
upper = cq.Workplane("XY").workplane(offset=12.0).center(-12.0, 0.0).box(36, 40, 18, centered=(True, True, False))
slot = cq.Workplane("XY").workplane(offset=-4.0).center(14.0, 0.0).slot2D(20.0, 8.0, 90.0).extrude(24.0)
result = lower.union(upper).cut(slot)
""",
    ),
    (
        "seed_t_rib_plate",
        """import cadquery as cq
plate = cq.Workplane("XY").box(64, 48, 8, centered=(True, True, False)).edges("|Z").chamfer(5.0)
rib = cq.Workplane("XY").workplane(offset=8.0).box(10, 48, 26, centered=(True, True, False))
holes = cq.Workplane("XY").workplane(offset=-4.0).pushPoints([(-20, -14), (-20, 14), (20, -14), (20, 14)]).circle(3.8).extrude(20.0)
result = plate.union(rib).cut(holes)
""",
    ),
    (
        "seed_cross_spacer",
        """import cadquery as cq
arm_x = cq.Workplane("XY").box(60, 18, 16, centered=(True, True, False))
arm_y = cq.Workplane("XY").box(18, 60, 16, centered=(True, True, False))
boss = cq.Workplane("XY").workplane(offset=16.0).cylinder(10.0, 13.0, centered=(True, True, False))
bore = cq.Workplane("XY").workplane(offset=-4.0).cylinder(36.0, 6.5, centered=(True, True, False))
result = arm_x.union(arm_y).union(boss).cut(bore)
""",
    ),
]


def _make_record(part_id: str, img: Image.Image, code: str) -> dict[str, Any] | None:
    from cad_env.executor import execute_cadquery
    from cad_env.vlm_agent import SYSTEM_PROMPT

    build = execute_cadquery(code, timeout_s=10.0)
    if not build.ok or build.mesh is None or build.bbox_extents is None:
        return None
    min_e, max_e = min(build.bbox_extents), max(build.bbox_extents)
    if max_e <= 1e-6 or (min_e / max_e) < 0.10:
        return None
    if len(build.mesh.vertices) > 12000:
        return None

    return {
        "part_id": part_id,
        "image": img.convert("RGB"),
        # Structured multimodal blocks with unfilled {"type": "image"} placeholder work across both TRL & Unsloth
        "prompt": [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": USER_PROMPT},
                ],
            },
        ],
        "gt_vertices": build.mesh.vertices.round(5).tolist(),
        "gt_faces": build.mesh.faces.tolist(),
        "gt_code": code.strip(),
    }


def build_grpo_cad_dataset(
    num_hf_samples: int = 24,
    include_synthetic: bool = True,
    image_size: int = 320,
) -> Dataset:
    """Build an Arrow Dataset with pre-compiled ground-truth 3D meshes for `GRPOTrainer`."""
    from cad_env.executor import execute_cadquery
    from cad_env.renderer import render_single_view

    records: list[dict[str, Any]] = []

    if include_synthetic:
        palette = [
            (218, 138, 72),
            (92, 152, 225),
            (110, 175, 128),
            (184, 118, 210),
            (210, 105, 115),
            (130, 150, 175),
        ]
        for idx, (part_id, code) in enumerate(SYNTHETIC_SEED_PARTS):
            build = execute_cadquery(code, timeout_s=10.0)
            if not build.ok or build.mesh is None:
                continue
            img = render_single_view(
                build.mesh,
                view="iso",
                size=image_size,
                base_color=palette[idx % len(palette)],
                bg_color=(244, 246, 250),
            )
            rec = _make_record(part_id, img, code)
            if rec is not None:
                records.append(rec)
        print(f"[Dataset] Built {len(records)} synthetic seed CAD parts.")

    if num_hf_samples > 0:
        print(f"[Dataset] Streaming up to {num_hf_samples} real CAD parts from CADCODER/GenCAD-Code ...")
        try:
            from datasets import load_dataset

            ds = load_dataset("CADCODER/GenCAD-Code", split="train", streaming=True)
            added = 0
            for idx, row in enumerate(ds):
                if added >= num_hf_samples or idx >= max(num_hf_samples * 8, 120):
                    break
                code = row.get("cadquery") or row.get("code") or row.get("output") or ""
                img = row.get("image")
                if not code or img is None:
                    for v in row.values():
                        if isinstance(v, Image.Image):
                            img = v
                        elif isinstance(v, str) and "import cadquery" in v:
                            code = v
                if not code or img is None or len(code) > 1800:
                    continue

                resized = img.convert("RGB")
                resized.thumbnail((image_size, image_size), Image.Resampling.LANCZOS)
                rec = _make_record(f"gencad_{idx}", resized, code)
                if rec is not None:
                    records.append(rec)
                    added += 1
            print(f"[Dataset] Compiled {added} valid GenCAD-Code parts (total dataset size: {len(records)}).")
        except Exception as exc:  # noqa: BLE001
            print(f"[Dataset] Warning: Hugging Face streaming skipped ({exc}). Using {len(records)} local parts.")

    if not records:
        raise RuntimeError("No valid CAD training examples were compiled.")

    return Dataset.from_list(records)


def _vllm_available() -> bool:
    if not sys.platform.startswith("linux"):
        return False
    return importlib.util.find_spec("vllm") is not None


def _filter_grpo_kwargs(grpo_cls: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Filter `GRPOConfig` kwargs to those supported by the installed `trl` version."""
    valid = set(inspect.signature(grpo_cls.__init__).parameters.keys())
    if "kwargs" in valid:
        return kwargs
    return {k: v for k, v in kwargs.items() if k in valid}


def run_sft_warmup(
    model: Any,
    processor: Any,
    dataset: Dataset,
    sft_steps: int,
    learning_rate: float = 1e-4,
    grad_accum: int = 4,
    max_seq_length: int = 2048,
    save_dir: Path | None = None,
) -> None:
    """Assistant-only multimodal SFT warmup on the PEFT LoRA model before GRPO so compile_rate starts high."""
    if sft_steps <= 0:
        return
    if "gt_code" not in dataset.column_names:
        raise ValueError("SFT warmup requires `gt_code` column in the dataset.")

    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError("No trainable LoRA parameters found for SFT warmup.")

    try:
        import bitsandbytes as bnb

        optimizer: Any = bnb.optim.AdamW8bit(trainable, lr=learning_rate, weight_decay=0.01)
    except Exception:
        optimizer = torch.optim.AdamW(trainable, lr=learning_rate, weight_decay=0.01)

    model.train()
    if hasattr(model, "for_training"):
        try:
            model.for_training()
        except Exception:
            pass

    device = next(model.parameters()).device
    n_rows = len(dataset)
    print(
        f"[SFT Warmup] Running {sft_steps} assistant-masked multimodal SFT steps "
        f"(grad_accum={grad_accum}, lr={learning_rate:.1e}) on {n_rows} ground-truth scripts ..."
    )

    sample_cursor = 0
    optimizer.zero_grad(set_to_none=True)
    for step in range(1, sft_steps + 1):
        step_loss = 0.0
        valid_micro = 0
        for _ in range(grad_accum):
            row = dataset[sample_cursor % n_rows]
            sample_cursor += 1

            img = row["image"].convert("RGB")
            prompt_msgs = row["prompt"]
            target_text = f"```python\n{row['gt_code'].strip()}\n```"
            full_msgs = list(prompt_msgs) + [
                {"role": "assistant", "content": [{"type": "text", "text": target_text}]}
            ]

            prompt_str = processor.apply_chat_template(
                prompt_msgs, tokenize=False, add_generation_prompt=True
            )
            full_str = processor.apply_chat_template(
                full_msgs, tokenize=False, add_generation_prompt=False
            )

            prompt_inputs = processor(
                text=[prompt_str], images=[img], return_tensors="pt"
            )
            full_inputs = processor(
                text=[full_str],
                images=[img],
                return_tensors="pt",
                truncation=True,
                max_length=max_seq_length,
            )

            prompt_len = int(prompt_inputs["input_ids"].shape[1])
            full_len = int(full_inputs["input_ids"].shape[1])
            if prompt_len >= full_len - 4:
                continue

            labels = full_inputs["input_ids"].clone()
            labels[:, :prompt_len] = -100

            batch = {
                k: (v.to(device) if hasattr(v, "to") else v)
                for k, v in full_inputs.items()
            }
            batch["labels"] = labels.to(device)

            out = model(**batch)
            loss = out.loss / grad_accum
            loss.backward()
            step_loss += float(out.loss.detach().item())
            valid_micro += 1

            del prompt_inputs, full_inputs, labels, batch, out, loss

        if valid_micro > 0:
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            avg_loss = step_loss / valid_micro
            if step == 1 or step % 5 == 0 or step == sft_steps:
                print(f"  [SFT step={step}/{sft_steps}] loss={avg_loss:.4f}")

        if torch.cuda.is_available() and step % 10 == 0:
            torch.cuda.empty_cache()

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(save_dir))
        print(f"[SFT Warmup] Saved warmed-up LoRA adapter to {save_dir}")

    del optimizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def create_unsloth_grpo_trainer(
    dataset: Dataset,
    model_id: str = DEFAULT_HF_MODEL,
    output_dir: str | Path = "outputs/grpo_unsloth_qwen25_vl_3b",
    num_generations: int = 4,
    max_steps: int = 30,
    learning_rate: float = 1.5e-5,
    max_completion_length: int = 512,
    max_seq_length: int = 2048,
    lora_r: int = 16,
    use_4bit: bool = True,
    use_vllm: bool = True,
    gpu_memory_utilization: float = 0.55,
    report_to: str = "none",
    push_to_hub_repo: str | None = None,
    reward_funcs: list[Any] | None = None,
    callbacks: list[Any] | None = None,
    sft_steps: int = 0,
    sft_lr: float = 1e-4,
    init_lora: str | None = None,
):
    """Instantiate Unsloth `FastVisionModel` + optional `vLLM` standby + `GRPOTrainer` for 10 GB+ GPUs."""
    from unsloth import FastVisionModel
    from trl import GRPOConfig, GRPOTrainer

    # If the base model is already cached locally, pass its local snapshot path directly so Unsloth
    # loads immediately from disk instead of re-downloading an `unsloth/*-unsloth-bnb-4bit` copy.
    resolved_model = model_id
    if use_4bit and model_id in UNSLOTH_4BIT_MODEL_MAP:
        hf_cache = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
        base_snapshots_dir = hf_cache / f"models--{model_id.replace('/', '--')}" / "snapshots"
        local_snaps = sorted(base_snapshots_dir.iterdir()) if base_snapshots_dir.exists() else []
        if local_snaps:
            resolved_model = str(local_snaps[-1])
        else:
            resolved_model = UNSLOTH_4BIT_MODEL_MAP[model_id]
    fast_inference = bool(use_vllm and _vllm_available() and torch.cuda.is_available())
    print(
        f"[Unsloth] Loading {resolved_model} "
        f"(4bit={use_4bit}, vllm_fast_inference={fast_inference}, "
        f"gpu_mem_util={gpu_memory_utilization:.2f}, standby={os.environ.get('UNSLOTH_VLLM_STANDBY')})"
    )

    load_kwargs: dict[str, Any] = {
        "model_name": resolved_model,
        "max_seq_length": max_seq_length,
        "load_in_4bit": use_4bit,
    }
    from_pretrained_params = set(inspect.signature(FastVisionModel.from_pretrained).parameters.keys())
    if "fast_inference" in from_pretrained_params:
        load_kwargs["fast_inference"] = fast_inference
    if fast_inference and "gpu_memory_utilization" in from_pretrained_params:
        load_kwargs["gpu_memory_utilization"] = gpu_memory_utilization

    model, processor = FastVisionModel.from_pretrained(**load_kwargs)

    # Cap vision tokens (~128-320 patches) to keep 10 GB+ VRAM comfortable across G rollouts
    if hasattr(processor, "image_processor") and processor.image_processor is not None:
        img_proc = processor.image_processor
        if isinstance(getattr(img_proc, "size", None), dict) and (
            "shortest_edge" in img_proc.size or "longest_edge" in img_proc.size
        ):
            img_proc.size["shortest_edge"] = 128 * 28 * 28
            img_proc.size["longest_edge"] = 320 * 28 * 28
        else:
            for attr, val in (("min_pixels", 128 * 28 * 28), ("max_pixels", 320 * 28 * 28)):
                try:
                    setattr(img_proc, attr, val)
                except AttributeError:
                    pass
    if hasattr(processor, "tokenizer") and processor.tokenizer is not None:
        processor.tokenizer.padding_side = "left"

    model = FastVisionModel.get_peft_model(
        model,
        finetune_vision_layers=False,  # keep ViT frozen on 10 GB GPU (also required by vLLM VLM LoRA)
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=lora_r,
        lora_alpha=lora_r * 2,
        lora_dropout=0.0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=3407,
    )

    if init_lora:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file as load_safetensors

        init_dir = Path(init_lora)
        st_path = init_dir / "adapter_model.safetensors"
        bin_path = init_dir / "adapter_model.bin"
        if st_path.exists():
            lora_sd = load_safetensors(str(st_path))
        elif bin_path.exists():
            lora_sd = torch.load(str(bin_path), map_location="cpu")
        else:
            raise FileNotFoundError(f"--init-lora directory missing adapter_model.safetensors/.bin: {init_dir}")
        res_load = set_peft_model_state_dict(model, lora_sd)
        print(
            f"[Unsloth] Warm-started LoRA weights from {init_dir} "
            f"(loaded={len(lora_sd)} tensors, unexpected={len(getattr(res_load, 'unexpected_keys', []))})"
        )

    if sft_steps > 0:
        run_sft_warmup(
            model=model,
            processor=processor,
            dataset=dataset,
            sft_steps=sft_steps,
            learning_rate=sft_lr,
            grad_accum=4,
            max_seq_length=max_seq_length,
            save_dir=Path(output_dir) / "sft_warmup_adapter",
        )

    bf16_ok = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    raw_cfg: dict[str, Any] = {
        "output_dir": str(output_dir),
        "use_vllm": fast_inference,
        "max_steps": max_steps,
        "learning_rate": learning_rate,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": num_generations,
        "num_generations": num_generations,
        "max_prompt_length": max_seq_length - max_completion_length,
        "max_completion_length": max_completion_length,
        "temperature": 0.8,
        "beta": 0.02,
        "reward_weights": [1.0, 0.10],
        "bf16": bf16_ok,
        "fp16": (torch.cuda.is_available() and not bf16_ok),
        "optim": "adamw_8bit" if use_4bit else "adamw_torch",
        "logging_steps": 1,
        "save_steps": max(10, max_steps // 4),
        "report_to": report_to,
        "remove_unused_columns": False,
    }
    if push_to_hub_repo:
        raw_cfg["push_to_hub"] = True
        raw_cfg["hub_model_id"] = push_to_hub_repo
        raw_cfg["hub_strategy"] = "every_save"

    grpo_args = GRPOConfig(**_filter_grpo_kwargs(GRPOConfig, raw_cfg))

    return GRPOTrainer(
        model=model,
        processing_class=processor,
        reward_funcs=reward_funcs or [trl_grpo_3d_reward_fn, trl_cad_format_reward_fn],
        args=grpo_args,
        train_dataset=dataset,
        callbacks=callbacks,
    )


def create_grpo_trainer(
    dataset: Dataset,
    model_id: str = DEFAULT_HF_MODEL,
    output_dir: str | Path = "outputs/grpo_qwen25_vl_3b",
    num_generations: int = 4,
    max_steps: int = 30,
    learning_rate: float = 2e-5,
    max_completion_length: int = 512,
    lora_r: int = 16,
    use_4bit: bool = True,
    use_vllm: bool = False,
    vllm_gpu_memory_utilization: float = 0.45,
    report_to: str = "none",
    push_to_hub_repo: str | None = None,
    reward_funcs: list[Any] | None = None,
    callbacks: list[Any] | None = None,
    sft_steps: int = 0,
    sft_lr: float = 1e-4,
    init_lora: str | None = None,
):
    """Instantiate a native HF QLoRA / bf16 LoRA `GRPOTrainer` (supports co-located vLLM & HF Hub sync)."""
    from peft import LoraConfig
    import transformers
    from transformers import AutoProcessor, BitsAndBytesConfig
    from trl import GRPOConfig, GRPOTrainer

    use_cuda = torch.cuda.is_available()
    bf16_ok = use_cuda and torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if bf16_ok else (torch.float16 if use_cuda else torch.float32)

    quant_config = None
    if use_cuda and use_4bit:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )

    # Target Qwen2.5-VL language backbone linear projections (leaves ViT `visual.*` frozen)
    peft_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )

    tf_major = int(transformers.__version__.split(".")[0])
    if tf_major >= 5:
        processor = AutoProcessor.from_pretrained(
            model_id,
            size={"shortest_edge": 128 * 28 * 28, "longest_edge": 320 * 28 * 28},
            padding_side="left",
        )
    else:
        processor = AutoProcessor.from_pretrained(
            model_id,
            min_pixels=128 * 28 * 28,
            max_pixels=320 * 28 * 28,
            padding_side="left",
        )
    if hasattr(processor, "tokenizer") and processor.tokenizer is not None:
        processor.tokenizer.padding_side = "left"

    dtype_key = "dtype" if tf_major >= 5 else "torch_dtype"
    model_init_kwargs: dict[str, Any] = {
        dtype_key: compute_dtype,
        **({"device_map": {"": 0}} if (use_cuda and not use_vllm) else {}),
    }
    if tf_major >= 5 and importlib.util.find_spec("triton") is None:
        model_init_kwargs["use_kernels"] = False

    raw_cfg: dict[str, Any] = {
        "output_dir": str(output_dir),
        "max_steps": max_steps,
        "learning_rate": learning_rate,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": num_generations,
        "num_generations": num_generations,
        "max_completion_length": max_completion_length,
        "temperature": 0.8,
        "beta": 0.02,
        "reward_weights": [1.0, 0.10],
        "bf16": bf16_ok,
        "fp16": (use_cuda and not bf16_ok),
        "optim": "paged_adamw_8bit" if (use_cuda and use_4bit) else "adamw_torch",
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "logging_steps": 1,
        "save_steps": max(10, max_steps // 4),
        "report_to": report_to,
        "remove_unused_columns": False,
        "model_init_kwargs": model_init_kwargs,
    }
    if use_vllm:
        raw_cfg["use_vllm"] = True
        raw_cfg["vllm_mode"] = "colocate"
        raw_cfg["vllm_gpu_memory_utilization"] = vllm_gpu_memory_utilization

    if push_to_hub_repo:
        raw_cfg["push_to_hub"] = True
        raw_cfg["hub_model_id"] = push_to_hub_repo
        raw_cfg["hub_strategy"] = "every_save"

    grpo_args = GRPOConfig(**_filter_grpo_kwargs(GRPOConfig, raw_cfg))

    trainer = GRPOTrainer(
        model=model_id,
        reward_funcs=reward_funcs or [trl_grpo_3d_reward_fn, trl_cad_format_reward_fn],
        args=grpo_args,
        train_dataset=dataset,
        processing_class=processor,
        quantization_config=quant_config,
        peft_config=peft_config,
        callbacks=callbacks,
    )
    if sft_steps > 0:
        run_sft_warmup(
            model=trainer.model,
            processor=processor,
            dataset=dataset,
            sft_steps=sft_steps,
            learning_rate=sft_lr,
            grad_accum=4,
            save_dir=Path(output_dir) / "sft_warmup_adapter",
        )
    return trainer


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-turn QLoRA GRPO Image-to-CAD & Blender trainer (Unsloth / TRL)")
    parser.add_argument(
        "--env",
        choices=["cad", "blender"],
        default="cad",
        help="Target 3D domain: 'cad' (CadQuery + GenCAD-Code) or 'blender' (Headless Blender + BlendNet + procedural rooms)",
    )
    parser.add_argument(
        "--blender-dataset",
        default="FreedomIntelligence/BlendNet",
        help="Hugging Face Blender `bpy` dataset ID when `--env blender` is selected",
    )
    parser.add_argument("--model", default=DEFAULT_HF_MODEL, help="Base VLM model ID or local path")
    parser.add_argument("--output-dir", default="outputs/grpo_qwen25_vl_3b", help="Checkpoint output directory")
    parser.add_argument(
        "--unsloth",
        "--use-unsloth",
        dest="unsloth",
        action="store_true",
        help="Use Unsloth FastVisionModel (+ vLLM standby in WSL2/Linux/Vast.ai)",
    )
    parser.add_argument("--no-vllm", action="store_true", help="Disable vLLM fast_inference in --unsloth mode")
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.55,
        help="vLLM GPU memory fraction (0.55 leaves headroom for Windows desktop apps on 10 GB VRAM)",
    )
    parser.add_argument("--max-seq-length", type=int, default=2048, help="Max context window for Unsloth")
    parser.add_argument("--num-hf-samples", type=int, default=24, help="Streamed GenCAD-Code parts to compile")
    parser.add_argument("--synthetic-only", action="store_true", help="Train on local synthetic CAD parts only")
    parser.add_argument("--num-generations", type=int, default=4, help="GRPO group size G (>=2)")
    parser.add_argument("--max-steps", type=int, default=30, help="Number of GRPO optimizer steps")
    parser.add_argument(
        "--sft-steps",
        type=int,
        default=0,
        help="Optional assistant-masked multimodal SFT warmup steps before GRPO (recommended: 40-80 for 3B Blender)",
    )
    parser.add_argument("--sft-lr", type=float, default=1e-4, help="Learning rate for SFT warmup stage")
    parser.add_argument("--max-completion-length", type=int, default=512, help="Max generated tokens per rollout")
    parser.add_argument("--lr", type=float, default=2e-5, help="LoRA learning rate")
    parser.add_argument("--lora-r", type=int, default=16, help="LoRA rank")
    parser.add_argument("--no-4bit", action="store_true", help="Disable 4-bit NF4 quantization (use bf16/fp16)")
    parser.add_argument(
        "--use-vllm",
        action="store_true",
        help="Use co-located TRL vLLM rollout engine in non-Unsloth mode (recommended on >=40 GB Vast.ai GPUs)",
    )
    parser.add_argument(
        "--report-to",
        choices=["none", "wandb", "tensorboard"],
        default="none",
        help="External logger (metrics.jsonl + learning_curve.png are ALWAYS saved locally)",
    )
    parser.add_argument(
        "--push-to-hub",
        default=None,
        help="Optional Hugging Face Hub repo ID (e.g. user/qwen25-vl-cad-grpo-lora) to sync LoRA checkpoints every save_steps",
    )
    parser.add_argument(
        "--resume-from-checkpoint",
        default=None,
        help="Resume training from an existing checkpoint directory or 'true'",
    )
    parser.add_argument(
        "--init-lora",
        default=None,
        help="Warm-start LoRA adapter weights from a previous phase's final_lora_adapter directory (keeps fresh optimizer/schedule)",
    )
    parser.add_argument(
        "--num-procedural-variations",
        type=int,
        default=0,
        help="Extra parameterized procedural PBR Blender scenes to generate alongside the 6 seed scenes (e.g. 60-114 for Phase 5)",
    )
    parser.add_argument(
        "--multiturn-ratio",
        type=float,
        default=0.0,
        help="Fraction of extra multi-turn visual-critique RL examples (side-by-side Target | Previous Render) to mix into SFT & GRPO (e.g. 0.35)",
    )
    parser.add_argument(
        "--glb-bank-dir",
        default=None,
        help="Optional directory of pre-generated PBR-painted Hunyuan3D-2 `.glb` meshes to mix into Phase 8 procedural training scenes",
    )
    parser.add_argument(
        "--real-images-dataset",
        default=None,
        help="Train GRPO directly on a real photographs HF dataset (e.g. 'ellljoy/interior-design') with zero synthetic gt_code required",
    )
    parser.add_argument(
        "--num-real-images",
        type=int,
        default=200,
        help="Number of real photographs to load when --real-images-dataset is set",
    )
    parser.add_argument(
        "--include-text-prompt",
        action="store_true",
        help="Include scene text descriptions & keyword checks alongside target images (default: pure Image -> Blender)",
    )
    parser.add_argument(
        "--validate-pipeline",
        action="store_true",
        help="Compile dataset and verify Arrow -> 3D reward + format reward pipeline without downloading VLM weights",
    )
    args = parser.parse_args()

    hf_count = 0 if args.synthetic_only else args.num_hf_samples
    if args.env == "blender":
        from blender_env.dataset import PROCEDURAL_BLENDER_SCENES, build_grpo_blender_dataset, build_real_images_grpo_dataset
        from blender_env.reward import trl_blender_format_reward_fn, trl_grpo_blender_reward_fn

        if args.real_images_dataset:
            dataset = build_real_images_grpo_dataset(
                hf_dataset_id=args.real_images_dataset,
                num_samples=args.num_real_images,
                image_only=not args.include_text_prompt,
            )
            if args.sft_steps > 0:
                print("[Real-Image GRPO] Skipping SFT warmup (pure real-photo RL uses --init-lora warm-start).")
                args.sft_steps = 0
        else:
            dataset = build_grpo_blender_dataset(
                num_hf_samples=hf_count,
                hf_dataset_id=args.blender_dataset,
                include_procedural=True,
                num_procedural_variations=args.num_procedural_variations,
                multiturn_ratio=args.multiturn_ratio,
                glb_bank_dir=args.glb_bank_dir,
                image_only=not args.include_text_prompt,
            )
        active_reward_funcs = [trl_grpo_blender_reward_fn, trl_blender_format_reward_fn]
    else:
        from grpo_reward_adapter import trl_cad_format_reward_fn, trl_grpo_3d_reward_fn

        dataset = build_grpo_cad_dataset(num_hf_samples=hf_count, include_synthetic=True)
        active_reward_funcs = [trl_grpo_3d_reward_fn, trl_cad_format_reward_fn]

    if args.validate_pipeline:
        sample = dataset[0]
        metrics: dict[str, float] = {}
        if args.env == "blender":
            from PIL import ImageDraw

            preview_dir = Path(__file__).resolve().parent / "outputs" / "blender_evals"
            preview_dir.mkdir(parents=True, exist_ok=True)
            cols = min(5, len(dataset))
            rows = (min(10, len(dataset)) + cols - 1) // cols
            tw, hh = 240, 36
            sheet = Image.new("RGB", (tw * cols, (tw + hh) * rows), (241, 245, 249))
            dr = ImageDraw.Draw(sheet)
            for i in range(min(10, len(dataset))):
                row_i = dataset[i]
                r_idx, c_idx = divmod(i, cols)
                x0, y0 = c_idx * tw, r_idx * (tw + hh)
                dr.rectangle([(x0, y0), (x0 + tw - 2, y0 + hh - 2)], fill=(15, 23, 42))
                dr.text((x0 + 8, y0 + 10), f"{row_i['part_id']} (obj>={row_i['min_objects']})"[:32], fill=(248, 250, 252))
                sheet.paste(row_i["image"].resize((tw - 8, tw - 8), Image.Resampling.LANCZOS), (x0 + 4, y0 + hh + 4))
            preview_path = preview_dir / "blender_dataset_preview.png"
            sheet.save(preview_path)
            print(f"[Validate:blender] Saved dataset preview sheet -> {preview_path}")
            dummy_good = f"```python\n{PROCEDURAL_BLENDER_SCENES[0]['script']}\n```"
            dummy_bad = (
                "```python\nimport bpy\n"
                "m = bpy.data.materials.new('Gray')\n"
                "bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, 0.5))\n"
                "bpy.context.active_object.data.materials.append(m)\n```"
            )
            dummy_crash = "not valid python"
            r_3d = trl_grpo_blender_reward_fn(
                completions=[[{"role": "assistant", "content": dummy_good}], dummy_bad, dummy_crash],
                target_png_bytes=[sample["target_png_bytes"]] * 3,
                target_depth_png_bytes=[sample.get("target_depth_png_bytes", b"")] * 3,
                scene_prompt=[sample["scene_prompt"]] * 3,
                min_objects=[sample["min_objects"]] * 3,
                min_materials=[sample["min_materials"]] * 3,
                required_keywords=[sample["required_keywords"]] * 3,
                auto_light=[sample["auto_light"]] * 3,
                log_metric=lambda k, v: metrics.__setitem__(k, round(v, 4)),
            )
            r_fmt = trl_blender_format_reward_fn(
                completions=[[{"role": "assistant", "content": dummy_good}], dummy_bad, dummy_crash]
            )
        else:
            dummy_good = f"```python\n{SYNTHETIC_SEED_PARTS[0][1]}\n```"
            dummy_bad = "```python\nimport cadquery as cq\nresult = cq.Workplane('XY').box(10, 10, 10)\n```"
            dummy_crash = "not valid python"
            r_3d = trl_grpo_3d_reward_fn(
                completions=[[{"role": "assistant", "content": dummy_good}], dummy_bad, dummy_crash],
                gt_vertices=[sample["gt_vertices"]] * 3,
                gt_faces=[sample["gt_faces"]] * 3,
                log_metric=lambda k, v: metrics.__setitem__(k, round(v, 4)),
            )
            r_fmt = trl_cad_format_reward_fn(
                completions=[[{"role": "assistant", "content": dummy_good}], dummy_bad, dummy_crash]
            )
        print(f"[Validate:{args.env}] Dataset rows: {len(dataset)} | Columns: {dataset.column_names}")
        print(f"[Validate:{args.env}] Unsloth active: {args.unsloth} | vLLM available: {_vllm_available()}")
        print(f"[Validate:{args.env}] 3D rewards (exact / single-cube / crash): {[round(x, 4) for x in r_3d]}")
        print(f"[Validate:{args.env}] Format rewards (exact / single-cube / crash): {[round(x, 4) for x in r_fmt]}")
        print(f"[Validate:{args.env}] Logged metrics: {metrics}")
        from cad_env.metrics import GRPOMetricsTracker

        tracker = GRPOMetricsTracker(output_dir=args.output_dir, env_name=args.env)
        for mk, mv in metrics.items():
            tracker.record_submetric(mk, mv)
        tracker.record_submetric(f"{args.env}/reward_mean", float(sum(r_3d) / len(r_3d)))
        tracker.log_train_step(step=1, logs={"loss": 0.1, "reward": float(sum(r_3d) / len(r_3d))})
        summary = tracker.save_summary_and_plot()
        print(f"[Validate:{args.env}] Telemetry saved -> {summary['metrics_jsonl']} | {summary['plot_path']}")
        return

    from cad_env.metrics import GRPOMetricsCallback, GRPOMetricsTracker

    tracker = GRPOMetricsTracker(output_dir=args.output_dir, env_name=args.env)
    tracked_reward_funcs = [tracker.wrap_reward_fn(active_reward_funcs[0]), *active_reward_funcs[1:]]
    callbacks = [GRPOMetricsCallback(tracker)]

    if args.unsloth:
        trainer = create_unsloth_grpo_trainer(
            dataset=dataset,
            model_id=args.model,
            output_dir=args.output_dir,
            num_generations=args.num_generations,
            max_steps=args.max_steps,
            learning_rate=args.lr,
            max_completion_length=args.max_completion_length,
            max_seq_length=args.max_seq_length,
            lora_r=args.lora_r,
            use_4bit=not args.no_4bit,
            use_vllm=not args.no_vllm,
            gpu_memory_utilization=args.gpu_memory_utilization,
            report_to=args.report_to,
            push_to_hub_repo=args.push_to_hub,
            reward_funcs=tracked_reward_funcs,
            callbacks=callbacks,
            sft_steps=args.sft_steps,
            sft_lr=args.sft_lr,
            init_lora=args.init_lora,
        )
    else:
        trainer = create_grpo_trainer(
            dataset=dataset,
            model_id=args.model,
            output_dir=args.output_dir,
            num_generations=args.num_generations,
            max_steps=args.max_steps,
            learning_rate=args.lr,
            max_completion_length=args.max_completion_length,
            lora_r=args.lora_r,
            use_4bit=not args.no_4bit,
            use_vllm=args.use_vllm,
            vllm_gpu_memory_utilization=args.gpu_memory_utilization,
            report_to=args.report_to,
            push_to_hub_repo=args.push_to_hub,
            reward_funcs=tracked_reward_funcs,
            callbacks=callbacks,
            sft_steps=args.sft_steps,
            sft_lr=args.sft_lr,
            init_lora=args.init_lora,
        )

    mode_label = "Unsloth FastVisionModel" if args.unsloth else "HF PEFT LoRA"
    print(f"[GRPO:{args.env}] Starting {mode_label} GRPO training on {len(dataset)} tasks (G={args.num_generations}) ...")
    resume_arg: bool | str | None = None
    if args.resume_from_checkpoint:
        resume_arg = True if args.resume_from_checkpoint.lower() == "true" else args.resume_from_checkpoint
    trainer.train(resume_from_checkpoint=resume_arg)
    save_dir = Path(args.output_dir) / "final_lora_adapter"
    trainer.save_model(str(save_dir))
    print(f"[GRPO] Saved trained LoRA adapter to {save_dir}")
    if args.push_to_hub:
        trainer.push_to_hub()
        print(f"[GRPO] Pushed final LoRA adapter to Hugging Face Hub: {args.push_to_hub}")


if __name__ == "__main__":
    main()
