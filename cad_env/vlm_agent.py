"""Local Hugging Face Qwen2.5-VL agent for multi-turn Image-to-CAD self-correction."""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import time
from typing import Any, Optional

from PIL import Image
import torch

from grpo_reward_adapter import extract_python_code

SYSTEM_PROMPT = """You are an expert mechanical CAD engineer writing Python `cadquery` (v2) scripts to reconstruct 3D solids from 2D target images.

Rules:
1. Output ONLY one concise, executable top-level Python block fenced with ```python ... ``` (under 35 lines, no loops/if-checks, NEVER `return` at top level).
2. Start with `import cadquery as cq` and assign the final `cq.Workplane` solid to `result`.
3. Valid CadQuery v2 API signatures (ONLY use these exact signatures):
   - Box solid (already 3D — NEVER chain `.extrude()` after `.box()`):
     `cq.Workplane("XY").box(len_x, wid_y, hgt_z, centered=(True, True, False))`
   - Extruded cylinder or rectangle from an offset plane:
     `cq.Workplane("XY").workplane(offset=z0).center(cx, cy).circle(r).extrude(h)`
     `cq.Workplane("XY").workplane(offset=z0).center(cx, cy).rect(w, d).extrude(h)`
   - Boolean operations (use `.union()` and `.cut()`, NEVER `+` or `-`):
     `part = part_a.union(part_b)`
     `part = part.cut(cutter_solid)`
   - Through-holes (already 3D — NEVER chain `.extrude()` after `.hole()`):
     `part = part.faces(">Z").workplane().pushPoints([(x1, y1), (x2, y2)]).hole(diameter)`
   - Fillets & chamfers (positional float argument ONLY — NEVER `radius=...`; keep value < 0.35 * min thickness):
     `part = part.edges("|Z").fillet(4.0)`
     `part = part.edges(">Z").chamfer(2.0)`
4. Coordinate frame (matches the 4-view verification renderer):
   - `XY` is the horizontal ground plane; `+Z` points UP.
   - `FRONT (XZ)`: `+X` right, `+Z` up | `TOP (XY)`: `+X` right, `+Y` up | `RIGHT (YZ)`: `+Y` right, `+Z` up.
   - `ISOMETRIC`: camera looks from `(+X, -Y, +Z)` toward origin with `+Z` up.
   - Scoring normalizes centroid and max extent to 1.0, so relative X:Y:Z proportions, feature placement, cutouts/holes, and axis orientation determine your 3D IoU and Chamfer score.
"""


@dataclass
class VLMGeneration:
    raw_text: str
    code: str
    latency_s: float
    input_tokens: int
    output_tokens: int
    gpu_mem_allocated_gb: float


class Qwen25VLCADAgent:
    """Loads Qwen/Qwen2.5-VL-*-Instruct on GPU (auto 4-bit NF4 when VRAM is tight) for CAD generation."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-VL-3B-Instruct",
        quantization: str = "auto",
        lora_adapter: Optional[str] = None,
        min_pixels: int = 256 * 28 * 28,
        max_pixels: int = 512 * 28 * 28,
    ) -> None:
        import transformers
        from transformers import AutoProcessor

        self.model_id = model_id
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        use_4bit = False
        if self.device == "cuda":
            free_bytes, total_bytes = torch.cuda.mem_get_info()
            free_gb = free_bytes / (1024**3)
            total_gb = total_bytes / (1024**3)
            if quantization == "4bit":
                use_4bit = True
            elif quantization == "auto":
                use_4bit = free_gb < 8.2 or "7B" in model_id or "7b" in model_id
            print(
                f"[VLM] CUDA device: {torch.cuda.get_device_name(0)} "
                f"(free VRAM: {free_gb:.2f} / {total_gb:.2f} GiB) -> "
                f"loading {model_id} ({'4-bit NF4 + bf16' if use_4bit else 'bf16'})"
            )
        else:
            print(f"[VLM] CUDA unavailable -> loading {model_id} on CPU (float32)")

        model_cls = self._resolve_model_class()
        tf_major = int(transformers.__version__.split(".")[0])
        dtype_key = "dtype" if tf_major >= 5 else "torch_dtype"
        load_kwargs: dict[str, Any] = {}
        if tf_major >= 5 and importlib.util.find_spec("triton") is None:
            # Hub liger-kernels require Triton (Linux); disable on Windows to use native PyTorch CUDA/SDPA
            load_kwargs["use_kernels"] = False

        if self.device == "cuda":
            compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            if use_4bit:
                from transformers import BitsAndBytesConfig

                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=compute_dtype,
                )
                load_kwargs["device_map"] = {"": 0}
            else:
                load_kwargs[dtype_key] = compute_dtype
                load_kwargs["device_map"] = {"": 0}
        else:
            load_kwargs[dtype_key] = torch.float32

        t0 = time.perf_counter()
        if tf_major >= 5:
            self.processor = AutoProcessor.from_pretrained(
                model_id,
                size={"shortest_edge": min_pixels, "longest_edge": max_pixels},
            )
        else:
            self.processor = AutoProcessor.from_pretrained(
                model_id,
                min_pixels=min_pixels,
                max_pixels=max_pixels,
            )
        self.model = model_cls.from_pretrained(model_id, **load_kwargs)
        if lora_adapter:
            from peft import PeftModel

            print(f"[VLM] Attaching trained LoRA adapter: {lora_adapter}")
            self.model = PeftModel.from_pretrained(self.model, lora_adapter)
        self.model.eval()
        print(f"[VLM] Loaded {model_id} in {time.perf_counter() - t0:.1f}s")

    @staticmethod
    def _resolve_model_class():
        try:
            from transformers import Qwen2_5_VLForConditionalGeneration

            return Qwen2_5_VLForConditionalGeneration
        except ImportError:
            from transformers import AutoModelForImageTextToText

            return AutoModelForImageTextToText

    def generate_turn(
        self,
        target_image: Image.Image,
        turn_idx: int,
        max_turns: int,
        prior_turns: list[dict[str, Any]],
        best_four_view: Optional[Image.Image] = None,
        max_new_tokens: int = 512,
        temperature: float = 0.2,
    ) -> VLMGeneration:
        """Generate CadQuery code for `turn_idx` conditioned on target image + best visual/compiler feedback."""
        messages = self._build_messages(
            target_image=target_image,
            turn_idx=turn_idx,
            max_turns=max_turns,
            prior_turns=prior_turns,
            best_four_view=best_four_view,
        )

        text_prompt = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        images = self._extract_images(messages)
        inputs = self.processor(
            text=[text_prompt],
            images=images if images else None,
            padding=True,
            return_tensors="pt",
        )
        inputs = {
            k: (v.to(self.model.device) if hasattr(v, "to") else v)
            for k, v in inputs.items()
        }

        do_sample = temperature > 1e-4
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "repetition_penalty": 1.08,
        }
        if do_sample:
            torch.manual_seed(1000 + turn_idx * 97)
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = 0.92
        else:
            gen_kwargs["temperature"] = None
            gen_kwargs["top_p"] = None
            gen_kwargs["top_k"] = None

        t0 = time.perf_counter()
        with torch.inference_mode():
            generated_ids = self.model.generate(**inputs, **gen_kwargs)
        latency_s = time.perf_counter() - t0

        in_len = inputs["input_ids"].shape[1]
        trimmed_ids = generated_ids[:, in_len:]
        out_len = int(trimmed_ids.shape[1])
        raw_text = self.processor.batch_decode(
            trimmed_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0].strip()

        code = extract_python_code(raw_text)

        mem_gb = 0.0
        if self.device == "cuda":
            mem_gb = torch.cuda.memory_allocated(0) / (1024**3)
            del inputs, generated_ids, trimmed_ids
            torch.cuda.empty_cache()

        return VLMGeneration(
            raw_text=raw_text,
            code=code,
            latency_s=latency_s,
            input_tokens=int(in_len),
            output_tokens=out_len,
            gpu_mem_allocated_gb=mem_gb,
        )

    @staticmethod
    def _extract_images(messages: list[dict[str, Any]]) -> list[Image.Image]:
        imgs: list[Image.Image] = []
        for msg in messages:
            content = msg.get("content", [])
            if isinstance(content, list):
                for item in content:
                    if isinstance(item, dict) and item.get("type") == "image":
                        img = item.get("image")
                        if isinstance(img, Image.Image):
                            imgs.append(img.convert("RGB"))
        return imgs

    @staticmethod
    def _build_messages(
        target_image: Image.Image,
        turn_idx: int,
        max_turns: int,
        prior_turns: list[dict[str, Any]],
        best_four_view: Optional[Image.Image],
    ) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": target_image},
                    {
                        "type": "text",
                        "text": (
                            "[Turn 1] Examine this target 3D mechanical part carefully (count its walls/flanges/cylinders, "
                            "estimate its X:Y:Z aspect ratios, and locate any holes, slots, or cutouts). "
                            "Write a clean Python `cadquery` script assigning the final solid to `result`."
                        ),
                    },
                ],
            },
        ]

        if not prior_turns:
            return messages

        # Anchor refinement on the best compiling turn (so a failed edit doesn't erase visual 4-view feedback)
        compiled_turns = [pt for pt in prior_turns if pt["build_ok"]]
        failed_turns = [pt for pt in prior_turns if not pt["build_ok"]]

        if compiled_turns:
            anchor = max(compiled_turns, key=lambda pt: pt["reward"])
            messages.append(
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": f"```python\n{anchor['code']}\n```"}],
                }
            )
            feedback_items: list[dict[str, Any]] = []
            if best_four_view is not None:
                feedback_items.append({"type": "image", "image": best_four_view})

            err_notes = ""
            if failed_turns:
                err_lines = ["Recent compiler errors to AVOID (do NOT repeat these invalid calls):"]
                for ft in failed_turns[-2:]:
                    err_lines.append(f"  - Turn {ft['turn']} error: {ft['feedback']}")
                err_notes = "\n".join(err_lines) + "\n\n"

            feedback_items.append(
                {
                    "type": "text",
                    "text": (
                        f"Best working solid so far (Turn {anchor['turn']}):\n{anchor['feedback']}\n\n"
                        f"{err_notes}"
                        f"[Turn {turn_idx}/{max_turns}] Compare the 4-view render above against the initial TARGET image. "
                        "Produce a genuinely modified script that improves geometry accuracy (adjust box/cylinder "
                        "dimensions, wall/flange positions, cutouts/holes, or safe fillets) while avoiding any prior "
                        "errors. Output ONLY one complete ```python ... ``` block assigning `result`."
                    ),
                }
            )
            messages.append({"role": "user", "content": feedback_items})
        else:
            last = prior_turns[-1]
            messages.append(
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": f"```python\n{last['code']}\n```"}],
                }
            )
            err_history = "\n".join(f"- Turn {ft['turn']}: {ft['feedback']}" for ft in failed_turns)
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                f"All previous attempts failed to compile:\n{err_history}\n\n"
                                f"[Turn {turn_idx}/{max_turns}] Write a simple, valid `cadquery` script from scratch "
                                "using ONLY `cq.Workplane('XY').box(...)`, `.circle(...).extrude(...)`, `.union(...)`, "
                                "and `.cut(...)`. Assign the final solid to `result`."
                            ),
                        }
                    ],
                }
            )

        return messages
