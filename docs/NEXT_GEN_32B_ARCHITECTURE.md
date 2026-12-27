# Image-to-Blender Scene Agent: Phases 1–14 Post-Mortem & Gated `32B` Plan

> **Purpose:** An honest record of what Phases 1–14 (`Qwen2.5-VL-7B` + `Hunyuan3D-2` + `Depth-Anything-V2-Metric` + Blender 4.2 + GRPO) actually established, what is still unverified, and a **gated, go/no-go plan** for deciding whether — and how — to train `Qwen2.5-VL-32B`.
>
> **Revision note (2026-12-26):** This replaces the earlier "clean-slate `32B` blueprint". A review found that several of its premises (scale as the bottleneck, working yaw calibration, a `0.2655` "oracle" target, and a ~\$20 budget) were not supported by our own logs. Corrections are called out inline.

---

## 1. Results So Far (`Nano Banana v2`, 12 scenes, `512×512`, AgX Cycles 24 spp)

| Phase | What changed | Mean `R` | In-Dom (4) | OOD (8) | Compile |
| :--- | :--- | :---: | :---: | :---: | :---: |
| 6 (`7B` RL) | Raw-Python codegen, Poly Haven only | `0.1925` | `0.3169` | `0.1303` | `67%` |
| 8 (`7B` real-photo RL) | 450 GRPO steps on real photos, Hunyuan3D-2 `.glb`s | `0.1985` | `0.1995` | `0.1980` | `92%` |
| `32B` zero-shot | **Raw-Python pipeline**, no training | `0.0576` | `0.0974` | `0.0377` | `50%` |
| 9 (`7B` tool SFT) | Python-inside-JSON tool calls | `0.0285` | `0.0855` | `0.0000` | `25%` |
| 10 (`7B`) | Declarative atomic JSON tools, metric depth priors, CPU-offloaded Hunyuan3D-2 | `0.2088` | `0.2481` | `0.1891` | `100%` |
| 11 (`7B`) | Unclipped GRPO (1280 tok), 2D reprojection reward | `0.2140` | `0.2580` | `0.1920` | `100%` |
| 12 (`7B`) | glTF dielectric material fix, AABB collision solver | `0.2420` | `0.2683` | `0.2383` | `100%` |
| 13 (`7B`) | Up to 8 hero assets/scene, hollow-arch filter, outdoor depth model, physics tag sync | **`0.2470`** | `0.3033` | `0.2190` | `100%` |
| 14 (`7B`) | Macro-tool SFT (`place_array`, `scatter_foliage`) + 80-step mixed GRPO | `0.2393` best (Step 0) | `0.2817` | `0.2181` | `100%` → `92%` |

**How to read this table:**
- **Run-to-run noise is large and was never measured.** The same adapter (`lora_grpo100`) scored `0.2420`, `0.2470`, and `0.2393` across Phases 12–14 (environment also changed between runs). Single scenes swing by `±0.05–0.10` (`stone_courtyard_arch`: `0.2718` vs `0.2250`, same adapter). With 12 scenes, sampling at `T=0.8`, and one seed, **differences below roughly `±0.02` in the mean should be treated as noise.**
- **Phase 14 training did not improve the single-adapter score.** Its best checkpoint was the untrained Step 0. Some dense scenes improved at intermediate checkpoints (e.g. `minimalist_kitchen_island` `0.1453 → 0.2355` at GRPO Step 40) while sparse scenes regressed.
- **The `0.2655` "specialist oracle" is withdrawn as a metric.** It picks the best of four checkpoints *per test scene*, i.e. it is selected on the test set. It is an upper bound on routing, not an achievable score.
- **The benchmark is now partly overfit.** Across 14 phases, `scene_lib` primitives (3-arch colonnade, barrel-vault conservatory, shoji pavilion, `cabinet_wall`), prompt-keyword routing in `vision_priors.py`, and the Phase 14 SFT archetypes were all designed while looking at these 12 scenes. Scores on them overstate generalization.

---

## 2. What Is Actually Solved (Verified in Logs)

| Fix | Where | Evidence |
| :--- | :--- | :--- |
| Declarative atomic JSON tools instead of Python-in-JSON | `blender_env/scene_graph_tools.py` | `100%` compile across 100+ scene evals (Phases 10–14 Step 40) |
| CPU offload of Hunyuan3D-2 before Blender renders | `scene_graph_tools.offload_hunyuan_to_cpu` | Zero Cycles CUDA OOMs since Phase 10 |
| `max_completion_length` 640 → 1280–1408 | `train_phase11.py`, `train_phase14.py` | `clipped_ratio` 80% → 0–10% |
| `trimesh` glTF `metallicFactor=1.0` black-material bug | `scene_lib._fix_imported_glb_materials` | Phase 12 visual fix; mean `0.214 → 0.242` |
| Hollow arches must stay parametric, not Hunyuan3D-2 | `run_hunyuan_scene_eval.py`, `scene_graph_tools._match_registered_glb_entry` | `stone_courtyard_arch` `0.137` (`.glb` arch) vs `0.27–0.34` (parametric) |
| Elevated architecture must be tagged structural | `headless_blender.py` | `japanese_zen_patio` stopped losing physics score on roof eaves (`phys 0.63 → 1.00`) |
| Aisle-preserving collision solver for walkway scenes | `scene_lib.resolve_collisions` | `botanical_conservatory` `phys = 1.00` at Step 0 |

---

## 3. Known Defects & Unverified Claims (Must Fix Before Any Large Run)

1. **Imported assets never rotated (fixed 2026-12-26).** Every `.glb` and Poly Haven asset in earlier phases rendered at 0°, whatever `rot_z_deg` the model chose, because glTF imports use quaternion mode and ignore `rotation_euler`. RL could not learn yaw for these assets, and all scores above include this bug. Yaw calibration also crashed on import, which is why Phase 12–14 logs show `match=-1000000000.000`; `ca51f38` fixed that after Phase 14 ran. Both are covered by `tests/test_asset_rotation.py`. Cached yaws still need recomputing.
2. **Physics checks are bypassable by object name.** `is_structural` in `headless_blender.py` (and `structural_tags` in `scene_lib.resolve_collisions`) is decided by name substring. Any object whose name contains `wall`, `art`, `window`, `pane`, etc. skips collision and floating checks — and `art` also matches `cart`, `party`, `artichoke`. A policy under RL can exploit this. **Fix:** set a structural flag from the compiled object `kind` (or a custom property written by `compile_to_python`), never from the name.
3. **Phase 14 SFT trained on fabricated critique feedback.** The `render_and_critique` tool responses in SFT trajectories were hard-coded (`reward_total: 0.44`, `r_visual: 0.66`, etc.) rather than measured. Future SFT data must use real reward values from actual renders.
4. **Multi-turn RL is not implemented.** All GRPO so far scores a single completion via TRL `GRPOTrainer`. Multi-turn refinement is only used at eval time. Any plan assuming 3–4 turn RL episodes needs a custom rollout loop first.
5. **Reward ceiling is unknown.** We have never scored a near-ideal, hand-built scene for each target. Without that, targets like "`R ≥ 0.35–0.45`" may be unreachable by construction.
6. **Prompt-keyword environment routing.** `vision_priors.analyze_photo` chooses `conservatory`/`colonnade`/`zen_patio` from caption keywords. On images without matching captions this silently falls back to `room`. Needs an image-based classifier or must be acknowledged as a caption dependency.

---

## 4. Is Model Scale the Bottleneck? (Open Question)

The earlier blueprint concluded that a 4-bit `7B` LoRA had hit a capacity limit ("sparse-vs-dense plasticity trade-off"). **That is a hypothesis, not a measurement:**
- The only `32B` result (`0.0576`) used the old raw-Python pipeline at `50%` compile. `32B` has never been tested on the current atomic-tool pipeline.
- Phase 14's regression on sparse scenes is equally consistent with (a) SFT data that over-represented dense scenes, (b) fabricated feedback in SFT data, (c) eval noise, or (d) too few GRPO steps.
- Competing explanations that are model-size-independent: imprecise camera estimation, rectangular `u2net` crops, broken yaw calibration, and the unknown reward ceiling.

The plan below is built to answer this question cheaply before spending on `32B` training.

---

## 5. Gated Plan

Each gate has a cost estimate, a deliverable, and a go/no-go criterion. Do not proceed past a failed gate.

### Gate 0 — Fix measurement *(local, ~\$0)*
- **Held-out test set:** ≥12 new scenes (indoor sparse, indoor dense, outdoor) that no `scene_lib` primitive, SFT archetype, or keyword rule was designed around. Keep the existing 12 as a dev set.
- **Repeat evals:** 3 seeds per configuration; report mean ± std for overall, in-domain, OOD, and held-out.
- **Reward ceiling:** hand-author near-ideal declarative scene graphs for each target and score them. This sets the realistic target.
- **Go:** noise band and ceiling are known. Every later comparison uses them.

### Gate 1 — Fix known defects *(local, ~\$0)*
- Structural flag from object `kind`, not name (`headless_blender.py`, `scene_lib.resolve_collisions`, object-count logic).
- Recompute cached yaws with the fixed calibration and check them on real assets.
- Regenerate SFT data with real measured critique values.
- Add an over-placement penalty keyed on asset type (not name), e.g.
  $$g_{\text{count}} = \min\!\left(1, \tfrac{n}{n_{\text{req}}}\right)^{1.5} \cdot \exp\!\left(-0.18 \cdot \max(0,\, n_{\text{furniture}} - n_{\text{req}} - 2)\right)$$
- **Go:** unit tests confirm the name-based exploit is closed; re-run the current best `7B` adapter (3 seeds) to establish the corrected baseline.

### Gate 2 — Strong `7B` baselines *(~\$1–2 on one RTX 5090)*
- Corrected `lora_grpo100` baseline (from Gate 1).
- **Density router:** Stage-1 detection count ≤4 → `lora_grpo100`, ≥5 → `phase14/step_40_lora`. Route on detections only (no test-set selection).
- **Go:** the better of the two becomes **the bar `32B` must beat** on the held-out set, beyond the noise band.

### Gate 3 — `32B` zero-shot on the current pipeline *(~\$2–4)*
- `unsloth/Qwen2.5-VL-32B-Instruct-bnb-4bit` on the atomic-tool pipeline, 3 seeds, dev + held-out sets.
- Hardware: a single 48 GB GPU is sufficient for inference.
- **Go:** `32B` zero-shot is within reach of, or exceeds, the `7B` bar. **No-go:** if it is clearly worse and shows no better tool-use quality (object counts, collisions, framing), scale is not the bottleneck — spend instead on Section 6 perception upgrades with `7B`.

### Gate 4 — `32B` SFT only *(~\$5–8)*
- ~250 steps on balanced data (≈50% sparse 2–4 objects, ≈50% dense/outdoor 6–12), with **real** measured critique turns, LoRA `r=64`.
- **Go:** beats both `32B` zero-shot and the `7B` bar on the held-out set beyond the noise band.

### Gate 5 — Build multi-turn RL *(engineering, local)*
- Custom rollout loop that executes tool calls, renders, feeds back the 3-panel critique, and assigns credit across turns (or explicitly decide to stay single-turn and drop multi-turn claims).
- Verify on `7B` first for a handful of steps.

### Gate 6 — `32B` GRPO *(only after Gates 3–5 pass)*
- Single-turn or multi-turn depending on Gate 5; Cycles 256px for layout rewards (EEVEE headless on Vast is **untested** — validate before relying on it).
- Periodic eval on dev + held-out with 3 seeds; keep best checkpoint by held-out score.

---

## 6. Perception Upgrades (Useful at Any Model Size)

These address bottlenecks that model scale alone will not fix:
- **Camera & depth:** `MoGe` (or similar) for focal length, pitch/roll, and floor plane, replacing the heuristic camera distance in `vision_priors.py`.
- **Instance masks:** `GroundingDINO` + `SAM-2` instead of rectangular `u2net` crops — cleaner Hunyuan3D-2 inputs and pixel-level mask-IoU reward instead of 2D box IoU.
- **Environment classification from pixels**, not caption keywords.
- **Material synthesis:** crop-to-SVBRDF for floors/walls/countertops once layout quality is no longer the dominant error.

---

## 7. Budget (Estimates, Not Quotes)

Extrapolated from measured `7B` timings (~40 s/GRPO step, G=4, Cycles 256px) and ~40 s per PBR-painted Hunyuan3D-2 asset on an RTX 5090.

| Item | Previous plan | Revised estimate | Basis |
| :--- | :---: | :---: | :--- |
| Gates 0–1 | — | ~\$0 | Local work |
| Gate 2 (`7B` baselines, 3 seeds) | — | ~\$1–2 | ~45 min/eval on RTX 5090 |
| Gate 3 (`32B` zero-shot, 3 seeds) | — | ~\$2–4 | 48 GB GPU, slower decoding |
| Gate 4 (`32B` SFT) | ~\$0.80 | ~\$5–8 | Incl. eval |
| Hunyuan3D-2 cache for 1,500 photos | ~\$12 | ~\$40–60 | ~7,500 assets × ~40 s ≈ 80+ GPU-hours |
| Gate 6 Stage 2 (400 GRPO steps) | ~\$3.80 | ~\$15–25 | `32B` likely 120–200 s/step |
| Gate 6 Stage 3 (200 steps, 512px) | ~\$3.80 | ~\$10–20 | Slower renders |
| **Total if all gates pass** | **~\$20.50** | **~\$75–120** | Before failed runs / retries |

**Cost to answer "is scale the bottleneck?" (Gates 0–3): ~\$3–6.**

---

## 8. Compute Notes for `32B` (If Gate 3 Passes)

- **Inference:** 4-bit `32B` (~20–22 GB) fits a single 48 GB GPU alongside Hunyuan3D-2 offloaded to CPU.
- **Training:** `r=64` LoRA, 1408-token completions, G=4–6 with gradient checkpointing is tight on 48 GB; plan for `2×48 GB` (policy on GPU 0; Hunyuan3D-2, evaluators, Blender on GPU 1) or `1×80 GB`.
- **Unverified:** `vLLM` fast generation for Qwen2.5-VL-32B via Unsloth, and headless EEVEE in Vast containers. Test both in a short smoke run before committing to timings that depend on them.
- **Persistent Blender workers** (socket-driven, reset scene instead of re-spawning `blender -b`) would remove ~1.2 s per render and are worth building before any long GRPO run regardless of model size.
