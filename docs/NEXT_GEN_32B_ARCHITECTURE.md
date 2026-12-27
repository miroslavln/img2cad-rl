# Image-to-Blender Scene Agent: Phases 1–14 Post-Mortem & Gated `32B` Plan

> **Purpose:** An honest record of what Phases 1–14 (`Qwen2.5-VL-7B` + `Hunyuan3D-2` + `Depth-Anything-V2-Metric` + Blender 4.2 + GRPO) actually established, what is still unverified, and a **gated, go/no-go plan** for deciding whether — and how — to train `Qwen2.5-VL-32B`.
>
> **Revision note (2026-12-27):** Updated with measured findings from **Phase S0** (local audit, rotation & physics exploit fixes, reward ceiling) and the **Phase S1.1 10-scene × 3-seed `Hypersim` GPU bake-off** (`\$3.05` on `RTX 6000 Ada 48GB`). S1.1 decisively showed that token-guessed 3D coordinates (`Phase 13 7B`: `0.0589` 3D Box IoU, `64.6%` scale error) lose by **`5×–8.4×`** to dedicated 3D vision backbones (`D_5dof`: `0.2914`; raw `SAM 3D Objects`: `0.4938` in `40.1 s/scene`). The project has therefore pivoted to the 4-layer architecture in `docs/SOTA_HYBRID_PLAN.md`, where vision models handle 3D geometry/pose and the VLM is reserved for semantic relations, materials, lighting, and visual refinement.
>
> **Earlier revision note (2026-12-26):** Replaced the "clean-slate `32B` blueprint" after review found that several premises (scale as the bottleneck, working yaw calibration, a `0.2655` "oracle" target, and a ~\$20 budget) were not supported by our own logs.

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

1. **Imported assets never rotated (fixed 2026-12-26, verified in S0).** Every `.glb` and Poly Haven asset in earlier phases rendered at 0°, whatever `rot_z_deg` the model chose, because glTF imports use quaternion mode and ignore `rotation_euler`. In addition, off-center mesh origins swung assets on an arc when rotated. Both are fixed across all three `scene_lib.py` loaders and verified in `tests/test_asset_rotation.py`. Cached S3 `canonical_yaw_deg` values still need recomputing if the `Hunyuan3D-2` cache is reused.
2. **Physics checks were bypassable by object name (fixed 2026-12-27 in S0).** `is_structural` in `headless_blender.py` (and `structural_tags` in `scene_lib.resolve_collisions`) previously matched name substrings (`wall`, `art`, `window`, `pane`), allowing names like `cart` or `wall_chair` to skip collision and floating checks and diluting the floating-penalty denominator with structural meshes. Closed via typed `obj["is_structural"] = True` custom properties written solely from architectural builder `kind`; covered by `tests/test_structural_exploit.py`.
3. **Phase 14 SFT trained on fabricated critique feedback.** The `render_and_critique` tool responses in SFT trajectories were hard-coded (`reward_total: 0.44`, `r_visual: 0.66`, etc.) rather than measured. Future SFT data must use real reward values from actual renders.
4. **Multi-turn RL is not implemented.** All GRPO so far scores a single completion via TRL `GRPOTrainer`. Multi-turn refinement is only used at eval time. Any plan assuming multi-turn RL episodes needs a custom rollout loop first.
5. **Reward ceiling was unknown (measured 2026-12-27 in S0).** Scoring renders in `headless_blender.py` (`outputs/s0_audit/reward_ceiling_report.json`) established a Cycles self-render ceiling of **`R = 0.9295`** (same scene at 24 vs 64 spp; ~`0.07` irreducible Monte Carlo + LPIPS/DINO noise) and a hand-authored parametric `scene_lib` DSL ceiling of **`R = 0.3480`** on `Nano Banana v2` (`modern_dining_room`: `0.4153`, `scandi_bedroom`: `0.3407`, `stone_courtyard_arch`: `0.2879`). Parametric primitives alone top out around `~0.35`, confirming that real per-object 3D meshes are mandatory for higher realism.
6. **Prompt-keyword environment routing (replaced in Layer 1 `moge_room.py`).** `vision_priors.analyze_photo` chose `conservatory`/`colonnade`/`zen_patio` from caption keywords; `blender_env/moge_room.py` now infers indoor vs. outdoor and room planes directly from pixels and `MoGe-2` metric point/normal maps.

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

## 8. Compute Notes for `32B` (If S4 Gate Passes)

- **Inference:** 4-bit `32B` (~20–22 GB) fits a single 48 GB GPU alongside Hunyuan3D-2 or `SAM 3D Objects` offloaded to CPU.
- **Training:** `r=64` LoRA, 1408-token completions, G=4–6 with gradient checkpointing is tight on 48 GB; plan for `2×48 GB` (policy on GPU 0; 3D backbone, evaluators, Blender on GPU 1) or `1×80 GB`.
- **Unverified:** `vLLM` fast generation for Qwen2.5-VL-32B via Unsloth, and headless EEVEE in Vast containers. Test both in a short smoke run before committing to timings that depend on them.
- **Persistent Blender workers** (socket-driven, reset scene instead of re-spawning `blender -b`) would remove ~1.2 s per render and are worth building before any long GRPO run regardless of model size.

---

## 9. Phase S0 & S1.1 Update: What We Executed and Learned (2026-12-27)

Before spending on `32B` training, we executed **Phase S0** (local audit + defect fixes + 3D evaluation harness) and the **Phase S1.1 10-scene × 3-seed GPU geometry pilot** under `docs/SOTA_HYBRID_PLAN.md`.

### 9.1 Phase S0 Findings (Local, `\$0`)
- **S3 `Hunyuan3D-2` cache audit (`outputs/s0_audit/s3_cache_audit.json`):** Out of `600` scenes in `s3://img2cad-hy3d-cache-211125529762/img2cad-hy3d-1500/`, **`576` (`96.0%`) are healthy** (`1,485` valid `.glb` meshes), while **`24` pre-`354b869` items have `0` `.glb`s** despite having `meta.json` completion markers (`570` still had rectangular `u2net` crops rather than `SAM-2` masks).
- **3D & editability harnesses (`benchmarks/eval_recon.py`, `benchmarks/eval_editability.py`):** Built unified `Sim(3)`-aligned 3D evaluation (symmetry-aware 3D OBB IoU, visible-surface F-score/Chamfer via vectorized Möller–Trumbore raycasting on `Hypersim`, full-surface F-score + front-axis yaw on `3D-FRONT`, and native Cycles relighting + single-object edit isolation). All `12/12` Cycles unit tests pass.

### 9.2 Phase S1.1 10-Scene × 3-Seed `Hypersim` Bake-Off (`\$3.05`, `RTX 6000 Ada 48GB`)
Evaluated `180` reconstructions (`10` held-out `Hypersim` test-split scenes × `3` seeds × `6` variants, `54` objects/seed, identical `Sim(3)` alignment across all systems):

| System | Description | 3D Box IoU | Box F1@0.25 | Vis F1@5cm | Vis F1@10cm | Vis Chamfer | Unaligned Scale Err | Time / Scene |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`C0`** | `SAM 3D Objects` (`facebook/sam-3d-objects`, raw) | **`0.4938`** | **`0.9167`** | **`0.2821`** | **`0.5635`** | **`11.6 cm`** | — *(normalized)* | **`40.1 s`** (`7.4 s/obj`) |
| **`C1`** *(fixed offline)* | `SAM 3D Objects` + rigid whole-scene floor lift | **`0.4922`** | **`0.9167`** | *pending mesh run* | *pending* | *pending* | `10.53%` | `~40.5 s` |
| **`C1`** *(old cloud)* | `SAM 3D Objects` + AABB separation & per-box lift | `0.3579` | `0.6928` | `0.1585` | `0.3600` | `21.3 cm` | `10.33%` | `40.5 s` |
| **`D_5dof`** | `MoGe-2` + `Hunyuan3D-2` + `Orient-Anything` + 5-DoF solver | `0.2914` | `0.5011` | `0.1625` | `0.3316` | `25.9 cm` | **`8.44%`** | `148.9 s` (`25.2 s/obj`) |
| **`D_7dof`** | Same as `D_5dof` with regularized anisotropic 7-DoF scale | `0.2877` | `0.4856` | `0.1633` | `0.3206` | `27.2 cm` | `10.35%` | `157.8 s` |
| **`B`** | `VAST-AI/MIDI-3D` (OOD on real/V-Ray `Hypersim` crops) | `0.1226` | `0.1928` | `0.0509` | `0.1396` | `50.9 cm` | — *(normalized)* | `89.6 s` (`16.6 s/obj`) |
| **`A`** | `Phase 13 7B` LoRA (glTF yaw fix + shared `HY3D` meshes) | `0.0589` | `0.0639` | `0.0285` | `0.0728` | `81.6 cm` | `64.61%` | `150.2 s` (`13.9 s` VLM) |

### 9.3 Key Technical Lessons Learned
1. **Token-guessed 3D layout is the bottleneck — not `7B` vs `32B` parameter count.** Even with glTF quaternion rotation fixed and given the *exact same* `Hunyuan3D-2` meshes as `D`, `Phase 13 7B` (`System A`) scored `0.0589` Box IoU (`64.6%` metric scale error). Dedicated 3D vision backbones beat LLM-emitted coordinates by **`5×` (`D_5dof`) to `8.4×` (`SAM 3D Objects`)**. Scaling an LLM to `32B` to guess `(x, y, z, yaw)` tokens is the wrong division of labor; geometry belongs in vision/solver layers (Layers 1–3), while the VLM belongs in Layer 4 (instancing, constraints, PBR materials, lighting, and visual critique).
2. **Heuristic AABB separation damages real indoor layouts.** Our initial `C1` cleanup dropped `SAM 3D Objects` from `0.4938` to `0.3579` (and `0.3275` in `5e3b47d`) for two reasons: (a) `11/124` ground-truth `Hypersim` object box pairs legitimately overlap in 3D OBB space (e.g., dining chairs tucked under tables), so pushing AABBs apart destroys true layouts; and (b) clamping only sunken objects (`z_min < floor_z`) distorts relative Z heights when `floor_z` is imperfect. Replacing per-object clamping with a **whole-scene rigid vertical lift** and making overlap separation opt-in (`separate_overlaps=False`) restored `C1` Box IoU to **`0.4922`** (`95% CI [-0.0038, -0.0003]` vs `C0`).
3. **Anisotropic 7-DoF scale (`sx, sy, sz`) adds no accuracy over uniform 5-DoF scale.** `D_7dof - D_5dof` measured `-0.0037` Box IoU (`95% CI [-0.021, +0.015]`) and `+0.0008` Vis F1@5cm (`95% CI [-0.011, +0.014]`) while costing extra solve time. `7-DoF` is dropped.
4. **Two concrete Layer-1 (`MoGe-2`) failure modes surfaced on cluttered rooms — and both have clean physical fixes:**
   - *Weakly-supported camera roll:* On `ai_022_001` (`0.55%` visible floor), sloped surface normals outvoted the true vertical, inducing a `-36.2°` camera roll (`D` scored `0.000`). Adding `gravity_support` (`< 0.60` support with `|roll| > 20°` falls back to a zero-roll pitch sweep) reduced `ai_022_001` gravity error from `34°` to `6.4°` on local `MoGe-2` ViT-B while leaving the other 9 scenes unchanged (`≤ 2°`).
   - *Occluded-floor (`< 8%`) anchor selection & solver Z-bounds coupling:* All 8 pilot scenes with `≥ 8%` visible floor matched GT camera height closely (including `ai_008_005`: `0.35 m` vs GT `0.36 m`). On `ai_001_010` (`4.05%` floor, GT `1.55 m`) and `ai_022_001` (`0.55%` floor, GT `1.81 m`), every true floor object either touched an image border or was base-occluded, leaving only elevated wall cabinets / pendant lamps in `obj_bottoms`. Taking `floor_z_in_rot = min(obj_bottoms)` overwrote a valid `-1.55 m` RANSAC floor plane (`>15,000` pixels), clamped `cam_height_m = 0.35 m`, pushed 80% of room points `1.2 m` underground (`Z < 0`), and triggered inverted `(max(0.0, z0_init - 0.10), z0_init + 0.25)` bounds in `pose_solver.py`. Fix before S1.2: never let `obj_bottoms` raise `floor_z_in_rot` above a supported RANSAC floor mode or the lower `Z` percentile of observed room geometry, ignore upper-half ceiling/wall masks as floor anchors, and remove the `0.0` lower-bound clip inside `pose_solver.py` prior to whole-scene lift.
5. **Hardware & speed implications (`SAM 3D Objects` vs `Hunyuan3D-2`):**
   - `SAM 3D Objects` runs in **`7.4 s/object`** (`3.4×` faster than `Hunyuan3D-2` shape-only at `25.2 s/object`), peaks at `24.4 GB` VRAM, and pins `torch==2.5.1+cu121`, `kaolin==0.17.0`, and `spconv-cu121==2.3.8` (`sm_80/86/89` — incompatible with RTX 5090 Blackwell `sm_120`). `RTX 6000 Ada 48GB` / `A40 48GB` (`~\$0.54–0.65/hr`) is therefore the standard S1 GPU target.
6. **Reproducibility & cloud-artifact hygiene:**
   - Always verify offline re-scores through committed code (`benchmarks/rescore_s1_c1.py`), never ad-hoc scratch scripts (`0.4540` retracted).
   - Always save pre-cleanup raw poses for `System D` and sync generated mesh artifacts (or keep the instance alive until offline checks finish) if visible-surface mesh metrics may need re-scoring without a GPU rerun.
