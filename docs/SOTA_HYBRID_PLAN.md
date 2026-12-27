# SOTA Hybrid Plan: Geometric Reconstruction + VLM Inverse-Rendering in Blender

> **Goal:** From one photo, produce the best **editable, relightable Blender scene**: separate named objects, a parametric room, PBR materials, and real lights.
>
> **Approach:** Geometry comes from vision models and solvers, not LLM-written coordinates. The VLM handles what they lack: object relations, materials, lighting, and visual correction. RL is used only if untrained search leaves a measurable gap.
>
> **Revision note (2026-12-26 v4):** Main changes from v3: (1) imported assets ignored `rot_z_deg` in every earlier phase; now fixed and tested, so Phase 13 must be re-run before it is a baseline; (2) `Hypersim` meshes are not free, so it is scored on 3D boxes and visible surfaces only; (3) `3D-FRONT` is limited to `MIDI`'s published test split; (4) raw `SAM 3D Objects` gets its own row, and 5 vs 7 DoF is an ablation; (5) margins come from the S1 pilot; (6) the asset-transfer check moves after SFT, where it can actually be run; (7) S1 is re-budgeted. Section 6 has the full history.

---

## 1. Claim and Scope

**Claim to test:** on held-out photos, our output matches the best open single-image reconstruction system on 3D object layout, and beats it on editability and relighting.

**Not claimed:** general state of the art in 3D reconstruction, or better object shapes than the generators we build on.

If 3D layout is worse than the best baseline, the claim fails, however good the renders look.

---

## 2. Architecture

| Layer | Job | Default | Decided by |
| :--- | :--- | :--- | :--- |
| **1. Camera & room** | Focal length, pitch/roll, point map, floor/wall/ceiling planes, window cutouts | `MoGe-2` + `GroundingDINO`/`SAM-2` masks + gravity-constrained RANSAC planes | S1 |
| **2. Objects** | Shape, texture, and initial pose per object | **Open:** `SAM 3D Objects` or `Hunyuan3D-2` | S1 |
| **3. Pose & contact** | Final `x, y, z, yaw` + scale (uniform, or regularized `sx, sy, sz`), support, non-penetration | **Open:** contact + box-extent cleanup, or full solver | S1 |
| **4. VLM agent** | Relations, duplicates, materials, lighting, small corrections | `Qwen2.5-VL-7B` + Best-of-*K* | S3 |

**Layer 1 (`blender_env/moge_room.py`).**
- Indoor/outdoor is inferred from pixels (sky/ground masks and depth distribution), not caption keywords. `SAM-2` takes no text prompts, so `GroundingDINO` supplies boxes.
- **Model version:** use `MoGe-2` (`microsoft/moge-2-vitl-normal`) or `MoGe-3`. `MoGe-1` (`moge-vitl`) is not metric.
- **Gravity:** `MoGe` returns points, normals, and intrinsics, not pitch or roll. Estimate gravity from floor/ceiling normals, or from the shared vertical direction of two non-parallel walls, then constrain the RANSAC planes to it.
- **Occluded floor:** when visible floor covers `< 8%` of the image, use the lowest bottom edge among objects that are *not* cut off by the image border or another object. If there are none, assume a default camera height and mark the scene low-confidence.
- **Outdoor:** in outdoor/semi-outdoor scenes, extrude walls strictly as **2D-mask-clipped 3D facade polygons**, never infinite intersecting room planes.

**Layer 3 (`blender_env/pose_solver.py`).**
- **Yaw first.** Alpha silhouettes confuse `0°` and `180°` on symmetric furniture. For System D, start from `Orient Anything` (prefer V2, released December 2025) plus the top 3 render-and-compare candidates (RGB + depth + silhouette), and refine all 3.
- **Then scale: 5 DoF vs. 7 DoF is an ablation, not an assumption.** Generated meshes can have wrong proportions, which uniform scale cannot fix. But anisotropic scale has its own failure modes:
  - Swapping `sx` and `sy` looks like a `90°` turn, so it can hide a yaw error from box IoU. Keep yaw within `±20°` of the chosen candidate while fitting scale.
  - Extent hidden from the camera is not observed. Use a log-ratio prior and limit stretch to `±35%` per axis (starting value; tune on the pilot).
- Fit partial `MoGe` points to the *visible* mesh surface only (matching to the full mesh biases depth and scale), jointly with silhouette, floor/parent support, and AABB non-penetration terms.

**Layer 4 tools (`blender_env/hybrid_tools.py`).**
- `link_instances(member_ids, canonical_id, arrangement)`
- `set_constraint(obj_id, relation, target_id)`, re-solved by Layer 3
- `assign_pbr_material(target_id, mode, roughness, metallic, tint_rgb)`
- `tune_lighting(hdri, hdri_rot_deg, hdri_strength, window_energy, sun_energy, sun_az_el, exposure_ev)`
- `nudge_pose(obj_id, d_xy, d_yaw_deg, scale_mult)`

---

## 3. Evaluation

Stochastic systems use 3 seeds and report mean ± std (in S1, on a fixed 20-scene subset to control cost). Test scenes must be disjoint from the 600 cached S3 IDs, the 12 `Nano Banana v2` scenes, and anything used to design primitives or prompts.

### 3.1 Benchmarks

| Set | Role | Metrics |
| :--- | :--- | :--- |
| **`Hypersim`, 50 held-out clean scenes** (tone-mapped, whole-object filtered) | **Primary: layout** | Symmetry-aware 3D box IoU; *visible-surface* F-score and Chamfer |
| **`3D-FRONT`, 30 scenes from `MIDI`'s test split** | **Primary: full geometry & yaw** | Full-scene F-score and Chamfer, 3D box IoU, yaw error, native Cycles relighting error |
| **50 held-out real photos** (`ADE20K` + others) | Secondary (no 3D ground truth) | LPIPS, DreamSim/DINOv2, mask IoU, zero-collision rate, blind human preference |
| **Editability & relighting suite** (built in S0) | **Primary** for the claim | See 3.3 |
| **12 `Nano Banana v2` scenes** | Dev set only | Existing reward `R` |

*Note on `Hypersim` yaw:* Raw `Hypersim` Evermotion assets do not share a consistent semantic front axis (`+Y` vs `+X` vs `-Y` varies per mesh), so raw `yaw error` is undefined on `Hypersim` unless front axes are manually tagged. Yaw error is evaluated on `3D-FRONT`, after spot-checking its front axes by hand.

*Note on `Hypersim` geometry:* the public release has 3D boxes, depth, and world positions, but **the triangle meshes must be purchased**. Its F-score and Chamfer therefore use only surfaces visible in the input view. Some scenes also use tilt-shift cameras, so use the per-scene projection matrices from the `Hypersim` repository.

*Note on `3D-FRONT` fairness:* `MIDI` trained on `3D-FRONT`. Use only its published test split (the last 1,000 IDs in `midi_room_ids.json`) and state its in-domain advantage. A win there is strong evidence; a loss is weaker evidence.

### 3.2 Baselines

| Baseline | Use | Caveat |
| :--- | :--- | :--- |
| **`SAM 3D Objects`** (Meta, Nov 2025) | Main baseline (**raw output**) and backbone candidate | Needs ≥32 GB VRAM and gated checkpoint access. `SAM License` requires acknowledgement in publications and carries its terms to redistributed derivatives (check before releasing weights or commercial use) |
| **`MIDI`** (CVPR 2025) | Multi-object baseline | Trained on `3D-FRONT`; normalized scale; texture is a separate stage |
| **Phase 13** (`7B`, token-guessed layout) | Internal baseline | Its `0.2470` is a dev-set score from renders where imported assets could not rotate; re-run with the fix. It was also trained under the bug, so it may have learned to ignore yaw |

**Alignment rule:** `MIDI` output is not metric, so apply the same similarity alignment (rotation, translation, one global scale) to *every* system before computing 3D metrics. Report unaligned metric error separately, only for systems that predict metric scale.

**Two-tier rendering rule (isolating object backbone vs. full system):**
1. **Shared-room object comparison (S1):** Place all baseline object meshes inside the *same* Layer-1 Blender room, camera, and neutral light rig so S1 isolates 3D object layout and shape fairly.
2. **End-to-end & ablation comparison (S3 / Final):** Report (a) baselines rendered natively on a neutral ground plane + default HDRI (without gifting them our Layer-1 room/window portals), (b) **our Layers 1–3 (no VLM agent)**, and (c) **our Layers 1–4 (with VLM agent)**. This measures both Layer 1's room/lighting contribution and Layer 4's VLM contribution cleanly instead of cancelling Layer 1 out.

**Not used as headline comparisons:**
- **`CAST`:** no official code; the project page says "Coming Soon". The public repo is unofficial, simplified, and uses commercial APIs. Cite the paper only.
- **`BlenderGym`:** supplies a start scene's Python code and asks for edits to match a goal image, so Layers 1–3 are unused and our JSON tools do not apply. Optional side study on its placement, lighting, and material tasks (40 each).

### 3.3 Editability & relighting suite
- **Relighting (native Blender Cycles GT):** `Hypersim` uses proprietary 3ds Max + V-Ray and cannot be re-rendered natively under new Cycles lights. Build relighting ground-truth pairs from **`3D-FRONT` test-split scenes (via `BlenderProc`) and CC0 `.blend` archviz scenes** rendered natively in Blender 4.2 Cycles under Lighting Setup A (input photo) and Lighting Setup B (held-out target sun angle / interior lamp state). Apply Setup B to each reconstructed scene and measure LPIPS / SSIM / ΔE. Report two scores, because layout errors dominate pixel metrics:
  - **End-to-end:** the reconstructed scene as is.
  - **Materials only:** predicted materials on ground-truth geometry.
- **Edit success:** scripted edits (move, delete, or recolor one object; swap the floor material; change sun angle). Pass if only the intended target changes and physics stays valid.
- **Structure:** share of objects that are separate, named, and correctly instanced.

---

## 4. Gated Roadmap

Do not proceed past a failed gate. Set the numeric margins marked † from the **S1 pilot** (scene-level paired bootstrap plus seed variance), before running the full S1 set. Pilot scenes are then excluded from all reported results.

### S0 — Measurement, defect fixes, and data audit *(local, ~$0)*
1. **Audit the S3 cache.** For all 600 items in `s3://img2cad-hy3d-cache-211125529762/img2cad-hy3d-1500/`, count `.glb`s and masks. Completion is detected only by `meta.json`, so items committed before `354b869` may have no `.glb`s and still count as done. Flag bad items for `--force` regeneration.
2. **Asset rotation: fixed in code; data still to repair.** There were two bugs:
   - *Crash:* the calibration script failed on `import datasets` inside Blender, which still exited 0. Fixed by `ca51f38`, committed *after* the Phase 14 run.
   - *Ignored rotation:* glTF imports use quaternion mode, so `rotation_euler` had no effect. **Every `.glb` and Poly Haven asset in earlier phases rendered at 0°**, whatever the model asked for. Fixed in all three `scene_lib.py` loaders; covered by `tests/test_asset_rotation.py`.
   - *Remaining:* recompute `canonical_yaw_deg` for the S3 cache (stored values should all be 0; the `.glb`s are fine), then check about 20 real `Hunyuan3D-2` assets by eye. The test uses a synthetic chair only.
   - *Also remaining:* `scene_graph_tools.py` drops `rot_z_deg` for `box`, `bed`, `kitchen_island`, `rug`, `arch`, and `cabinet_wall`. Pass it through, or stop offering it for those kinds.
3. **Close the physics name exploit** with a typed `obj["is_structural"] = True` property set solely by architectural builders from object `kind` (never substring matching on object names).
4. **Measure the reward ceiling** by scoring hand-built / GT scenes in the evaluator.
5. **Build the harness:** `benchmarks/eval_recon.py` (`Hypersim` boxes and visible surfaces + `3D-FRONT` test split) and `benchmarks/eval_editability.py` (native Cycles relighting + scripted edits), with ID-disjointness checks and the shared similarity-alignment rule.

**Go:** cache audit report is saved; the rotation test passes and yaw looks right on real cached assets; the name exploit is closed by unit test; a ground-truth scene scores near-perfect in the harness and a deliberately perturbed one scores worse; the reward ceiling is recorded.

### S1 — Geometry bake-off, no RL *(GPU)*
Same `Hypersim` + `3D-FRONT` scenes and same input masks where a system accepts them:

| | System |
| :--- | :--- |
| A | Phase 13 (`7B` token-guessed layout) |
| B | `MIDI` |
| C0 | `SAM 3D Objects`, raw output |
| C1 | `SAM 3D Objects` + contact/extent cleanup |
| D | `MoGe-2` + `Hunyuan3D-2` + `Orient Anything` + pose solver (5 and 7 DoF) |

1. **Pilot (10 scenes, 3 seeds):** drop anything clearly broken, set the margins†, and replace the timing estimates in Section 5.
2. **Full run (50 `Hypersim` + 30 `3D-FRONT`):** one seed everywhere, three seeds on a fixed 20-scene subset. Skip textures; no S1 metric uses them. A and D share the same `Hunyuan3D-2` shapes.

**Primary metrics:** 3D box IoU and scene F-score (visible-surface on `Hypersim`, full on `3D-FRONT`), plus yaw error on `3D-FRONT`. **Mask IoU is diagnostic only:** D optimizes it directly, and a wrong depth/scale pair can still match a silhouette.

**Go:** C1 or D beats A and B on both primary metrics by more than the margin†, **and** is no worse than C0 (raw `SAM 3D Objects`) within the margin†.
- **C1 wins or ties D:** use `SAM 3D Objects`; drop the custom solver except contact/extent cleanup. If C1 does not beat C0, drop the cleanup too, apart from what physics validity needs. The S3 cache then holds the wrong asset type, which S3b checks.
- **D wins:** keep `Hunyuan3D-2` + `Orient Anything` + the better of the 5/7-DoF solvers (reusing the audited S3 `.glb` cache directly).
- **Neither wins:** stop. Diagnose by swapping in ground-truth camera, masks, and depth one at a time.

### S2 — Occlusion and materials *(GPU)*
- **Amodal completion:** build only if the S1 winner loses accuracy on occluded objects. Existing cached `.glb`s were made from visible pixels only, so occluded ones would need regenerating.
- **`link_instances`** for repeated chairs and stools.
- **Floor/wall PBR extraction** from homography-rectified crops.

**Go:** each component is kept only if it helps in its own ablation: F-score on the occluded subset for geometry, native Cycles relighting error for materials.

### S3a — VLM agent without training *(GPU)*
Run `7B` with Layer 4 tools on the S1/S2 output. Compare: no agent (Layers 1–3 only), one pass, and Best-of-*K* (`K=4`, up to 3 turns). Verifier choices must not use test ground truth.

**Go to S3b only if** the agent helps over Layers 1–3 alone, **and** a gap larger than the margin† remains below the S0 ceiling. If Best-of-*K* already reaches the ceiling, skip RL and go to final evaluation.

### S3b — SFT and RL *(GPU)*
- Build and smoke-test the two-turn rollout loop locally first (current GRPO scores a single completion).
- `7B` SFT (~150 steps) using **real measured** Cycles critiques, then 2-turn GRPO (~200 steps) using persistent Blender workers.
- **Asset-transfer check (only if C1 won S1):** after SFT and before GRPO, run the SFT adapter on 20 dev scenes with both asset types. If it is worse on `SAM 3D Objects` assets by more than the margin†, regenerate the 600-photo cache with `SAM 3D Objects` (~5 GPU-hours) and repeat SFT.
- Compare against S3a at the **same render budget**.

**Go:** the trained `7B` beats untrained Best-of-*K* on held-out scenes beyond the margin†, with no loss in 3D layout metrics.

### S4 — `32B` *(optional)*
Zero-shot plus Best-of-*K* on top of Layers 1–3 first. Train only if `32B` beats the best `7B` setup on semantic or lighting work beyond the margin†.

---

## 5. Budget

Remaining Vast.ai credit: **$31.37** as of 2026-12-26. Costs assume **~$0.60/hour** for a reliable high-RAM (`≥64 GB` system RAM, required for CPU offloading) RTX 5090 host as measured on 2026-12-26 (`$0.58–$0.64/hr`); **check live prices before each phase.** Per-item timings other than GRPO are assumptions to replace with pilot measurements.

| Phase | Basis | GPU-hours | Est. cost (`~$0.60/hr`) |
| :--- | :--- | :---: | :---: |
| S0 | Local audit, yaw fix, name-exploit fix, harness | 0 | $0 |
| S1 | Setup + pilot + 80 scenes × 5 systems (basis below) | ~14–20 | ~$8.5–12 |
| S2 | Ablations + partial occluded regeneration | ~3–4 | ~$2–2.5 |
| S3a | 50 scenes × 3 seeds × `K=4` × 3 turns = 1,800 renders | ~7–8 | ~$4–5 |
| S3b | SFT ~1 h + 2-turn GRPO ~5 h + held-out eval ~6–8 h | ~12–14 | ~$7–8.5 |
| *(Contingency)* | Only if C1 wins S1 *and* the S3b transfer check fails | *(~5)* | *(~$3)* |
| **Total S1–S3b** | | **~36–46** *(+5 if re-cached)* | **~$22–28** *(~$25–31 w/ re-cache)* |
| S4 gate | 48 GB GPU (`32B` zero-shot + Best-of-*K*) | ~4 | ~$3 *(only if credit remains)* |
| S4 training | See `NEXT_GEN_32B_ARCHITECTURE.md` §7 | — | **Not funded in current credit** |

- **S1 basis:** `Hunyuan3D-2` at ~40 s per textured asset × ~4 assets × 80 scenes is ~3.6 h per seed (an upper bound, since S1 skips textures); Phase 13 is ~4 min per scene; `MIDI` is ~40 s per scene. `SAM 3D Objects` timing is unknown until the pilot.
- **This is tight:** ~$3–9 is left without a re-cache, and almost nothing with one. To save money, stop System A after the 20-scene subset if it is clearly behind. Re-check the budget after the pilot and before S3b.
- `SAM 3D Objects` lists 32 GB VRAM as its *minimum*, right at an RTX 5090 (`32.6 GB`). If System C hits VRAM limits during the 10-scene pilot, run System C on a 48 GB GPU (`~$0.55–$0.75/hr`).
- Main uncosted item: engineering time, primarily the S0 3D/relighting harness and the S3b two-turn rollout loop.

---

## 6. Changelog Summary (v1 → v4)

| Area | Earlier draft | Problem identified | Current plan (v4) |
| :--- | :--- | :--- | :--- |
| Object backbone | Only `Hunyuan3D-2` + custom solver | `SAM 3D Objects` predicts shape, texture, and pose end-to-end | S1 bake-off: `SAM 3D Objects` (C) vs `Hunyuan3D-2` + solver (D) |
| External baselines | Headline gates on `CAST` & `BlenderGym` | `CAST` has no official code; `BlenderGym` tests code patching from an existing script | `CAST` cited only; `BlenderGym` optional side study |
| S1 gate metric | 2D Mask IoU `> 0.65` (v1); full F-score on `Hypersim` (v2–v3) | Solver optimizes mask IoU; `Hypersim` meshes must be purchased | 3D box IoU + visible-surface F-score (`Hypersim`), full F-score (`3D-FRONT`) |
| Yaw & relighting data | `Hypersim` (v2); `3D-FRONT` / `Scan2CAD` (v3) | `Hypersim` has no consistent front axes and uses V-Ray; `Scan2CAD` is real scans and cannot be relit; `MIDI` trained on `3D-FRONT` | `3D-FRONT` test split + CC0 `.blend` scenes |
| Asset rotation | Assumed solved (v1), likely fixed by `ca51f38` (v2), or not fixed by it (v3) | Two bugs: `ca51f38` fixed the crash; quaternion mode still ignored rotation in all imported assets | Both fixed and tested; recompute cached yaws; re-run Phase 13 |
| Pose DoF | "9-DoF" (v1), uniform 5-DoF (v2), 7-DoF (v3) | Uniform scale cannot fix wrong proportions; anisotropic scale can hide yaw errors | 5 vs. 7 DoF ablation, yaw fixed first |
| Fair rendering vs Layer 1 | Shared room for all evals (v2) | Gifting baselines Layer 1 in final eval hides Layer 1's contribution | Shared room in S1; both native-baseline and `Layers 1–3 vs 1–4` in S3/Final |
| S3 cache coupling | Assumed ready (v1), audited only (v2), transfer test before S3b (v3) | v3 tested a trained agent before the phase that trains it | Transfer check after SFT, before GRPO |
| RL justification & budget | Bundled SFT+RL at `$0.45/hr`; S1 at 6–8 h (v3) | Could not isolate RL gain; S1 had grown to 80 scenes | S3a/S3b split at ~$0.60/hr; S1 at 14–20 h |
| Margins† | From S0 (v2–v3) | S0 never runs `MIDI` or `SAM 3D Objects` | From the S1 pilot, whose scenes are then excluded |

## 7. References
- `SAM 3D Objects`: [paper](https://arxiv.org/abs/2511.16624), [code](https://github.com/facebookresearch/sam-3d-objects)
- `Orient Anything`: [paper](https://arxiv.org/abs/2412.18605), [code](https://github.com/SpatialVision/Orient-Anything), [V2 code](https://github.com/SpatialVision/Orient-Anything-V2)
- `MoGe`: [paper](https://arxiv.org/abs/2410.19115), [code](https://github.com/microsoft/MoGe)
- `MIDI`: [paper](https://arxiv.org/abs/2412.03558), [code and test split](https://github.com/VAST-AI-Research/MIDI-3D)
- `Hypersim`: [code and data notes](https://github.com/apple/ml-hypersim)
- `CAST`: [paper](https://arxiv.org/abs/2502.12894), [project page](https://sites.google.com/view/cast4), [unofficial code](https://github.com/FishWoWater/CAST)
- `BlenderGym`: [paper](https://arxiv.org/abs/2504.01786)
