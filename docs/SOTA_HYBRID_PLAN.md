# SOTA Hybrid Plan: Geometric Reconstruction + VLM Inverse-Rendering in Blender

> **Goal:** From one photo, produce the best **editable, relightable Blender scene**: separate named objects, a parametric room, PBR materials, and real lights.
>
> **Approach:** Geometry comes from vision models and solvers, not LLM-written coordinates. The VLM handles what they lack: object relations, materials, lighting, and visual correction. RL is used only if untrained search leaves a measurable gap.
>
> **Own model:** we also train a small **layout refiner** that corrects the best open system's object boxes. The aim is a trained model of ours that beats that system on 3D layout (stage S1R).
>
> **Status (2026-12-27):** S0 and the S1.1 pilot are done; the S1 gate is still open. The layout refiner passed a small free test. Next: (1) upload the rebuilt 80-scene benchmark to S3, (2) run S1.2, (3) test the frozen refiner on S1.2's saved outputs.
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
| **2b. Layout refiner (ours, trained)** | Correct every object's position, size and yaw, using all boxes and the depth points together | Off until it passes S1R | S1R |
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
| **`Hypersim`, 50 held-out views of 23 rooms** (tone-mapped, whole-object filtered) | **Primary: layout** | Symmetry-aware 3D box IoU; *visible-surface* F-score and Chamfer |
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
| **`SAM 3D Objects`** (Meta, Nov 2025) | Main baseline (**raw output**) and backbone candidate | Officially needs ≥32 GB VRAM (peaked at 24.4 GB without texture baking); gated checkpoint access. `SAM License` requires acknowledgement in publications and carries its terms to redistributed derivatives (check before releasing weights or commercial use) |
| **`MIDI`** (CVPR 2025) | Multi-object baseline | Trained on `3D-FRONT`; normalized scale; texture is a separate stage |
| **`Mira-Scene`** (VAST, Sep 2026) | Strongest released baseline for layout | MIT code and weights, but its mesh step uses `SAM 3D Objects` weights (`SAM License`). Its paper reports 3D box IoU `0.727` vs `0.520` for `SAM 3D` on BlendSwap and `0.694` vs `0.596` on 3D-Future Scene, with its own scoring. **Trained on 582 of the 619 houses in `MIDI`'s `3D-FRONT` test split**, so on `3D-FRONT` it is only a fair comparison on the 51 test rooms in the other houses |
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

### S0 — Measurement, defect fixes, and data audit *(local, ~$0 — COMPLETED 2026-12-27)*
1. **Audit the S3 cache (`outputs/s0_audit/s3_cache_audit.json`).** Across all `600` items in `s3://img2cad-hy3d-cache-211125529762/img2cad-hy3d-1500/`, **`576` (`96.0%`) are healthy** (`1,485` valid `.glb`s) and **`24` pre-`354b869` items have `0` `.glb`s** despite having `meta.json` (`570` items use pre-SAM rectangular `u2net` crops); all `24` empty IDs are flagged for `--force` regeneration if `Hunyuan3D-2` wins S1.
2. **Asset rotation: fixed in code; data still to repair if `D` wins.** There were two bugs:
   - *Crash:* the calibration script failed on `import datasets` inside Blender, which still exited 0. Fixed by `ca51f38`, committed *after* the Phase 14 run.
   - *Ignored rotation & off-center pivot:* glTF imports use quaternion mode, so `rotation_euler` had no effect (**every `.glb` and Poly Haven asset in earlier phases rendered at 0°**), and uncentered mesh bounds swung assets on an arc. Both are fixed across all three `scene_lib.py` loaders and covered by `tests/test_asset_rotation.py`.
   - *Remaining (only if `D` wins S1):* recompute `canonical_yaw_deg` for the S3 cache and check ~20 real `Hunyuan3D-2` assets by eye. (`scene_graph_tools.py` now passes `rot_z_deg` through for all kinds.)
3. **Close the physics name exploit (`tests/test_structural_exploit.py`).** Closed via a typed `obj["is_structural"] = True` custom property set solely by architectural builders from object `kind` (never substring matching on object names), and excluded structural meshes from the floating-penalty denominator.
4. **Measure the reward ceiling (`outputs/s0_audit/reward_ceiling.json`).** Cycles self-render ceiling (`24` vs `48` spp): **`R = 0.9295`, provisional.** `LPIPS` was not installed for this run and was silently dropped, so it is not comparable with Phase 13/14 scores, which include it. Re-measure before S3 (`scripts/measure_reward_ceiling.py` now refuses to run without `LPIPS`). Hand-authored parametric `scene_lib` DSL ceiling on `Nano Banana v2`: **`R = 0.3480`** (`modern_dining_room`: `0.4153`, `scandi_bedroom`: `0.3407`, `stone_courtyard_arch`: `0.2879`), confirming parametric primitives alone cap out near `~0.35`.
5. **Build the harness (unit tests passing):** `benchmarks/eval_recon.py` (`Hypersim` boxes and vectorized raycast visible surfaces + `3D-FRONT` test split) and `benchmarks/eval_editability.py` (native Cycles relighting + scripted edits), with ID-disjointness checks and the shared `Sim(3)` alignment rule.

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
| E | `Mira-Scene` (Sep 2026; added 2026-12-27, after the pilot) |

1. **Pilot (10 scenes, 3 seeds) — COMPLETED (2026-12-27, `$3.05` on `RTX 6000 Ada 48GB`):**
   - **Measured 10-scene `Hypersim` test-split results (`54` objects × `3` seeds = `180` reconstructions, permanently excluded via `outputs/s0_audit/s1_pilot_scene_ids.json`):**
     - **`C0` (`SAM 3D Objects` raw):** `Box IoU = 0.4938`, `Box F1@0.25 = 0.9167`, `Vis F1@5cm = 0.2821`, `Vis F1@10cm = 0.5635`, `Chamfer = 11.6 cm`, `40.1 s/scene`.
     - **`D_5dof` (`MoGe-2 + HY3D + OA + 5-DoF solver`):** `Box IoU = 0.2914`, `Box F1@0.25 = 0.5011`, `Vis F1@5cm = 0.1625`, `Vis F1@10cm = 0.3316`, `Chamfer = 25.9 cm`, `unaligned metric err = 8.44%`, `148.9 s/scene`.
     - **`D_7dof` (`MoGe-2 + HY3D + OA + 7-DoF solver`):** `Box IoU = 0.2877`, `Vis F1@5cm = 0.1633`, `Vis F1@10cm = 0.3206`, `Chamfer = 27.2 cm`, `unaligned metric err = 10.35%`, `157.8 s/scene`.
     - **`B` (`MIDI-3D`, OOD on `Hypersim`):** `Box IoU = 0.1226`, `Box F1@0.25 = 0.1928`, `Vis F1@5cm = 0.0509`, `Vis F1@10cm = 0.1396`, `Chamfer = 50.9 cm`, `89.6 s/scene`.
     - **`A` (`Phase 13 7B` LoRA w/ glTF rotation fix + shared `HY3D` shapes):** `Box IoU = 0.0589`, `Box F1@0.25 = 0.0639`, `Vis F1@5cm = 0.0285`, `Vis F1@10cm = 0.0728`, `Chamfer = 81.6 cm`, `unaligned metric err = 64.6%`, `150.2 s/scene` (`13.9 s` VLM).
   - **Pilot decisions & defect fix before the 80-scene run:**
     - **Margins†:** to beat A and B: `ΔBoxIoU† = 0.127`, `ΔVisF1@5cm† = 0.167` (pilot bootstrap and seed noise, locked). To be "no worse than C0": the lower 95% bound of the difference must stay above `-0.05` Box IoU and `-0.03` F1@5cm, about 10% of C0's pilot score. This limit is a judgment call set before S1.2; reusing `0.127` would have let a system lose a quarter of C0's score. The `3D-FRONT` yaw margin† is still to be set.
     - **Drop `7-DoF` in favor of `5-DoF`:** `D_7dof - D_5dof` is `-0.0037` Box IoU (`95% CI [-0.021, +0.015]`) and `+0.0008` Vis F1@5cm (`95% CI [-0.011, +0.014]`).
     - **Cap `System A` at the 20-scene subset:** `A` trails `D_5dof` by `-0.2325` Box IoU and `C0` by `-0.4349` Box IoU (`95% CI [-0.500, -0.369]`).
     - **`C1` cleanup fixed; earlier `0.4540` retracted:** that figure did not match the committed code, which scored `0.328` Box IoU (offline re-score). The cause was not scale, which the shared alignment removes. Pushing overlapping boxes apart broke correct layouts (11 of 124 ground-truth pairs overlap, e.g. chairs under tables), and lifting only the sunken objects distorted the rest. Cleanup now lifts the whole scene together, and separation is opt-in. **Re-scored `C1`: Box IoU `0.492`, Box F1@0.25 `0.917`, metric scale error `~10.5%`** (`C0`: `0.494`, `0.917`). So cleanup is harmless but adds no layout accuracy. Reproduce with `python -m benchmarks.rescore_s1_c1`. Visible F-score needs the predicted meshes and has not been re-scored.
     - **Gravity check added:** on `ai_022_001`, `MoGe-2` normals gave a `36°` camera roll and `D` scored `0.000`. Layer 1 now reports `gravity_support` and `low_confidence_gravity`, and uses a level camera when a large roll has weak support. With local `MoGe-2` ViT-B the error there drops from `34°` to `6.4°`; the other 9 scenes are unchanged (`≤2°`). The threshold was set on these 10 scenes, so check it on new ones.
     - **`D` has not been re-scored:** it used the same faulty cleanup and the bad gravity estimate, and its pre-cleanup raw poses were not saved. Only JSON metadata/poses (`s1_progress_meta_latest.tar.gz`) were synced to S3 before pilot instance `#68270977` was destroyed — the `1.9 GB` `hy3d_shapes` `.glb`s and `4.0 GB` `C0` `.ply`s were not uploaded — so re-scoring `D` or `C1` visible F-score on the pilot would need another GPU pass. That is not budgeted, because S1.2 replaces it. S1.2 uploads the shapes, meshes, and raw poses.
     - **Floor height fixed:** when less than 8% of the floor was visible, the lowest *unclipped* object replaced a correct floor plane, and in two scenes that object was a wall cabinet or lamp. Objects can now lower the floor but not raise it. With local `MoGe-2` ViT-B, `ai_001_010` goes from `0.35 m` to `1.53 m` (true `1.55 m`) and `ai_022_001` from `0.35 m` to `2.39 m` (true `1.81 m`; still wrong because gravity there is unreliable, so it is flagged low-confidence). The other 8 are unchanged. The `pose_solver.py` Z-bounds do not invert as an earlier draft said: `z0_init` is never below the support height, which is always 0.
     - **Benchmark staging status:** `50` held-out `Hypersim` **views of `23` rooms** are staged locally, disjoint from the 600 S3 IDs, 12 `Nano Banana v2` scenes, and 10 pilot scenes. Views of one room are not independent, so confidence intervals average per room and resample rooms: expect them to shrink to about `0.66×` of the pilot's, not `0.35×`. `MIDI`'s public `3D-FRONT` test split (`datasets/huanngzh/3D-Front`) has been verified; `30` rooms from `23` houses are staged. **Three staging bugs fixed on 2026-12-27:** photos were paired with the wrong camera; true box heights cut off thin headboards (one bed `0.79 m` instead of `1.07 m`); and rooms without a ceiling or ceiling lamp were scaled by furniture height (chairs `2.7 m` tall). True meshes now cover `98%` of their masks (median over rooms, worst `86%`), and staging stops if a room falls below `70%`. The 3D-FRONT scorer trimmed predicted heights the same way and now uses full height: feeding it the true meshes gives Box IoU `1.00` in all `30` rooms. Full-surface F1@5cm tops out at a median of `0.945` (worst room `0.745`) even for a perfect answer, because large rooms are covered by only `12k-20k` points; compare systems with each other, not with `1.0`.
     - **Gate status: not passed.** `C1` meets the Box IoU conditions, but its visible F-score and all `3D-FRONT` results are missing.
2. **Full run (50 `Hypersim` + 30 `3D-FRONT`):** one seed everywhere, three seeds on a fixed 20-scene subset (`System A` on the 20-scene subset only; `System D` with `5-DoF` only; `MIDI` at its default 50 steps, not the pilot's 35; `E` on every scene, with the shared masks and `MoGe-2` depth, photos padded instead of cropped, and the placement solver from its own evaluation script). `E` passed a one-scene smoke test on 2026-12-27 (`$0.33`; pilot scene `ai_010_004`, 6 objects, no failures). It scored `0.397` Box IoU against `0.464`–`0.499` for `C0`'s three seeds; one scene says nothing about which is better. Launch with `S1_GIT_COMMIT` set to a pushed commit; the script aborts if the code does not match. Skip textures; no S1 metric uses them. A and D share the same `Hunyuan3D-2` shapes.

**Primary metrics:** 3D box IoU and scene F-score (visible-surface on `Hypersim`, full on `3D-FRONT`), plus yaw error on `3D-FRONT`. **Mask IoU is diagnostic only:** D optimizes it directly, and a wrong depth/scale pair can still match a silhouette.

**Go:** C1, D or E beats A and B on both primary metrics by more than the margin†, **and** is no worse than the best open systems, C0 (raw `SAM 3D Objects`) and E (`Mira-Scene`), within the separate, tighter margin†. On `3D-FRONT`, E counts only if every scored room is listed in `benchmarks/mira_unseen_3dfront_rooms.json` (the 51 `MIDI` test rooms in houses absent from E's released training index); otherwise it is reported but is neither a candidate nor a reference. The first 30 staged rooms were all in E's training houses; they were replaced from that list on 2026-12-27, so E now counts on both benchmarks. The report computes this per benchmark (`s1_gate`); missing data never counts as a pass.
- **C1 wins or ties D:** use `SAM 3D Objects`; drop the custom solver except contact/extent cleanup. If C1 does not beat C0, drop the cleanup too, apart from what physics validity needs. The S3 cache then holds the wrong asset type, which S3b checks.
- **D wins:** keep `Hunyuan3D-2` + `Orient Anything` + the better of the 5/7-DoF solvers (reusing the audited S3 `.glb` cache directly).
- **Neither wins:** stop. Diagnose by swapping in ground-truth camera, masks, and depth one at a time.

### S1R — Layout refiner: our own trained model *(mostly local; one GPU pass)*
**Why:** on the pilot, `SAM 3D Objects` scored `0.494` Box IoU. With perfect sizes it would score `0.581`, with perfect positions `0.630`, and with both `0.890`; perfect yaw adds almost nothing. Position and size are where a trained model can gain.

**Model (`layout_refiner/`):** a small transformer that takes each object's predicted box, class, image position and `MoGe-2` points, plus background points, and corrects all boxes together. Shapes stay those of the backbone and move with their boxes. It runs after the backbone and before contact cleanup.

**Free test — done (2026-12-27, $0).** Trained on 1,341 `Hypersim` training-split views with *simulated* `SAM 3D Objects` errors; tested on its *real* saved outputs for the 10 pilot scenes:

| Version | Box IoU | Gain over raw (95% CI) |
| :--- | :---: | :---: |
| Raw `SAM 3D Objects` | `0.494` | — |
| Each object alone (2 seeds) | `0.529` | `+0.035 [0.002, 0.070]` |
| All objects together (3 seeds) | `0.531` | `+0.037 [-0.001, 0.075]` |
| **All objects together, corrections averaged over 8 depth-point samples** | **`0.538`** | `+0.044 [0.014, 0.077]` |

- **Correction (2026-12-27):** the first two rows are averages over 12 random depth-point samples. The figure first reported, `0.538` without averaging, came from one lucky sample; single samples give gains of `0.030`–`0.044`. Step 1 averages 8 samples, fixed before any S1.2 results.

- 8 of 10 scenes improved. The simulated error levels were set using these same scenes, so this is not an independent test.
- Refining objects together is not yet clearly better than one at a time, so do not claim that as a contribution.

**Step 1 — independent test (after S1.2, $0).** Apply the three all-objects models, unchanged, to `C0`'s saved boxes and `MoGe-2` points on the 50 `Hypersim` views. Weights are frozen (SHA-256 starts `36be8f8bc940`, `ee0a50e0d78c`, `f8d76c806e3b`). Run `python -m layout_refiner.apply_s1 --work-dir <S1 results>`; it refines the boxes, moves the meshes with them, and reports a pass only for this exact test on all 50 views. Report `3D-FRONT` too, as an out-of-domain check that does not decide anything.
- **Go to step 2 if**, averaged over the three models and resampling rooms, mean Box IoU gain is at least `+0.02` with its lower 95% bound above `0`, **and** the lower bound of the visible F1@5cm difference stays above `-0.03`.
- **Otherwise stop:** leave the refiner out and use the S1 winner as is.

**Step 2 — train on real mistakes (~3.6 GPU-hours, ~$2.1–2.3).** Run the better of `C0` and `E` on about 300 training-split views, then retrain on its real errors mixed with simulated ones. The cost assumes `C0` at its measured `7.4 s/object`; `E` is unmeasured. First check whether `C0`'s layout step alone, without meshes, gives usable boxes, as that would be cheaper. Also check that the `SAM License` allows training on its outputs. Choose settings only on validation rooms from the training split, never on S1 scenes.

**Pass mark for "our model beats the baseline":** one final run on the 50 `Hypersim` views. The refined system must beat the best raw open system there (`C0` or `E`, whichever has the higher Box IoU) with the lower 95% bound of the Box IoU gain above `0`, and be no worse on visible F1@5cm (lower bound above `-0.03`). Beating `C0` alone does not count if `E` scores higher.

These pass marks are judgment calls, set on 2026-12-27 before any S1.2 results. Do not change them afterwards.

### S2 — Occlusion and materials *(GPU)*
- **Amodal completion:** build only if the S1 winner loses accuracy on occluded objects. Existing cached `.glb`s were made from visible pixels only, so occluded ones would need regenerating.
- **`link_instances`** for repeated chairs and stools.
- **Floor/wall PBR extraction** from homography-rectified crops.

**Go:** each component is kept only if it helps in its own ablation: F-score on the occluded subset for geometry, native Cycles relighting error for materials.

### S3a — VLM agent without training *(GPU)*
Run `7B` with Layer 4 tools on the S1/S2 output. Compare: no agent (Layers 1–3 only), one pass, and Best-of-*K* (`K=4`, up to 3 turns). Verifier choices must not use test ground truth.

**Go to S3b only if** the agent helps over Layers 1–3 alone, **and** a gap larger than the margin† remains below the **re-measured self-render ceiling** (not the `0.35` hand-authored score, which is a baseline, not a limit). If Best-of-*K* already reaches the ceiling, skip RL and go to final evaluation.

### S3b — SFT and RL *(GPU)*
- Build and smoke-test the two-turn rollout loop locally first (current GRPO scores a single completion).
- `7B` SFT (~150 steps) using **real measured** Cycles critiques, then 2-turn GRPO (~200 steps) using persistent Blender workers.
- **Asset-transfer check (only if C1 won S1):** after SFT and before GRPO, run the SFT adapter on 20 dev scenes with both asset types. If it is worse on `SAM 3D Objects` assets by more than the margin†, regenerate the 600-photo cache with `SAM 3D Objects` (~3.1 GPU-hours) and repeat SFT.
- Compare against S3a at the **same render budget**.

**Go:** the trained `7B` beats untrained Best-of-*K* on held-out scenes beyond the margin†, with no loss in 3D layout metrics.

### S4 — `32B` *(optional)*
Zero-shot plus Best-of-*K* on top of Layers 1–3 first. Train only if `32B` beats the best `7B` setup on semantic or lighting work beyond the margin†.

---

## 5. Budget

Remaining Vast.ai credit: **$27.96** as of 2026-12-27 (after a `$0.33` `Mira-Scene` smoke test and the **$3.05** S1.1 10-scene × 3-seed pilot on an `RTX 6000 Ada 48GB` at `$0.54–$0.64/hr`). Note on GPU selection: `SAM 3D Objects` pins `torch==2.5.1+cu121`, `kaolin==0.17.0`, and `spconv-cu121==2.3.8` (`sm_80`/`sm_86`/`sm_89`, incompatible with Blackwell `sm_120` on RTX 5090), and peaks at `24.4 GB` VRAM without texture baking — making **`RTX 6000 Ada 48GB` / `A40 48GB` / `RTX A6000 48GB` (`~$0.54–$0.65/hr`)** the preferred S1 host; **check live prices before each phase.**

| Phase | Basis | GPU-hours | Est. cost (`~$0.58–$0.64/hr`) |
| :--- | :--- | :---: | :---: |
| S0 | Local audit, yaw fix, name-exploit fix, harness *(completed)* | 0 | $0 |
| S1.1 Pilot | Setup + 10 `Hypersim` scenes × 3 seeds × 6 variants *(completed)* | 4.9 | **$3.05** *(spent)* |
| S1.2 Full | 80 scenes (`120` runs for B/C/D_5dof/E, `60` runs for A; timings measured below; E at its `RTX A6000` speed) | ~13.8 | ~$8–9 |
| S1R | Test the frozen refiner locally ($0), then ~300 training views through the S1 winner and local retraining (assumes `SAM 3D` speed) | ~3.6 | ~$2.1–2.3 |
| S2 | Ablations + partial occluded regeneration | ~3–4 | ~$2–2.5 |
| S3a | 50 scenes × 3 seeds × `K=4` × 3 turns = 1,800 renders | ~7–8 | ~$4–5 |
| S3b | SFT ~1 h + 2-turn GRPO ~5 h + held-out eval ~5–6 h | ~11–12 | ~$6.5–7.5 |
| *(Contingency)* | Only if C1 wins S1 *and* the S3b transfer check fails (`SAM 3D` @ `7.4 s/obj`) | *(~3.1)* | *(~$1.9)* |
| **Total S1–S3b** | *(including $3.05 spent on S1.1)* | **~43.5–46.5** *(+3.1 if re-cached)* | **~$26–29.8** *(~$28–31.7 w/ re-cache)* |
| S4 gate | 48 GB GPU (`32B` zero-shot + Best-of-*K*) | ~4 | ~$2.5 *(within remaining credit)* |
| S4 training | See `NEXT_GEN_32B_ARCHITECTURE.md` §7 | — | **Not funded in current credit** |

- **Measured S1 per-scene timings (`RTX 6000 Ada 48GB`, `5.4` objects/scene average in pilot):**
  - `MoGe-2` (`moge-2-vitl-normal`): **`0.18 s/scene`** (after 24 s cold load).
  - `Orient-Anything` (`croplargeEX2`): **`0.09 s/scene`**.
  - `Hunyuan3D-2` shape-only (`30` steps, shared by A & D): **`25.2 s/object`** (`136.3 s/scene` at 5.4 objs; `~113 s/scene` at ~4.5 objs → `~3.8 h` for 120 scene-runs).
  - `System D_5dof` pose solver: **`~3.7 s/scene`** incremental (`148.9 s/scene` total w/ shared `HY3D`).
  - `System A` (`Phase 13 7B` Unsloth 4-bit): **`13.9 s/scene`** incremental VLM (`~0.25 h` on the 20-scene × 3-seed subset).
  - `System B` (`MIDI-3D`, `35` steps): **`16.6 s/object`** (`89.6 s/scene` at 5.4 objs). At 50 steps, estimate `~24 s/object`, `~3.6 h` for 120 scene-runs.
  - `Systems C0 & C1` (`SAM 3D Objects`, shape + vertex color, `24.4 GB` peak VRAM): **`7.4 s/object`** (`40.1 s/scene` at 5.4 objs → `~1.15 h` for 120 scene-runs; also cuts a potential 600-photo S3b re-cache from `~5 h` down to `~3.1 h` / `~$1.90`!).
  - `System E` (`Mira-Scene`, measured on `RTX A6000 48GB`, `21.6 GB` peak VRAM): **`~24 s/object`** (`143 s` for 6 objects, half layout and half meshes) plus about 100 s of loading per seed → `~3.8 h` for 120 scene-runs. An `RTX 6000 Ada` should be faster but is unmeasured.
- **Budget headroom improved after pilot:** Because `SAM 3D Objects` runs in `7.4 s/object` (`3.4×` faster than `Hunyuan3D-2`) and `System A` + `D_7dof` are pruned early, **$27.96** remaining credit (after the `E` smoke test) covers S1.2 (`~$8–9`), S1R (`~$2.2`), S2 (`~$2.3`), S3a (`~$4.5`), S3b (`~$7.0`), **and** the `$1.9` S3b `SAM 3D` re-cache contingency if needed (`~$0–3` buffer; running `E` with one seed instead of three on the 20-scene subset would save about `$0.7`).
- Main uncosted item: engineering time, primarily the S3b two-turn rollout loop and `3D-FRONT` / CC0 `.blend` staging.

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
| Margins† | From S0 (v2–v3) | S0 never runs `MIDI` or `SAM 3D Objects` | From the S1 pilot, whose scenes are then excluded; separate, tighter margin for "no worse than C0" |
| Trained model | Only the S3b agent (v1–v4) | Nothing trained targeted 3D layout, the main metric | S1R layout refiner (added 2026-12-27) |

## 7. References
- `SAM 3D Objects`: [paper](https://arxiv.org/abs/2511.16624), [code](https://github.com/facebookresearch/sam-3d-objects)
- `Orient Anything`: [paper](https://arxiv.org/abs/2412.18605), [code](https://github.com/SpatialVision/Orient-Anything), [V2 code](https://github.com/SpatialVision/Orient-Anything-V2)
- `MoGe`: [paper](https://arxiv.org/abs/2410.19115), [code](https://github.com/microsoft/MoGe)
- `Mira-Scene`: [paper](https://arxiv.org/abs/2609.23796), [code](https://github.com/VAST-AI-Research/Mira-Scene), [weights](https://huggingface.co/Yang-Tian/Mira-Scene)
- `MIDI`: [paper](https://arxiv.org/abs/2412.03558), [code and test split](https://github.com/VAST-AI-Research/MIDI-3D)
- `Hypersim`: [code and data notes](https://github.com/apple/ml-hypersim)
- `CAST`: [paper](https://arxiv.org/abs/2502.12894), [project page](https://sites.google.com/view/cast4), [unofficial code](https://github.com/FishWoWater/CAST)
- `BlenderGym`: [paper](https://arxiv.org/abs/2504.01786)
