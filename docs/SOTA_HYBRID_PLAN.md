# SOTA Hybrid Plan: Continuous 3D Registration + VLM/RL Inverse-Rendering in Blender

> **Goal:** Achieve verifiable State-of-the-Art on **Single-Image → Photorealistic Editable Blender 3D Scene Reconstruction** by combining **continuous 3D vision solvers** (`MoGe` metric point clouds, RANSAC room/window plane fitting, `SAM-2` + amodal completion, and differentiable ICP/silhouette 9-DoF pose registration) with a **trained VLM + Multi-Turn RL + Verifier-Scaled Inverse-Rendering Agent** (`Qwen2.5-VL-7B` → optional `32B`), evaluated head-to-head against **`MIDI` (CVPR 2025)**, **`CAST` (SIGGRAPH 2025)**, and **`BlenderGym` (CVPR 2025)**.
>
> **Asset Cache Status:** `s3://img2cad-hy3d-cache-211125529762/img2cad-hy3d-1500/` has completed **600 / 600 target photos** (`30` `interior-design` + `320` `ADE20K` indoor + `250` `ADE20K` outdoor/architectural with human pixel-exact instance masks and ~1,800 dielectric-fixed PBR `Hunyuan3D-2` `.glb`s). Active Vast.ai instances: `0`; remaining Vast.ai credit: `$31.37 USD` (sufficient for Phases S0–S3 at `~$10` total).

---

## 1. Core Architectural Shift

2025–2026 SOTA scene-reconstruction pipelines (`CAST`, `MIDI`, `Diorama`) prove that continuous 3D optimization beats LLM text-token coordinate guessing on 9-DoF object pose, while `BlenderGym` proves that inference-time verifier scaling and closed-loop editing are essential for Blender lighting, materials, and program structure (which `CAST` and `MIDI` lack — outputting unlit triangle soups).

### Four-Layer Hybrid Pipeline

1. **Layer 1 — Calibrated Metric Geometry & Room Envelope (`blender_env/moge_room.py`):**
   - Run **`MoGe` (`Ruicheng/moge-vitl`)** (~0.12s GPU) to recover exact camera focal length, pitch/roll, and metric 3D point map $P(u,v) \in \mathbb{R}^3$.
   - Segment structural masks (`floor`, `wall_*`, `ceiling`, `window`, `sky`) via `GroundingDINO` + `SAM-2` (inferring indoor vs. outdoor directly from pixels, not caption keywords).
   - Fit RANSAC 3D planes to visible floor/wall/ceiling points and extrude perspective-aligned Blender room meshes with window cutouts at exact projected 3D coordinates.
2. **Layer 2 — Occlusion-Aware Asset Generation (`blender_env/amodal_hy3d.py`):**
   - Detect foreground occlusions via `MoGe` depth discontinuities along `SAM-2` mask boundaries ($z_{\text{neighbor}} < z_{\text{obj}} - 0.15\text{m}$).
   - Run 2D amodal completion on occluded objects before `Hunyuan3D-2` shape + PBR texture paint + dielectric glTF material fix (`Metallic = 0.04`).
3. **Layer 3 — Continuous 9-DoF Pose & Contact Solver (`blender_env/pose_solver.py`):**
   - Initialize yaw via a standalone PyTorch/NumPy 12-angle (`30°` step) silhouette + RGB rasterizer (no Blender subprocess dependency).
   - Optimize `(x, y, z, scale, yaw)` via PyTorch Adam (~0.25s/object) minimizing **3D Point-to-Mesh ICP against sliced `MoGe` points + Differentiable 2D Soft-Silhouette IoU against `SAM-2` mask + Floor/Parent Support Contact + AABB Non-Penetration**.
4. **Layer 4 — VLM + Multi-Turn RL Inverse-Rendering Agent (`blender_env/hybrid_tools.py`):**
   - Operating on the registered 3D draft + `[Target Photo | Cycles Render | Error Heatmap]`, the VLM invokes semantic & photometric tools:
     - `link_instances(member_ids, canonical_id, arrangement)` (deduplicating repeated chairs/stools onto the cleanest unoccluded `.glb`)
     - `set_constraint(obj_id, relation, target_id)` (re-solved continuously by `pose_solver.py`; structural flags set via typed Blender object properties, closing the name-substring exploit)
     - `assign_pbr_material(target_id, mode="crop_svbrdf" | "polyhaven", roughness, metallic, tint_rgb)`
     - `tune_lighting(hdri, hdri_rot_deg, hdri_strength, window_energy, sun_energy, sun_az_el, exposure_ev)`
     - `nudge_pose(obj_id, d_xy, d_yaw_deg, scale_mult)`
   - Paired at inference with **`BlenderGym`-style Best-of-$K$ verifier search** across turns.

---

## 2. Public Benchmarks & Head-to-Head Baselines (3 Seeds, Mean ± Std)

1. **`BlenderGym` (CVPR 2025 — 245 tasks; Placement, Lighting, & Material subsets):**
   - Metrics: Photometric Loss (`PL` $\downarrow$), Negative CLIP (`N-CLIP` $\downarrow$), 3D Chamfer Distance (`CD` $\downarrow$) vs. published GPT-4o, Claude 3.5 Sonnet, and Qwen2.5-VL results.
2. **3D Metric Scene Reconstruction (`Apple Hypersim` / `3D-FRONT` Held-Out 50 Scenes):**
   - Metrics: Scene 3D Chamfer Distance ($\downarrow$), F-Score @ 5cm/10cm ($\uparrow$), 3D Oriented BBox IoU ($\uparrow$), Penetration/Floating Rate ($\downarrow$) vs. open-source **`MIDI` (CVPR 2025)** and **`CAST` (SIGGRAPH 2025)** run on the exact same images.
3. **In-the-Wild Real Photographs (`50` Held-Out `ADE20K` + Real Photos strictly disjoint from the `600` S3 cache IDs):**
   - Metrics: `SAM-2` Mask Reprojection IoU ($\uparrow$), `MoGe` Depth SI-L1 ($\downarrow$), LPIPS ($\downarrow$), DreamSim/DINOv2 ($\uparrow$), Zero-Collision Rate ($\uparrow$) vs. `MIDI`.

---

## 3. Gated Execution Roadmap & Budget

| Phase | Deliverables | Go / No-Go Gate | Est. Cost |
| :--- | :--- | :--- | :---: |
| **Phase S0** *(Local)* | Typed `is_structural` custom property (closes name exploit); standalone 12-yaw rasterizer; `benchmarks/eval_blendergym.py` & `benchmarks/eval_sota_recon.py` (3-seed + S3 ID disjointness). | Name exploit unit-tested closed; `100%` synthetic yaw quadrant recovery; benchmark harness runs end-to-end. | **`$0.00`** |
| **Phase S1** *(1× RTX 5090)* | `moge_room.py` (RANSAC room/window planes + pixel sky detector) + `pose_solver.py` (ICP + 2D silhouette Adam solver); zero-RL comparison vs. Phase 13 (`0.2470`) and open-source `MIDI`. | Mean 2D Mask IoU **`> 0.65`** (vs. `~0.35` token-guessed) and beats Phase 13 on held-out scenes with **zero RL**. | **`~$1.50`** |
| **Phase S2** *(1× RTX 5090)* | `amodal_hy3d.py` (depth-boundary occlusion detector + 2D amodal completion + `link_instances`) + `svbrdf_materials.py` (homography-rectified floor/wall PBR extraction). | Measurable F-Score & LPIPS gain on occluded multi-object rooms over un-inpainted cutouts. | **`~$1.50`** |
| **Phase S3** *(1× RTX 5090)* | Pull `600` completed S3 scenes via `s5cmd`; pre-solve `MoGe + PoseSolver` drafts with **real measured Cycles feedback**; persistent Blender socket daemons; `7B` SFT (~150 steps) + true 2-turn online GRPO (~200 steps) + Best-of-$K$ verifier eval on `BlenderGym` & `MIDI`/`CAST` splits. | Beats published GPT-4o / Claude on `BlenderGym` subsets and beats `MIDI`/`CAST` on photorealistic re-rendering while matching/beating 3D CD / F-Score. | **`~$7.00`** |
| **Phase S4** *(1–2× 48 GB)* | `32B` zero-shot + Best-of-$K$ gate (`~$3`) on top of Layers 1–3; only run `32B` LoRA SFT+GRPO (`~$18`) if `32B` beats `7B` beyond 3-seed noise on semantic/lighting tools. | `32B` > `7B` beyond 3-seed std on held-out `BlenderGym` & 50-photo wild set. | **`~$3–$21`** |
