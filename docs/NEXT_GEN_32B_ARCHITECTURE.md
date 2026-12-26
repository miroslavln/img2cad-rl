# Image-to-Blender Photorealistic 3D Scene Agent: Phases 1–9 Post-Mortem & Clean-Slate `32B` Architecture Blueprint

> **Purpose:** Permanent technical reference summarizing every empirical result, bottleneck, and systems lesson from **Phases 1–9 (`Qwen2.5-VL-7B` + `Hunyuan3D-2` + `Blender 4.2` + `GRPO`)** and our **`Qwen2.5-VL-32B` zero-shot benchmark**, followed by the complete clean-slate architecture for training a production **`32B` Tool-Calling 3D Scene Agent** from scratch.

---

## 1. Empirical Summary Across Phases 1–9 (`Nano Banana v2` 12-Scene Benchmark)

All late-stage evaluations run on the **12-scene `Nano Banana v2` photorealistic benchmark** (`4` In-Domain + `8` Out-of-Domain scenes: `scandi_bedroom`, `modern_home_office`, `minimalist_kitchen_island`, `cafe_bistro_corner`, `japanese_zen_patio`, `mediterranean_colonnade`, `industrial_loft_studio`, `botanical_conservatory`) rendered at `512×512` with Blender 4.2 LTS AgX Cycles (`24` samples) and scored with our gated anti-reward-hacking evaluator (`R_physics`, `R_completeness`, `R_camera_light`, `R_visual` = CLIP + DINOv2 + LPIPS + SSIM + Edge + Depth + Exposure).

| Phase / Model | Training Data & Regime | Asset Pipeline | Mean Reward (12) | In-Dom (4) | OOD (8) | Compile Rate | Key Takeaway |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Phase 5 (`7B` RL)** | 400 GRPO steps (synthetic rooms) | Poly Haven only | — | `0.3017` | — | `100%` (4/4) | Strong in-domain layout, enclosed rooms + Poly Haven assets work. |
| **Phase 6 (`7B` RL)** | +600 GRPO steps (expanded `scene_lib`) | 40+ Poly Haven GLTFs | `0.1925` | **`0.3169`** | `0.1303` | `67%` (8/12) | Severe OOD drop (`0.1303`) when photo furniture isn't in Poly Haven. |
| **Phase 7b (`7B` Phase 6 LoRA)** | Zero RL on Hunyuan3D-2 | External Stage 1–2 **PBR-Painted `Hunyuan3D-2`** + sunlit windows/drapes | `0.1336` | `0.1285` | `0.1361` | `75%` → `100%` | Distribution shift from Poly Haven IDs to `sl.place_glb(...)` required real-photo RL adaptation. |
| **Phase 8 (`7B` Real-Photo RL)** | **450 GRPO steps on real photos** (`ellljoy/interior-design`, no `gt_code`) | External Stage 1–2 **PBR-Painted `Hunyuan3D-2`** (36 `.glb`s) | **`0.1985`** | `0.1995` | **`0.1980`** | **`92%` (11/12)** | **+48.6% overall / +45.5% OOD jump**; `9/11` compiled scenes achieved `phys=1.00` (zero collisions). |
| **32B Zero-Shot (`Qwen2.5-VL-32B`)** | Zero-shot 4-bit (`turns=3, cands=2`) | Same 36 PBR-Painted `Hunyuan3D-2` `.glb`s | `0.0576` | `0.0974` | `0.0377` | `50%` (6/12) | Scale alone fails at 3D grounding (`0/6` collision-free), **but `6/6` compiled scenes improved across Turns 2–3 (`+0.0482` delta)**. |
| **Phase 9 (`7B` Tool-Calling SFT)** | 36-step `<tool_call>` SFT warm-started from Phase 8 | **Autonomous VLM `<tool_call>`** (`Hunyuan3D-2` + PBR + Blender) | `0.0285` (`0.2327` top) | `0.0855` | `0.0000` | `25%` (3/12)* | Proved autonomous tool calling works (`12/12` valid tool traces); exposed **single-GPU Cycles CUDA OOM** (`4` scenes) + **JSON-escaped Python syntax fragility** (`5` scenes). |

*\*In Phase 9 v2, 4 additional OOD scenes (`scandi_bedroom`, `modern_home_office`, `cafe_bistro_corner`, `mediterranean_colonnade`) generated valid Python scripts via `<tool_call>` and failed only because co-resident `7B VLM + Hunyuan3D-2 + Paint + CLIP/DINOv2/LPIPS` occupied `29.4 / 32.6 GB` VRAM on a single RTX 5090, starving the external `blender -b` Cycles CUDA subprocess.*

---

## 2. Root-Cause Diagnosis: What Currently Blocks Photorealism & Scale

1. **Blind 2D-to-3D Coordinate & Camera Guessing (The #1 Visual Quality Gap)**
   - Both `7B` and `32B` look at a 2D RGB image and guess `camera_location=(2.1, -3.2, 1.5)`, `lens=38`, and `xy=(-0.4, 0.8)` purely from token priors. Even slight camera pitch/FOV errors make every rendered object misalign with the target photo's perspective, crushing LPIPS, SSIM, Edge, and Depth rewards.
2. **Code-Inside-JSON Tool Fragility (`{"python_code": "import scene_lib as sl\n..."}`)**
   - Asking an autoregressive model to emit 60–100 lines of Python *inside* a single JSON string argument causes frequent quote-escaping bugs, trailing `"}}]` syntax crashes, and `max_new_tokens` truncations — and forces the model to regenerate ~800 tokens on Turn 2 just to move one chair by `0.3m`.
3. **Unguided 6-DoF Canonical Yaw (`rot_z_deg`) on Hunyuan3D-2 `.glb` Meshes**
   - `Hunyuan3D-2` exports each mesh in a canonical coordinate frame relative to the cropped view, not the world room axes. Without knowing the mesh's front-facing axis (or seeing a quick 4-angle thumbnail / top-down preview), the VLM frequently places sofas or chairs rotated 90° or 180°.
4. **Single-Process / Single-GPU VRAM Contention & Cold-Boot Overhead**
   - Packing the VLM policy + `Hunyuan3D-2` DiT + `Hunyuan3DPaintPipeline` + `CLIP` + `DINOv2` + `LPIPS` + `Blender Cycles CUDA` onto one 32 GB GPU hits `29.4+ GB` even with a 4-bit `7B` VLM (and requires `48–80 GB` for `32B`).
   - Spawning a fresh `blender -b` process per render pays a ~1.2s startup + library load penalty every rollout, and running HF `.generate()` without `vLLM` + `FlashAttention-2` limits `32B` decoding to ~14 tok/s.
5. **Rectangular `u2net` Cutouts & Fixed 18-Texture PBR Lookup**
   - Rectangular `bbox_2d` crops with `u2net` sometimes include neighboring furniture edges (contaminating `Hunyuan3D-2` shapes), and mapping surfaces to 18 static Poly Haven textures caps material fidelity when a photo has distinctive wallpaper, marble veining, or rugs.

---

## 3. Clean-Slate `32B` Architecture Blueprint (v2)

```mermaid
flowchart LR
    Photo["Input Photo"] --> Prior["Vision Prior Tool\n(MoGe Metric Depth + Camera FOV\n+ GroundingDINO + SAM-2 Masks)"]
    Prior --> VLM["Qwen2.5-VL-32B Policy\n(GPU 0: Unsloth + vLLM + FA2)"]
    VLM -->|"Atomic JSON Tool Calls\n(No Raw Python in JSON)"| Router["Async Tool & Scene Graph Server\n(GPU 1)"]
    Router --> HY3D["Hunyuan3D-2 + PBR Paint\n(SAM-2 Masked Cutout + Canonical Yaw)"]
    Router --> SVBRDF["Crop-to-PBR Material Gen\n(StableMaterials / Chord + Poly Haven)"]
    Router --> Daemon["Persistent Blender 4.2 Daemon Pool\n(Stateful Scene Graph + AgX Cycles)"]
    Daemon -->|"Side-by-Side [Target | Camera | Top-Down]\n+ Exact AABB Collision Pairs"| VLM
```

### Optimization 1: Replace Raw Python-in-JSON with Stateful Atomic Scene-Graph Tools
Instead of `render_blender_scene(python_code="...")`, maintain a live `SceneState` on the tool server backed by `scene_lib.py` and expose compact, typed JSON tools:

- `analyze_photo_geometry()`
  - Returns estimated room dimensions `(W, D, H)`, camera `location`, `target`, `fov_deg`, and a list of detected objects with `mask_id`, `label`, `bbox_2d`, back-projected 3D metric centroid `(x, y, z)`, and `est_size_m`.
- `set_environment(kind, width, depth, height, floor_mat_id, wall_mat_id, window_side, window_style, curtains, hdri, sun_energy, camera_loc, camera_target, lens_mm)`
- `generate_3d_asset(name, mask_id_or_bbox, target_height_m)`
  - Runs `SAM-2` clean mask cutout → `Hunyuan3D-2` shape → `20k` decimation → `Hunyuan3DPaintPipeline` → renders a lightweight 4-yaw (`0°, 90°, 180°, 270°`) contact thumbnail or auto-aligns canonical orientation, returning `asset_id` and `dimensions_m`.
- `generate_pbr_material(name, surface_bbox_2d, prompt, roughness, metallic)`
  - Synthesizes or retrieves tileable BaseColor/Normal/Roughness maps, returning `mat_id`.
- `upsert_object(name, asset_id_or_primitive, xy, z_base, rot_z_deg, target_height_m, mat_id=None)`
  - Adds or **updates** a single object in the scene graph (automatically snapping `z_base` to supporting surfaces when requested).
- `remove_object(name)`
- `render_preview(mode="fast_eevee" | "cycles_512")`
  - Renders **both** the main camera view and an orthographic **top-down floorplan view**, returning `[Target | Camera Render | Top-Down Layout]` + structured physics diagnostics (`colliding_pairs: [["ChairLeft", "OakTable"]]`, `out_of_frustum: [...]`).
- `finish_scene(summary)`

**Why this is transformative for `32B`:**
- **100.0% compile rate** — Python syntax errors become impossible.
- **5–10× shorter generations** — Turn 2 refinement is a 40-token `upsert_object("ChairLeft", xy=[-0.85, 0.25], rot_z_deg=90)` + `render_preview()` instead of rewriting 80 lines of Python.
- Adding the **top-down orthographic blueprint** alongside the camera view gives `32B` unambiguous 2D spatial feedback to resolve collisions and rotations in 1 step.

---

### Optimization 2: Add Frozen 3D Metric Priors (`MoGe` / `Depth-Anything-V2-Metric` + `SAM-2`)
- **Camera & Metric Depth:** Run **`MoGe`** (or `Depth-Anything-V2-Metric-Indoor/Outdoor` + `WildCamera`) once at episode start (~0.15s on GPU 1). Extract focal length (`lens_mm`), camera height/pitch, floor plane normal, and metric point cloud.
- **Instance Masks:** Run **`GroundingDINO` + `SAM-2`** (~0.2s) to produce exact pixel masks for freestanding objects:
  1. Pixel-accurate RGBA cutouts eliminate background bleed into `Hunyuan3D-2` meshes.
  2. Median depth of each object mask back-projects directly to an initial metric `(x, y, z)` anchor in the Blender camera coordinate frame!
  3. **2D Reprojection Reward Bonus:** During RL, project each placed 3D object's bounding box/mask into the Blender camera and compute **2D Mask IoU** against the `SAM-2` masks from the target photo — providing a dense, differentiable-like spatial alignment signal!

---

### Optimization 3: Decoupled 2-GPU Runtime + Persistent Blender Worker Daemons + `vLLM`
For `Qwen2.5-VL-32B`, split inference/training across **`2× 48 GB` GPUs** (e.g. `2× L40S` or `2× RTX 6000 Ada` at `~$1.05–$1.25/hr` total on Vast.ai) or **`1× 80 GB A100/H100`**:

- **GPU 0 (`48 GB`) — Policy & `vLLM` Rollout Engine:**
  - Runs `unsloth/Qwen2.5-VL-32B-Instruct-bnb-4bit` (`~21 GB` weights) with **`vLLM` standby (`UNSLOTH_VLLM_STANDBY=1`) + `FlashAttention-2`**.
  - Batches `G=4` or `G=8` multi-turn episodes concurrently (`~65–95 tok/s` effective throughput vs `14 tok/s` serial).
- **GPU 1 (`48 GB`) — Persistent Tool & Reward Microservice (FastAPI / ZeroMQ):**
  - Keeps `Hunyuan3D-2` + `Hunyuan3DPaintPipeline` (`~16 GB`), `SAM-2` + `MoGe` (`~3 GB`), and `CLIP` + `DINOv2` + `LPIPS` (`~2.5 GB`) permanently warm (`~21.5 GB` total), leaving **`>26 GB` free VRAM** for Blender Cycles!
  - Runs a pool of **4 persistent headless Blender 4.2 worker processes** listening over localhost sockets (`bpy.ops.wm.read_homefile()` scene reset in `<15 ms`, eliminating the `1.2s` subprocess boot overhead per render).

---

### Optimization 4: Offline `Hunyuan3D-2` Asset Pre-Caching for RL Training
- Never run `Hunyuan3D-2` (65s/mesh) synchronously inside the GRPO inner loop.
- **Offline Dataset Prep Job (~$12–$15 one-time on 4 cheap GPUs):**
  - Take **1,500 real diverse indoor/outdoor photographs** (`Apple Hypersim` + `ellljoy/interior-design` + `ADE20K` architectural subsets).
  - Pre-compute `MoGe` depth/camera, `SAM-2` instance masks, and all `~4,500` PBR-painted `20k`-face `Hunyuan3D-2` `.glb`s once, storing an Arrow/Parquet manifest + `.glb` tarball.
- **During `32B` GRPO Training:**
  - When `32B` calls `generate_3d_asset(bbox_2d=...)`, the training tool server matches `bbox_2d` against the photo's pre-cached `SAM-2` detections (`IoU > 0.5`) and returns the real painted `.glb` in **`<5 ms`**!
- **At Inference / Evaluation Time:**
  - The exact same tool call transparently invokes live `Hunyuan3D-2` + PBR Paint on unseen user images.

---

### Optimization 5: Crop-Conditioned Tileable PBR Texture Generation
- Upgrade `generate_pbr_material` from static keyword matching to a two-tier pipeline:
  1. **Crop-to-SVBRDF (`Chord` / `StableMaterials` / rectified SDXL-Tileable + normal/roughness estimator, ~2.5s on GPU 1):** Takes `surface_bbox_2d` from the target photo (e.g., floor planks, brick wall, marble island), homography-rectifies perspective via the `MoGe` surface normal, and generates seamless `1024×1024` BaseColor, Normal, and Roughness maps.
  2. **Expanded Poly Haven Catalog Fallback (`200+` pre-indexed CC0 materials via CLIP embedding similarity)** when a surface is heavily occluded or `<64×64` px.

---

### Optimization 6: 3-Stage `32B` Training Curriculum (From Scratch)

| Stage | Goal | Dataset | Render Mode & Speed | Steps & Est. Time (`2× 48GB`) | Reward / Loss |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **Stage 1: Grounded Multi-Turn Tool SFT** | Teach `32B` atomic tool grammar, metric prior usage, **and Turn-2 error recovery** | ~600 multi-turn trajectories built from **`Apple Hypersim`** (ground-truth 3D boxes & camera!) + synthetically perturbed Turn-1 layouts -> Turn-2 fixes | Pre-rendered (`0s` online render) | `300` SFT steps (~40 min, `~$0.85`) | Token cross-entropy on assistant `<tool_call>` turns only |
| **Stage 2: Fast Spatial & 6-DoF Layout GRPO** | Master 3D placement, `rot_z_deg` orientation, camera framing, & zero collisions | 1,500 real photos (`Hypersim` + `interior-design` + `ADE20K`) with pre-cached `.glb`s | Persistent Blender **EEVEE Next `256px` + Depth + Instance ID pass** (`~0.18s/render`) | `450` GRPO steps, `G=6`, `3` turns (~3.5 hrs, `~$4.20`) | `R_physics` (AABB) + **2D `SAM-2` Mask Reprojection IoU** + **Metric Depth Scale-Invariant L1** + `DINOv2` patch cosine |
| **Stage 3: Photorealistic AgX Cycles & Material GRPO** | Master HDRI/window lighting, exposure, color tinting, drapes, & perceptual realism | Top 600 real indoor/outdoor photos | Persistent Blender **AgX Cycles CUDA `512px`** (`24` samples, `~1.1s/render`) | `200` GRPO steps, `G=4`, `4` turns (~3.0 hrs, `~$3.60`) | Full gated `R_physics × (0.35 DreamSim/LPIPS + 0.30 DINOv2 + 0.20 Depth/Edge + 0.15 Exposure/Color)` |

**Total Estimated `32B` Clean-Slate Training Cost:** **~$8.50–$10.00 compute** (+ ~$12 one-time `.glb` dataset cache) ≈ **~$22 total on Vast.ai**.

---

## 4. Concrete Implementation Roadmap (When Ready to Build)

1. **`blender_env/scene_graph_server.py` (Optimization #1 + #3):**
   - Implement stateful `SceneGraph` + atomic JSON tools (`set_environment`, `upsert_object`, `remove_object`, `render_preview` with `[Target | Camera | Top-Down]` 3-panel visual feedback) + persistent socket-driven `blender -b` worker pool.
2. **`blender_env/vision_priors.py` (Optimization #2):**
   - Integrate `MoGe` (or `Depth-Anything-V2-Metric`) + `GroundingDINO` + `SAM-2` behind `analyze_photo_geometry()`, plus 2D mask-reprojection IoU in `blender_env/reward.py`.
3. **`scripts/precache_real_dataset_glbs.py` (Optimization #4):**
   - Batch-process 1,500 real photos (`ellljoy/interior-design` + `Hypersim` / `ADE20K`) into cached `SAM-2` cutouts + `20k`-face PBR-painted `Hunyuan3D-2` `.glb`s.
4. **`train_32b_stage1_sft.py` → `train_32b_grpo.py` (Optimization #6):**
   - Run Stage 1 SFT (with synthetic perturbation → correction turns), Stage 2 fast EEVEE layout/mask-IoU GRPO, and Stage 3 `512px` AgX Cycles GRPO on `2× 48 GB` Vast.ai GPUs with `Unsloth + vLLM + FA2`.
5. **Re-benchmark on `Nano Banana v2` (12 scenes):**
   - Target metrics for clean-slate `32B` v2: **`100%` compile rate**, **`12/12` collision-free (`phys >= 0.95`)**, and **`Mean Reward >= 0.35–0.45`** across both In-Domain and Out-of-Domain photographs.
