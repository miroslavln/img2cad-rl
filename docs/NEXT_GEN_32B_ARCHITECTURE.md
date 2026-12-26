# Image-to-Blender Photorealistic 3D Scene Agent: Phases 1–14 Post-Mortem & Clean-Slate `32B` Architecture Blueprint

> **Purpose:** Permanent technical reference summarizing every empirical result, systems bug solved, and scaling lesson across **Phases 1–14 (`Qwen2.5-VL-7B` + `Hunyuan3D-2` + `Depth-Anything-V2-Metric` + `Blender 4.2` + `GRPO`)** and our **`Qwen2.5-VL-32B` zero-shot benchmark**, followed by the complete clean-slate architecture for training a production **`32B` Tool-Calling 3D Scene Agent**.

---

## 1. Complete Empirical Progression: Phases 1–14 (`Nano Banana v2` 12-Scene Benchmark)

All benchmarks evaluate on the **12-scene `Nano Banana v2` photorealistic test suite** (`4` In-Domain + `8` Out-of-Domain scenes: `scandi_bedroom`, `modern_home_office`, `minimalist_kitchen_island`, `cafe_bistro_corner`, `japanese_zen_patio`, `mediterranean_colonnade`, `industrial_loft_studio`, `botanical_conservatory`) rendered at `512×512` with Blender 4.2 LTS AgX Cycles (`24` samples) and scored with our gated anti-reward-hacking evaluator (`R_physics`, `R_completeness`, `R_camera_light`, `R_visual` = CLIP + DINOv2 + LPIPS + SSIM + Edge + Depth + Exposure).

| Phase / Model | Training & Architecture Regime | Asset & Geometry Pipeline | Mean `R` (12) | In-Dom (4) | OOD (8) | Compile | Zero-Col | Key Empirical Takeaway |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Phase 5 (`7B` RL)** | 400 GRPO steps (synthetic rooms) | Poly Haven only (raw Python) | — | `0.3017` | — | `100%` (4/4) | — | Enclosed rooms + Poly Haven assets work well in-domain. |
| **Phase 6 (`7B` RL)** | +600 GRPO steps (expanded `scene_lib`) | 40+ Poly Haven GLTFs (raw Python) | `0.1925` | **`0.3169`** | `0.1303` | `67%` (8/12) | `6/8` | Severe OOD drop (`0.1303`) when photo furniture is missing from Poly Haven. |
| **Phase 7b (`7B` P6 LoRA)** | Zero RL on Hunyuan3D-2 | Stage 1–2 **PBR-Painted `Hunyuan3D-2`** + sunlit windows/drapes | `0.1336` | `0.1285` | `0.1361` | `100%` | `7/12` | Distribution shift from Poly Haven IDs to `sl.place_glb(...)` needed real-photo RL. |
| **Phase 8 (`7B` Real-Photo RL)** | **450 GRPO steps on real photos** (`ellljoy/interior-design`) | External PBR-Painted `Hunyuan3D-2` (36 `.glb`s, raw Python) | `0.1985` | `0.1995` | `0.1980` | `92%` (11/12) | `9/11` | **+48.6% overall / +45.5% OOD jump** without ground-truth Blender scripts. |
| **32B Zero-Shot (`Qwen2.5-VL-32B`)** | Zero-shot 4-bit (`turns=3, cands=2`) | Same 36 PBR-Painted `Hunyuan3D-2` `.glb`s (raw Python) | `0.0576` | `0.0974` | `0.0377` | `50%` (6/12) | `0/6` | Scale alone fails at 3D coordinates (`0/6` collision-free), **but `6/6` compiled scenes improved across Turns 2–3 (`Δ = +0.0482`)**. |
| **Phase 9 (`7B` Python-in-JSON Tool SFT)** | 36-step `<tool_call>` SFT from Phase 8 | Live `<tool_call>` (`Hunyuan3D-2` + PBR + `python_code` in JSON) | `0.0285` (`0.2327` top) | `0.0855` | `0.0000` | `25%` (3/12)* | `2/3` | Proved autonomous tool calling works; exposed **single-GPU Cycles CUDA OOM** + **Python-inside-JSON syntax fragility**. |
| **Phase 10 (`7B` Atomic Tools + Metric Priors)** | 80-step Perturbation-Recovery SFT (`DeclarativeSceneGraph`) | `Depth-Anything-V2-Metric` 3D anchors + CPU-offloaded `Hunyuan3D-2` + 3-panel top-down feedback | `0.2088` | `0.2481` | `0.1891` | **`100%` (12/12)** | `7/12` | **Eliminated all syntax crashes & CUDA OOMs (`100%` compile)**; uncovered `640`-token GRPO clipping (`80%` clipped). |
| **Phase 11 (`7B` 2D Reprojection GRPO)** | **100-step Unclipped (`1280`-tok) Real-Photo GRPO** + `(n/req)^1.5` gate | + **2D Screen-Space Reprojection BBox IoU** + priority fuzzy `.glb` binding | `0.2140` | `0.2580` | `0.1920` | **`100%` (36/36)** | `8/12` | `0%` token clipping (`5–10` objs/scene); `OOD 8` climbed `0.1540 → 0.1920` across Steps 0→100. |
| **Phase 12 (`7B` Dielectric PBR + AABB Solver)** | Phase 11 SFT & GRPO-100 LoRAs | + **`trimesh` glTF dielectric PBR fix (`Metallic 1.0 → 0.04`)** + **`sl.resolve_collisions()`** + albedo blend | `0.2422` (`0.2420` GRPO) | `0.2683` | **`0.2383`** | **`100%`** | **`10/12`** | **+20.6% jump**; curing black-metal glTF exports & residual overlaps lifted `modern_dining_room` to `0.3850` & `scandi_bedroom` to `0.2905`. |
| **Phase 13 (`7B` Dense 8-Hero + Outdoor Arch)** | Phase 11 GRPO-100 LoRA on upgraded environment | **Hero cap `4 → 8` (`56` `.glb`s)** + **hollow-arch `.glb` filter** + `Metric-Outdoor` + curved Roman arches/eaves/vaults + synced structural physics tags | **`0.2470` (Single-LoRA Record)** | **`0.3033`** | `0.2190` | **`100%`** | **`10/12`** | **`japanese_zen_patio` jumped `0.1510 → 0.2873` (`vis=0.383`)** and **`stone_courtyard_arch` jumped `0.1370 → 0.2718`**; exposed uncalibrated KITTI outdoor depth scale & conservatory aisle crowding. |
| **Phase 14 (`7B` Macro-Tool SFT + Mixed GRPO)** | **70-step Macro-Tool SFT + 80-step Mixed Real/Outdoor GRPO (`1408`-tok)** | + Courtyard depth affine calibration + `cabinet_wall` + aisle-preserving solver + learned **`place_array` & `scatter_foliage`** | `0.2393` Step-0 / `0.2167` GRPO-40 / **`0.2655` Specialist Oracle** | `0.2817` (`0.2935` Oracle) | `0.2181` (**`0.2515` Oracle**) | **`100%`** (Step 0–40) | **`10–12/12`** | **8/12 scenes set new highs** (`kitchen_island: 0.1453 → 0.2355`, `conservatory: 0.1351 → 0.2319`, `bedroom: 0.2539 → 0.3080`, `home_office: 0.2514 → 0.2774`); pinpointed **4-bit `7B` LoRA (`r=32`) sparse-vs-dense plasticity trade-off**. |

*\*In Phase 9 v2, 4 additional OOD scenes generated valid scripts via `<tool_call>` and failed only because co-resident `7B VLM + Hunyuan3D-2 + Paint + Evaluators` used `29.4 / 32.6 GB` VRAM before CPU offloading was introduced in Phase 10.*

---

## 2. Hard-Won Systems & Modeling Discoveries (Phases 9–14)

### A. Solved Bottlenecks (Already Implemented & Verified in `blender_env/`)

1. **Crash-Proof Declarative Atomic Tools (`blender_env/scene_graph_tools.py` — Phase 10)**
   - Replacing raw Python-inside-JSON with typed atomic JSON tools (`set_environment`, `generate_3d_asset`, `upsert_object`, `place_array`, `scatter_foliage`, `remove_object`, `render_and_critique`, `finish_scene`) backed by `DeclarativeSceneGraph.compile_to_python()` raised compilation from `25–50%` to **`100.0%` across >100 multi-turn scene evaluations**.
   - Offloading `Hunyuan3D-2` shape & paint pipelines to host RAM (`offload_hunyuan_to_cpu()`) before spawning `blender -b` eliminated every single-GPU Cycles CUDA OOM on 32 GB GPUs, and calling `torch.cuda.empty_cache()` at GRPO `reward_fn` entry prevented late-step PyTorch caching-allocator fragmentation.

2. **`trimesh` Black-Metal glTF Export Bug (`blender_env/scene_lib.py` — Phase 12)**
   - `trimesh` exports `TextureVisuals` `.glb` meshes with default glTF `metallicFactor = 1.0, roughnessFactor = 1.0`, causing wood, fabric, terracotta, and foliage `Hunyuan3D-2` meshes to render nearly black under Cycles PBR lighting.
   - `_fix_imported_glb_materials()` in `scene_lib.py` clamps dielectric props to `Metallic = 0.04, Roughness = 0.52` (preserving `0.85 / 0.24` for `brass`, `gold`, `bronze`, `chrome`, `steel`) and rewires `KHR_materials_unlit` / `COLOR_0` vertex attributes into `Principled BSDF`.

3. **Hollow Architectural Portals vs. Freestanding Solid Props (`run_hunyuan_scene_eval.py` — Phase 13)**
   - Cropping a hollow stone archway (`arch_lintel`) with `rembg` (`u2net`) retains background sky/shadow pixels inside the opening, causing `Hunyuan3D-2` to hallucinate a solid black disk filling the arch (`stone_courtyard_arch` scored `0.1370` with a `.glb` arch vs. **`0.2718–0.3375`** with parametric `sl.add_arch`).
   - **Rule for all future pipelines:** Open architectural portals (`arch`, `colonnade`, `shoji`, `windows`, `cabinet_wall`) and ceiling-hung fixtures (`pendant_lamp`, `chandelier`) must route to parametric `scene_lib` geometry, while freestanding 3D furniture/props/statues/plants route to `Hunyuan3D-2` `.glb` generation.

4. **KITTI-to-Courtyard Metric Depth Calibration (`blender_env/vision_priors.py` — Phase 13 & 14)**
   - Routing exterior scenes to `Depth-Anything-V2-Metric-Outdoor-Small-hf` fixed sky/canopy depth ordering (where the indoor model hallucinated sky at ~3m), **but** because the outdoor checkpoint is calibrated on 80m KITTI street scenes, raw depth overestimated 3–6m architectural courtyards by ~2× (`z_cam ≈ 7.5m`), doubling back-projected object heights (`metric_h = (bbox_h / fy) * z_cam` → 1.9m-tall terracotta pots in `mediterranean_colonnade`).
   - Affine-rescaling outdoor foreground/midground depth quantiles (`[p12, p88] → [2.25m, 6.45m]` whenever `p88 > 7.6m`) plus semantic height caps (`potted_plant <= 1.32m`, `stool <= 0.78m`, `chair <= 0.96m`) restored accurate courtyard scale while keeping clean sky separation.

5. **Exact AABB De-Penetration, Aisle Preservation & Structural Physics Sync (`scene_lib.py` & `headless_blender.py` — Phase 12–14)**
   - `sl.resolve_collisions()` deterministically separates overlapping furniture groups while keeping `on_top_of` child props Riding with their parent table/pedestal (`10–12 / 12` zero-collision scenes).
   - In walkway scenes (`conservatory`, `colonnade`, or central `bench`), naive minimum-axis separation pushed overlapping border plants sideways *into* the central walkway onto the bench; restricting foliage separation to aisle depth (`Y`) and enforcing `|x| >= aisle_half_width` lifted `botanical_conservatory` from **`0.1351 → 0.2319` (+72%, `phys = 1.00`)**.
   - Any elevated architectural sub-meshes (`RoofEave`, `RoofRafter`, `ArchRing`, `Spandrel`, `Entablature`, `WallCabinet*`) must be included in `is_structural` in `headless_blender.py` so physics verification never penalizes roof eaves or arch voussoirs as floating foreground props (fixing `japanese_zen_patio` from `0.1457 → 0.2873`).

6. **Unclipped GRPO (`1280–1408` Tokens) + Strict Multi-Object Completeness Gate (`train_phase11.py` & `train_phase14.py`)**
   - Setting `max_completion_length = 640` in Phase 10 caused `80%` of multi-object tool plans to clip before `</tool_call>`, rewarding degenerate 1-object plans. Raising `max_completion_length` to `1280–1408` and gating GRPO reward by `min(1.0, n_obj / req_objs)^1.5` eliminated 1-object collapse (`clipped_ratio = 0–10%`, GRPO rollout mean reward climbing `0.1955 → 0.3358` in Phase 14).

---

### B. Why `Qwen2.5-VL-7B` Hit Its Single-Adapter Ceiling in Phase 14 (`0.2470` Single vs. `0.2655` Specialist Oracle)

Phase 14 provided the clearest possible test of whether a single 4-bit **`Qwen2.5-VL-7B`** LoRA (`r = 32`) can simultaneously master sparse 2–3 object scenes and dense 8–15 object scenes:

- **Dense scenes jumped across the board once `place_array`, `scatter_foliage`, and `cabinet_wall` were trained:**
  - `minimalist_kitchen_island` (8 `.glb`s): **`0.1453 → 0.2355` (+62%, `r_visual: 0.219 → 0.313`)**
  - `botanical_conservatory` (8 `.glb`s): **`0.1351 → 0.2319` (+72%, `phys = 1.00`)**
  - `scandi_bedroom` (6 `.glb`s): **`0.2539 → 0.3080` (+21%, `r_visual: 0.313 → 0.364`)**
  - `modern_home_office` (5 `.glb`s): **`0.2514 → 0.2774` (+10%, `r_visual: 0.294 → 0.320`)**
- **Plasticity interference on sparse scenes:** Learning macro-placement tools on the 4-bit `7B` LoRA shifted the policy's prior toward higher object counts even when the photo contained only 2–3 hero props (`cafe_bistro_corner` dropped `0.2897 → 0.2095` after placing a duplicate bistro table; `stone_courtyard_arch` dropped `0.2718 → 0.1979`; and at Step 80 one dense rollout emitted 26 tool calls).
- **Implication:**
  1. **On `7B` today:** Combining our two saved specialists via a simple Stage-1 object-count router (`<= 4` detected hero props → `lora_grpo100`; `>= 5` detected hero props → `phase14/step_40_lora`) captures **`Mean R ≈ 0.26+`** with zero LoRA interference.
  2. **For a unified single model pushing past `0.35–0.45`:** Scaling to **`Qwen2.5-VL-32B`** (`r = 64` LoRA) provides **4.5× the parameter capacity** to hold both sparse precision and dense macro-tool composition in one policy — **provided** we pair it with an explicit **over-count penalty** in GRPO (`penalty when n_placed > 1.5 * n_detected` except `scatter_foliage` border greenery) and upgrade perception from rectangular `u2net` crops to **`SAM-2` masks + `MoGe` metric camera intrinsics**.

---

## 3. Clean-Slate `32B` Architecture Blueprint (v2 — Incorporating Phases 10–14)

```mermaid
flowchart LR
    Photo["Input Photo"] --> Prior["Vision Prior Service\n(MoGe Camera/Depth + Courtyard Calib\n+ GroundingDINO + SAM-2 Masks)"]
    Prior --> VLM["Qwen2.5-VL-32B Policy (r=64 LoRA)\n(GPU 0: Unsloth + vLLM + FA2)"]
    VLM -->|"Atomic Scene-Graph JSON Tools\n(upsert / place_array / scatter_foliage)"| Router["DeclarativeSceneGraph & Tool Server\n(GPU 1 — 100% Compile Rate)"]
    Router --> HY3D["Hunyuan3D-2 + Dielectric PBR Fix\n(Hollow-Portal Filtered + 4-Yaw Align)"]
    Router --> SVBRDF["Crop-to-PBR Material Gen\n(StableMaterials / Chord + Poly Haven)"]
    Router --> Daemon["Persistent Blender 4.2 Daemon Pool\n(AABB + Aisle Solver + AgX Cycles)"]
    Daemon -->|"3-Panel [Target | Camera | Top-Down]\n+ 2D Mask Reprojection IoU Hints"| VLM
```

### What Transfers Directly from Phases 10–14 (Already Built & Battle-Tested)
| Module | Current File | Status for `32B` |
| :--- | :--- | :--- |
| Crash-proof atomic JSON tools (`set_environment`, `upsert_object`, `place_array`, `scatter_foliage`, `remove_object`, `render_and_critique`) | `blender_env/scene_graph_tools.py` | **Ready as-is** (`100%` compile rate; add soft per-turn cap `<= 16` calls). |
| Dielectric glTF PBR material repair + AABB & aisle-preserving collision solver + outdoor/kitchen architectural primitives (`add_colonnade`, `add_shoji_wall`, `add_glass_conservatory`, `add_cabinet_wall`) | `blender_env/scene_lib.py` | **Ready as-is**. |
| Synced structural/glass raycast & BVH physics verifier + Cycles Z-depth pass + 2D screen-space AABB projection | `blender_env/headless_blender.py` | **Ready as-is** (wrap in persistent socket worker daemon to save `1.2s` boot overhead). |
| Indoor/Outdoor metric depth routing + KITTI-to-courtyard depth calibration + semantic height bounds | `blender_env/vision_priors.py` | **Ready**; upgrade depth/FOV backbone to `MoGe` and boxes to `SAM-2` masks. |
| 2D screen-space reprojection alignment (`r_reproj_2d`) + actionable `(x, y)` nudge hints + 3-panel top-down blueprint | `blender_env/scene_graph_tools.py` | **Ready**; upgrade from 2D BBox IoU to pixel-exact `SAM-2` Mask IoU. |

---

### Five High-Leverage Upgrades for the Clean-Slate `32B` Pipeline

#### Upgrade 1: `MoGe` Camera Registration + `GroundingDINO` / `SAM-2` Instance Masks
- **Exact Camera Pitch & Focal Length:** Replace heuristic pinhole camera distance (`near_d + 1.45`) with **`MoGe`** (or `WildCamera` + `Depth-Anything-V2-Metric`), recovering true vertical pitch, roll, focal length (`lens_mm`), and floor-plane normal in ~0.15s so back-projected 3D coordinates project back onto the exact target pixels.
- **Clean `SAM-2` RGBA Cutouts:** Replace rectangular `u2net` crops with `SAM-2` instance masks so neighboring furniture edges never contaminate `Hunyuan3D-2` shape generation, and compute **2D `SAM-2` Mask Reprojection IoU** in the GRPO reward.

#### Upgrade 2: Reliable Pure-Blender 4-Yaw Canonical Orientation (`0° / 90° / 180° / 270°`)
- `Hunyuan3D-2` generates meshes in crop-canonical space rather than room-world axes.
- Run a persistent headless Blender calibration pass (`128×128` RGBA, 2 samples, ~0.08s/view) comparing rendered alpha silhouette IoU + foreground RGB L1 against the `SAM-2` mask cutout across `12` yaws (`30°` increments), storing `calibrated_yaw_deg` directly in the asset manifest.

#### Upgrade 3: Symmetric Object-Budget Gate in GRPO (Prevents Sparse-Scene Over-Scattering)
- Phase 11–14 proved `(n_obj / req_objs)^1.5` prevents **under-placement** (1-object reward hacking), while Phase 14 showed macro tools (`place_array`) can cause **over-placement** on sparse 2–3 object photos (`26` tool calls or duplicate tables).
- Add a symmetric **over-budget decay** for non-foliage hero furniture:
  $$g_{\text{count}}(n, n_{\text{req}}) = \min\!\left(1,\; \frac{n}{n_{\text{req}}}\right)^{1.5} \cdot \exp\!\left(-0.18 \cdot \max(0,\; n_{\text{furniture}} - n_{\text{req}} - 2)\right)$$
  so the `32B` policy uses `place_array` / `scatter_foliage` aggressively when `n_req >= 6` and stays surgical (`3–4` calls) when `n_req <= 3`.

#### Upgrade 4: Decoupled 2-GPU Runtime + Persistent Blender Daemon Pool + Offline `.glb` Cache
- Split `32B` training across **`2× 48 GB` GPUs** (`2× L40S` or `2× RTX 6000 Ada` at `~$1.10–$1.30/hr` on Vast.ai) or **`1× 80 GB A100/H100`**:
  - **GPU 0 (`48 GB`):** `unsloth/Qwen2.5-VL-32B-Instruct-bnb-4bit` (`r = 64` LoRA, `~22 GB`) + `vLLM` standby + `FlashAttention-2` (`~65–95 tok/s` batched rollouts).
  - **GPU 1 (`48 GB`):** Persistent tool & reward server holding `SAM-2` + `MoGe` + `CLIP` + `DINOv2` + `LPIPS` + **4 persistent Blender 4.2 socket daemons** (`<15 ms` scene reset vs. `1.2s` cold boot).
- **Offline `Hunyuan3D-2` Dataset Cache (~$12 one-time):** Pre-generate `SAM-2` cutouts + `20k`-face PBR-painted, 12-yaw-calibrated `.glb`s across **1,500 real indoor & outdoor photographs** (`Apple Hypersim` + `ellljoy/interior-design` + `ADE20K` gardens/courtyards/architecture) so `generate_3d_asset` resolves in `<5 ms` during GRPO and runs live `Hunyuan3D-2` at test time.

#### Upgrade 5: Crop-Conditioned Tileable SVBRDF Material Synthesis
- Pair our Poly Haven PBR library with a crop-to-SVBRDF generator (`StableMaterials` / `Chord`) that perspective-rectifies visible floor/wall/countertop patches using the `MoGe` surface normal and synthesizes tileable `1024×1024` BaseColor, Normal, and Roughness maps for custom wallpaper, veining, masonry, and rugs.

---

## 4. 3-Stage Clean-Slate `32B` Training Curriculum

| Stage | Goal | Dataset | Render Mode & Speed | Steps & Est. Cost (`2× 48GB`) | Loss / Verifiable Reward |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Stage 1: Balanced Sparse + Dense Multi-Turn Tool SFT** | Teach atomic + macro tools (`upsert_object`, `place_array`, `scatter_foliage`), `MoGe` prior usage, **object-count discipline**, and Turn-2 collision/aisle/alignment recovery | `600` balanced trajectories (`50%` sparse 2–4 obj, `50%` dense 6–12 obj & outdoor) from `Apple Hypersim` + procedural archetypes | Pre-rendered (`0s` online render) | `250` SFT steps (`lr=2e-5`, ~35 min, `~$0.80`) | Token cross-entropy on assistant `<tool_call>` turns |
| **Stage 2: Fast Spatial, Budget-Gated & Mask-IoU GRPO** | Master 3D coordinates, `rot_z_deg`, exact object counts, aisle clearance, and camera framing across indoor + outdoor photos | `1,500` real indoor & outdoor photos (`Hypersim` + `interior-design` + `ADE20K` exteriors) with pre-cached `.glb`s | Persistent Blender **EEVEE Next `256px` + Depth + Instance Mask pass** (`~0.18s/render`) | `400` GRPO steps (`G=6`, `1408`-tok, ~3.0 hrs, `~$3.80`) | `g_count × [R_physics + 0.30 SAM2_Mask_IoU + 0.25 Depth_SI_L1 + 0.25 DINOv2]` |
| **Stage 3: Photorealistic AgX Cycles & SVBRDF GRPO** | Master lighting energy, shadows, exposure, albedo matching, sheer drapes, and fine perceptual realism | Top `600` diverse indoor/outdoor real photos | Persistent Blender **AgX Cycles CUDA `512px`** (`24` samples, `~1.1s/render`) | `200` GRPO steps (`G=4`, `1408`-tok, ~3.0 hrs, `~$3.80`) | Full gated `g_count × R_physics × (0.35 LPIPS/DreamSim + 0.30 DINOv2 + 0.20 Depth/Edge + 0.15 Exposure/Color)` |

**Total Estimated `32B` Clean-Slate Training Cost:** **`~$8.50` RL/SFT compute** (+ `~$12` one-time 1,500-photo `.glb` cache) ≈ **`~$20.50` total on Vast.ai**, targeting **`100%` compile**, **`12/12` zero-collision**, and **`Mean R >= 0.35–0.45`** across sparse, dense, and outdoor real photographs.
