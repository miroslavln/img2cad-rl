# Image-to-CAD Multi-Turn RL Environment (`CadQuery` + MCP + GRPO)

Minimal, fast CPU-only RL environment and verifiable 3D reward evaluator for training Vision-Language Models (`Qwen2.5-VL-7B`, etc.) to reverse-engineer 2D images into watertight `.step` B-Rep CAD solids.

## Layout
- `cad_env/executor.py` — Isolated subprocess `CadQuery` compiler with timeout, `.step` export, and `trimesh` tessellation.
- `cad_env/renderer.py` — `<30ms` headless CPU 4-view orthographic/isometric CAD renderer (diffuse studio shading + B-Rep crease edges, no OpenGL/EGL required).
- `cad_env/reward.py` — Staged verifiable 3D reward ($R_{\text{valid}}$, $R_{\text{coarse}}$, 3D Voxel IoU, and Surface Chamfer Distance).
- `cad_env/env.py` — Stateful multi-turn `ImageToCADEnv` returning compiler feedback + 4-view PNG observations each turn.
- `mcp_server.py` — `FastMCP` server exposing `run_cad_script` (returns geometry diagnostics + 4-view `MCPImage`).
- `grpo_reward_adapter.py` — Drop-in reward adapter for Hugging Face `TRL` `GRPOTrainer` (Arrow mesh/code ground-truth resolution, syntax format shaping, and 3D IoU/Chamfer telemetry).
- `train_grpo.py` — QLoRA / `bf16` LoRA `GRPOTrainer` sampler + policy optimizer (supports `--unsloth` `FastVisionModel` + `vLLM` standby in WSL2/Linux, 10 GB local QLoRA, or Vast.ai `--no-4bit --use-vllm` + `--push-to-hub`).
- `run_unsloth_wsl.ps1` — PowerShell launcher running `train_grpo.py --unsloth` inside WSL2 `Ubuntu-22.04` (`~/.venvs/img2cad-unsloth`).
- `cad_env/vlm_agent.py` — Local Hugging Face `Qwen2.5-VL` CAD agent (auto 4-bit NF4 / `bf16` VRAM-aware loader + `--lora-adapter` support).
- `run_vlm_rollout.py` — Live multi-turn `Qwen/Qwen2.5-VL-*` rollout on synthetic + streamed `CADCODER/GenCAD-Code` targets, saving `.step` solids, per-turn scripts, and visual montages.
- `blender_env/headless_blender.py` — Headless `blender -b` GPU Cycles OptiX renderer, BVH mesh-collision, floor-support, camera frustum & raycast line-of-sight occlusion telemetry, and write-through CC0 Poly Haven HDRI cache.
- `blender_env/reward.py` — 4-gate anti-reward-hacking Blender scene evaluator (`R_physics`, `R_completeness`, `R_camera_light`, and `R_visual` SSIM/edge/color/CLIP) + drop-in `trl_grpo_blender_reward_fn`.
- `blender_env/dataset.py` — Streams real `(instruction, bpy_script)` tasks from `FreedomIntelligence/BlendNet` (~12k rows) + 6 procedural PBR environments, rendering target Cycles images into an Arrow `Dataset` for `train_grpo.py --env blender`.
- `run_blender_evals.py` — 7-scene adversarial anti-reward-hacking unit suite + 3-scene `BlenderBench-Mini` inverse-rendering benchmark producing visual contact sheets and JSON reports.
- `blender_env/scene_lib.py` — High-level photorealistic Blender 4.2 architectural & CC0 Poly Haven asset library (enclosed sunlit rooms, sheer drapes, curved barrel-vault conservatories, raked-gravel zen patios with timber eaves & canopy, Roman voussoir colonnades, full-height `add_cabinet_wall`, dielectric PBR `.glb` repair, and aisle-preserving `resolve_collisions()`).
- `blender_env/vision_priors.py` & `blender_env/scene_graph_tools.py` — Phases 10–14 indoor/outdoor `Depth-Anything-V2-Metric` 3D geometry priors (with KITTI-to-courtyard depth calibration), crash-proof `DeclarativeSceneGraph` atomic & macro JSON tools (`set_environment`, `upsert_object`, `place_array`, `scatter_foliage`, `remove_object`, `render_and_critique`), VRAM-isolated `Hunyuan3D-2`, 2D screen-space reprojection IoU, and 3-panel top-down visual critique.
- `train_phase10.py`, `train_phase11.py`, `train_phase14.py`, & `run_phase10_eval.py` — Multi-stage atomic/macro-tool SFT + unclipped (`1280–1408` token) real-photo & outdoor GRPO trainers and 12-scene `512×512` AgX Cycles evaluator (`100%` compile rate, best single-adapter `Mean R = 0.2470` on `Qwen2.5-VL-7B`, single seed).
- `blender_env/tool_agent.py`, `train_tool_sft.py`, `run_tool_agent_eval.py` — Phase 9 autonomous `<tool_call>` VLM agent driving live `Tencent/Hunyuan3D-2` + PBR texture painting + headless Blender 4.2 Cycles.
- `run_nano_banana_eval.py` & `run_hunyuan_scene_eval.py` — 12-scene `Nano Banana v2` photorealistic benchmark (4 In-Domain + 8 Out-of-Domain) with dense (up to 8/scene, hollow-arch-filtered) PBR-painted `Hunyuan3D-2` hero `.glb` generation and multi-turn visual-diff refinement (4-yaw calibration fixed after Phase 14; cached yaws still need recomputing — see docs).
- `tests/test_asset_rotation.py` — Blender regression test that imported assets rotate and yaw calibration recovers known yaws (`python -m unittest tests.test_asset_rotation -v`; skipped without Blender).
- `docs/NEXT_GEN_32B_ARCHITECTURE.md` — **Phases 1–14 post-mortem** (verified fixes, known defects, eval-noise caveats) and gated `32B` analysis.
- `docs/SOTA_HYBRID_PLAN.md` — **Gated SOTA Hybrid Plan** for editable, relightable Blender scenes from one photo: cache audit and 3D-ground-truth harness, a no-RL geometry bake-off (`SAM 3D Objects`, `MIDI`, and `MoGe` + `Hunyuan3D-2` + pose solver), then a VLM material/lighting agent with RL only if untrained Best-of-K leaves a gap.
- `docker/Dockerfile.vast` & `vast/` — Turnkey Vast.ai CUDA 12.4 + Headless Blender 4.2 LTS Docker image, GHCR publish workflow, and Vast.ai CLI deployment scripts.
- `run_demo.py` — Streams real pairs from `CADCODER/GenCAD-Code` on Hugging Face and runs a 4-turn self-correcting CAD episode.

## Quickstart
```powershell
# Local Windows demo & multi-turn VLM rollout
.\.venv\Scripts\python.exe run_demo.py
.\.venv\Scripts\python.exe run_vlm_rollout.py --model Qwen/Qwen2.5-VL-3B-Instruct --max-turns 4

# Local WSL2 Unsloth + vLLM QLoRA GRPO training (10 GB RTX 3080)
.\run_unsloth_wsl.ps1 --model Qwen/Qwen2.5-VL-3B-Instruct --num-generations 4 --max-steps 30

# MCP tool server
.\.venv\Scripts\python.exe mcp_server.py
```

## Vast.ai Scaling (Docker + Headless Blender + GRPO)
```powershell
# 1. Build & push locally (with Docker Desktop running) OR push to GitHub main to trigger .github/workflows/docker-publish.yml
.\vast\build_and_push.ps1 -ImageTag ghcr.io/miroslavln/img2cad-rl:vast-latest

# 2. Search & rent a 48 GB+ Vast.ai GPU (auto-enables bf16 + vLLM + HF Hub LoRA sync)
.\vast\deploy_vast.ps1 -SearchOnly
.\vast\deploy_vast.ps1 -OfferId <ID> -PushToHubRepo miroslavln/qwen25-vl-7b-cad-grpo-lora

# 3. Run the Vast.ai-trained LoRA adapter locally on your RTX 3080
.\.venv\Scripts\python.exe run_vlm_rollout.py --model Qwen/Qwen2.5-VL-7B-Instruct --quantization 4bit --lora-adapter miroslavln/qwen25-vl-7b-cad-grpo-lora
```
