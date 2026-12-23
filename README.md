# Image-to-CAD Multi-Turn RL Environment (`CadQuery` + MCP + GRPO)

Minimal, fast CPU-only RL environment and verifiable 3D reward evaluator for training Vision-Language Models (`Qwen2.5-VL-7B`, etc.) to reverse-engineer 2D images into watertight `.step` B-Rep CAD solids.

## Layout
- `cad_env/executor.py` — Isolated subprocess `CadQuery` compiler with timeout, `.step` export, and `trimesh` tessellation.
- `cad_env/renderer.py` — `<30ms` headless CPU 4-view orthographic/isometric CAD renderer (diffuse studio shading + B-Rep crease edges, no OpenGL/EGL required).
- `cad_env/reward.py` — Staged verifiable 3D reward ($R_{\text{valid}}$, $R_{\text{coarse}}$, 3D Voxel IoU, and Surface Chamfer Distance).
- `cad_env/env.py` — Stateful multi-turn `ImageToCADEnv` returning compiler feedback + 4-view PNG observations each turn.
- `mcp_server.py` — `FastMCP` server exposing `run_cad_script` (returns geometry diagnostics + 4-view `MCPImage`).
- `grpo_reward_adapter.py` — Drop-in reward adapter for Hugging Face `TRL` `GRPOTrainer`.
- `run_demo.py` — Streams real pairs from `CADCODER/GenCAD-Code` on Hugging Face and runs a 4-turn self-correcting CAD episode.

## Quickstart
```bash
.venv/bin/python run_demo.py
.venv/bin/python mcp_server.py
```
