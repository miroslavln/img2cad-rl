"""Standalone HTTP microservice for Hunyuan3D-2 (`tencent/Hunyuan3D-2mini` + optional texture paint).

Run on a dedicated GPU or Vast.ai instance so vLLM GRPO rollouts and Hunyuan3D-2 image-to-3D generation
never contend for VRAM, then point training/eval at it via:
    export HUNYUAN3D_API_URL=http://127.0.0.1:8080/generate

Requires:
    pip install fastapi uvicorn pillow
    pip install git+https://github.com/Tencent/Hunyuan3D-2.git
"""

from __future__ import annotations

import argparse
import base64
import io
import tempfile
from pathlib import Path
from typing import Any

from PIL import Image


def create_app(model_id: str = "tencent/Hunyuan3D-2mini", enable_texture: bool = True) -> Any:
    from fastapi import FastAPI, HTTPException, Response
    from pydantic import BaseModel

    app = FastAPI(title="Hunyuan3D-2 Asset Server")
    state: dict[str, Any] = {"shape_pipe": None, "tex_pipe": None}

    class GenRequest(BaseModel):
        image: str
        texture: bool = True
        num_inference_steps: int = 30
        octree_resolution: int = 256
        type: str = "glb"

    def _ensure_loaded() -> None:
        if state["shape_pipe"] is None:
            from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline  # type: ignore

            state["shape_pipe"] = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(model_id)
        if enable_texture and state["tex_pipe"] is None:
            try:
                from hy3dgen.texgen import Hunyuan3DPaintPipeline  # type: ignore

                state["tex_pipe"] = Hunyuan3DPaintPipeline.from_pretrained("tencent/Hunyuan3D-2")
            except Exception as exc:
                print(f"[Hunyuan3D-2 Server] Texture pipeline unavailable ({exc}); serving geometry-only GLBs.")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "model_id": model_id, "loaded": state["shape_pipe"] is not None}

    @app.post("/generate")
    def generate(req: GenRequest) -> Response:
        try:
            _ensure_loaded()
            img_bytes = base64.b64decode(req.image)
            img = Image.open(io.BytesIO(img_bytes)).convert("RGBA")
            mesh = state["shape_pipe"](
                image=img,
                num_inference_steps=req.num_inference_steps,
                octree_resolution=req.octree_resolution,
            )[0]
            if req.texture and state["tex_pipe"] is not None:
                mesh = state["tex_pipe"](mesh, image=img)
            with tempfile.TemporaryDirectory(prefix="hy3d_srv_") as tmp:
                out_p = Path(tmp) / "mesh.glb"
                mesh.export(str(out_p))
                data = out_p.read_bytes()
            return Response(content=data, media_type="model/gltf-binary")
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Start Hunyuan3D-2 HTTP asset generation server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--model-id", default="tencent/Hunyuan3D-2mini")
    parser.add_argument("--no-texture", action="store_true", help="Skip Hunyuan3DPaintPipeline for faster geometry-only GLBs")
    args = parser.parse_args()

    import uvicorn

    app = create_app(model_id=args.model_id, enable_texture=not args.no_texture)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
