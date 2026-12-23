"""MCP Server exposing headless CadQuery execution + 4-view visual feedback to any VLM/LLM agent."""

from __future__ import annotations

import io
from pathlib import Path
import tempfile

try:
    from mcp.server.mcpserver import Image as MCPImage, MCPServer as _MCPServerClass
except ImportError:
    from mcp.server.fastmcp import FastMCP as _MCPServerClass, Image as MCPImage

from cad_env.executor import execute_cadquery
from cad_env.renderer import render_four_view_sheet

mcp = _MCPServerClass("CadQuery-RL-Environment")
ARTIFACT_DIR = Path(tempfile.gettempdir()) / "cadquery_mcp_artifacts"
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)


@mcp.tool()
def run_cad_script(code: str, part_name: str = "candidate") -> list:
    """Execute Python CadQuery code (assigning final solid to `result`), export a .step file,
    and return geometry diagnostics plus a 4-view rendered sheet (Isometric, Front, Top, Right).
    """
    step_path = ARTIFACT_DIR / f"{part_name}.step"
    res = execute_cadquery(code, export_step_path=step_path)
    if not res.ok or res.mesh is None:
        return [f"BUILD FAILED:\n{res.error}"]

    sheet = render_four_view_sheet(res.mesh, panel_size=256)
    buf = io.BytesIO()
    sheet.save(buf, format="PNG")

    bx, by, bz = res.bbox_extents or (0.0, 0.0, 0.0)
    summary = (
        f"BUILD OK\n"
        f"Bounding Box (X, Y, Z): ({bx:.3f}, {by:.3f}, {bz:.3f})\n"
        f"Volume: {res.volume:.4f} | B-Rep Faces: {res.num_faces} | Edges: {res.num_edges}\n"
        f"Exported STEP: {step_path}"
    )
    return [summary, MCPImage(data=buf.getvalue(), format="png")]


if __name__ == "__main__":
    mcp.run()
