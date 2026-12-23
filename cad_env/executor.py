"""Sandboxed CadQuery execution with a warm persistent worker for <80ms RL rollouts."""

from __future__ import annotations

from dataclasses import dataclass
import multiprocessing as mp
from pathlib import Path
import traceback
from typing import Any, Optional

import numpy as np
import trimesh


@dataclass
class CADBuildResult:
    ok: bool
    mesh: Optional[trimesh.Trimesh] = None
    error: Optional[str] = None
    bbox_extents: Optional[tuple[float, float, float]] = None
    volume: float = 0.0
    num_faces: int = 0
    num_edges: int = 0
    step_path: Optional[str] = None


def _extract_cq_shape(namespace: dict[str, Any]):
    """Find the final CadQuery Workplane or Shape produced by a script."""
    import cadquery as cq

    for name in ("result", "solid", "part", "model", "out", "shape"):
        if name in namespace:
            obj = namespace[name]
            if isinstance(obj, (cq.Workplane, cq.Shape, cq.Assembly)):
                return obj

    candidates = [
        v
        for k, v in namespace.items()
        if not k.startswith("_") and isinstance(v, (cq.Workplane, cq.Shape, cq.Assembly))
    ]
    return candidates[-1] if candidates else None


def _run_one_job(
    code: str,
    step_out: Optional[str],
    tolerance: float,
    angular_tolerance: float,
) -> dict[str, Any]:
    try:
        import cadquery as cq

        ns: dict[str, Any] = {"__builtins__": __builtins__}
        exec(compile(code, "<cad_agent_script>", "exec"), ns, ns)

        target = _extract_cq_shape(ns)
        if target is None:
            return {
                "ok": False,
                "error": (
                    "No CadQuery Workplane/Shape found. Assign your final solid "
                    "to `result` (e.g. `result = cq.Workplane('XY').box(10, 10, 10)`)."
                ),
            }

        if isinstance(target, cq.Assembly):
            shape = target.toCompound()
        elif isinstance(target, cq.Workplane):
            shape = target.val()
            if hasattr(shape, "wrapped") and not isinstance(shape, cq.Shape):
                shape = cq.Shape.cast(shape.wrapped)
        else:
            shape = target

        if not isinstance(shape, cq.Shape):
            return {"ok": False, "error": f"Final object {type(shape).__name__} is not a 3D Shape."}

        verts, tris = shape.tessellate(tolerance, angular_tolerance)
        if not verts or not tris:
            return {"ok": False, "error": "Tessellation produced an empty mesh."}

        v_arr = np.array([[v.x, v.y, v.z] for v in verts], dtype=np.float64)
        f_arr = np.array(tris, dtype=np.int64)

        if step_out:
            cq.exporters.export(shape, step_out)

        return {
            "ok": True,
            "vertices": v_arr,
            "faces": f_arr,
            "brep_volume": float(abs(shape.Volume())),
            "num_faces": len(shape.Faces()),
            "num_edges": len(shape.Edges()),
            "step_path": step_out,
        }
    except Exception as exc:  # noqa: BLE001
        tb_lines = traceback.format_exception_only(type(exc), exc)
        return {"ok": False, "error": "".join(tb_lines).strip()}


def _persistent_worker_loop(req_q: mp.Queue, res_q: mp.Queue) -> None:
    import cadquery  # noqa: F401 - warm OpenCascade once at worker startup

    while True:
        job = req_q.get()
        if job is None:
            break
        code, step_out, tol, ang_tol = job
        res_q.put(_run_one_job(code, step_out, tol, ang_tol))


class _WarmCADWorker:
    """Keeps a spawned OpenCascade worker warm across RL turns; respawns cleanly on timeout."""

    def __init__(self) -> None:
        self._ctx = mp.get_context("spawn")
        self._req_q: Optional[mp.Queue] = None
        self._res_q: Optional[mp.Queue] = None
        self._proc: Optional[mp.Process] = None

    def _ensure_alive(self) -> None:
        if self._proc is not None and self._proc.is_alive():
            return
        self._req_q = self._ctx.Queue()
        self._res_q = self._ctx.Queue()
        self._proc = self._ctx.Process(
            target=_persistent_worker_loop,
            args=(self._req_q, self._res_q),
            daemon=True,
        )
        self._proc.start()

    def _kill(self) -> None:
        if self._proc is not None:
            if self._proc.is_alive():
                self._proc.terminate()
                self._proc.join(1.0)
            self._proc = None

    def execute(
        self,
        code: str,
        step_str: Optional[str],
        tolerance: float,
        angular_tolerance: float,
        timeout_s: float,
    ) -> dict[str, Any]:
        self._ensure_alive()
        assert self._req_q is not None and self._res_q is not None
        self._req_q.put((code, step_str, tolerance, angular_tolerance))
        try:
            return self._res_q.get(timeout=timeout_s)
        except Exception:  # noqa: BLE001
            self._kill()
            return {"ok": False, "error": f"Execution timed out after {timeout_s:.1f}s."}


_DEFAULT_WORKER = _WarmCADWorker()


def execute_cadquery(
    code: str,
    timeout_s: float = 12.0,
    export_step_path: Optional[str | Path] = None,
    tolerance: float = 0.02,
    angular_tolerance: float = 0.1,
) -> CADBuildResult:
    """Execute a CadQuery Python snippet in a warm isolated child process with timeout protection."""
    step_str = str(export_step_path) if export_step_path else None
    payload = _DEFAULT_WORKER.execute(code, step_str, tolerance, angular_tolerance, timeout_s)

    if not payload.get("ok"):
        return CADBuildResult(ok=False, error=payload.get("error", "Unknown CAD build error."))

    mesh = trimesh.Trimesh(
        vertices=payload["vertices"],
        faces=payload["faces"],
        process=True,
    )
    if mesh.vertices.shape[0] == 0 or mesh.faces.shape[0] == 0:
        return CADBuildResult(ok=False, error="Generated mesh has zero geometry.")

    extents = tuple(float(x) for x in mesh.extents)
    vol = float(payload["brep_volume"]) if payload["brep_volume"] > 0 else float(abs(mesh.volume))

    return CADBuildResult(
        ok=True,
        mesh=mesh,
        bbox_extents=extents,
        volume=vol,
        num_faces=int(payload["num_faces"]),
        num_edges=int(payload["num_edges"]),
        step_path=payload.get("step_path"),
    )
