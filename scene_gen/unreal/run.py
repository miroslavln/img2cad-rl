"""Spec to Unreal project:  python -m scene_gen.unreal.run SPEC.json PROJECT_DIR NAME [--only export|assets|level|shot]

Exports the scene with Blender, makes an Unreal project, builds the level /Game/NAME/L_NAME in it and takes a picture through its
PhotoCamera (PROJECT_DIR/shot.png). Set BLENDER and UNREAL if the programs are somewhere else.
"""

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BLENDER = os.environ.get("BLENDER", str(Path.home() / "AppData/Local/Programs/Blender-5.3/blender.exe"))
UNREAL = Path(os.environ.get("UNREAL", "D:/Epic Games/UE_5.9")) / "Engine/Binaries/Win64"

ENGINE_INI = """[/Script/EngineSettings.GameMapsSettings]
EditorStartupMap=/Game/{name}/L_{name}
GameDefaultMap=/Game/{name}/L_{name}

[/Script/WindowsTargetPlatform.WindowsTargetSettings]
DefaultGraphicsRHI=DefaultGraphicsRHI_DX12
-D3D12TargetedShaderFormats=PCD3D_SM5
+D3D12TargetedShaderFormats=PCD3D_SM6

[/Script/Engine.RendererSettings]
r.DynamicGlobalIlluminationMethod=1
r.ReflectionMethod=1
r.GenerateMeshDistanceFields=True
r.SkinCache.CompileShaders=True
r.RayTracing=True
r.Lumen.HardwareRayTracing=True
r.Lumen.HardwareRayTracing.LightingMode=1
r.Shadow.Virtual.Enable=1
r.MegaLights.EnableForProject=1
r.AllowStaticLighting=False
r.DefaultFeature.AutoExposure.ExtendDefaultLuminanceRange=True
r.RayTracing.Culling=0
r.Lumen.Reflections.DownsampleFactor=1
r.HighResScreenshotDelay=64
"""


def project(folder, name):
    (folder / "Config").mkdir(parents=True, exist_ok=True)
    (folder / "Content").mkdir(exist_ok=True)
    plugins = [dict(Name=n, Enabled=True) for n in ("PythonScriptPlugin", "EditorScriptingUtilities", "Interchange", "InterchangeEditor")]
    up = folder / f"{name}.uproject"
    if not up.exists():
        up.write_text(json.dumps(dict(FileVersion=3, EngineAssociation="5.9", Category="", Description="Made by scene_gen/unreal", Plugins=plugins), indent=1))
        (folder / "Config" / "DefaultEngine.ini").write_text(ENGINE_INI.format(name=name))
    return up


def call(cmd, log, keep):
    """Run a program with its output in a file; prints the lines that matter."""
    t = time.time()
    with open(log, "w", encoding="utf-8", errors="replace") as f:
        code = subprocess.call([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT)
    lines = [x.rstrip() for x in open(log, encoding="utf-8", errors="replace") if any(k in x for k in keep)]
    print("\n".join(lines[-60:]), f"\n{Path(str(cmd[0])).stem}: exit {code}, {time.time() - t:.0f}s, log {log}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("spec")
    ap.add_argument("project")
    ap.add_argument("name")
    ap.add_argument("--only", choices=("export", "assets", "level", "shot"))
    a = ap.parse_args()
    folder = Path(a.project).resolve()
    files = folder / "Import"
    up = project(folder, a.name)
    if a.only in (None, "export"):
        call([BLENDER, "-b", "--factory-startup", "-P", HERE / "export.py", "--", Path(a.spec).resolve(), files], folder / "export.log", ("DONE", "Error", 'File "'))
    quiet, watch = ["-unattended", "-nosplash", "-nop4", "-stdout"], ("Warning: VEF ", "LogPython: Error", "Failed to compile", "Fatal")
    if a.only in (None, "assets"):
        script = f"{(HERE / 'build_level.py').as_posix()} {files.as_posix()} {a.name} assets"
        call([UNREAL / "UnrealEditor-Cmd.exe", up, "-run=pythonscript", f"-script={script}", "-AllowCommandletRendering", *quiet], folder / "assets.log", watch)
    if a.only in (None, "level"):
        script = f"{(HERE / 'build_level.py').as_posix()} {files.as_posix()} {a.name} level"
        call([UNREAL / "UnrealEditor-Cmd.exe", up, f"-ExecutePythonScript={script}", "-RenderOffscreen", *quiet], folder / "level.log", watch)
    if a.only in (None, "shot"):
        os.environ["SHOT"] = (folder / "shot.png").as_posix()
        os.environ["SHOT_MAP"] = f"/Game/{a.name}/L_{a.name}"
        call([UNREAL / "UnrealEditor.exe", up, f"-ExecCmds=py {(HERE / 'shot.py').as_posix()}", "-RenderOffscreen", *quiet], folder / "shot.log", ("Warning: SHOT ", "LogPython: Error", "Fatal"))


if __name__ == "__main__":
    main()
