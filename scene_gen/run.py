"""Generate a batch of random scenes: python -m scene_gen.run --env beach_club --out outputs/scene_gen/batch --seeds 0-19 [--jobs 3]

Each scene folder gets `spec.json`, `image.png`, `segments.png` and `labels.json`. Finished scenes are skipped, and a view that
the builder rejects is resampled with the next attempt number.
"""

import argparse
import os
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scene_gen.envs import ENVS
from scene_gen.spec import dumps, sample_spec

ROOT = Path(__file__).resolve().parent.parent


def blender() -> str:
    for p in (os.environ.get("BLENDER_BIN"), shutil.which("blender"), *sorted((Path.home() / "AppData/Local/Programs").glob("Blender*/blender.exe"), reverse=True)):
        if p and Path(p).exists():
            return str(p)
    raise SystemExit("Blender not found: set BLENDER_BIN")


def make(env: str, seed: int, out: Path, samples: int, attempts: int = 8, save_blend: bool = False) -> str:
    d = out / f"scene_{seed:05d}"
    if (d / "labels.json").exists():
        return f"{seed}: already done"
    d.mkdir(parents=True, exist_ok=True)
    t, why = time.time(), []
    for k in range(attempts):
        (d / "spec.json").write_text(dumps(sample_spec(env, seed, k)), encoding="utf-8")
        cmd = [blender(), "-b", "--factory-startup", "-P", str(ROOT / "scene_gen/build.py"), "--", str(d / "spec.json"), str(d), "--samples", str(samples)]
        r = subprocess.run(cmd + ["--save-blend"] * save_blend, capture_output=True, text=True, encoding="utf-8", errors="replace")
        lines = r.stdout.splitlines()
        if any(x.startswith("DONE") for x in lines):
            return f"{seed}: {next(x for x in lines if x.startswith('DONE'))} ({time.time() - t:.0f}s){' after rejecting: ' + '; '.join(why) if why else ''}"
        rejected = [x[7:] for x in lines if x.startswith("REJECT")]
        if not rejected:
            return f"{seed}: FAILED\n" + "\n".join((r.stdout + r.stderr).splitlines()[-15:])
        why += rejected
    return f"{seed}: gave up: {'; '.join(why)}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", choices=list(ENVS), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", default="0-19")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--samples", type=int, default=48)
    ap.add_argument("--save-blend", action="store_true")
    a = ap.parse_args()
    lo, _, hi = a.seeds.partition("-")
    t0 = time.time()
    with ThreadPoolExecutor(a.jobs) as pool:
        for line in pool.map(lambda s: make(a.env, s, a.out, a.samples, save_blend=a.save_blend), range(int(lo), int(hi or lo) + 1)):
            print(line, flush=True)
    print(f"finished in {time.time() - t0:.0f}s")
