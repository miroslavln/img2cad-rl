"""Download the Poly Haven (CC0) texture sets used by the scene scripts into the shared asset cache, with checksums.

    python scripts/fetch_polyhaven_textures.py rock_face_03 rusty_metal_02 sand_03 concrete_floor_02
"""

import hashlib
import json
import os
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CACHE = Path(os.environ.get("BLENDER_ASSET_CACHE", Path.home() / ".cache" / "blender_rl_assets")) / "textures"
MAPS = {"Diffuse": "diff", "Rough": "rough", "Displacement": "disp"}


def get(url: str) -> bytes:
    if not url.startswith(("https://api.polyhaven.com/", "https://dl.polyhaven.org/")):
        raise ValueError(f"unexpected host: {url}")
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "scene-texture-fetch/1.0"}), timeout=60).read()


def fetch(name: str, res: str = "2k") -> list[str]:
    files = json.loads(get(f"https://api.polyhaven.com/files/{name}"))
    done = []
    for key, short in MAPS.items():
        entry = files[key][res]["jpg"]
        dest = CACHE / name / f"{short}_{res}.jpg"
        if not (dest.exists() and hashlib.md5(dest.read_bytes()).hexdigest() == entry["md5"]):
            data = get(entry["url"])
            if hashlib.md5(data).hexdigest() != entry["md5"]:
                raise OSError(f"checksum mismatch: {entry['url']}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
        done.append(f"{name}/{dest.name} {dest.stat().st_size / 1e6:.1f} MB")
    return done


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as pool:
        for lines in pool.map(fetch, sys.argv[1:]):
            print(*lines, sep="\n")
    print("saved in", CACHE)
