"""Download Poly Haven (CC0) textures and models into the shared asset cache, with checksums.

    python scripts/fetch_polyhaven_textures.py rock_face_03 rusty_metal_02 sand_03 concrete_floor_02
    python scripts/fetch_polyhaven_textures.py weathered_brown_planks:4k rough_linen pine_bark model/plastic_crate_01

`:4k` picks the resolution (default 2k). Models are saved as glTF with their textures.
"""

import hashlib
import json
import os
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

CACHE = Path(os.environ.get("BLENDER_ASSET_CACHE", Path.home() / ".cache" / "blender_rl_assets"))
MAPS = {"Diffuse": "diff", "Rough": "rough", "Displacement": "disp"}


def get(url: str) -> bytes:
    if not url.startswith(("https://api.polyhaven.com/", "https://dl.polyhaven.org/")):
        raise ValueError(f"unexpected host: {url}")
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "scene-texture-fetch/1.0"}), timeout=60).read()


def save(entry: dict, dest: Path) -> str:
    if not (dest.exists() and hashlib.md5(dest.read_bytes()).hexdigest() == entry["md5"]):
        data = get(entry["url"])
        if hashlib.md5(data).hexdigest() != entry["md5"]:
            raise OSError(f"checksum mismatch: {entry['url']}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    return f"{dest.relative_to(CACHE).as_posix()} {dest.stat().st_size / 1e6:.1f} MB"


def fetch(item: str) -> list[str]:
    item, _, res = item.partition(":")
    res, model, name = res or "2k", item.startswith("model/"), item.removeprefix("model/")
    files = json.loads(get(f"https://api.polyhaven.com/files/{name}"))
    if not model:
        if "Diffuse" not in files:  # materials that come in several colours
            files["Diffuse"] = files["col1"]
        return [save(files[key][res]["jpg"], CACHE / "textures" / name / f"{short}_{res}.jpg") for key, short in MAPS.items()]
    main, folder = files["gltf"][res]["gltf"], CACHE / "models" / name
    done = [save(main, folder / f"{name}.gltf")]
    for rel, entry in main.get("include", {}).items():
        if PurePosixPath(rel).is_absolute() or ".." in PurePosixPath(rel).parts or ":" in rel or "\\" in rel:
            raise ValueError(f"unsafe path in {name}: {rel}")
        done.append(save(entry, folder / rel))
    return done


if __name__ == "__main__":
    with ThreadPoolExecutor(8) as pool:
        for lines in pool.map(fetch, sys.argv[1:]):
            print(*lines, sep="\n")
    print("saved in", CACHE)
