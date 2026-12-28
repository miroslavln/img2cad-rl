"""Random scene specs: plain JSON that describes any environment with the same layers.

- `materials`: name -> kind and settings, used by name everywhere else
- `structure`: ground, buildings and other large fixed parts
- `items`: things placed in the scene, each with a `type`, an `id` and that type's settings
- `atmosphere`: sky, haze, sun and lamps
- `camera`

`sample_spec` is deterministic and needs no Blender; `scene_gen/build.py` turns a spec into a Blender scene. Every part type
works in every environment, so a new environment is mostly a new sampler in `scene_gen/envs`. Units are metres, z is up.
"""

from __future__ import annotations

import json
from typing import Any

from scene_gen.envs import ENVS


def sample_spec(env: str, seed: int, attempt: int = 0) -> dict[str, Any]:
    return ENVS[env].sample(seed, attempt)


def dumps(spec: dict) -> str:
    return json.dumps(spec, indent=1)
