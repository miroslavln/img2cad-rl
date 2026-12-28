"""Environment samplers. Each module has `sample(seed, attempt) -> spec` and `reject(share, blocked) -> reason or ""`."""

from scene_gen.envs import beach_club, lounge

ENVS = {"lounge": lounge, "beach_club": beach_club}
