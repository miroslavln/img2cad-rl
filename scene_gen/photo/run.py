"""Photo to 3D scene: python -m scene_gen.photo.run PHOTO --out outputs/photo_to_scene/NAME [--rounds 4] [--budget 2]

An AI model writes a recipe for the photo, Blender renders it from the same viewpoint, and the model corrects it from what it
sees, round after round. The best round is rendered large and saved as `final/scene.blend`. The photo is sent to Anthropic.

  --estimate        say what a run would cost, and send nothing
  --replay FOLDER   use the answers saved by an earlier run instead of the model
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

from PIL import Image, ImageOps

from scene_gen.photo import model as M
from scene_gen.photo.catalog import guide
from scene_gen.photo.compare import colour_grid, compare, side_by_side
from scene_gen.photo.recipe import Wrong, apply, read_answer, resolve
from scene_gen.run import blender
from scene_gen.spec import dumps

ROOT = Path(__file__).resolve().parents[2]
REPAIRS = 2  # extra tries per round for a recipe that breaks the rules
SLACK = 0.5  # a later round this little below the best still replaces it: the score cannot see such differences
LONG_SIDE = 1280  # photo and renders are compared at this size


def load_photo(path: Path) -> Image.Image:
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    k = min(1.0, LONG_SIDE / max(im.size))
    return im.resize((round(im.width * k), round(im.height * k)), Image.Resampling.LANCZOS)


def render(spec: dict, out: Path, samples: int, timeout: int, save_blend=False) -> str:
    """Build and render; returns what went wrong, or an empty string."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "spec.json").write_text(dumps(spec), encoding="utf-8")
    cmd = [blender(), "-b", "--factory-startup", "-P", str(ROOT / "scene_gen" / "build.py"), "--", str(out / "spec.json"), str(out), "--samples", str(samples)] + ["--save-blend"] * save_blend
    for log in ("blender.log", "blender_retry.log"):  # a full memory can stop a good recipe, so a failure must happen twice to count
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
        except subprocess.TimeoutExpired:
            return f"building took longer than {timeout} s; use fewer or simpler things"
        (out / log).write_text(r.stdout + r.stderr, encoding="utf-8")
        if "DONE built" in r.stdout and (out / "image.png").exists():
            return ""
    lines = [s for s in (r.stdout + r.stderr).splitlines() if "Error" in s and "HIP" not in s]
    return "the scene could not be built: " + (lines[-1] if lines else "Blender gave no reason")


def first_message(photo: Image.Image) -> list:
    return [M.image_block(photo), M.text_block(f"This is the photo, {photo.width} x {photo.height} pixels. Write the first recipe for the whole scene.")]


def feedback(photo: Image.Image, image: Image.Image, labels: dict, result: dict, best: dict | None) -> list:
    seen = "\n".join(f"{e['id']}: x {e['bbox'][0]}..{e['bbox'][2]}, y {e['bbox'][1]}..{e['bbox'][3]}, nearest {e['nearest_m']} m" for e in labels["visible"])
    than = "" if best is None else f" The best round so far scored {best['score']}, colour {best['colour']}, outlines {best['outlines']}."
    return [M.image_block(image), M.text_block(
        f"This is the render of your recipe, at the same size as the photo. Score {result['score']} of 100: colour difference {result['colour']} (0 is identical), outline agreement {result['outlines']} (1 is identical).{than}\n\n"
        f"Where each thing ended up, in render pixels:\n{seen}\n\nNot visible: {', '.join(labels['hidden']) or 'nothing'}\n\n"
        f"Mean sRGB colour, photo vs render, for a grid of 6 x 4 areas from the top left:\n{colour_grid(photo, image)}\n\n"
        "Compare the render with the photo and send the corrections that matter most: first camera and large shapes, then positions and sizes (compare the pixel boxes above with the photo), then light and colours, then missing things. Leave alone what already fits.")]


def estimate(photo: Image.Image, rounds: int) -> str:
    fixed, picture = M.tokens([M.text_block(guide())]) * 2 // 3, M.tokens(first_message(photo)[:1])
    cost_in, cost_out, cached = M.PRICES[M.MODEL]
    out = []
    for name, first, later in (("low", 10000, 4000), ("high", 30000, 15000)):  # tokens written per answer, thinking included
        total, held = 0.0, 0
        for i in range(rounds):
            new, answer = (fixed + picture, first) if i == 0 else (picture + 2500, later)
            total += (held * cached + new * cost_in * 1.25 + answer * cost_out) / 1e6
            held += new + answer
        out.append(f"{name} ${total:.2f}")
    return f"{rounds} rounds with {M.MODEL}: {', '.join(out)}. Estimate only: about {fixed} tokens of instructions and {picture} per picture; how much the model writes is a guess until the first run."


def run(photo_path: Path, out: Path, talk, rounds=4, samples=48, final_width=1920, final_samples=256, timeout=240, log=print) -> dict:
    photo, t0 = load_photo(photo_path), time.time()
    out.mkdir(parents=True, exist_ok=True)
    photo.save(out / "photo.png")
    recipe, best, history, missing, message, why, asked = {}, None, [], [], first_message(photo), "all rounds used", 0

    def record():
        (out / "report.json").write_text(json.dumps(dict(best_round=best and best["round"], stopped=why, missing=missing, spent_dollars=round(talk.spent, 4), seconds=round(time.time() - t0), rounds=history, calls=talk.calls), indent=1), encoding="utf-8")

    for i in range(rounds):
        d, answer = out / f"round_{i}", None
        d.mkdir(exist_ok=True)
        try:
            for k in range(REPAIRS + 1):
                text = talk.ask(message)
                (out / f"answer_{asked:02d}.txt").write_text(text, encoding="utf-8")
                asked += 1
                try:
                    answer = read_answer(text)
                    finished = answer.get("done") is True and best is not None
                    trial = apply(recipe, answer)
                    if finished and trial == recipe:
                        raise M.Stopped("the model found nothing more worth correcting")
                    fault = render(resolve(trial, *photo.size), d, samples, timeout)
                except Wrong as e:
                    fault = "\n".join(e.args[0][:40])
                if not fault:
                    break
                log(f"round {i}: recipe rejected, asking again\n  " + fault.replace("\n", "\n  "))
                message = [M.text_block(f"That recipe was not used, and nothing in it was kept. Faults:\n{fault}\n\nSend the whole corrected answer again.")]
            else:
                raise M.Stopped(f"no valid recipe after {REPAIRS + 1} tries")
        except M.Stopped as e:
            why = str(e)
            break
        recipe = trial
        image = Image.open(d / "image.png").convert("RGB")
        result = compare(photo, image)
        side_by_side(photo, image).save(d / "comparison.jpg", quality=92)
        (d / "recipe.json").write_text(json.dumps(recipe, indent=1), encoding="utf-8")
        missing = answer.get("missing", missing)
        history.append(dict(round=i, **result, things=len(recipe["set"]), notes=str(answer.get("notes", ""))))
        log(f"round {i}: score {result['score']} (colour {result['colour']}, outlines {result['outlines']}), {len(recipe['set'])} things, ${talk.spent:.2f} so far")
        message = feedback(photo, image, json.loads((d / "labels.json").read_text(encoding="utf-8")), result, best)
        top = max(h["score"] for h in history)
        if result["score"] >= top - SLACK:
            best = history[-1]
        record()
        if finished:
            why = "the model found nothing more worth correcting"
            break
        if len(history) > 2 and max(h["score"] for h in history[-2:]) <= max(h["score"] for h in history[:-2]) - SLACK:
            why = "two rounds in a row were worse"
            break
    if best:
        spec = json.loads((out / f"round_{best['round']}" / "spec.json").read_text(encoding="utf-8"))
        k = max(1.0, final_width / photo.width)
        spec["image"] = [round(photo.width * k), round(photo.height * k)]
        fault = render(spec, out / "final", final_samples, timeout * 3, save_blend=True)
        if fault:
            why += f"; final render failed: {fault}"
        else:
            side_by_side(photo, Image.open(out / "final" / "image.png")).save(out / "comparison.jpg", quality=92)
    record()
    log(f"stopped: {why}. Best round: {best and best['round']}. Spent ${talk.spent:.2f} in {time.time() - t0:.0f} s")
    return json.loads((out / "report.json").read_text(encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("photo", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--budget", type=float, default=2.0, help="most dollars to spend on this photo")
    ap.add_argument("--effort", choices=("low", "medium", "high", "xhigh", "max"), default="high")
    ap.add_argument("--samples", type=int, default=48)
    ap.add_argument("--estimate", action="store_true")
    ap.add_argument("--replay", type=Path)
    a = ap.parse_args()
    if a.estimate:
        return print(estimate(load_photo(a.photo), a.rounds))
    if not a.out:
        ap.error("--out is needed")
    if (a.out / "report.json").exists():
        ap.error(f"{a.out} already holds a run; choose another folder")
    run(a.photo, a.out, M.Replay(a.replay) if a.replay else M.Claude(a.budget, a.effort), a.rounds, a.samples)


if __name__ == "__main__":
    main()
