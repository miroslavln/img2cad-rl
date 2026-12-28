"""How closely a render matches the photo: python -m scene_gen.photo.compare PHOTO RENDER..."""

import sys

import numpy as np
from PIL import Image, ImageFilter


def lab(im: Image.Image) -> np.ndarray:
    c = np.asarray(im.convert("RGB"), np.float32) / 255
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92) @ np.array([[0.4124, 0.2126, 0.0193], [0.3576, 0.7152, 0.1192], [0.1805, 0.0722, 0.9505]], np.float32) / np.array([0.9505, 1, 1.089], np.float32)
    f = np.where(c > 0.008856, np.cbrt(c), 7.787 * c + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def edges(im: Image.Image) -> np.ndarray:
    """Strength of outlines, softened so that a shift of a few pixels still counts as a match."""
    im = im.convert("L")
    im = im.resize((320, round(320 * im.height / im.width)), Image.Resampling.BOX)
    gy, gx = np.gradient(np.asarray(im, np.float32))
    e = Image.fromarray(np.clip(np.hypot(gx, gy) * 4, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(4))
    return np.asarray(e, np.float32)


def compare(photo: Image.Image, render: Image.Image) -> dict:
    """`colour`: mean colour difference (0 = same, 10 = clearly different); `outlines`: 0..1 agreement; `score`: 0..100."""
    render = render.convert("RGB").resize(photo.size, Image.Resampling.LANCZOS)
    small = (32, max(1, round(32 * photo.height / photo.width)))
    colour = float(np.linalg.norm(lab(photo.resize(small, Image.Resampling.BOX)) - lab(render.resize(small, Image.Resampling.BOX)), axis=-1).mean())
    a, b = (edges(x).ravel() for x in (photo, render))
    a, b = a - a.mean(), b - b.mean()
    outlines = float(max(0.0, a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6)))
    return dict(score=round(50 * max(0.0, 1 - colour / 40) + 50 * outlines, 1), colour=round(colour, 1), outlines=round(outlines, 3))


def colour_grid(photo: Image.Image, render: Image.Image, cols=6, rows=4) -> str:
    """Mean colours of matching areas, in words the model can use."""
    a, b = (np.asarray(x.convert("RGB").resize((cols, rows), Image.Resampling.BOX)).astype(int) for x in (photo, render))
    return "\n".join(" | ".join(f"{','.join(map(str, a[j, i]))} vs {','.join(map(str, b[j, i]))}" for i in range(cols)) for j in range(rows))


def side_by_side(photo: Image.Image, render: Image.Image) -> Image.Image:
    out = Image.new("RGB", (photo.width * 2, photo.height))
    out.paste(photo.convert("RGB"), (0, 0))
    out.paste(render.convert("RGB").resize(photo.size, Image.Resampling.LANCZOS), (photo.width, 0))
    return out


if __name__ == "__main__":
    ref = Image.open(sys.argv[1]).convert("RGB")
    for path in sys.argv[2:]:
        print(path, compare(ref, Image.open(path)))
