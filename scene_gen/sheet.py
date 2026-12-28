"""Contact sheet of a batch, pictures next to their segment maps: python -m scene_gen.sheet BATCH_DIR OUT.jpg [--plain]"""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def main(batch: Path, out: Path, segments: bool, cols: int = 4, w: int = 480) -> None:
    scenes = sorted(p.parent for p in batch.glob("scene_*/labels.json"))
    h, colors = w * 9 // 16, np.random.default_rng(1).integers(40, 255, (256, 3), np.uint8)
    colors[0] = 0
    cell = 2 if segments else 1
    cols = cols // cell
    sheet = Image.new("RGB", (cols * cell * w, -(-len(scenes) // cols) * h))
    draw = ImageDraw.Draw(sheet)
    for i, d in enumerate(scenes):
        x, y = i % cols * cell * w, i // cols * h
        sheet.paste(Image.open(d / "image.png").convert("RGB").resize((w, h), Image.LANCZOS), (x, y))
        if segments:
            seg = np.asarray(Image.open(d / "segments.png").convert("RGB"))[..., 0]
            sheet.paste(Image.fromarray(colors[seg]).resize((w, h), Image.NEAREST), (x + w, y))
        draw.text((x + 6, y + 4), f"{d.name[6:]} {json.loads((d / 'spec.json').read_text()).get('env', '')}", fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
    sheet.save(out, quality=90)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), "--plain" not in sys.argv)
