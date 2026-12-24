import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from bloomset import Bloomset

PER_CLASS = 10
THUMB = 160
LABEL_W = 140


def main() -> None:
    data = Path(sys.argv[1] if len(sys.argv) > 1 else "beans_subset")
    # scripts put examples/ on sys.path, not the repo root
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from experiments.beans.constants import CAPTIONS
    from experiments.beans.data import BeansSubset

    if not data.exists():
        BeansSubset(data).write()
    mps = torch.backends.mps.is_available()
    device = "cuda" if torch.cuda.is_available() else "mps" if mps else "cpu"
    out = Path("out/demo") / datetime.now().strftime("%Y%m%d-%H%M%S")
    bs = Bloomset("sana-0.6b", out, device, captions=CAPTIONS)
    bs.fit(data)
    dataset = bs.augment(per_class=PER_CLASS)

    rows: dict[int, list[Image.Image]] = defaultdict(list)
    for image, label in dataset.synthetic_subset():
        rows[label].append(image.resize((THUMB, THUMB)))
    size = (LABEL_W + PER_CLASS * THUMB, len(rows) * THUMB)
    grid = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(grid)
    for label, images in rows.items():
        draw.text(
            (8, label * THUMB + THUMB // 2), dataset.classes[label], "black"
        )
        for col, image in enumerate(images):
            grid.paste(image, (LABEL_W + col * THUMB, label * THUMB))
    grid.save(out / "grid.png")
    print(out / "grid.png")


if __name__ == "__main__":
    main()
