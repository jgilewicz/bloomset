import argparse
import json
import tempfile
from pathlib import Path

from PIL import Image
from torchvision.datasets import CIFAR10

from bloomset import AugmentedDataset, Bloomset
from bloomset.config import FinetuneConfig, GenerateConfig
from bloomset.constants import VARIANTS
from bloomset.store import LocalStore

NUM_CLASSES = 3
IMAGES_PER_CLASS = 20
PER_CLASS_SYNTH = 8
TILE_SIZE = 256


def _prepare_cifar10_subset(dest: Path, cache_dir: Path) -> Path:
    cifar = CIFAR10(root=cache_dir, train=True, download=True)
    counts = {label: 0 for label in range(NUM_CLASSES)}
    for image, label in cifar:
        if label not in counts or counts[label] >= IMAGES_PER_CLASS:
            continue
        cls_dir = dest / cifar.classes[label]
        cls_dir.mkdir(parents=True, exist_ok=True)
        image.save(cls_dir / f"{counts[label]:04d}.png", format="PNG")
        counts[label] += 1
        if all(c >= IMAGES_PER_CLASS for c in counts.values()):
            break
    return dest


def _save_sample_grid(dataset: AugmentedDataset, path: Path) -> None:
    rows: dict[int, list[Image.Image]] = {
        label: [] for label in range(len(dataset.classes))
    }
    for idx in range(len(dataset)):
        if dataset.is_synthetic(idx):
            image, label = dataset[idx]
            rows[label].append(image.resize((TILE_SIZE, TILE_SIZE)))

    cols = max(len(imgs) for imgs in rows.values())
    grid = Image.new("RGB", (cols * TILE_SIZE, len(rows) * TILE_SIZE))
    for row_idx, (_, imgs) in enumerate(sorted(rows.items())):
        for col_idx, img in enumerate(imgs):
            grid.paste(img, (col_idx * TILE_SIZE, row_idx * TILE_SIZE))
    grid.save(path, format="PNG")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Bloomset on CIFAR-10.")
    parser.add_argument("variant", choices=sorted(VARIANTS))
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--steps", type=int, default=FinetuneConfig().steps)
    parser.add_argument(
        "--num-steps", type=int, default=GenerateConfig().num_steps
    )
    args = parser.parse_args()

    output_dir: Path = args.output_dir
    grid_path = output_dir.parent / f"{output_dir.name}_grid.png"

    with tempfile.TemporaryDirectory() as tmp:
        subset_dir = _prepare_cifar10_subset(
            Path(tmp) / "cifar10", output_dir / "cifar10"
        )
        Bloomset(
            model=args.variant,
            output_dir=output_dir,
            steps=args.steps,
            num_steps=args.num_steps,
        ).fit(subset_dir)
        dataset = Bloomset(
            model=args.variant,
            output_dir=output_dir,
            device="cuda",
        ).augment(PER_CLASS_SYNTH)
        expected_synth = NUM_CLASSES * PER_CLASS_SYNTH
        expected_real = NUM_CLASSES * IMAGES_PER_CLASS
        assert len(dataset.synthetic_subset()) == expected_synth
        assert len(dataset) == expected_real + expected_synth

    _save_sample_grid(dataset, grid_path)

    store = LocalStore(output_dir)
    records = [
        json.loads(line)
        for line in store.loss_log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    print(f"grid: {grid_path}")
    print(f"num_steps: {args.num_steps}")
    print(f"loss first: {records[0]['loss']:.6f}")
    print(f"loss last: {records[-1]['loss']:.6f}")
    print(f"peak_vram_gb: {records[-1].get('peak_vram_gb')}")


if __name__ == "__main__":
    main()
