from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import CIFAR10

from bloomset import Bloomset


def main() -> None:
    data_dir = Path("cifar10_subset")
    cifar = CIFAR10(root="cifar10_cache", train=True, download=True)
    counts = dict.fromkeys(range(3), 0)
    for image, label in cifar:
        if label in counts and counts[label] < 20:
            cls_dir = data_dir / cifar.classes[label]
            cls_dir.mkdir(parents=True, exist_ok=True)
            image.save(cls_dir / f"{counts[label]:04d}.png")
            counts[label] += 1
        if all(count >= 20 for count in counts.values()):
            break

    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    bloomset = Bloomset(
        model="sana-sprint-0.6b", output_dir=Path("out"), device=device
    )
    bloomset.fit(data_dir)

    transform = transforms.Compose(
        [transforms.Resize((64, 64)), transforms.ToTensor()]
    )
    dataset = bloomset.augment(per_class=8, transform=transform)
    loader = DataLoader(dataset, batch_size=8, shuffle=True)
    images, labels = next(iter(loader))
    n_synth = len(dataset.synthetic_subset())
    print(f"{len(dataset)} images ({n_synth} synthetic)")
    print(images.shape, labels.tolist())


if __name__ == "__main__":
    main()
