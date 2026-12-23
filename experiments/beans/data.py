import argparse
import random
from pathlib import Path

from datasets import load_dataset

from experiments.beans.constants import DATASET_ID, SEED, SUBSET_PER_CLASS


class BeansSubset:
    def __init__(
        self,
        out: Path,
        per_class: int = SUBSET_PER_CLASS,
        seed: int = SEED,
    ) -> None:
        self.out = out
        self.per_class = per_class
        self.seed = seed

    def write(self) -> Path:
        if self.out.exists() and any(self.out.iterdir()):
            raise ValueError(
                f"output directory {self.out} is not empty; "
                "use a new directory or empty it"
            )
        dataset = load_dataset(DATASET_ID, split="train")
        names: list[str] = dataset.features["labels"].names
        rng = random.Random(self.seed)
        labels: list[int] = dataset["labels"]
        for label, name in enumerate(names):
            members = [i for i, y in enumerate(labels) if y == label]
            if len(members) < self.per_class:
                raise ValueError(
                    f"class {name!r} has {len(members)} train images, "
                    f"need {self.per_class}"
                )
            (self.out / name).mkdir(parents=True, exist_ok=True)
            for idx in sorted(rng.sample(members, self.per_class)):
                image = dataset[idx]["image"].convert("RGB")
                image.save(self.out / name / f"{idx:04d}.png")
        return self.out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    BeansSubset(parser.parse_args().out).write()


if __name__ == "__main__":
    main()
