import random
from collections.abc import Sequence
from typing import Any

from torch.utils.data import Subset
from torchvision.datasets import ImageFolder

from experiments.beans.constants import N_FOLDS, SEED


class Folds:
    def __init__(
        self,
        labels: Sequence[int],
        n_folds: int = N_FOLDS,
        seed: int = SEED,
    ) -> None:
        self.n_folds = n_folds
        self._fold_of: list[int] = [0] * len(labels)
        rng = random.Random(seed)
        for label in sorted(set(labels)):
            members = [i for i, y in enumerate(labels) if y == label]
            rng.shuffle(members)
            for position, idx in enumerate(members):
                self._fold_of[idx] = position % n_folds

    def split(self, fold: int) -> tuple[list[int], list[int]]:
        if not 0 <= fold < self.n_folds:
            raise ValueError(f"fold {fold} out of range 0..{self.n_folds - 1}")
        train = [i for i, f in enumerate(self._fold_of) if f != fold]
        test = [i for i, f in enumerate(self._fold_of) if f == fold]
        return train, test


class ClassSubset(Subset[Any]):
    def __init__(self, dataset: ImageFolder, indices: list[int]) -> None:
        super().__init__(dataset, indices)
        self.classes = dataset.classes
