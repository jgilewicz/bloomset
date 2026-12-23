from collections.abc import Callable
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import resnet18

from experiments.beans.constants import (
    BATCH_SIZE,
    EPOCHS,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    LEARNING_RATE,
    NUM_CLASSES,
    SEED,
)

EpochCallback = Callable[[int, float, float], None]


class Transforms:
    @staticmethod
    def _finish() -> list[Any]:
        return [
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]

    @classmethod
    def base(cls) -> transforms.Compose:
        resize = transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))
        return transforms.Compose([resize, *cls._finish()])

    @classmethod
    def classic(cls) -> transforms.Compose:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(IMAGE_SIZE),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(15),
                transforms.ColorJitter(0.2, 0.2, 0.2),
                *cls._finish(),
            ]
        )


class Classifier:
    def __init__(
        self, device: str, epochs: int = EPOCHS, seed: int = SEED
    ) -> None:
        self.device = device
        self.epochs = epochs
        self.seed = seed

    def train(
        self,
        train_set: Dataset[tuple[torch.Tensor, int]],
        test_set: Dataset[tuple[torch.Tensor, int]],
        on_epoch: EpochCallback | None = None,
    ) -> float:
        torch.manual_seed(self.seed)
        model = resnet18(weights=None, num_classes=NUM_CLASSES)
        model.to(self.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
        loader = DataLoader(
            train_set,
            batch_size=BATCH_SIZE,
            shuffle=True,
            generator=torch.Generator().manual_seed(self.seed),
        )
        accuracy = 0.0
        for epoch in range(self.epochs):
            loss = self._train_epoch(model, optimizer, loader)
            accuracy = self._evaluate(model, test_set)
            if on_epoch is not None:
                on_epoch(epoch, loss, accuracy)
        return accuracy

    def _train_epoch(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        loader: DataLoader[tuple[torch.Tensor, int]],
    ) -> float:
        model.train()
        total, count = 0.0, 0
        for images, labels in loader:
            images, labels = images.to(self.device), labels.to(self.device)
            loss = nn.functional.cross_entropy(model(images), labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(labels)
            count += len(labels)
        return total / count

    @torch.no_grad()
    def _evaluate(
        self, model: nn.Module, test_set: Dataset[tuple[torch.Tensor, int]]
    ) -> float:
        model.eval()
        correct, count = 0, 0
        for images, labels in DataLoader(test_set, batch_size=BATCH_SIZE):
            predicted = model(images.to(self.device)).argmax(dim=1).cpu()
            correct += int((predicted == labels).sum())
            count += len(labels)
        return correct / count
