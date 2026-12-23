from collections.abc import Callable
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import resnet18

from experiments.beans.constants import (
    BATCH_SIZE,
    EVAL_EVERY,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    LEARNING_RATE,
    NUM_CLASSES,
    SEED,
    STEPS,
)

StepCallback = Callable[[int, float, float], None]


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
        self, device: str, steps: int = STEPS, seed: int = SEED
    ) -> None:
        self.device = device
        self.steps = steps
        self.seed = seed

    def train(
        self,
        train_set: Dataset[tuple[torch.Tensor, int]],
        test_set: Dataset[tuple[torch.Tensor, int]],
        on_step: StepCallback | None = None,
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
        losses: list[float] = []
        step = 0
        model.train()
        while step < self.steps:
            for images, labels in loader:
                losses.append(
                    self._train_step(model, optimizer, images, labels)
                )
                step += 1
                if step % EVAL_EVERY == 0 or step == self.steps:
                    accuracy = self._evaluate(model, test_set)
                    if on_step is not None:
                        on_step(step, sum(losses) / len(losses), accuracy)
                    losses.clear()
                    model.train()
                if step == self.steps:
                    break
        return accuracy

    def _train_step(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        images: torch.Tensor,
        labels: torch.Tensor,
    ) -> float:
        images, labels = images.to(self.device), labels.to(self.device)
        loss = nn.functional.cross_entropy(model(images), labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        return loss.item()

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
