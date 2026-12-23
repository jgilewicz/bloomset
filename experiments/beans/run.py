import argparse
import json
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
import wandb
from torch.utils.data import Subset
from torchvision.datasets import ImageFolder

from bloomset import Bloomset
from experiments.beans.classifier import (
    Classifier,
    EpochCallback,
    Transforms,
)
from experiments.beans.constants import (
    ARMS,
    EPOCHS,
    N_FOLDS,
    SEED,
    SYNTHETIC_PER_CLASS,
    WANDB_PROJECT,
)
from experiments.beans.folds import ClassSubset, Folds


@dataclass
class RunSettings:
    device: str = "cuda"
    epochs: int = EPOCHS
    n_folds: int = N_FOLDS
    per_class: int = SYNTHETIC_PER_CLASS
    overrides: dict[str, Any] = field(default_factory=dict)


class BeansRun:
    def __init__(
        self, data: Path, out: Path, settings: RunSettings | None = None
    ) -> None:
        self.data = data
        self.out = out
        self.settings = settings or RunSettings()

    def result_path(self, variant: str, fold: int) -> Path:
        return self.out / f"{variant}-fold{fold}.json"

    def run(self, variant: str, fold: int) -> Path:
        path = self.result_path(variant, fold)
        if path.is_file():
            return path
        settings = self.settings
        timings: dict[str, float] = {}
        is_cuda = torch.device(settings.device).type == "cuda"
        if is_cuda:
            torch.cuda.reset_peak_memory_stats()
        folder = ImageFolder(self.data)
        train_idx, test_idx = Folds(folder.targets, settings.n_folds).split(
            fold
        )
        work = self.out / "work" / f"{variant}-fold{fold}"
        # a crashed attempt leaves a non-empty train dir that fit() rejects
        shutil.rmtree(work, ignore_errors=True)
        bloomset = Bloomset(
            model=variant,
            output_dir=work,
            device=settings.device,
            **settings.overrides,
        )
        started = time.perf_counter()
        bloomset.fit(ClassSubset(folder, train_idx))
        timings["finetune"] = time.perf_counter() - started
        started = time.perf_counter()
        synthetic = bloomset.augment(
            settings.per_class, transform=Transforms.base()
        )
        timings["augment"] = time.perf_counter() - started

        arm_sets: dict[str, Any] = {
            "original": Subset(
                ImageFolder(self.data, Transforms.base()), train_idx
            ),
            "classic": Subset(
                ImageFolder(self.data, Transforms.classic()), train_idx
            ),
            "synthetic": synthetic,
        }
        test_set = Subset(ImageFolder(self.data, Transforms.base()), test_idx)
        classifier = Classifier(settings.device, settings.epochs)
        accuracies: dict[str, float] = {}
        run_name = f"{variant}-fold{fold}"
        wandb_run = wandb.init(
            project=WANDB_PROJECT,
            group=variant,
            name=run_name,
            config={"variant": variant, "fold": fold, **asdict(settings)},
            reinit="finish_previous",
        )
        wandb_run.define_metric("*", step_metric="epoch")
        try:
            for arm in ARMS:
                started = time.perf_counter()
                accuracies[arm] = classifier.train(
                    arm_sets[arm], test_set, self._epoch_logger(arm)
                )
                timings[arm] = time.perf_counter() - started
            wandb_run.log({f"final_acc/{a}": v for a, v in accuracies.items()})
        finally:
            wandb_run.finish()

        result = {
            "variant": variant,
            "fold": fold,
            "accuracies": accuracies,
            "config": {
                "seed": SEED,
                **asdict(settings),
                "bloomset": asdict(bloomset.config),
                "n_train": len(train_idx),
                "n_test": len(test_idx),
            },
            "timings_s": timings,
            "peak_vram_gb": (
                torch.cuda.max_memory_allocated() / 1024**3 if is_cuda else None
            ),
        }
        self.out.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        return path

    @staticmethod
    def _epoch_logger(arm: str) -> EpochCallback:
        def log(epoch: int, loss: float, accuracy: float) -> None:
            wandb.log(
                {
                    "epoch": epoch,
                    f"{arm}/loss": loss,
                    f"{arm}/accuracy": accuracy,
                }
            )

        return log


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    BeansRun(args.data, args.out).run(args.variant, args.fold)


if __name__ == "__main__":
    main()
