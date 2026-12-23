import argparse
import fcntl
import json
import os
import shutil
import time
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
import wandb
from torch.utils.data import Subset
from torchvision.datasets import ImageFolder

from bloomset import AugmentedDataset, Bloomset
from experiments.beans.classifier import (
    Classifier,
    StepCallback,
    Transforms,
)
from experiments.beans.constants import (
    ARMS,
    CAPTIONS,
    FINETUNE_STEPS,
    GENERATE_STEPS,
    LORA_ALPHA,
    LORA_RANK,
    N_FOLDS,
    SEED,
    STEPS,
    SYNTHETIC_PER_CLASS,
    WANDB_PROJECT,
)
from experiments.beans.folds import ClassSubset, Folds


@dataclass
class RunSettings:
    device: str = "cuda"
    steps: int = STEPS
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
        if self._is_done(path):
            return path
        with self._claim(variant, fold):
            if not self._is_done(path):
                self._execute(variant, fold, path)
        return path

    @staticmethod
    def _is_done(path: Path) -> bool:
        if not path.is_file():
            return False
        try:
            return "accuracies" in json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return False

    @contextmanager
    def _claim(self, variant: str, fold: int) -> Generator[None]:
        self.out.mkdir(parents=True, exist_ok=True)
        lock_path = self.out / f"{variant}-fold{fold}.lock"
        # flock is released when the process dies, so no stale locks
        with lock_path.open("w") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(
                    f"{variant} fold {fold} is already running ({lock_path})"
                ) from exc
            yield

    def _execute(self, variant: str, fold: int, path: Path) -> None:
        settings = self.settings
        folder = ImageFolder(self.data)
        train_idx, test_idx = Folds(folder.targets, settings.n_folds).split(
            fold
        )
        work = self.out / "work" / f"{variant}-fold{fold}"
        # a crashed attempt leaves a non-empty train dir that fit() rejects
        shutil.rmtree(work, ignore_errors=True)
        defaults: dict[str, Any] = {
            "captions": dict(CAPTIONS),
            "rank": LORA_RANK,
            "alpha": LORA_ALPHA,
            "num_steps": GENERATE_STEPS,
        }
        if variant in FINETUNE_STEPS:
            defaults["steps"] = FINETUNE_STEPS[variant]
        bloomset = Bloomset(
            model=variant,
            output_dir=work,
            device=settings.device,
            **{**defaults, **settings.overrides},
        )
        timings, vram = self._finetune(bloomset, folder, train_idx)
        started = time.perf_counter()
        synthetic = bloomset.augment(
            settings.per_class, transform=Transforms.base()
        )
        timings["augment"] = time.perf_counter() - started
        if vram is not None:
            vram["generate"] = torch.cuda.max_memory_allocated() / 1e9

        classic = Transforms.classic()
        arm_sets: dict[str, Any] = {
            "original": Subset(
                ImageFolder(self.data, Transforms.base()), train_idx
            ),
            "classic": Subset(ImageFolder(self.data, classic), train_idx),
            "synthetic": synthetic,
            "classic_synthetic": AugmentedDataset(
                bloomset.store, transform=classic, synthetic_transform=classic
            ),
        }
        test_set = Subset(ImageFolder(self.data, Transforms.base()), test_idx)
        classifier = Classifier(settings.device, settings.steps)
        accuracies: dict[str, float] = {}
        wandb_run = wandb.init(
            project=WANDB_PROJECT,
            group=variant,
            name=f"{variant}-fold{fold}",
            config={"variant": variant, "fold": fold, **asdict(settings)},
            reinit="finish_previous",
        )
        wandb_run.define_metric("*", step_metric="step")
        try:
            for arm in ARMS:
                started = time.perf_counter()
                accuracies[arm] = classifier.train(
                    arm_sets[arm], test_set, self._step_logger(wandb_run, arm)
                )
                timings[arm] = time.perf_counter() - started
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
                "peak_vram_gb": vram,
            }
            self._write(path, result)
            wandb_run.summary.update(
                {f"final_acc/{a}": v for a, v in accuracies.items()}
            )
        finally:
            wandb_run.finish()

    def _finetune(
        self, bloomset: Bloomset, folder: ImageFolder, train_idx: list[int]
    ) -> tuple[dict[str, float], dict[str, float] | None]:
        started = time.perf_counter()
        bloomset.fit(ClassSubset(folder, train_idx))
        timings = {"finetune": time.perf_counter() - started}
        if torch.device(self.settings.device).type != "cuda":
            return timings, None
        last_line = bloomset.store.loss_log_path.read_text(
            encoding="utf-8"
        ).splitlines()[-1]
        record = json.loads(last_line)
        vram = {
            "finetune_cache": record["peak_vram_cache_gb"],
            "finetune": record["peak_vram_gb"],
        }
        torch.cuda.reset_peak_memory_stats()
        return timings, vram

    def _write(self, path: Path, result: dict[str, Any]) -> None:
        # .tmp suffix keeps partial files out of the *-fold*.json glob
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)

    @staticmethod
    def _step_logger(wandb_run: wandb.Run, arm: str) -> StepCallback:
        def log(step: int, loss: float, accuracy: float) -> None:
            wandb_run.log(
                {
                    "step": step,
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
