import json
from pathlib import Path
from typing import Any

import pytest
import torch
from fakes import FakeModel
from PIL import Image
from torchvision.datasets import ImageFolder

from bloomset.config import FinetuneConfig
from experiments.beans.classifier import Classifier, StepCallback, Transforms
from experiments.beans.constants import ARMS, CAPTIONS
from experiments.beans.folds import Folds
from experiments.beans.run import BeansRun, RunSettings

VARIANT = "sana-0.6b"
SETTINGS = RunSettings(
    device="cpu",
    steps=2,
    per_class=2,
    overrides={"steps": 2, "num_steps": 3, "resolution": 16},
)


@pytest.fixture
def loads(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    monkeypatch.setenv("WANDB_MODE", "disabled")
    calls: list[str] = []

    def _fake_load(
        name: str, device: str = "cuda", reporter: object = None
    ) -> FakeModel:
        calls.append(name)
        return FakeModel()

    monkeypatch.setattr("bloomset.bloomset.load_model", _fake_load)
    return calls


def test_run_writes_json_with_all_arms_and_skips_when_present(
    beans_folder: Path, tmp_path: Path, loads: list[str]
) -> None:
    runner = BeansRun(beans_folder, tmp_path / "results", SETTINGS)

    path = runner.run(VARIANT, fold=1)

    result = json.loads(path.read_text())
    assert set(result["accuracies"]) == set(ARMS)
    assert result["config"]["n_train"] == 24 and result["config"]["n_test"] == 6
    assert result["config"]["steps"] == 2
    assert result["config"]["bloomset"]["data"]["captions"] == CAPTIONS
    assert (
        result["config"]["bloomset"]["finetune"]["rank"]
        == FinetuneConfig().rank
    )
    assert (
        result["config"]["bloomset"]["finetune"]["alpha"]
        == FinetuneConfig().alpha
    )
    assert result["peak_vram_gb"] is None
    runner.run(VARIANT, fold=1)
    assert loads == [VARIANT]


def test_run_reruns_when_result_json_is_truncated(
    beans_folder: Path, tmp_path: Path, loads: list[str]
) -> None:
    out = tmp_path / "results"
    runner = BeansRun(beans_folder, out, SETTINGS)
    out.mkdir()
    runner.result_path(VARIANT, 0).write_text('{"variant": "sana-sp')

    path = runner.run(VARIANT, fold=0)

    assert "accuracies" in json.loads(path.read_text())
    assert loads == [VARIANT]


def test_no_test_image_reaches_finetune_or_any_training_set(
    beans_folder: Path,
    tmp_path: Path,
    loads: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fold = 2
    base = ImageFolder(beans_folder, Transforms.base())
    _, test_idx = Folds(base.targets, SETTINGS.n_folds).split(fold)
    test_pixels = [
        Image.open(base.samples[i][0]).getpixel((0, 0)) for i in test_idx
    ]
    test_tensors = [base[i][0] for i in test_idx]
    seen: list[Any] = []
    original_train = Classifier.train

    def _spy(
        self: Classifier,
        train_set: Any,
        test_set: Any,
        on_step: StepCallback | None = None,
    ) -> float:
        seen.append(train_set)
        return original_train(self, train_set, test_set, on_step)

    monkeypatch.setattr(Classifier, "train", _spy)
    out = tmp_path / "results"

    BeansRun(beans_folder, out, SETTINGS).run(VARIANT, fold)

    finetune_dir = out / "work" / f"{VARIANT}-fold{fold}" / "train"
    finetune_pixels = [
        Image.open(png).convert("RGB").getpixel((0, 0))
        for png in finetune_dir.glob("*.png")
    ]
    assert len(finetune_pixels) == 24
    assert not set(finetune_pixels) & set(test_pixels)
    assert [len(ds) for ds in seen] == [24, 24, 30, 30]
    for train_set in seen:
        for image, _ in train_set:
            assert not any(torch.equal(image, t) for t in test_tensors)
