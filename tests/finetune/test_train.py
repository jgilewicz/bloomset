import json
from dataclasses import asdict
from pathlib import Path

import pytest
import torch
from fakes import FakeModel
from PIL import Image

from bloomset.config import DataConfig, FinetuneConfig
from bloomset.constants import FINETUNE_CONFIG_NAME
from bloomset.data import prepare_training_set
from bloomset.finetune import finetune
from bloomset.store import LocalStore


@pytest.fixture
def store(tmp_path: Path) -> LocalStore:
    src = tmp_path / "src"
    for cls, color in (("rose", "red"), ("tulip", "yellow")):
        (src / cls).mkdir(parents=True)
        for i in range(2):
            Image.new("RGB", (40, 30), color).save(src / cls / f"{i}.png")
    store = LocalStore(tmp_path / "run")
    prepare_training_set(src, store, DataConfig())
    return store


def _losses(store: LocalStore) -> list[float]:
    lines = store.loss_log_path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line)["loss"] for line in lines]


def test_finetune_writes_loss_log_adapter_and_config(store: LocalStore) -> None:
    config = FinetuneConfig(
        steps=20, batch_size=2, resolution=16, learning_rate=0.05
    )
    model = FakeModel()
    adapter_dir = finetune(model, store, config)

    lines = store.loss_log_path.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["step"] for line in lines] == list(range(20))
    assert "peak_vram_gb" not in lines[-1]
    saved = json.loads((adapter_dir / FINETUNE_CONFIG_NAME).read_text())
    assert saved == asdict(config)
    fresh = FakeModel()
    fresh.load_adapter(adapter_dir)
    assert model.linear is not None
    assert fresh.loaded == [p.tolist() for p in model.linear.parameters()]
    losses = _losses(store)
    assert losses[-1] < losses[0]


def test_same_seed_gives_same_losses(store: LocalStore, tmp_path: Path) -> None:
    config = FinetuneConfig(steps=5, batch_size=2, resolution=16)
    finetune(FakeModel(), store, config)
    other = LocalStore(tmp_path / "run2")
    other.root.mkdir()
    (other.root / "train").symlink_to(store.train_dir)
    finetune(FakeModel(), other, config)
    assert _losses(other) == _losses(store)


@pytest.mark.parametrize("content", [None, ""])
def test_missing_or_empty_metadata_names_prepare_training_set(
    tmp_path: Path, content: str | None
) -> None:
    store = LocalStore(tmp_path)
    if content is not None:
        store.train_dir.mkdir()
        store.train_metadata_path.write_text(content)
    with pytest.raises(ValueError, match="prepare_training_set"):
        finetune(FakeModel(), store, FinetuneConfig(steps=1))


def test_non_empty_adapter_dir_is_rejected(store: LocalStore) -> None:
    store.adapter_dir.mkdir()
    (store.adapter_dir / "old.bin").write_bytes(b"x")
    with pytest.raises(ValueError, match="not empty"):
        finetune(FakeModel(), store, FinetuneConfig(steps=1))


def test_images_are_cropped_to_resolution(store: LocalStore) -> None:
    seen: list[torch.Tensor] = []

    class Spy(FakeModel):
        def training_loss(
            self, images: torch.Tensor, prompts: list[str]
        ) -> torch.Tensor:
            seen.append(images)
            return super().training_loss(images, prompts)

    finetune(Spy(), store, FinetuneConfig(steps=1, batch_size=2, resolution=16))
    assert seen[0].shape == (2, 3, 16, 16)
    assert 0.0 <= seen[0].min() and seen[0].max() <= 1.0
