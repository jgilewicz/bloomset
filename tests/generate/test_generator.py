import json
from pathlib import Path
from typing import Any

import pytest
from fakes import FakeModel
from PIL import Image

from bloomset.config import DataConfig, GenerateConfig
from bloomset.data import prepare_training_set
from bloomset.generate import SampleGenerator
from bloomset.store import LocalStore


@pytest.fixture
def store(tmp_path: Path) -> LocalStore:
    src = tmp_path / "src"
    for cls, color in (("rose", "red"), ("tulip", "yellow")):
        (src / cls).mkdir(parents=True)
        Image.new("RGB", (40, 30), color).save(src / cls / "0.png")
    store = LocalStore(tmp_path / "run")
    prepare_training_set(src, store, DataConfig())
    return store


def _rows(store: LocalStore) -> list[dict[str, Any]]:
    lines = store.samples_metadata_path.read_text().splitlines()
    return [json.loads(line) for line in lines]


def test_generates_per_class_images_with_metadata(store: LocalStore) -> None:
    config = GenerateConfig(batch_size=2, resolution=16, seed=10)
    out = SampleGenerator(FakeModel(), store, config, "sana-test").generate(3)

    assert out == store.samples_dir
    rows = _rows(store)
    assert [r["file_name"] for r in rows] == [
        f"{c}_{i:04d}.png" for c in ("rose", "tulip") for i in range(3)
    ]
    assert [r["seed"] for r in rows] == [10, 10, 11, 12, 12, 13]
    assert [r["batch_index"] for r in rows] == [0, 0, 1, 2, 2, 3]
    assert [r["label"] for r in rows] == [0, 0, 0, 1, 1, 1]
    assert rows[0] == {
        "file_name": "rose_0000.png",
        "label": 0,
        "class_name": "rose",
        "text": "a photo of a rose",
        "seed": 10,
        "batch_index": 0,
        "model": "sana-test",
        "adapter": store.adapter_dir.name,
        "num_steps": 20,
        "guidance_scale": 4.5,
        "resolution": 16,
        "synthetic": True,
    }
    assert all((store.samples_dir / r["file_name"]).is_file() for r in rows)


def test_same_seed_gives_same_images(store: LocalStore, tmp_path: Path) -> None:
    config = GenerateConfig(batch_size=2, resolution=8)
    SampleGenerator(FakeModel(), store, config, "m").generate(3)
    other = LocalStore(tmp_path / "run2")
    other.root.mkdir()
    (other.root / "train").symlink_to(store.train_dir)
    SampleGenerator(FakeModel(), other, config, "m").generate(3)
    for path in store.samples_dir.glob("*.png"):
        assert path.read_bytes() == (other.samples_dir / path.name).read_bytes()


@pytest.mark.parametrize("content", [None, ""])
def test_missing_or_empty_metadata_names_prepare_training_set(
    tmp_path: Path, content: str | None
) -> None:
    store = LocalStore(tmp_path)
    if content is not None:
        store.train_dir.mkdir()
        store.train_metadata_path.write_text(content)
    with pytest.raises(ValueError, match="prepare_training_set"):
        SampleGenerator(FakeModel(), store, GenerateConfig(), "m").generate(1)


def test_non_empty_samples_dir_is_rejected(store: LocalStore) -> None:
    store.samples_dir.mkdir()
    (store.samples_dir / "old.png").write_bytes(b"x")
    with pytest.raises(ValueError, match="not empty"):
        SampleGenerator(FakeModel(), store, GenerateConfig(), "m").generate(1)


def test_samples_path_that_is_a_file_is_rejected(store: LocalStore) -> None:
    store.samples_dir.write_bytes(b"x")
    with pytest.raises(ValueError, match="is a file"):
        SampleGenerator(FakeModel(), store, GenerateConfig(), "m").generate(1)


def test_wrong_image_count_from_model_is_rejected(store: LocalStore) -> None:
    class ShortModel(FakeModel):
        def generate(
            self, prompts: list[str], **kwargs: Any
        ) -> list[Image.Image]:
            return super().generate(prompts[:-1], **kwargs)

    with pytest.raises(ValueError, match="returned 1 images for 2 prompts"):
        SampleGenerator(
            ShortModel(), store, GenerateConfig(batch_size=2, resolution=8), "m"
        ).generate(2)


@pytest.mark.parametrize(
    ("per_class", "batch_size", "match"),
    [(0, 8, "per_class"), (1, 0, "batch_size")],
)
def test_invalid_counts_are_rejected_before_generating(
    store: LocalStore, per_class: int, batch_size: int, match: str
) -> None:
    config = GenerateConfig(batch_size=batch_size)
    with pytest.raises(ValueError, match=match):
        SampleGenerator(FakeModel(), store, config, "m").generate(per_class)
    assert not store.samples_dir.exists()
