import json
from pathlib import Path

import pytest
import torch
from PIL import Image
from torch.utils.data import Dataset

from bloomset.config import DataConfig
from bloomset.data import prepare_training_set
from bloomset.store import LocalStore


class _MemDS(Dataset[tuple[torch.Tensor, int]]):
    def __init__(
        self,
        items: list[tuple[torch.Tensor, int]],
        classes: list[str] | None = None,
    ) -> None:
        self._items = items
        if classes is not None:
            self.classes = classes

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        return self._items[index]


def _rows(train_dir: Path) -> list[dict[str, object]]:
    text = (train_dir / "metadata.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines()]


def test_folder_prepares_pngs_and_preserves_source(tmp_path: Path) -> None:
    src, before = tmp_path / "src", {}
    for cls in ("cat_a", "dog-b"):
        (src / cls).mkdir(parents=True)
        for i in range(2):
            p = src / cls / f"{i}.png"
            Image.new("L" if i else "RGB", (4, 4), i).save(p)
            before[p] = p.read_bytes()
    cfg = DataConfig(captions={"cat_a": "Exact cat caption."})
    store = LocalStore(tmp_path / "out")
    out = prepare_training_set(src, store, cfg)
    assert out == store.train_dir
    rows = _rows(out)
    assert [
        (r["file_name"], r["label"], r["class_name"], r["text"]) for r in rows
    ] == [
        ("cat_a_0000.png", 0, "cat_a", "Exact cat caption."),
        ("cat_a_0001.png", 0, "cat_a", "Exact cat caption."),
        ("dog-b_0000.png", 1, "dog-b", "a photo of a dog b"),
        ("dog-b_0001.png", 1, "dog-b", "a photo of a dog b"),
    ]
    for r in rows:
        with Image.open(out / str(r["file_name"])) as img:
            assert (img.format, img.mode) == ("PNG", "RGB")
    assert {p: p.read_bytes() for p in before} == before


def test_tensor_dataset_with_classes(tmp_path: Path) -> None:
    items = [
        (torch.rand(3, 4, 4), 0),
        (torch.randint(0, 256, (3, 4, 4), dtype=torch.uint8), 0),
    ]
    out = prepare_training_set(
        _MemDS(items, ["red_rose"]), LocalStore(tmp_path), DataConfig()
    )
    rows = _rows(out)
    assert [r["file_name"] for r in rows] == [
        "red_rose_0000.png",
        "red_rose_0001.png",
    ]
    assert all(r["text"] == "a photo of a red rose" for r in rows)
    for r in rows:
        with Image.open(out / str(r["file_name"])) as img:
            assert img.mode == "RGB"


def test_errors(tmp_path: Path) -> None:
    ds_no_cls = _MemDS([(torch.rand(3, 4, 4), 0)])
    with pytest.raises(ValueError, match=r"classes.*class_names"):
        prepare_training_set(ds_no_cls, LocalStore(tmp_path), DataConfig())

    ds = _MemDS([(torch.rand(3, 4, 4), 0)], ["rose"])
    with pytest.raises(ValueError, match="rose"):
        prepare_training_set(
            ds, LocalStore(tmp_path), DataConfig(captions={"tulip": "t"})
        )

    store = LocalStore(tmp_path / "nonempty")
    store.train_dir.mkdir(parents=True)
    (store.train_dir / "keep.txt").write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        prepare_training_set(ds, store, DataConfig())

    with pytest.raises(ValueError, match="empty"):
        prepare_training_set(
            _MemDS([], ["rose"]), LocalStore(tmp_path), DataConfig()
        )

    for name in ("cat/dog", "a\\b", "../escape"):
        ds_bad_name = _MemDS([(torch.rand(3, 4, 4), 0)], [name])
        store = LocalStore(tmp_path / "bad_name")
        with pytest.raises(ValueError, match="outside the training"):
            prepare_training_set(ds_bad_name, store, DataConfig())
        assert not store.train_dir.exists()

    bad_ds = _MemDS([(torch.rand(3, 4, 4), -1)], ["rose"])
    with pytest.raises(ValueError, match=r"-1.*1"):
        prepare_training_set(bad_ds, LocalStore(tmp_path), DataConfig())
