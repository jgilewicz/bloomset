import json
from pathlib import Path
from typing import Any

import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision.transforms import v2

from bloomset.dataset import AugmentedDataset
from bloomset.store import LocalStore


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), "utf-8")


@pytest.fixture
def store(tmp_path: Path) -> LocalStore:
    s = LocalStore(tmp_path / "run")
    s.train_dir.mkdir(parents=True)
    s.samples_dir.mkdir(parents=True)
    Image.new("L", (4, 4), 128).save(s.train_dir / "t1.png")
    Image.new("RGB", (4, 4), (255, 0, 0)).save(s.train_dir / "t0.png")
    train = [
        {
            "file_name": "t1.png",
            "text": "tulip",
            "label": 1,
            "class_name": "tulip",
        },
        {
            "file_name": "t0.png",
            "text": "rose",
            "label": 0,
            "class_name": "rose",
        },
    ]
    _write_jsonl(s.train_metadata_path, train)
    samples = []
    for i, name in enumerate(("rose", "tulip")):
        Image.new("RGB", (4, 4), (0, 255, i)).save(s.samples_dir / f"s{i}.png")
        samples.append(
            {
                "file_name": f"s{i}.png",
                "label": i,
                "class_name": name,
                "text": f"a {name}",
                "seed": 42 + i,
                "batch_index": 0,
                "model": "sana-sprint-0.6b",
                "adapter": "adapter",
                "num_steps": 2,
                "guidance_scale": 4.5,
                "resolution": 4,
                "synthetic": True,
            }
        )
    _write_jsonl(s.samples_metadata_path, samples)
    return s


def _tag_real(img: Image.Image) -> str:
    return f"real:{img.mode}"


def _tag_synth(img: Image.Image) -> str:
    return f"synth:{img.mode}"


def test_items_classes_subset_and_rgb(store: LocalStore) -> None:
    ds = AugmentedDataset(store)
    assert len(ds) == 4
    assert ds.classes == ["rose", "tulip"]
    assert [ds[i][1] for i in range(4)] == [1, 0, 0, 1]
    assert [ds.is_synthetic(i) for i in range(4)] == [False, False, True, True]
    assert all(ds[i][0].mode == "RGB" for i in range(4))
    sub = ds.synthetic_subset()
    assert [sub[i][1] for i in range(len(sub))] == [0, 1]


def test_transforms(store: LocalStore) -> None:
    shared = AugmentedDataset(store, transform=_tag_real)
    assert [shared[i][0] for i in range(4)] == ["real:RGB"] * 4
    split = AugmentedDataset(store, _tag_real, _tag_synth)
    assert [split[i][0] for i in range(4)] == [
        "real:RGB",
        "real:RGB",
        "synth:RGB",
        "synth:RGB",
    ]


def test_absent_samples_file(store: LocalStore) -> None:
    store.samples_metadata_path.unlink()
    ds = AugmentedDataset(store)
    assert len(ds) == 2 and len(ds.synthetic_subset()) == 0
    assert not any(ds.is_synthetic(i) for i in range(len(ds)))


@pytest.mark.parametrize("content", [None, ""])
def test_bad_train_metadata(tmp_path: Path, content: str | None) -> None:
    s = LocalStore(tmp_path)
    if content is not None:
        s.train_dir.mkdir(parents=True)
        s.train_metadata_path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match="prepare_training_set"):
        AugmentedDataset(s)


def test_conflicting_class_names(store: LocalStore) -> None:
    rows = [
        json.loads(line)
        for line in store.samples_metadata_path.read_text().splitlines()
    ]
    rows[0]["class_name"] = "daisy"
    _write_jsonl(store.samples_metadata_path, rows)
    with pytest.raises(ValueError, match="conflicting class names"):
        AugmentedDataset(store)


def test_non_dense_labels(store: LocalStore) -> None:
    rows = [
        json.loads(line)
        for line in store.samples_metadata_path.read_text().splitlines()
    ]
    rows[1]["label"] = 3
    rows[1]["class_name"] = "iris"
    _write_jsonl(store.samples_metadata_path, rows)
    with pytest.raises(ValueError, match="dense"):
        AugmentedDataset(store)


@pytest.mark.parametrize(
    "bad_line",
    [
        "{not json",
        '["a"]',
        '{"file_name": "x.png", "label": 0}',
        '{"file_name": "x.png", "label": true, "class_name": "rose"}',
        '{"file_name": "", "label": 0, "class_name": "rose"}',
        '{"file_name": "x.png", "label": 0, "class_name": ""}',
    ],
)
def test_malformed_metadata_row(store: LocalStore, bad_line: str) -> None:
    path = store.samples_metadata_path
    first = path.read_text(encoding="utf-8").splitlines()[0]
    path.write_text(f"{first}\n{bad_line}\n", encoding="utf-8")
    with pytest.raises(ValueError, match=f"{path.name}:2:"):
        AugmentedDataset(store)


def test_dataloader_workers(store: LocalStore) -> None:
    tf = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])
    loader = DataLoader(
        AugmentedDataset(store, transform=tf), batch_size=2, num_workers=2
    )
    assert [int(y) for _, ys in loader for y in ys] == [1, 0, 0, 1]
