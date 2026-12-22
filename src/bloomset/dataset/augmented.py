import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PIL import Image
from torch.utils.data import Dataset, Subset

from bloomset.constants import METADATA_REQUIRED_FIELDS
from bloomset.store import IArtifactStore


class AugmentedDataset(Dataset[tuple[Any, int]]):
    def __init__(
        self,
        store: IArtifactStore,
        transform: Callable[[Image.Image], Any] | None = None,
        synthetic_transform: Callable[[Image.Image], Any] | None = None,
    ) -> None:
        real_rows = _read_rows(store.train_metadata_path, required=True)
        sample_rows = _read_rows(store.samples_metadata_path, required=False)
        self._items: list[tuple[Path, int, bool]] = [
            (store.train_dir / row["file_name"], int(row["label"]), False)
            for row in real_rows
        ] + [
            (store.samples_dir / row["file_name"], int(row["label"]), True)
            for row in sample_rows
        ]
        self.transform = transform
        self.synthetic_transform = synthetic_transform
        self.classes = _resolve_classes(real_rows + sample_rows)

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, index: int) -> tuple[Any, int]:
        path, label, synthetic = self._items[index]
        with Image.open(path) as img:
            image: Any = img.convert("RGB")
        active_transform = (
            self.synthetic_transform
            if synthetic and self.synthetic_transform is not None
            else self.transform
        )
        if active_transform is not None:
            image = active_transform(image)
        return image, label

    def is_synthetic(self, idx: int) -> bool:
        return self._items[idx][2]

    def synthetic_subset(self) -> Subset[tuple[Any, int]]:
        indices = [
            idx
            for idx, (_, _, synthetic) in enumerate(self._items)
            if synthetic
        ]
        return Subset(self, indices)


def _read_rows(path: Path, *, required: bool) -> list[dict[str, Any]]:
    hint = "run prepare_training_set first"
    if not path.is_file():
        if required:
            raise ValueError(f"training metadata {path} not found, {hint}")
        return []
    rows: list[dict[str, Any]] = []
    lines = path.read_text(encoding="utf-8").splitlines()
    for line_no, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"{path}:{line_no}: invalid JSON ({exc.msg})"
            ) from exc
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{line_no}: expected a JSON object")
        for key in METADATA_REQUIRED_FIELDS:
            if key not in row:
                raise ValueError(f"{path}:{line_no}: missing {key!r}")
        if not isinstance(row["file_name"], str) or not row["file_name"]:
            raise ValueError(
                f"{path}:{line_no}: 'file_name' must be a non-empty string"
            )
        label = row["label"]
        if isinstance(label, bool) or not isinstance(label, int):
            raise ValueError(f"{path}:{line_no}: 'label' must be an int")
        if not isinstance(row["class_name"], str) or not row["class_name"]:
            raise ValueError(
                f"{path}:{line_no}: 'class_name' must be a non-empty string"
            )
        rows.append(row)
    if required and not rows:
        raise ValueError(f"training metadata {path} is empty, {hint}")
    return rows


def _resolve_classes(rows: list[dict[str, Any]]) -> list[str]:
    by_label: dict[int, str] = {}
    for row in rows:
        label = int(row["label"])
        name = str(row["class_name"])
        if label in by_label and by_label[label] != name:
            raise ValueError(
                f"conflicting class names for label {label}: "
                f"{by_label[label]!r} vs {name!r}"
            )
        by_label[label] = name
    labels = sorted(by_label)
    if labels != list(range(len(labels))):
        raise ValueError(f"labels must be dense 0..{len(labels) - 1}: {labels}")
    return [by_label[label] for label in labels]
