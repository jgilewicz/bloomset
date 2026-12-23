import json
from collections.abc import Sized
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.datasets import ImageFolder
from torchvision.transforms.functional import to_pil_image

from bloomset.config import DataConfig
from bloomset.store import IArtifactStore


def prepare_training_set(
    source: Path | Dataset[Any],
    store: IArtifactStore,
    config: DataConfig,
    class_names: list[str] | None = None,
) -> Path:
    train_dir = store.train_dir
    if train_dir.exists() and any(train_dir.iterdir()):
        raise ValueError(
            f"training directory {train_dir} is not empty; "
            "use a new store root or empty the directory"
        )

    dataset: Dataset[Any] = (
        ImageFolder(source) if isinstance(source, Path) else source
    )
    classes = _resolve_classes(dataset, class_names)
    _check_class_names(classes)
    _check_caption_keys(config.captions, classes)
    if not isinstance(dataset, Sized):
        raise TypeError(
            f"dataset of type {type(dataset).__name__} must implement __len__"
        )
    if len(dataset) == 0:
        raise ValueError("dataset is empty; expected at least one image")

    captions = {
        name: config.captions[name]
        if name in config.captions
        else config.caption_template.format(
            class_name=name.replace("_", " ").replace("-", " ")
        )
        for name in classes
    }

    train_dir.mkdir(parents=True, exist_ok=True)
    counts = dict.fromkeys(classes, 0)
    with store.train_metadata_path.open("w", encoding="utf-8") as meta_file:
        for idx in range(len(dataset)):
            image, raw_label = dataset[idx]
            label = int(raw_label)
            if not 0 <= label < len(classes):
                raise ValueError(
                    f"label {label} is out of range for {len(classes)} classes"
                )
            class_name = classes[label]
            file_name = f"{class_name}_{counts[class_name]:04d}.png"
            counts[class_name] += 1
            _to_rgb_pil(image).save(train_dir / file_name, format="PNG")
            row = {
                "file_name": file_name,
                "text": captions[class_name],
                "label": label,
                "class_name": class_name,
            }
            meta_file.write(json.dumps(row, ensure_ascii=False) + "\n")

    return train_dir


def _resolve_classes(
    dataset: Dataset[Any], class_names: list[str] | None
) -> list[str]:
    raw_classes = getattr(dataset, "classes", None)
    if raw_classes is not None:
        return list(raw_classes)
    if class_names is not None:
        return list(class_names)
    raise ValueError(
        "cannot determine class names: dataset has no .classes attribute "
        "and class_names was not provided"
    )


def _check_class_names(classes: list[str]) -> None:
    bad = [c for c in classes if "/" in c or "\\" in c or ".." in c]
    if bad:
        raise ValueError(
            f"class name(s) {bad} contain '/', '\\' or '..' and would "
            "be written outside the training directory, rename the classes"
        )


def _check_caption_keys(captions: dict[str, str], classes: list[str]) -> None:
    unknown = sorted(set(captions) - set(classes))
    if unknown:
        raise ValueError(
            f"unknown caption key(s): {unknown}; known classes: {classes}"
        )


def _to_rgb_pil(image: Any) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, torch.Tensor):
        return to_pil_image(image).convert("RGB")
    raise TypeError(
        f"expected PIL.Image or torch.Tensor, got {type(image).__name__}"
    )
