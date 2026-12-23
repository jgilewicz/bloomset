from pathlib import Path

import pytest
from PIL import Image

CLASSES = ("angular_leaf_spot", "bean_rust", "healthy")


@pytest.fixture
def beans_folder(tmp_path: Path) -> Path:
    root = tmp_path / "beans"
    for cls_idx, cls in enumerate(CLASSES):
        (root / cls).mkdir(parents=True)
        for i in range(10):
            color = (cls_idx * 100, i * 20, 50)
            Image.new("RGB", (32, 32), color).save(root / cls / f"{i}.png")
    return root
