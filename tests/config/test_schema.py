import json
from pathlib import Path

import pytest

from bloomset.config import (
    BloomsetConfig,
    DataConfig,
    FinetuneConfig,
    GenerateConfig,
)


def test_defaults_match_spec() -> None:
    cfg = BloomsetConfig()
    assert cfg.model == "sana-0.6b"
    ft = cfg.finetune
    assert (ft.rank, ft.alpha, ft.steps, ft.learning_rate) == (
        16,
        16,
        2400,
        1e-4,
    )
    assert (ft.resolution, ft.batch_size, ft.seed) == (512, 1, 42)
    assert cfg.generate == GenerateConfig(10, 4.5, 512, 4, 42)
    assert cfg.data == DataConfig("a photo of a {class_name}", {})


def test_kwargs_override() -> None:
    cfg = BloomsetConfig(finetune=FinetuneConfig(rank=8, steps=10))
    assert (cfg.finetune.rank, cfg.finetune.steps) == (8, 10)
    assert cfg.finetune.alpha == 16


def test_save_then_load_roundtrip(tmp_path: Path) -> None:
    cfg = BloomsetConfig(
        model="sana-0.6b",
        data=DataConfig("a {class_name}", {"róża": "czerwona róża"}),
        finetune=FinetuneConfig(1, 3, 4, 5e-5, 256, 2, 7),
        generate=GenerateConfig(4, 1.0, 256, 2, 9),
    )
    cfg.save(tmp_path / "config.json")
    assert BloomsetConfig.load(tmp_path / "config.json") == cfg


@pytest.mark.parametrize(
    ("raw", "key"),
    [
        ({"modle": "x"}, "modle"),
        ({"data": {"caption": "x"}}, "caption"),
        ({"finetune": {"lr": 1}}, "lr"),
        ({"data": None}, "DataConfig"),
        ({"generate": {"steps": 1}}, "steps"),
        ({"finetune": ["steps"]}, "FinetuneConfig"),
        (["model"], "BloomsetConfig"),
    ],
)
def test_load_rejects_invalid_content(
    tmp_path: Path, raw: dict[str, object], key: str
) -> None:
    path = tmp_path / "config.json"
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match=key) as exc:
        BloomsetConfig.load(path)
    assert str(path) in str(exc.value)
