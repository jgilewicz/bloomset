import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any


@dataclass
class FinetuneConfig:
    rank: int = 2
    alpha: int = 2
    steps: int = 300
    learning_rate: float = 1e-4
    resolution: int = 512
    batch_size: int = 1
    seed: int = 42


@dataclass
class DataConfig:
    caption_template: str = "a photo of a {class_name}"
    captions: dict[str, str] = field(default_factory=dict)


@dataclass
class BloomsetConfig:
    model: str = "sana-sprint-1.6b"
    data: DataConfig = field(default_factory=DataConfig)
    finetune: FinetuneConfig = field(default_factory=FinetuneConfig)

    def save(self, path: Path) -> None:
        text = json.dumps(asdict(self), indent=2, ensure_ascii=False)
        path.write_text(text + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "BloomsetConfig":
        raw = json.loads(path.read_text(encoding="utf-8"))
        _reject_unknown(cls, raw, path)
        data, finetune = raw.get("data", {}), raw.get("finetune", {})
        _reject_unknown(DataConfig, data, path)
        _reject_unknown(FinetuneConfig, finetune, path)
        return cls(
            **{k: v for k, v in raw.items() if k not in ("data", "finetune")},
            data=DataConfig(**data),
            finetune=FinetuneConfig(**finetune),
        )


def _reject_unknown(cls: Any, raw: Any, path: Path) -> None:
    if not isinstance(raw, dict):
        raise ValueError(
            f"expected a JSON object for {cls.__name__} in {path}, "
            f"got {type(raw).__name__}"
        )
    known = {f.name for f in fields(cls)}
    for key in raw:
        if key not in known:
            raise ValueError(
                f"unknown key {key!r} in {path} for {cls.__name__}, "
                f"expected one of {sorted(known)}"
            )
