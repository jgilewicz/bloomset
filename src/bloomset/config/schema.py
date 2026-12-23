import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from bloomset.constants import DEFAULT_MODEL


@dataclass
class FinetuneConfig:
    rank: int = 16
    alpha: int = 16
    steps: int = 2400
    learning_rate: float = 1e-4
    resolution: int = 512
    batch_size: int = 1
    seed: int = 42


@dataclass
class DataConfig:
    caption_template: str = "a photo of a {class_name}"
    captions: dict[str, str] = field(default_factory=dict)


@dataclass
class GenerateConfig:
    num_steps: int = 10
    guidance_scale: float = 4.5
    resolution: int = 512
    batch_size: int = 4
    seed: int = 42


@dataclass
class BloomsetConfig:
    model: str = DEFAULT_MODEL
    data: DataConfig = field(default_factory=DataConfig)
    finetune: FinetuneConfig = field(default_factory=FinetuneConfig)
    generate: GenerateConfig = field(default_factory=GenerateConfig)

    def save(self, path: Path) -> None:
        text = json.dumps(asdict(self), indent=2, ensure_ascii=False)
        path.write_text(text + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "BloomsetConfig":
        raw = json.loads(path.read_text(encoding="utf-8"))
        _reject_unknown(cls, raw, path)
        sections: dict[str, Any] = {
            "data": DataConfig,
            "finetune": FinetuneConfig,
            "generate": GenerateConfig,
        }
        built = {}
        for name, section_cls in sections.items():
            section = raw.get(name, {})
            _reject_unknown(section_cls, section, path)
            built[name] = section_cls(**section)
        return cls(
            **{k: v for k, v in raw.items() if k not in sections}, **built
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
