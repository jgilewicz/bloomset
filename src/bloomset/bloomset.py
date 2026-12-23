from collections.abc import Callable
from dataclasses import fields
from pathlib import Path
from typing import Any, ClassVar

from PIL import Image
from torch.utils.data import Dataset

from bloomset.config import (
    BloomsetConfig,
    DataConfig,
    FinetuneConfig,
    GenerateConfig,
)
from bloomset.constants import DEFAULT_MODEL, DEFAULT_STEPS
from bloomset.data import prepare_training_set
from bloomset.dataset import AugmentedDataset
from bloomset.finetune import Trainer
from bloomset.generate import SampleGenerator
from bloomset.models import IBaseModel, load_model
from bloomset.store import LocalStore


class Bloomset:
    @staticmethod
    def _build_field_targets() -> dict[str, list[str]]:
        targets: dict[str, list[str]] = {}
        for section, cls in (
            ("data", DataConfig),
            ("finetune", FinetuneConfig),
            ("generate", GenerateConfig),
        ):
            for field in fields(cls):
                targets.setdefault(field.name, []).append(section)
        return targets

    _FIELD_TARGETS: ClassVar[dict[str, list[str]]] = _build_field_targets()

    @classmethod
    def _build_config(
        cls, model: str, overrides: dict[str, Any]
    ) -> BloomsetConfig:
        sections: dict[str, dict[str, Any]] = {
            "data": {},
            "finetune": {},
            "generate": {},
        }
        if model in DEFAULT_STEPS:
            sections["finetune"]["steps"] = DEFAULT_STEPS[model]
        for name, value in overrides.items():
            targets = cls._FIELD_TARGETS.get(name)
            if targets is None:
                valid = sorted(cls._FIELD_TARGETS)
                raise ValueError(
                    f"unknown override {name!r}; valid names: {valid}"
                )
            for section in targets:
                sections[section][name] = value
        return BloomsetConfig(
            model=model,
            data=DataConfig(**sections["data"]),
            finetune=FinetuneConfig(**sections["finetune"]),
            generate=GenerateConfig(**sections["generate"]),
        )

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        output_dir: Path = Path("bloomset_output"),
        device: str = "cuda",
        **overrides: Any,
    ) -> None:
        self.model = model
        self.output_dir = Path(output_dir)
        self.device = device
        self.store = LocalStore(self.output_dir)
        self._overrides = dict(overrides)
        self.config = self._build_config(model, overrides)
        self._model: IBaseModel | None = None

    def fit(self, dataset: Path | Dataset[Any]) -> None:
        prepare_training_set(dataset, self.store, self.config.data)
        model = load_model(self.model, self.device)
        Trainer(model, self.store, self.config.finetune).train()
        self.config.save(self.store.config_path)
        self._model = model

    def augment(
        self,
        per_class: int,
        transform: Callable[[Image.Image], Any] | None = None,
        synthetic_transform: Callable[[Image.Image], Any] | None = None,
    ) -> AugmentedDataset:
        if self._model is None:
            if not self.store.config_path.is_file():
                raise ValueError(
                    f"no fitted run found at {self.store.config_path}; "
                    "call fit() first"
                )
            if not self.store.adapter_dir.is_dir():
                raise ValueError(
                    f"adapter directory {self.store.adapter_dir} not found; "
                    "call fit() first"
                )
            if self._overrides:
                raise ValueError(
                    f"overrides {sorted(self._overrides)} cannot be passed "
                    "when augmenting from a saved run; omit them or call fit()"
                )
            loaded = BloomsetConfig.load(self.store.config_path)
            if self.model != loaded.model:
                raise ValueError(
                    f"model {self.model!r} differs from saved config "
                    f"{loaded.model!r}"
                )
            self.config = loaded
            model = load_model(self.config.model, self.device)
            model.load_adapter(self.store.adapter_dir)
            self._model = model
        SampleGenerator(
            self._model,
            self.store,
            self.config.generate,
            self.config.model,
        ).generate(per_class)
        return AugmentedDataset(
            self.store,
            transform=transform,
            synthetic_transform=synthetic_transform,
        )

    def run(
        self, dataset: Path | Dataset[Any], per_class: int
    ) -> AugmentedDataset:
        self.fit(dataset)
        return self.augment(per_class)
