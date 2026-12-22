from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


class IArtifactStore(Protocol):
    @property
    def root(self) -> Path: ...

    @property
    def config_path(self) -> Path: ...

    @property
    def train_dir(self) -> Path: ...

    @property
    def adapter_dir(self) -> Path: ...

    @property
    def samples_dir(self) -> Path: ...


@dataclass(frozen=True)
class LocalStore:
    root: Path

    @property
    def config_path(self) -> Path:
        return self.root / "config.json"

    @property
    def train_dir(self) -> Path:
        return self.root / "train"

    @property
    def adapter_dir(self) -> Path:
        return self.root / "adapter"

    @property
    def samples_dir(self) -> Path:
        return self.root / "samples"
