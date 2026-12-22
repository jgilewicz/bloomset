from dataclasses import dataclass
from pathlib import Path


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
