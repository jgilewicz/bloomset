from dataclasses import dataclass
from pathlib import Path

from bloomset.constants import (
    LOSS_LOG_NAME,
    SAMPLES_METADATA_NAME,
    TRAIN_METADATA_NAME,
)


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

    @property
    def train_metadata_path(self) -> Path:
        return self.train_dir / TRAIN_METADATA_NAME

    @property
    def loss_log_path(self) -> Path:
        return self.adapter_dir / LOSS_LOG_NAME

    @property
    def samples_metadata_path(self) -> Path:
        return self.samples_dir / SAMPLES_METADATA_NAME
