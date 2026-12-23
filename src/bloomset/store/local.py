from dataclasses import dataclass
from pathlib import Path

from bloomset.constants import (
    ADAPTER_DIR_NAME,
    CONFIG_NAME,
    LOSS_LOG_NAME,
    SAMPLES_DIR_NAME,
    SAMPLES_METADATA_NAME,
    TRAIN_DIR_NAME,
    TRAIN_METADATA_NAME,
)


@dataclass(frozen=True)
class LocalStore:
    root: Path

    @property
    def config_path(self) -> Path:
        return self.root / CONFIG_NAME

    @property
    def train_dir(self) -> Path:
        return self.root / TRAIN_DIR_NAME

    @property
    def adapter_dir(self) -> Path:
        return self.root / ADAPTER_DIR_NAME

    @property
    def samples_dir(self) -> Path:
        return self.root / SAMPLES_DIR_NAME

    @property
    def train_metadata_path(self) -> Path:
        return self.train_dir / TRAIN_METADATA_NAME

    @property
    def loss_log_path(self) -> Path:
        return self.adapter_dir / LOSS_LOG_NAME

    @property
    def samples_metadata_path(self) -> Path:
        return self.samples_dir / SAMPLES_METADATA_NAME
