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

    @property
    def train_metadata_path(self) -> Path: ...

    @property
    def loss_log_path(self) -> Path: ...

    @property
    def samples_metadata_path(self) -> Path: ...
