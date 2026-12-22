from collections.abc import Iterator
from pathlib import Path
from typing import Protocol

import torch
from PIL import Image


class IBaseModel(Protocol):
    def add_lora(self, rank: int, alpha: int) -> None: ...

    def trainable_parameters(self) -> Iterator[torch.nn.Parameter]: ...

    def training_loss(
        self, images: torch.Tensor, prompts: list[str]
    ) -> torch.Tensor: ...

    def save_adapter(self, path: Path) -> None: ...

    def load_adapter(self, path: Path) -> None: ...

    def generate(
        self,
        prompts: list[str],
        *,
        seed: int,
        resolution: int,
        num_steps: int,
        guidance_scale: float,
    ) -> list[Image.Image]: ...
