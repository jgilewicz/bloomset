from collections.abc import Iterator
from pathlib import Path
from typing import Protocol

import torch
from PIL import Image


class IBaseModel(Protocol):
    def add_lora(self, rank: int, alpha: int) -> None: ...

    def trainable_parameters(self) -> Iterator[torch.nn.Parameter]: ...

    def encode_images(self, images: torch.Tensor) -> torch.Tensor: ...

    def encode_prompts(
        self, prompts: list[str]
    ) -> tuple[torch.Tensor, torch.Tensor]: ...

    def prepare_encoding(self) -> None: ...

    def prepare_training(self) -> None: ...

    def restore(self) -> None: ...

    def training_loss(
        self, latents: torch.Tensor, embeds: torch.Tensor, mask: torch.Tensor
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
