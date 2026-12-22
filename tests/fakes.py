import json
from collections.abc import Iterator
from pathlib import Path

import torch
from PIL import Image

_WEIGHTS = "fake_adapter.json"


class FakeModel:
    def __init__(self) -> None:
        self.linear: torch.nn.Linear | None = None
        self.loaded: list[list[float]] | None = None

    def add_lora(self, rank: int, alpha: int) -> None:
        self.linear = torch.nn.Linear(3, 1)

    def trainable_parameters(self) -> Iterator[torch.nn.Parameter]:
        assert self.linear is not None, "call add_lora first"
        return iter(self.linear.parameters())

    def training_loss(
        self, images: torch.Tensor, prompts: list[str]
    ) -> torch.Tensor:
        assert self.linear is not None, "call add_lora first"
        target = torch.full((images.shape[0], 1), 0.5)
        return (self.linear(images.mean(dim=(2, 3))) - target).pow(2).mean()

    def save_adapter(self, path: Path) -> None:
        assert self.linear is not None, "call add_lora first"
        path.mkdir(parents=True, exist_ok=True)
        weights = [p.tolist() for p in self.linear.parameters()]
        (path / _WEIGHTS).write_text(json.dumps(weights), encoding="utf-8")

    def load_adapter(self, path: Path) -> None:
        text = (path / _WEIGHTS).read_text(encoding="utf-8")
        self.loaded = json.loads(text)

    def generate(
        self,
        prompts: list[str],
        *,
        seed: int,
        resolution: int,
        num_steps: int,
        guidance_scale: float,
    ) -> list[Image.Image]:
        return [
            Image.new(
                "RGB",
                (resolution, resolution),
                ((seed + i * 37) % 256, (seed * 3) % 256, (i * 91) % 256),
            )
            for i in range(len(prompts))
        ]
