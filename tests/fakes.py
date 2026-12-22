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
        self.moves: list[str] = []

    def add_lora(self, rank: int, alpha: int) -> None:
        self.linear = torch.nn.Linear(3, 1)

    def trainable_parameters(self) -> Iterator[torch.nn.Parameter]:
        assert self.linear is not None, "call add_lora first"
        return iter(self.linear.parameters())

    def encode_images(self, images: torch.Tensor) -> torch.Tensor:
        return images.mean(dim=(2, 3))

    def encode_prompts(
        self, prompts: list[str]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        embeds = torch.tensor([[float(len(p))] for p in prompts])
        return embeds, torch.ones_like(embeds, dtype=torch.long)

    def prepare_encoding(self) -> None:
        self.moves.append("encoding")

    def prepare_training(self) -> None:
        self.moves.append("training")

    def restore(self) -> None:
        self.moves.append("restore")

    def training_loss(
        self, latents: torch.Tensor, embeds: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        assert self.linear is not None, "call add_lora first"
        self.moves.append("step")
        target = 0.5 + 0.01 * embeds * mask
        return (self.linear(latents) - target).pow(2).mean()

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
