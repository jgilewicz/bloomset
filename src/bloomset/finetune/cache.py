from dataclasses import dataclass

import torch


@dataclass
class TrainingCache:
    latents: torch.Tensor
    embeds: torch.Tensor
    masks: torch.Tensor
    prompt_index: torch.Tensor
    device: torch.device

    @property
    def nbytes(self) -> int:
        tensors = (self.latents, self.embeds, self.masks)
        return sum(t.numel() * t.element_size() for t in tensors)

    def to(self, device: torch.device) -> "TrainingCache":
        return TrainingCache(
            self.latents.to(device),
            self.embeds.to(device),
            self.masks.to(device),
            self.prompt_index,
            self.device,
        )

    def batch(
        self, picks: list[int]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        prompts = self.prompt_index[picks]
        return (
            self.latents[picks].to(self.device),
            self.embeds[prompts].to(self.device),
            self.masks[prompts].to(self.device),
        )
