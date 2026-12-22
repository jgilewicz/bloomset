import inspect
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Protocol

import torch
import torch.nn.functional as F
from diffusers import SanaSprintPipeline
from peft import (
    LoraConfig,
    get_peft_model_state_dict,
    set_peft_model_state_dict,
)
from PIL import Image

_HUB = "Efficient-Large-Model"
VARIANTS: dict[str, str] = {
    "sana-sprint-1.6b": f"{_HUB}/Sana_Sprint_1.6B_1024px_diffusers",
    "sana-sprint-0.6b": f"{_HUB}/Sana_Sprint_0.6B_1024px_diffusers",
}

_DEVICE_AVAILABLE = {
    "cuda": torch.cuda.is_available,
    "mps": torch.backends.mps.is_available,
    "cpu": lambda: True,
}
_LORA_TARGETS = ["to_q", "to_k", "to_v", "to_out.0"]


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


def _pipeline_default(name: str) -> Any:
    params = inspect.signature(SanaSprintPipeline.__call__).parameters
    return params[name].default


class SanaSprintModel:
    def __init__(self, hf_id: str, device: str = "cuda") -> None:
        kind = torch.device(device).type
        if kind not in _DEVICE_AVAILABLE:
            raise ValueError(
                f"unsupported device {device!r}, use one of "
                f"{sorted(_DEVICE_AVAILABLE)}"
            )
        if not _DEVICE_AVAILABLE[kind]():
            raise RuntimeError(
                f"device {device!r} is not available on this machine, "
                "pass device='cpu' (slow) or run on a machine with it"
            )
        self.device = torch.device(device)
        self.pipe = SanaSprintPipeline.from_pretrained(
            hf_id, torch_dtype=torch.bfloat16
        ).to(self.device)
        for module in (
            self.pipe.transformer,
            self.pipe.vae,
            self.pipe.text_encoder,
        ):
            module.requires_grad_(False)

    def add_lora(self, rank: int, alpha: int) -> None:
        transformer = self.pipe.transformer
        transformer.add_adapter(
            LoraConfig(
                r=rank,
                lora_alpha=alpha,
                init_lora_weights="gaussian",
                target_modules=_LORA_TARGETS,
            )
        )
        for param in self.trainable_parameters():
            param.data = param.data.float()
        transformer.enable_gradient_checkpointing()

    def trainable_parameters(self) -> Iterator[torch.nn.Parameter]:
        return (
            p for p in self.pipe.transformer.parameters() if p.requires_grad
        )

    def training_loss(
        self, images: torch.Tensor, prompts: list[str]
    ) -> torch.Tensor:
        pipe = self.pipe
        with torch.no_grad():
            pixels = (images * 2 - 1).to(self.device, pipe.vae.dtype)
            latent = pipe.vae.encode(pixels).latent
            x0 = (latent * pipe.vae.config.scaling_factor).float()
            embeds, mask = pipe.encode_prompt(
                prompts,
                device=self.device,
                complex_human_instruction=_pipeline_default(
                    "complex_human_instruction"
                ),
            )
        noise = torch.randn_like(x0)
        # sigma doubles as the transformer's scm timestep: the pipeline's
        # rescaled input latents / sqrt(s^2 + (1-s)^2) is this interpolation
        sigma = torch.rand(x0.shape[0], device=self.device)
        s = sigma.view(-1, 1, 1, 1)
        noisy = (1 - s) * x0 + s * noise
        guidance = torch.full_like(
            sigma, _pipeline_default("guidance_scale")
        ) * float(pipe.transformer.config.guidance_embeds_scale)
        pred = pipe.transformer(
            noisy.to(pipe.transformer.dtype),
            encoder_hidden_states=embeds,
            encoder_attention_mask=mask,
            guidance=guidance.to(embeds.dtype),
            timestep=sigma,
            return_dict=False,
        )[0]
        return F.mse_loss(pred.float(), noise - x0)

    def save_adapter(self, path: Path) -> None:
        transformer = self.pipe.transformer
        if not getattr(transformer, "peft_config", None):
            raise RuntimeError(
                "no LoRA to save, call add_lora or load_adapter first"
            )
        # load_lora_weights names its adapter default_0, not default
        adapter_name = next(iter(transformer.peft_config))
        SanaSprintPipeline.save_lora_weights(
            path,
            transformer_lora_layers=get_peft_model_state_dict(
                transformer, adapter_name=adapter_name
            ),
            transformer_lora_adapter_metadata=transformer.peft_config[
                adapter_name
            ].to_dict(),
        )

    def load_adapter(self, path: Path) -> None:
        pipe = self.pipe
        pipe.load_lora_weights(path)
        # load_lora_weights copies into bf16 params and rounds the fp32 weights
        for param in self.trainable_parameters():
            param.data = param.data.float()
        transformer = pipe.transformer
        saved = pipe.lora_state_dict(str(path))
        set_peft_model_state_dict(
            transformer,
            {k.removeprefix("transformer."): v for k, v in saved.items()},
            adapter_name=next(iter(transformer.peft_config)),
        )

    def generate(
        self,
        prompts: list[str],
        *,
        seed: int,
        resolution: int,
        num_steps: int,
        guidance_scale: float,
    ) -> list[Image.Image]:
        generator = torch.Generator(self.device).manual_seed(seed)
        return self.pipe(
            prompt=prompts,
            num_inference_steps=num_steps,
            guidance_scale=guidance_scale,
            height=resolution,
            width=resolution,
            use_resolution_binning=False,
            generator=generator,
        ).images


def load_model(name: str, device: str = "cuda") -> IBaseModel:
    if name not in VARIANTS:
        raise ValueError(
            f"unknown model {name!r}, known models: {sorted(VARIANTS)}"
        )
    return SanaSprintModel(VARIANTS[name], device)
