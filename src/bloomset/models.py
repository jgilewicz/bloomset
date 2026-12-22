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
_ADAPTER = "default"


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
        kind = device.split(":", 1)[0]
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

    def _require_no_adapter(self) -> None:
        if getattr(self.pipe.transformer, "peft_config", None):
            raise RuntimeError(
                "an adapter is already attached, create a new model "
                "instance to start from a different adapter"
            )

    def add_lora(self, rank: int, alpha: int) -> None:
        self._require_no_adapter()
        transformer = self.pipe.transformer
        transformer.add_adapter(
            LoraConfig(
                r=rank,
                lora_alpha=alpha,
                init_lora_weights="gaussian",
                target_modules=_LORA_TARGETS,
            ),
            adapter_name=_ADAPTER,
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
        if len(prompts) != images.shape[0]:
            raise ValueError(
                f"got {images.shape[0]} images but {len(prompts)} prompts, "
                "pass one prompt per image"
            )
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
        if path.is_file():
            raise NotADirectoryError(
                f"{path} is a file, pass a directory to save_adapter"
            )
        SanaSprintPipeline.save_lora_weights(
            path,
            transformer_lora_layers=get_peft_model_state_dict(
                transformer, adapter_name=_ADAPTER
            ),
            transformer_lora_adapter_metadata=transformer.peft_config[
                _ADAPTER
            ].to_dict(),
        )

    def load_adapter(self, path: Path) -> None:
        self._require_no_adapter()
        pipe = self.pipe
        transformer = pipe.transformer
        saved, metadata = pipe.lora_state_dict(
            str(path), return_lora_metadata=True
        )
        pipe.load_lora_into_transformer(
            saved,
            transformer=transformer,
            adapter_name=_ADAPTER,
            metadata=metadata,
            _pipeline=pipe,
        )
        if not getattr(transformer, "peft_config", None):
            raise ValueError(
                f"no transformer LoRA weights in {path}, expected keys "
                "prefixed with 'transformer.' as written by save_adapter"
            )
        # loading copies into bf16 params and rounds the fp32 weights
        for param in self.trainable_parameters():
            param.data = param.data.float()
        set_peft_model_state_dict(
            transformer,
            {k.removeprefix("transformer."): v for k, v in saved.items()},
            adapter_name=_ADAPTER,
        )
        transformer.enable_gradient_checkpointing()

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
            intermediate_timesteps=(
                _pipeline_default("intermediate_timesteps")
                if num_steps == 2
                else None
            ),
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
