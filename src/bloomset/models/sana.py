import inspect
from collections.abc import Iterator
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from diffusers import SanaPipeline
from huggingface_hub.errors import LocalEntryNotFoundError
from peft import (
    LoraConfig,
    get_peft_model_state_dict,
    set_peft_model_state_dict,
)
from PIL import Image
from torch.nn.attention import SDPBackend, sdpa_kernel

from bloomset.constants import ADAPTER_NAME, LORA_TARGETS
from bloomset.models.utils import resolve_device


class SanaModel:
    def __init__(self, source: str, device: str = "cuda") -> None:
        self.device = resolve_device(device)
        self.pipe = SanaPipeline.from_pretrained(
            source, dtype=torch.bfloat16
        ).to(self.device)
        self.pipe.set_progress_bar_config(disable=True)
        for module in (
            self.pipe.transformer,
            self.pipe.vae,
            self.pipe.text_encoder,
        ):
            module.requires_grad_(False)

    @staticmethod
    def cached_folder(hf_id: str) -> str | None:
        try:
            return str(SanaPipeline.download(hf_id, local_files_only=True))
        except LocalEntryNotFoundError:
            return None

    @staticmethod
    def download(hf_id: str) -> str:
        return str(SanaPipeline.download(hf_id))

    @staticmethod
    def _pipeline_default(name: str) -> Any:
        params = inspect.signature(SanaPipeline.__call__).parameters
        return params[name].default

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
                target_modules=LORA_TARGETS,
            ),
            adapter_name=ADAPTER_NAME,
        )
        for param in self.trainable_parameters():
            param.data = param.data.float()

    def trainable_parameters(self) -> Iterator[torch.nn.Parameter]:
        return (
            p for p in self.pipe.transformer.parameters() if p.requires_grad
        )

    def encode_images(self, images: torch.Tensor) -> torch.Tensor:
        vae = self.pipe.vae
        with torch.no_grad():
            pixels = (images * 2 - 1).to(self.device, vae.dtype)
            latent = vae.encode(pixels).latent
        return (latent * vae.config.scaling_factor).float()

    def encode_prompts(
        self, prompts: list[str]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            embeds, mask, _, _ = self.pipe.encode_prompt(
                prompts,
                do_classifier_free_guidance=False,
                device=self.device,
                complex_human_instruction=self._pipeline_default(
                    "complex_human_instruction"
                ),
            )
        return embeds, mask

    def prepare_encoding(self) -> None:
        self._place(transformer=torch.device("cpu"), encoders=self.device)

    def prepare_training(self) -> None:
        self._place(transformer=self.device, encoders=torch.device("cpu"))
        if self.device.type == "cuda":
            # per-block, as whole-model compile costs more than it saves at
            # 300 steps. compile_repeated_blocks needs _repeated_blocks
            for block in self.pipe.transformer.transformer_blocks:
                block.compile()

    def restore(self) -> None:
        self._place(transformer=self.device, encoders=self.device)
        if self.device.type == "cuda":
            # generation runs eager, and nn.Module has no public way to
            # undo compile()
            for block in self.pipe.transformer.transformer_blocks:
                block._compiled_call_impl = None

    def _place(
        self, *, transformer: torch.device, encoders: torch.device
    ) -> None:
        self.pipe.transformer.to(transformer)
        self.pipe.vae.to(encoders)
        self.pipe.text_encoder.to(encoders)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        elif self.device.type == "mps":
            torch.mps.empty_cache()

    def training_loss(
        self, latents: torch.Tensor, embeds: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        if not latents.shape[0] == embeds.shape[0] == mask.shape[0]:
            raise ValueError(
                f"got {latents.shape[0]} latents, {embeds.shape[0]} embeds "
                f"and {mask.shape[0]} masks, pass one of each per sample"
            )
        pipe = self.pipe
        noise = torch.randn_like(latents)
        # diffusers train_dreambooth_lora_sana.py default: uniform sigma,
        # no loss weighting
        steps = pipe.scheduler.config.num_train_timesteps
        sigma = (
            torch.randint(
                1, steps + 1, (latents.shape[0],), device=latents.device
            )
            / steps
        )
        s = sigma.view(-1, 1, 1, 1)
        noisy = (1 - s) * latents + s * noise
        timestep = sigma * steps * pipe.transformer.config.timestep_scale
        # the fused MPS SDPA backward overflows to inf in the masked
        # cross-attention. autograd records the math ops, so only the
        # forward needs the backend
        backend = (
            sdpa_kernel(SDPBackend.MATH)
            if self.device.type == "mps"
            else nullcontext()
        )
        with backend:
            pred = pipe.transformer(
                noisy.to(pipe.transformer.dtype),
                encoder_hidden_states=embeds,
                encoder_attention_mask=mask,
                timestep=timestep,
                return_dict=False,
            )[0]
        return F.mse_loss(pred.float(), noise - latents)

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
        SanaPipeline.save_lora_weights(
            path,
            transformer_lora_layers=get_peft_model_state_dict(
                transformer, adapter_name=ADAPTER_NAME
            ),
            transformer_lora_adapter_metadata=transformer.peft_config[
                ADAPTER_NAME
            ].to_dict(),
        )

    def load_adapter(self, path: Path) -> None:
        self._require_no_adapter()
        pipe = self.pipe
        transformer = pipe.transformer
        saved, metadata = pipe.lora_state_dict(
            str(path),
            return_lora_metadata=True,
            use_safetensors=True,
            local_files_only=True,
        )
        pipe.load_lora_into_transformer(
            saved,
            transformer=transformer,
            adapter_name=ADAPTER_NAME,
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
            adapter_name=ADAPTER_NAME,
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
