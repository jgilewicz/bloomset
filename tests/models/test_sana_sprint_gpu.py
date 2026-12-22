import re
from collections.abc import Iterator
from pathlib import Path

import pytest
import torch
from diffusers import SanaSprintPipeline
from safetensors.torch import load_file

from bloomset.config import FinetuneConfig
from bloomset.constants import VARIANTS
from bloomset.models import SanaSprintModel

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
]

WEIGHTS = "pytorch_lora_weights.safetensors"


@pytest.fixture(scope="module", params=sorted(VARIANTS))
def hf_id(request: pytest.FixtureRequest) -> str:
    return VARIANTS[request.param]


@pytest.fixture(scope="module")
def model(hf_id: str) -> Iterator[SanaSprintModel]:
    model = SanaSprintModel(hf_id)
    defaults = FinetuneConfig()
    model.add_lora(defaults.rank, defaults.alpha)
    yield model
    del model
    torch.cuda.empty_cache()


def _base_checksum(model: SanaSprintModel) -> float:
    return sum(
        p.double().abs().sum().item()
        for n, p in model.pipe.transformer.named_parameters()
        if "lora_" not in n
    )


def test_trainable_params_are_attention_lora_under_one_percent(
    model: SanaSprintModel,
) -> None:
    trainable = sum(p.numel() for p in model.trainable_parameters())
    total = sum(p.numel() for p in model.pipe.transformer.parameters())
    assert 0 < trainable / total < 0.01
    lora_names = [
        n
        for n, p in model.pipe.transformer.named_parameters()
        if p.requires_grad
    ]
    assert all("lora_" in n for n in lora_names)
    assert all(
        re.search(r"\.(to_q|to_k|to_v|to_out\.0)\.", n) for n in lora_names
    )
    frozen = [model.pipe.vae, model.pipe.text_encoder]
    assert not any(p.requires_grad for m in frozen for p in m.parameters())


def test_train_step_updates_only_lora(model: SanaSprintModel) -> None:
    before = _base_checksum(model)
    lora_before = [p.detach().clone() for p in model.trainable_parameters()]
    optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=1e-3)
    latents = model.encode_images(torch.rand(2, 3, 512, 512))
    embeds, mask = model.encode_prompts(["a rose", "a fern"])
    loss = model.training_loss(latents, embeds, mask)
    loss.backward()
    optimizer.step()
    assert torch.isfinite(loss)
    assert _base_checksum(model) == before
    lora_after = list(model.trainable_parameters())
    assert not all(
        torch.equal(a, b) for a, b in zip(lora_before, lora_after, strict=True)
    )


def test_adapter_roundtrip_in_new_instance(
    model: SanaSprintModel, hf_id: str, tmp_path: Path
) -> None:
    params = list(model.trainable_parameters())
    backup = [p.detach().clone() for p in params]
    with torch.no_grad():
        for p in params:
            p.add_(torch.randn_like(p) * 1e-2)
    model.save_adapter(tmp_path / "a")
    with torch.no_grad():
        for p, saved_p in zip(params, backup, strict=True):
            p.copy_(saved_p)
    fresh = SanaSprintModel(hf_id)
    fresh.load_adapter(tmp_path / "a")
    fresh.save_adapter(tmp_path / "b")
    saved = load_file(tmp_path / "a" / WEIGHTS)
    loaded = load_file(tmp_path / "b" / WEIGHTS)
    assert saved.keys() == loaded.keys()
    assert all(torch.equal(saved[k], loaded[k]) for k in saved)
    # the saved file must also load in plain Diffusers
    plain = SanaSprintPipeline.from_pretrained(hf_id, dtype=torch.bfloat16)
    plain.load_lora_weights(tmp_path / "a")
    assert plain.transformer.peft_config


def test_generate_one_image(model: SanaSprintModel) -> None:
    (image,) = model.generate(
        ["a rose"], seed=0, resolution=512, num_steps=4, guidance_scale=4.5
    )
    assert image.size == (512, 512)


def test_generate_after_staging_and_restore(model: SanaSprintModel) -> None:
    pipe = model.pipe
    model.prepare_encoding()
    assert pipe.transformer.device.type == "cpu"
    assert pipe.vae.device.type == "cuda"
    assert pipe.text_encoder.device.type == "cuda"
    model.prepare_training()
    assert pipe.transformer.device.type == "cuda"
    assert pipe.vae.device.type == "cpu"
    assert pipe.text_encoder.device.type == "cpu"
    model.restore()
    (image,) = model.generate(
        ["a rose"], seed=0, resolution=512, num_steps=4, guidance_scale=4.5
    )
    assert image.size == (512, 512)


def test_training_loss_rejects_mismatched_batch_sizes(
    model: SanaSprintModel,
) -> None:
    latents = model.encode_images(torch.rand(2, 3, 512, 512))
    embeds, mask = model.encode_prompts(["a rose"])
    with pytest.raises(ValueError, match="one of each per sample"):
        model.training_loss(latents, embeds, mask)
