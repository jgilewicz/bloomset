from collections.abc import Iterator
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

from bloomset.models import VARIANTS, SanaSprintModel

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
    model.add_lora(rank=16, alpha=16)
    yield model
    del model
    torch.cuda.empty_cache()


def _base_checksum(model: SanaSprintModel) -> float:
    return sum(
        p.double().abs().sum().item()
        for n, p in model.pipe.transformer.named_parameters()
        if "lora_" not in n
    )


def test_trainable_params_under_one_percent(model: SanaSprintModel) -> None:
    trainable = sum(p.numel() for p in model.trainable_parameters())
    total = sum(p.numel() for p in model.pipe.transformer.parameters())
    assert 0 < trainable / total < 0.01


def test_train_step_updates_only_lora(model: SanaSprintModel) -> None:
    before = _base_checksum(model)
    optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=1e-3)
    loss = model.training_loss(torch.rand(2, 3, 512, 512), ["a rose", "a fern"])
    loss.backward()
    optimizer.step()
    assert torch.isfinite(loss)
    assert _base_checksum(model) == before


def test_adapter_roundtrip_in_new_instance(
    model: SanaSprintModel, hf_id: str, tmp_path: Path
) -> None:
    with torch.no_grad():
        for p in model.trainable_parameters():
            p.add_(torch.randn_like(p) * 1e-2)
    fresh = SanaSprintModel(hf_id)
    model.save_adapter(tmp_path / "a")
    fresh.load_adapter(tmp_path / "a")
    fresh.save_adapter(tmp_path / "b")
    saved = load_file(tmp_path / "a" / WEIGHTS)
    loaded = load_file(tmp_path / "b" / WEIGHTS)
    assert saved.keys() == loaded.keys()
    assert all(torch.equal(saved[k], loaded[k]) for k in saved)


def test_generate_one_image(model: SanaSprintModel) -> None:
    (image,) = model.generate(
        ["a rose"], seed=0, resolution=512, num_steps=4, guidance_scale=4.5
    )
    assert image.size == (512, 512)
