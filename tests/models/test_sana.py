import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
from diffusers.models.transformers.sana_transformer import (
    SanaTransformer2DModel,
)

from bloomset.models import SanaModel


def test_invalid_device_string_lists_valid_devices() -> None:
    with pytest.raises(ValueError, match="cpu"):
        SanaModel("unused", device="tpu")


def test_import_does_not_touch_network() -> None:
    code = (
        "import socket\n"
        "def deny(*a, **k): raise AssertionError('network used')\n"
        "socket.socket.connect = deny\n"
        "import bloomset.models\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


_RANDN, _RANDINT = torch.randn, torch.randint


def _rng() -> torch.Generator:
    return torch.Generator().manual_seed(2)


def _tiny_sana(device: str) -> SanaModel:
    torch.manual_seed(0)
    transformer = SanaTransformer2DModel(
        in_channels=4,
        out_channels=4,
        num_attention_heads=2,
        attention_head_dim=4,
        num_layers=1,
        num_cross_attention_heads=2,
        cross_attention_head_dim=4,
        cross_attention_dim=8,
        caption_channels=8,
        sample_size=4,
    ).to(device)
    model = SanaModel.__new__(SanaModel)
    model.device = torch.device(device)
    model.pipe = SimpleNamespace(
        transformer=transformer,
        scheduler=SimpleNamespace(
            config=SimpleNamespace(num_train_timesteps=1000)
        ),
    )
    return model


def _training_grad(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> tuple[torch.Tensor, torch.Tensor]:
    # RNG streams differ per device, so draw noise and sigma on the CPU
    monkeypatch.setattr(
        torch,
        "randn_like",
        lambda x: _RANDN(x.shape, generator=_rng()).to(x.device),
    )
    monkeypatch.setattr(
        torch,
        "randint",
        lambda low, high, size, device: _RANDINT(
            low, high, size, generator=_rng()
        ).to(device),
    )
    model = _tiny_sana(device)
    torch.manual_seed(1)
    latents = torch.randn(2, 4, 4, 4).to(device)
    embeds = torch.randn(2, 5, 8).to(device)
    mask = torch.tensor([[1] * 5, [1, 1, 1, 0, 0]], device=device)
    loss = model.training_loss(latents, embeds, mask)
    loss.backward()
    grad = next(model.pipe.transformer.parameters()).grad
    assert grad is not None
    return loss.detach().cpu(), grad.cpu()


def test_training_loss_gives_finite_loss_and_grads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loss, grad = _training_grad("cpu", monkeypatch)
    assert loss.ndim == 0
    assert torch.isfinite(loss)
    assert torch.isfinite(grad).all()
    assert grad.abs().sum() > 0


@pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="needs Apple MPS"
)
def test_training_grads_on_mps_match_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, cpu_grad = _training_grad("cpu", monkeypatch)
    _, mps_grad = _training_grad("mps", monkeypatch)
    torch.testing.assert_close(mps_grad, cpu_grad, rtol=1e-3, atol=1e-4)
