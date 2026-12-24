import json
import math
from dataclasses import asdict
from pathlib import Path

import pytest
import torch
from fakes import FakeModel
from PIL import Image

from bloomset.config import DataConfig, FinetuneConfig
from bloomset.constants import FINETUNE_CONFIG_NAME, MAX_GRAD_NORM
from bloomset.data import prepare_training_set
from bloomset.finetune import Trainer
from bloomset.store import LocalStore


@pytest.fixture
def store(tmp_path: Path) -> LocalStore:
    src = tmp_path / "src"
    for cls, color in (("rose", "red"), ("tulip", "yellow")):
        (src / cls).mkdir(parents=True)
        for i in range(2):
            Image.new("RGB", (40, 30), color).save(src / cls / f"{i}.png")
    store = LocalStore(tmp_path / "run")
    prepare_training_set(src, store, DataConfig())
    return store


def _losses(store: LocalStore) -> list[float]:
    lines = store.loss_log_path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line)["loss"] for line in lines]


def test_finetune_writes_loss_log_adapter_and_config(store: LocalStore) -> None:
    config = FinetuneConfig(
        steps=20, batch_size=2, resolution=16, learning_rate=0.05
    )
    model = FakeModel()
    adapter_dir = Trainer(model, store, config).train()

    lines = store.loss_log_path.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["step"] for line in lines] == list(range(20))
    assert "peak_vram_gb" not in json.loads(lines[-1])
    assert all(json.loads(line)["time_s"] >= 0 for line in lines)
    assert all(math.isfinite(json.loads(line)["grad_norm"]) for line in lines)
    assert model.moves == ["encoding", "training"] + ["step"] * 20 + ["restore"]
    saved = json.loads((adapter_dir / FINETUNE_CONFIG_NAME).read_text())
    assert saved == asdict(config)
    fresh = FakeModel()
    fresh.load_adapter(adapter_dir)
    assert model.linear is not None
    assert fresh.loaded == [p.tolist() for p in model.linear.parameters()]
    losses = _losses(store)
    assert losses[-1] < losses[0]


def test_same_seed_gives_same_losses(store: LocalStore, tmp_path: Path) -> None:
    config = FinetuneConfig(steps=5, batch_size=2, resolution=16)
    Trainer(FakeModel(), store, config).train()
    other = LocalStore(tmp_path / "run2")
    other.root.mkdir()
    (other.root / "train").symlink_to(store.train_dir)
    Trainer(FakeModel(), other, config).train()
    assert _losses(other) == _losses(store)


@pytest.mark.parametrize("content", [None, ""])
def test_missing_or_empty_metadata_names_prepare_training_set(
    tmp_path: Path, content: str | None
) -> None:
    store = LocalStore(tmp_path)
    if content is not None:
        store.train_dir.mkdir()
        store.train_metadata_path.write_text(content)
    with pytest.raises(ValueError, match="prepare_training_set"):
        Trainer(FakeModel(), store, FinetuneConfig(steps=1)).train()


def test_non_empty_adapter_dir_is_rejected(store: LocalStore) -> None:
    store.adapter_dir.mkdir()
    (store.adapter_dir / "old.bin").write_bytes(b"x")
    with pytest.raises(ValueError, match="not empty"):
        Trainer(FakeModel(), store, FinetuneConfig(steps=1)).train()


@pytest.mark.parametrize(
    "field", ["rank", "alpha", "steps", "batch_size", "resolution"]
)
def test_invalid_config_is_rejected_before_touching_model(
    store: LocalStore, field: str
) -> None:
    model = FakeModel()
    with pytest.raises(ValueError, match=field):
        Trainer(model, store, FinetuneConfig(**{field: 0})).train()
    assert model.linear is None
    assert not store.adapter_dir.exists()


def test_adapter_path_that_is_a_file_is_rejected(store: LocalStore) -> None:
    store.adapter_dir.write_bytes(b"x")
    with pytest.raises(ValueError, match="is a file"):
        Trainer(FakeModel(), store, FinetuneConfig(steps=1)).train()


def test_cuda_run_logs_cache_and_train_peaks_on_last_line_only(
    store: LocalStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    class CudaParam(torch.nn.Parameter):
        # fakes a CUDA device on a CPU tensor, ty types Tensor.device as a field
        device = property(  # ty: ignore[invalid-assignment]
            lambda self: torch.device("cuda:1")
        )

    class CudaModel(FakeModel):
        def add_lora(self, rank: int, alpha: int) -> None:
            super().add_lora(rank, alpha)
            assert self.linear is not None
            self.linear.weight = CudaParam(self.linear.weight.data)

    calls: list[str] = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(
        torch.cuda,
        "reset_peak_memory_stats",
        lambda device: calls.append(f"reset {device}"),
    )
    monkeypatch.setattr(
        torch.cuda,
        "max_memory_allocated",
        lambda device: calls.append(f"peak {device}") or 2_000_000_000,
    )
    Trainer(CudaModel(), store, FinetuneConfig(steps=3, resolution=16)).train()
    rows = [
        json.loads(line)
        for line in store.loss_log_path.read_text().splitlines()
    ]
    assert [r.get("peak_vram_gb") for r in rows] == [None, None, 2.0]
    assert [r.get("peak_vram_cache_gb") for r in rows] == [None, None, 2.0]
    assert calls == [
        "reset cuda:1",
        "peak cuda:1",
        "reset cuda:1",
        "peak cuda:1",
    ]


def test_images_are_cropped_to_resolution(store: LocalStore) -> None:
    seen: list[torch.Tensor] = []

    class Spy(FakeModel):
        def encode_images(self, images: torch.Tensor) -> torch.Tensor:
            seen.append(images)
            return super().encode_images(images)

    Trainer(Spy(), store, FinetuneConfig(steps=1, resolution=16)).train()
    assert seen[0].shape[1:] == (3, 16, 16)
    assert 0.0 <= seen[0].min() and seen[0].max() <= 1.0


def test_each_sample_is_paired_with_its_own_prompt(store: LocalStore) -> None:
    pairs: set[tuple[float, float]] = set()

    class Spy(FakeModel):
        def training_loss(
            self,
            latents: torch.Tensor,
            embeds: torch.Tensor,
            mask: torch.Tensor,
        ) -> torch.Tensor:
            green, length = latents[:, 1], embeds[:, 0]
            pairs.update(zip(green.tolist(), length.tolist(), strict=True))
            return super().training_loss(latents, embeds, mask)

    config = FinetuneConfig(steps=8, batch_size=2, resolution=16)
    Trainer(Spy(), store, config).train()
    assert pairs == {(0.0, 17.0), (1.0, 18.0)}


@pytest.mark.parametrize(
    ("failing", "moves"),
    [
        ("encode_images", ["encoding", "restore"]),
        ("training_loss", ["encoding", "training", "restore"]),
    ],
)
def test_weights_are_restored_when_a_stage_fails(
    store: LocalStore,
    monkeypatch: pytest.MonkeyPatch,
    failing: str,
    moves: list[str],
) -> None:
    def boom(*args: object, **kwargs: object) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(FakeModel, failing, boom)
    model = FakeModel()
    with pytest.raises(RuntimeError, match="boom"):
        Trainer(model, store, FinetuneConfig(steps=2, resolution=16)).train()
    assert model.moves == moves


def test_gradients_are_clipped_and_pre_clip_norm_logged(
    store: LocalStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    class BigLossModel(FakeModel):
        def training_loss(
            self,
            latents: torch.Tensor,
            embeds: torch.Tensor,
            mask: torch.Tensor,
        ) -> torch.Tensor:
            return super().training_loss(latents, embeds, mask) * 100.0

    seen: list[float] = []
    real_step = torch.optim.AdamW.step

    def spy_step(self: torch.optim.AdamW) -> None:
        grads = [
            p.grad.detach().flatten()
            for group in self.param_groups
            for p in group["params"]
            if p.grad is not None
        ]
        seen.append(float(torch.linalg.vector_norm(torch.cat(grads)).item()))
        real_step(self)

    monkeypatch.setattr(torch.optim.AdamW, "step", spy_step)
    config = FinetuneConfig(steps=2, resolution=16)
    Trainer(BigLossModel(), store, config).train()
    rows = [
        json.loads(line)
        for line in store.loss_log_path.read_text(encoding="utf-8").splitlines()
    ]
    assert all(r["grad_norm"] > MAX_GRAD_NORM for r in rows)
    assert all(norm == pytest.approx(MAX_GRAD_NORM, abs=1e-5) for norm in seen)
