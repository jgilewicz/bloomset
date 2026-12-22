import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torchvision.transforms import v2

from bloomset.config import FinetuneConfig
from bloomset.constants import FINETUNE_CONFIG_NAME
from bloomset.models.base import IBaseModel
from bloomset.store import IArtifactStore


def finetune(
    model: IBaseModel, store: IArtifactStore, config: FinetuneConfig
) -> Path:
    for name in ("steps", "batch_size", "resolution"):
        value = getattr(config, name)
        if value < 1:
            raise ValueError(f"FinetuneConfig.{name} must be >= 1, got {value}")
    rows = _read_rows(store.train_metadata_path)
    adapter_dir = store.adapter_dir
    if adapter_dir.is_file():
        raise ValueError(
            f"adapter path {adapter_dir} is a file, expected a directory"
        )
    if adapter_dir.exists() and any(adapter_dir.iterdir()):
        raise ValueError(
            f"adapter directory {adapter_dir} is not empty; resuming is "
            "not supported, use a new store root or empty the directory"
        )

    torch.manual_seed(config.seed)
    model.add_lora(config.rank, config.alpha)
    params = list(model.trainable_parameters())
    optimizer = torch.optim.AdamW(params, lr=config.learning_rate)
    device = params[0].device
    on_cuda = device.type == "cuda"
    if on_cuda:
        torch.cuda.reset_peak_memory_stats(device)
    sampler = torch.Generator().manual_seed(config.seed)

    adapter_dir.mkdir(parents=True, exist_ok=True)
    with store.loss_log_path.open("w", encoding="utf-8") as log:
        for step in range(config.steps):
            picks = torch.randint(
                len(rows), (config.batch_size,), generator=sampler
            ).tolist()
            images = torch.stack(
                [
                    _load_image(
                        store.train_dir / rows[i]["file_name"],
                        config.resolution,
                    )
                    for i in picks
                ]
            )
            loss = model.training_loss(images, [rows[i]["text"] for i in picks])
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            record: dict[str, Any] = {"step": step, "loss": float(loss.item())}
            if on_cuda and step == config.steps - 1:
                record["peak_vram_gb"] = (
                    torch.cuda.max_memory_allocated(device) / 1e9
                )
            log.write(json.dumps(record) + "\n")
            log.flush()

    model.save_adapter(adapter_dir)
    (adapter_dir / FINETUNE_CONFIG_NAME).write_text(
        json.dumps(asdict(config), indent=2) + "\n", encoding="utf-8"
    )
    return adapter_dir


def _read_rows(path: Path) -> list[dict[str, Any]]:
    hint = "run prepare_training_set first"
    if not path.is_file():
        raise ValueError(f"training metadata {path} not found, {hint}")
    lines = path.read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines if line.strip()]
    if not rows:
        raise ValueError(f"training metadata {path} is empty, {hint}")
    return rows


def _load_image(path: Path, resolution: int) -> torch.Tensor:
    with Image.open(path) as img:
        rgb = img.convert("RGB")
    transform = v2.Compose(
        [
            v2.Resize(resolution),
            v2.CenterCrop(resolution),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
        ]
    )
    return transform(rgb)
