import json
import time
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


class Trainer:
    def __init__(
        self, model: IBaseModel, store: IArtifactStore, config: FinetuneConfig
    ) -> None:
        self.model = model
        self.store = store
        self.config = config

    def train(self) -> Path:
        config, store = self.config, self.store
        self._check_config()
        rows = self._read_rows()
        adapter_dir = store.adapter_dir
        self._check_adapter_dir()

        torch.manual_seed(config.seed)
        self.model.add_lora(config.rank, config.alpha)
        params = list(self.model.trainable_parameters())
        optimizer = torch.optim.AdamW(params, lr=config.learning_rate)
        device = params[0].device
        on_cuda = device.type == "cuda"
        if on_cuda:
            torch.cuda.reset_peak_memory_stats(device)
        sampler = torch.Generator().manual_seed(config.seed)

        adapter_dir.mkdir(parents=True, exist_ok=True)
        with store.loss_log_path.open("w", encoding="utf-8") as log:
            for step in range(config.steps):
                start = self._now(device)
                images, prompts = self._sample_batch(rows, sampler)
                loss = self.model.training_loss(images, prompts)
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()

                record: dict[str, Any] = {
                    "step": step,
                    "loss": float(loss.item()),
                    "time_s": self._now(device) - start,
                }
                if on_cuda and step == config.steps - 1:
                    peak = torch.cuda.max_memory_allocated(device)
                    record["peak_vram_gb"] = peak / 1e9
                log.write(json.dumps(record) + "\n")
                log.flush()

        self.model.save_adapter(adapter_dir)
        (adapter_dir / FINETUNE_CONFIG_NAME).write_text(
            json.dumps(asdict(config), indent=2) + "\n", encoding="utf-8"
        )
        return adapter_dir

    @staticmethod
    def _now(device: torch.device) -> float:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return time.perf_counter()

    def _check_config(self) -> None:
        for name in ("steps", "batch_size", "resolution"):
            value = getattr(self.config, name)
            if value < 1:
                raise ValueError(
                    f"FinetuneConfig.{name} must be >= 1, got {value}"
                )

    def _check_adapter_dir(self) -> None:
        adapter_dir = self.store.adapter_dir
        if adapter_dir.is_file():
            raise ValueError(
                f"adapter path {adapter_dir} is a file, expected a directory"
            )
        if adapter_dir.exists() and any(adapter_dir.iterdir()):
            raise ValueError(
                f"adapter directory {adapter_dir} is not empty; resuming is "
                "not supported, use a new store root or empty the directory"
            )

    def _read_rows(self) -> list[dict[str, Any]]:
        path = self.store.train_metadata_path
        hint = "run prepare_training_set first"
        if not path.is_file():
            raise ValueError(f"training metadata {path} not found, {hint}")
        lines = path.read_text(encoding="utf-8").splitlines()
        rows = [json.loads(line) for line in lines if line.strip()]
        if not rows:
            raise ValueError(f"training metadata {path} is empty, {hint}")
        return rows

    def _sample_batch(
        self, rows: list[dict[str, Any]], sampler: torch.Generator
    ) -> tuple[torch.Tensor, list[str]]:
        picks = torch.randint(
            len(rows), (self.config.batch_size,), generator=sampler
        ).tolist()
        images = torch.stack(
            [
                self._load_image(self.store.train_dir / rows[i]["file_name"])
                for i in picks
            ]
        )
        return images, [rows[i]["text"] for i in picks]

    def _load_image(self, path: Path) -> torch.Tensor:
        resolution = self.config.resolution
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
