import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torchvision.transforms import v2

from bloomset.config import FinetuneConfig
from bloomset.constants import (
    CACHE_BATCH_SIZE,
    CACHE_GPU_MAX_BYTES,
    FINETUNE_CONFIG_NAME,
    LOSS_SMOOTHING,
    MAX_GRAD_NORM,
    STAGE_ENCODE,
    STAGE_FINETUNE,
)
from bloomset.finetune.cache import TrainingCache
from bloomset.models.base import IBaseModel
from bloomset.progress import Reporter
from bloomset.store import IArtifactStore


class Trainer:
    def __init__(
        self,
        model: IBaseModel,
        store: IArtifactStore,
        config: FinetuneConfig,
        reporter: Reporter | None = None,
    ) -> None:
        self.model = model
        self.store = store
        self.config = config
        self.reporter = reporter or Reporter()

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

        try:
            self.model.prepare_encoding()
            if on_cuda:
                torch.cuda.reset_peak_memory_stats(device)
            with self.reporter.stage(STAGE_ENCODE) as stage:
                cache = self._build_cache(rows)
                stage.detail = (
                    f"{len(rows)} images, {len(cache.embeds)} captions"
                )
            cache_peak = self._peak_gb(device) if on_cuda else None
            self.model.prepare_training()
            if cache.nbytes <= CACHE_GPU_MAX_BYTES:
                cache = cache.to(cache.device)
            if on_cuda:
                torch.cuda.reset_peak_memory_stats(device)
            adapter_dir.mkdir(parents=True, exist_ok=True)
            loop_peak = self._run_loop(
                cache, params, optimizer, device, cache_peak
            )
            if cache_peak is not None and loop_peak is not None:
                self.reporter.peak_vram_gb = max(cache_peak, loop_peak)
        finally:
            self.model.restore()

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
        for name in ("rank", "alpha", "steps", "batch_size", "resolution"):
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

    @staticmethod
    def _peak_gb(device: torch.device) -> float:
        return torch.cuda.max_memory_allocated(device) / 1e9

    def _run_loop(
        self,
        cache: TrainingCache,
        params: list[torch.nn.Parameter],
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        cache_peak: float | None,
    ) -> float | None:
        config = self.config
        loop_peak: float | None = None
        sampler = torch.Generator().manual_seed(config.seed)
        smoothed: float | None = None
        with (
            self.store.loss_log_path.open("w", encoding="utf-8") as log,
            self.reporter.bar(STAGE_FINETUNE, config.steps) as advance,
        ):
            for step in range(config.steps):
                start = self._now(device)
                picks = torch.randint(
                    len(cache.prompt_index),
                    (config.batch_size,),
                    generator=sampler,
                ).tolist()
                loss = self.model.training_loss(*cache.batch(picks))
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    params, MAX_GRAD_NORM
                )
                optimizer.step()
                optimizer.zero_grad()

                record: dict[str, Any] = {
                    "step": step,
                    "loss": float(loss.item()),
                    "grad_norm": float(grad_norm.item()),
                    "time_s": self._now(device) - start,
                }
                if cache_peak is not None and step == config.steps - 1:
                    record["peak_vram_cache_gb"] = cache_peak
                    loop_peak = self._peak_gb(device)
                    record["peak_vram_gb"] = loop_peak
                log.write(json.dumps(record) + "\n")
                log.flush()
                smoothed = (
                    record["loss"]
                    if smoothed is None
                    else LOSS_SMOOTHING * smoothed
                    + (1 - LOSS_SMOOTHING) * record["loss"]
                )
                advance(f"loss {smoothed:.4f}", 1)
        return loop_peak

    def _build_cache(self, rows: list[dict[str, Any]]) -> TrainingCache:
        step = CACHE_BATCH_SIZE
        latents: list[torch.Tensor] = []
        for i in range(0, len(rows), step):
            images = torch.stack(
                [
                    self._load_image(self.store.train_dir / row["file_name"])
                    for row in rows[i : i + step]
                ]
            )
            encoded = self.model.encode_images(images)
            device = encoded.device
            latents.append(encoded.cpu())
        texts = list(dict.fromkeys(row["text"] for row in rows))
        embeds: list[torch.Tensor] = []
        masks: list[torch.Tensor] = []
        for i in range(0, len(texts), step):
            embed, mask = self.model.encode_prompts(texts[i : i + step])
            embeds.append(embed.cpu())
            masks.append(mask.cpu())
        position = {text: i for i, text in enumerate(texts)}
        return TrainingCache(
            torch.cat(latents),
            torch.cat(embeds),
            torch.cat(masks),
            torch.tensor([position[row["text"]] for row in rows]),
            device,
        )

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
