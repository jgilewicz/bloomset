import json
from pathlib import Path
from typing import Any

from bloomset.config import GenerateConfig
from bloomset.constants import STAGE_GENERATE
from bloomset.models.base import IBaseModel
from bloomset.progress import Reporter
from bloomset.store import IArtifactStore


class SampleGenerator:
    def __init__(
        self,
        model: IBaseModel,
        store: IArtifactStore,
        config: GenerateConfig,
        model_name: str,
        reporter: Reporter | None = None,
    ) -> None:
        self.model = model
        self.store = store
        self.config = config
        self.model_name = model_name
        self.reporter = reporter or Reporter()

    def generate(self, per_class: int) -> Path:
        config, store = self.config, self.store
        if per_class < 1:
            raise ValueError(f"per_class must be >= 1, got {per_class}")
        if config.batch_size < 1:
            raise ValueError(
                "GenerateConfig.batch_size must be >= 1, "
                f"got {config.batch_size}"
            )
        classes = self._read_classes()
        samples_dir = store.samples_dir
        self._check_samples_dir()

        samples_dir.mkdir(parents=True, exist_ok=True)
        batch_index = 0
        with (
            store.samples_metadata_path.open("w", encoding="utf-8") as meta,
            self.reporter.bar(
                STAGE_GENERATE, per_class * len(classes), "images"
            ) as advance,
        ):
            for label, (class_name, text) in sorted(classes.items()):
                for start in range(0, per_class, config.batch_size):
                    count = min(config.batch_size, per_class - start)
                    rows = self._generate_batch(
                        label, (class_name, text), start, count, batch_index
                    )
                    for row in rows:
                        meta.write(json.dumps(row, ensure_ascii=False) + "\n")
                    meta.flush()
                    advance(f"class {class_name}", count)
                    batch_index += 1
        return samples_dir

    def _generate_batch(
        self,
        label: int,
        prompt: tuple[str, str],
        start: int,
        count: int,
        batch_index: int,
    ) -> list[dict[str, Any]]:
        config = self.config
        class_name, text = prompt
        seed = config.seed + batch_index
        images = self.model.generate(
            [text] * count,
            seed=seed,
            resolution=config.resolution,
            num_steps=config.num_steps,
            guidance_scale=config.guidance_scale,
        )
        if len(images) != count:
            raise ValueError(
                f"model returned {len(images)} images for "
                f"{count} prompts (class {class_name})"
            )
        rows: list[dict[str, Any]] = []
        for offset, image in enumerate(images):
            file_name = f"{class_name}_{start + offset:04d}.png"
            image.save(self.store.samples_dir / file_name, format="PNG")
            rows.append(
                {
                    "file_name": file_name,
                    "label": label,
                    "class_name": class_name,
                    "text": text,
                    "seed": seed,
                    "batch_index": batch_index,
                    "model": self.model_name,
                    "adapter": self.store.adapter_dir.name,
                    "num_steps": config.num_steps,
                    "guidance_scale": config.guidance_scale,
                    "resolution": config.resolution,
                    "synthetic": True,
                }
            )
        return rows

    def _check_samples_dir(self) -> None:
        samples_dir = self.store.samples_dir
        if samples_dir.is_file():
            raise ValueError(
                f"samples path {samples_dir} is a file, expected a directory"
            )
        if samples_dir.exists() and any(samples_dir.iterdir()):
            raise ValueError(
                f"samples directory {samples_dir} is not empty; resuming is "
                "not supported, use a new store root or empty the directory"
            )

    def _read_classes(self) -> dict[int, tuple[str, str]]:
        path = self.store.train_metadata_path
        hint = "run prepare_training_set first"
        if not path.is_file():
            raise ValueError(f"training metadata {path} not found, {hint}")
        lines = path.read_text(encoding="utf-8").splitlines()
        rows = [json.loads(line) for line in lines if line.strip()]
        if not rows:
            raise ValueError(f"training metadata {path} is empty, {hint}")
        return {r["label"]: (r["class_name"], r["text"]) for r in rows}
