import json
from pathlib import Path
from typing import Any

from bloomset.config import GenerateConfig
from bloomset.models.base import IBaseModel
from bloomset.store import IArtifactStore


def generate_samples(
    model: IBaseModel,
    store: IArtifactStore,
    config: GenerateConfig,
    per_class: int,
    model_name: str,
) -> Path:
    if per_class < 1:
        raise ValueError(f"per_class must be >= 1, got {per_class}")
    if config.batch_size < 1:
        raise ValueError(
            f"GenerateConfig.batch_size must be >= 1, got {config.batch_size}"
        )
    classes = _read_classes(store.train_metadata_path)
    samples_dir = store.samples_dir
    if samples_dir.is_file():
        raise ValueError(
            f"samples path {samples_dir} is a file, expected a directory"
        )
    if samples_dir.exists() and any(samples_dir.iterdir()):
        raise ValueError(
            f"samples directory {samples_dir} is not empty; resuming is "
            "not supported, use a new store root or empty the directory"
        )

    samples_dir.mkdir(parents=True, exist_ok=True)
    batch_index = 0
    with store.samples_metadata_path.open("w", encoding="utf-8") as meta_file:
        for label, (class_name, text) in sorted(classes.items()):
            for start in range(0, per_class, config.batch_size):
                count = min(config.batch_size, per_class - start)
                seed = config.seed + batch_index
                images = model.generate(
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
                for offset, image in enumerate(images):
                    file_name = f"{class_name}_{start + offset:04d}.png"
                    image.save(samples_dir / file_name, format="PNG")
                    row: dict[str, Any] = {
                        "file_name": file_name,
                        "label": label,
                        "class_name": class_name,
                        "text": text,
                        "seed": seed,
                        "batch_index": batch_index,
                        "model": model_name,
                        "adapter": str(store.adapter_dir),
                        "num_steps": config.num_steps,
                        "guidance_scale": config.guidance_scale,
                        "resolution": config.resolution,
                        "synthetic": True,
                    }
                    meta_file.write(json.dumps(row, ensure_ascii=False) + "\n")
                meta_file.flush()
                batch_index += 1
    return samples_dir


def _read_classes(path: Path) -> dict[int, tuple[str, str]]:
    hint = "run prepare_training_set first"
    if not path.is_file():
        raise ValueError(f"training metadata {path} not found, {hint}")
    lines = path.read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines if line.strip()]
    if not rows:
        raise ValueError(f"training metadata {path} is empty, {hint}")
    return {r["label"]: (r["class_name"], r["text"]) for r in rows}
