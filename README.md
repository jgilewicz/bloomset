# bloomset

- Generative dataset augmentation with SANA diffusion transformers and LoRA
- PyTorch integration, Apache-2.0
- Status: `Bloomset` facade, config, `bloomset.data`, `bloomset.dataset`, SANA-Sprint model wrapper, `bloomset.finetune`, `bloomset.generate`

## Usage

```python
from pathlib import Path
from torchvision import transforms
from bloomset import Bloomset

bs = Bloomset(model="sana-sprint-1.6b", output_dir=Path("out"))
bs.fit(Path("data/train"))
ds = bs.augment(per_class=8, transform=transforms.ToTensor())
img, label = ds[0]
```

`augment()` also accepts `synthetic_transform` to override `transform` for generated images, or call `bs.run(Path("data/train"), per_class=8)` to fit and augment in one step.

| Parameter | Config | Default | Notes |
|---|---|---|---|
| `model` | `Bloomset` | `"sana-sprint-1.6b"` | or `"sana-sprint-0.6b"` |
| `output_dir` | `Bloomset` | `Path("bloomset_output")` | store root (`config.json`, `train/`, `adapter/`, `samples/`) |
| `device` | `Bloomset` | `"cuda"` | `"cuda"`, `"mps"`, `"cpu"` |
| `caption_template`, `captions` | `DataConfig` | `"a photo of a {class_name}"`, `{}` | training prompts |
| `rank`, `alpha`, `steps`, `learning_rate` | `FinetuneConfig` | `2`, `2`, `300`, `1e-4` | LoRA training |
| `num_steps`, `guidance_scale` | `GenerateConfig` | `2`, `4.5` | sampling |
| `resolution`, `batch_size`, `seed` | `FinetuneConfig` + `GenerateConfig` | `512`, `1`/`8`, `42` | shared override applies to both |

See [examples/cifar10.py](examples/cifar10.py) for a minimal end-to-end CIFAR-10 example.

## Layout

- `bloomset.bloomset`: `Bloomset(model, output_dir, device, **overrides)` facade (`fit`, `augment`, `run`)
- `bloomset.config`: `BloomsetConfig`, `DataConfig`, `FinetuneConfig`, `GenerateConfig` (dataclasses, JSON `save`/`load`)
- `bloomset.data`: `prepare_training_set` (folder or Dataset -> `train/` PNG + `metadata.jsonl`)
- `bloomset.dataset`: `AugmentedDataset(store, transform, synthetic_transform)` lazy real + synthetic PyTorch `Dataset`
- `bloomset.finetune`: `Trainer(model, store, config).train()` LoRA loop on cached VAE latents and prompt embeds (transformer sits on CPU while encoding, VAE and text encoder during the loop), writes `adapter/` (weights, `losses.jsonl` with `loss`, `time_s` per step and (cuda) `peak_vram_cache_gb`, `peak_vram_gb` on the last line, `finetune_config.json`), errors if `adapter/` is not empty
- `bloomset.generate`: `SampleGenerator(model, store, config, model_name).generate(per_class)` writes `per_class` PNGs per class to `samples/` plus `metadata.jsonl` (seed per batch = `config.seed` + batch index), errors if `samples/` is not empty, caller loads the adapter
- `bloomset.models`: `IBaseModel` Protocol, `SanaSprintModel` (Diffusers + PEFT LoRA, no gradient checkpointing, transformer blocks compiled per block on CUDA), `load_model(name, device)`
- `bloomset.constants`: model registry `VARIANTS` and other constants
- `bloomset.store`: `IArtifactStore` Protocol, `LocalStore` (paths only, no IO): `train/`, `train/metadata.jsonl`, `adapter/`, `adapter/losses.jsonl`, `samples/`, `samples/metadata.jsonl`

## Models

- `sana-sprint-1.6b`, `sana-sprint-0.6b`: bf16, LoRA on attention `to_q/to_k/to_v/to_out.0`
- Devices: `cuda` (default), `mps`, `cpu`
- Adapters save as `pytorch_lora_weights.safetensors`, loadable with Diffusers `load_lora_weights`
- Loss is flow matching, fine-tuning may weaken 1-2 step quality: use 3-4 steps if results look weak

## Install

```bash
pip install bloomset
```

## Development

```bash
uv sync
prek install
just check   # ruff, ty, pytest (CPU only)
uv run pytest -q -m gpu   # needs CUDA, downloads weights
just build   # sdist + wheel
```

## Release

- Bump `version` in `pyproject.toml` (single source, `__version__` reads package metadata)
- Tag and push: `git tag vX.Y.Z && git push origin vX.Y.Z`
- `release.yml` builds, checks tag == version, publishes via PyPI Trusted Publishing

## Model licenses

Weights are downloaded by the user, not shipped with this package.

| Model | License | Card |
|---|---|---|
| SANA 1.6B | Apache-2.0 (NVIDIA) | [Sana_1600M_1024px_diffusers](https://huggingface.co/Efficient-Large-Model/Sana_1600M_1024px_diffusers) |
| SANA 0.6B | Apache-2.0 (NVIDIA) | [Sana_600M_1024px_diffusers](https://huggingface.co/Efficient-Large-Model/Sana_600M_1024px_diffusers) |
| Gemma text encoder | Gemma Terms of Use | [gemma-2-2b-it](https://huggingface.co/google/gemma-2-2b-it) |
