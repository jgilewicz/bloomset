<div align="center">
  <p>
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/jgilewicz/bloomset/main/assets/logo-dark.svg">
      <img src="https://raw.githubusercontent.com/jgilewicz/bloomset/main/assets/logo.svg" alt="bloomset" width="360">
    </picture>
  </p>
  <p>Generative dataset augmentation with SANA LoRA fine-tuning for PyTorch</p>
  <p>
    <a href="https://pypi.org/project/bloomset/"><img src="https://img.shields.io/pypi/v/bloomset" alt="PyPI version"></a>
    <a href="https://pypi.org/project/bloomset/"><img src="https://img.shields.io/pypi/pyversions/bloomset" alt="Python versions"></a>
    <a href="https://github.com/jgilewicz/bloomset/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/jgilewicz/bloomset/ci.yml?branch=main&label=ci" alt="CI status"></a>
    <a href="https://coveralls.io/github/jgilewicz/bloomset?branch=main"><img src="https://coveralls.io/repos/github/jgilewicz/bloomset/badge.svg?branch=main" alt="Coverage status"></a>
    <a href="https://github.com/jgilewicz/bloomset/blob/main/LICENSE"><img src="https://img.shields.io/pypi/l/bloomset" alt="License: Apache-2.0"></a>
    <a href="https://github.com/astral-sh/ruff"><img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json" alt="Ruff"></a>
    <a href="https://github.com/astral-sh/uv"><img src="https://img.shields.io/badge/uv-261230?logo=uv&logoColor=de5fe9" alt="uv"></a>
  </p>
</div>

## What it does

- Fine-tunes a LoRA adapter on a SANA diffusion transformer (`1.6B` or `0.6B`) using your small labeled image dataset
- Generates `per_class` synthetic PNGs per class with JSONL metadata (seed, prompt, model, adapter name, sampling settings)
- Returns an `AugmentedDataset` (`torch.utils.data.Dataset`) that lazily loads real and synthetic images together

## Install

```bash
pip install bloomset
```

```bash
uv add bloomset
```

- Pass `device="mps"` to run on Apple Silicon (not benchmarked)

## Quickstart

```python
from pathlib import Path
from torchvision import transforms
from bloomset import Bloomset

bs = Bloomset(model="sana-0.6b", output_dir=Path("out"))
bs.fit(Path("data/train"))
ds = bs.augment(per_class=8, transform=transforms.ToTensor())
image, label = ds[0]
```

- `ds[0]` returns a tensor because of `transform`
- Call `bs.run(Path("data/train"), per_class=8)` to fit and augment in one step (returns PIL images)
- Pass `synthetic_transform` to `augment()` to transform generated images separately from real ones
- Use `ds.is_synthetic(idx)` or `ds.synthetic_subset()` to inspect or filter generated samples
- Full CIFAR-10 script: [examples/cifar10.py](https://github.com/jgilewicz/bloomset/blob/main/examples/cifar10.py)
- Beans demo script (10 images per class, one grid): [examples/beans.py](https://github.com/jgilewicz/bloomset/blob/main/examples/beans.py)

## Demo

```bash
uv run python -m experiments.beans.data --out beans_subset
uv run python examples/beans.py
```

- Fine-tunes `sana-0.6b` on 300 Beans images, generates 10 images per class
- Writes 30 images to `out/<YYYYmmdd-HHMMSS>/samples/` and a grid to `out/<YYYYmmdd-HHMMSS>/samples.png` (new directory per run)
- About 4 min on an H100
- Change the arguments at the top of the script (model, steps, rank, generation steps, ...)

## How it works

```mermaid
flowchart LR
    A[Dataset] --> B[Prepare]
    B --> C[LoRA fine-tune]
    C --> D[Generate]
    B --> E[AugmentedDataset]
    D --> E
```

- **Prepare**: writes images from a class-per-folder directory or PyTorch `Dataset` (requires a `.classes` attribute) to `train/` with `metadata.jsonl`
- **LoRA fine-tune**: trains attention LoRA weights (`to_q`, `to_k`, `to_v`, `to_out.0`) with flow-matching loss on cached VAE latents and prompt embeds (transformer sits on CPU while encoding, VAE and text encoder during the loop), and saves `pytorch_lora_weights.safetensors`, `losses.jsonl` (`loss` and `time_s` per step, plus `peak_vram_cache_gb` and `peak_vram_gb` on the last line on CUDA), and `finetune_config.json` to `adapter/`
- **Generate**: samples `per_class` images per class into `samples/` with `metadata.jsonl` (batch seed = `seed + batch_index`)
- **AugmentedDataset**: combines `train/` and `samples/` lazily using `LocalStore` under `output_dir`
- `augment()` runs once per `output_dir`. Delete `samples/` to regenerate
- After `fit()` alone, a new `Bloomset(model=..., output_dir=...)` without overrides can call `augment()`
- Existing non-empty `train/`, `adapter/`, or `samples/` directories raise `ValueError` (no resume)

## What you see while it runs

- One progress display from bloomset, Hugging Face / Diffusers / Transformers bars and info logs are off while `fit()`, `augment()` or `run()` work (your logging settings are restored after, errors still show). The one `TRITON_DEFAULT_FP_FUSION is unset` warning from `torch.compile` on CUDA is hidden the same way, all other warnings stay
- First-time weight downloads show as a `download weights` step
- On a TTY: spinners and live bars with loss, it/s and ETA
- In logs (SLURM, CI, pipes): plain lines, about ten per bar

```text
prepare training set ...
✓ prepare training set: 6 images, 2 classes (0.0s)
load model: sana-0.6b on cpu ...
✓ load model: sana-0.6b on cpu (0.0s)
encode cache ...
✓ encode cache: 6 images, 2 captions (0.0s)
finetune 2/20 loss 0.0905
...
finetune 20/20 loss 0.0860
✓ finetune: 20 steps (0.0s)
generate 4/8 class rose
generate 8/8 class tulip
✓ generate: 8 images (0.0s)
summary
  prepare training set  0.0s
  load model            0.0s
  encode cache          0.0s
  finetune              0.0s
  generate              0.0s
  total                 0.0s
  adapter               out/adapter
  samples               out/samples
```

- On CUDA the summary adds `peak vram`
- Pass `console=rich.console.Console(...)` to `Bloomset` to redirect or silence the display

## Configuration

Constructor arguments on `Bloomset(model, output_dir, device, console, **overrides)`:

| Argument | Default | Notes |
|---|---|---|
| `model` | `"sana-0.6b"` | `"sana-0.6b"` or `"sana-1.6b"` |
| `output_dir` | `Path("bloomset_output")` | Artifact root (`config.json`, `train/`, `adapter/`, `samples/`) |
| `device` | `"cuda"` | `"cuda"`, `"mps"`, or `"cpu"` |
| `console` | `None` | `rich.console.Console` the progress display writes to (default: stdout) |

Keyword overrides map directly to the dataclasses in [src/bloomset/config/schema.py](https://github.com/jgilewicz/bloomset/blob/main/src/bloomset/config/schema.py). Unknown names raise `ValueError`.

| Override | Config dataclass | Type | Default |
|---|---|---|---|
| `caption_template` | `DataConfig` | `str` | `"a photo of a {class_name}"` |
| `captions` | `DataConfig` | `dict[str, str]` | `{}` |
| `rank` | `FinetuneConfig` | `int` | `16` |
| `alpha` | `FinetuneConfig` | `int` | `16` |
| `steps` | `FinetuneConfig` | `int` | `2400` (both models) |
| `learning_rate` | `FinetuneConfig` | `float` | `1e-4` |
| `num_steps` | `GenerateConfig` | `int` | `10` |
| `guidance_scale` | `GenerateConfig` | `float` | `4.5` |
| `resolution` | `FinetuneConfig`, `GenerateConfig` | `int` | `512` |
| `batch_size` | `FinetuneConfig`, `GenerateConfig` | `int` | `1` (finetune), `4` (generate) |
| `seed` | `FinetuneConfig`, `GenerateConfig` | `int` | `42` |

- Defaults chosen by KID on Beans fold-0 train (sweep over 300/600/1000/1500/2400 steps), not by test accuracy
- Generation at 10 steps matched 20 steps in KID
- Generation `batch_size` 4 keeps peak generation VRAM near 9 GB (`sana-0.6b`) and 11 GB (`sana-1.6b`)

## Supported models and devices

| Name | Hugging Face ID | Precision |
|---|---|---|
| `sana-1.6b` | `Efficient-Large-Model/Sana_1600M_512px_diffusers` | `bfloat16` |
| `sana-0.6b` | `Efficient-Large-Model/Sana_600M_512px_diffusers` | `bfloat16` |

- Devices: `cuda` (default), `mps`, `cpu`
- Saved adapters (`pytorch_lora_weights.safetensors`) load with Diffusers `load_lora_weights`
- Fine-tuned with the flow-matching loss of the Diffusers SANA LoRA script, sampled with classifier-free guidance

## Hardware notes

- Timing and peak VRAM numbers from the previous base model were removed, to be re-measured for plain SANA
- On CUDA, transformer blocks are compiled with `torch.compile` for training only, generation runs eager
- Model weights are downloaded from Hugging Face on first use

## Experiments

- Beans benchmark (ResNet-18, 5-fold CV, original vs classic augmentation vs synthetic): [experiments/beans](https://github.com/jgilewicz/bloomset/tree/main/experiments/beans)
- Not part of the PyPI package: `uv run python -m experiments.beans.data --out beans_subset`, then `.run --data beans_subset --variant sana-0.6b --fold 0 --out results/`, then `.summarize --results results/`

## Development

```bash
uv sync
prek install
just check                 # ruff check, ruff format --check, ty check, pytest + coverage (CPU)
uv run pytest -q -m gpu    # CUDA GPU tests, downloads weights
just build                 # sdist + wheel
```

## License

`bloomset` is licensed under [Apache-2.0](https://github.com/jgilewicz/bloomset/blob/main/LICENSE). Model weights are downloaded by the user and keep their own licenses:

| Model | License | Card |
|---|---|---|
| SANA 1.6B 512px | Apache-2.0 | [Sana_1600M_512px_diffusers](https://huggingface.co/Efficient-Large-Model/Sana_1600M_512px_diffusers) |
| SANA 0.6B 512px | Apache-2.0 | [Sana_600M_512px_diffusers](https://huggingface.co/Efficient-Large-Model/Sana_600M_512px_diffusers) |
| Gemma text encoder | Gemma Terms of Use (use restrictions apply) | [Gemma Terms of Use](https://ai.google.dev/gemma/terms), [gemma-2-2b-it](https://huggingface.co/google/gemma-2-2b-it) |
