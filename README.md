# bloomset

- Generative dataset augmentation with SANA diffusion transformers and LoRA
- PyTorch integration, Apache-2.0
- Status: config, interfaces, and `bloomset.data` only (no training/generation API yet)

## Layout

- `bloomset.config`: `BloomsetConfig`, `DataConfig`, `FinetuneConfig` (dataclasses, JSON `save`/`load`)
- `bloomset.data`: `prepare_training_set` (folder or Dataset -> `train/` PNG + `metadata.jsonl`)
- `bloomset.models`: `IBaseModel` Protocol
- `bloomset.store`: `IArtifactStore` Protocol, `LocalStore` (paths only, no IO)

## Install

```bash
pip install bloomset
```

## Development

```bash
uv sync
prek install
just check   # ruff, ty, pytest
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
