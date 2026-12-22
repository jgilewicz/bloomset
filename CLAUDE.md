# bloomset

- Python library on PyPI: generative dataset augmentation (SANA + LoRA, PyTorch)
- Stack: Python >=3.11 (dev 3.13), uv, `uv_build`, ruff, ty, pytest, prek, just

## Layout

- `src/bloomset/`: package, `__init__.py` exposes `__version__` only
  - `config.py`: stdlib dataclasses + JSON, unknown keys raise `ValueError`
  - `data.py`: `prepare_training_set` (folder or Dataset -> `train/` PNG + `metadata.jsonl`)
  - `models.py`: `IBaseModel` Protocol, `SanaSprintModel` (only module importing Diffusers/PEFT), `VARIANTS` registry, `load_model`
  - `store.py`: `IArtifactStore` Protocol, `LocalStore` (paths only, stages create dirs)
- `tests/`: mirrors the package, `test_models_gpu.py` is `@pytest.mark.gpu` (skipped without CUDA)
- `.github/workflows/`: `ci.yml` (PR + main), `release.yml` (tag `v*`, name registered on PyPI)

## Commands

- `uv sync`: install deps and dev group
- `just check`: ruff check, ruff format --check, ty check, pytest -q (GPU tests skip)
- `uv run pytest -q -m gpu`: GPU tests, downloads weights
- `just build`: `uv build`
- `prek run --all-files`: hooks
- `zizmor .github/workflows/`: workflow lint

## Rules

- Runtime deps use `>=` lower bounds only, exact versions live in `uv.lock`
- Version lives only in `pyproject.toml`, `__version__` reads package metadata
- CI installs locked versions via `uv export` with `UV_TORCH_BACKEND=cpu` (no CUDA wheels)
- GitHub actions pinned by full SHA with version comment

## Release

- Bump version in `pyproject.toml`, merge to main
- `git tag vX.Y.Z && git push origin vX.Y.Z`
- Release workflow runs CI, fails if tag != pyproject version, publishes via Trusted Publishing (`pypi` environment)
