# bloomset

- Python library on PyPI: generative dataset augmentation (SANA + LoRA, PyTorch)
- Stack: Python >=3.11 (dev 3.13), uv, `uv_build`, ruff, ty, pytest, prek, just

## Layout

- `src/bloomset/`: package, `__init__.py` exposes `__version__` only
  - `constants.py`: all module-level constants (HF org, `VARIANTS`, `LORA_TARGETS`, `SUPPORTED_DEVICES`, `ADAPTER_NAME`), nothing else defines them
  - `config/`: `schema.py` stdlib dataclasses + JSON, unknown keys raise `ValueError`
  - `data/`: `prepare.py` `prepare_training_set` (folder or Dataset -> `train/` PNG + `metadata.jsonl`)
  - `models/`: `base.py` `IBaseModel` Protocol, `sana_sprint.py` `SanaSprintModel` (only module importing Diffusers/PEFT), `registry.py` `load_model`, `utils.py` device helpers
  - `store/`: `base.py` `IArtifactStore` Protocol, `local.py` `LocalStore` (paths only, stages create dirs)
  - each subpackage `__init__.py` re-exports its public names
- `tests/`: mirrors the package 1:1 (`tests/models/`, ...), `test_sana_sprint_gpu.py` is `@pytest.mark.gpu` (skipped without CUDA)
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
