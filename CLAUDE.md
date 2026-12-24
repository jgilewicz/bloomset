# bloomset

- Python library on PyPI: generative dataset augmentation (SANA + LoRA, PyTorch)
- Stack: Python >=3.11 (dev 3.13), uv, `uv_build`, ruff, ty, pytest, prek, just

## Layout

- `src/bloomset/`: package, `__init__.py` exports `Bloomset`, `AugmentedDataset`, `__version__`
  - `bloomset.py`: `Bloomset(model, output_dir, device, console, **overrides)` facade (`fit`, `augment`, `run`, each runs under `quiet_hf` and ends with one `Reporter.summary`)
  - `constants.py`: all module-level constants (HF org, `DEFAULT_MODEL`, `VARIANTS`, `DEFAULT_STEPS`, `LORA_TARGETS`, `SUPPORTED_DEVICES`, `ADAPTER_NAME`, store dir and file names, `STAGE_*` names, progress refresh and smoothing), nothing else defines them
  - `config/`: `schema.py` stdlib dataclasses (`FinetuneConfig`, `DataConfig`, `GenerateConfig`) + JSON, unknown keys raise `ValueError`
  - `data/`: `prepare.py` `prepare_training_set` (folder or Dataset -> `train/` PNG + `metadata.jsonl`)
  - `dataset/`: `augmented.py` `AugmentedDataset` (lazy real + synthetic `torch.utils.data.Dataset`)
  - `finetune/`: `trainer.py` `Trainer(model, store, config, reporter).train()` -> adapter dir (encodes all VAE latents and prompt embeds once into `cache.py` `TrainingCache` (GPU if <= `CACHE_GPU_MAX_BYTES`, else CPU), keeps the transformer on CPU while encoding and the VAE/text encoder on CPU during the loop, all restored after, clips gradients to `MAX_GRAD_NORM`, loss log `losses.jsonl` with `loss`, `grad_norm` (pre-clip), `time_s`, last line `peak_vram_cache_gb` and `peak_vram_gb` (cuda only), `finetune_config.json`, no resume)
  - `generate/`: `generator.py` `SampleGenerator(model, store, config, model_name, reporter).generate(per_class)` -> `samples/` PNG + `metadata.jsonl` (caller loads adapter, no resume)
  - `models/`: `base.py` `IBaseModel` Protocol, `sana.py` `SanaModel` (`SanaPipeline`, flow-matching loss as in the diffusers SANA LoRA script, CFG generation, with `quiet.py` the only modules importing Diffusers/PEFT/transformers/hub, `cached_folder`/`download` for the weights stage (load from the resolved local folder), pipeline bars off, no gradient checkpointing, `prepare_training` compiles each transformer block on CUDA only and `restore` undoes it so generation runs eager, whole-model compile loses at 300 steps, `training_loss` runs the transformer forward under `sdpa_kernel(MATH)` on MPS only, as the fused MPS SDPA backward returns inf grads), `registry.py` `load_model(name, device, reporter)` (own download stage if weights are not cached, then load stage), `quiet.py` `quiet_hf()` context manager (diffusers/transformers/hub verbosity to error, HF progress bars off, the one `TRITON_FUSION_WARNING` filtered, caller state restored even on error), `utils.py` device helpers
  - `progress/`: `reporter.py` `Reporter(console)` (rich, `stage` spinner, `bar` with step/total, loss, it/s, ETA, `summary(paths)` with per-stage time, paths and CUDA peak VRAM, plain lines instead of redraws when the console is not a TTY, tests inject a captured `Console`)
  - `store/`: `base.py` `IArtifactStore` Protocol, `local.py` `LocalStore` (paths only, stages create dirs, incl. `train_metadata_path`, `loss_log_path`, `samples_metadata_path`)
  - each subpackage `__init__.py` re-exports its public names
- `assets/`: README logos (`logo.svg`, `logo-dark.svg`) and `beans_samples.jpg` (sample grid from `examples/beans.py`, sana-0.6b, one H100, linked by raw URL in the README, not in the wheel)
- `examples/`: `cifar10.py` (minimal CIFAR-10 example, `sana-0.6b`, picks cuda/mps/cpu) and `beans.py` (flat Beans demo: `Bloomset(...)` with every useful argument written out, `run` on `beans_subset`, 10 images per class, torchvision grid `samples.png` in a new `out/<timestamp>/` per run); not run by `just check`
- `experiments/beans/`: Beans benchmark (ResNet-18, 5-fold CV, arms original / classic aug / synthetic, paired t-test), a package outside `src/`, not in the wheel, deps in the `experiments` group (a uv default group, so `just check` and CI install it)
  - `constants.py`, `data.py` `BeansSubset` (seeded 100 images per class -> ImageFolder), `folds.py` `Folds` (stratified, seeded) + `ClassSubset`, `classifier.py` `Classifier` (one loop for every arm, same fixed optimizer steps `STEPS`) + `Transforms`, `run.py` `BeansRun(data, out, settings).run(variant, fold)` -> `<variant>-fold<k>.json` (atomic write, flock per fold, skipped if a valid JSON exists, wandb project `bloomset-beans`, respects `WANDB_MODE`), `summarize.py` `Summary` (requires all folds 0..n-1 and identical configs per variant) -> `results.md`, `results.json`, `results.png`
- `tests/`: mirrors the package 1:1 (`tests/models/`, `tests/experiments/beans/`, ...), `tests/fakes.py` `FakeModel` (CPU `IBaseModel`, importable as `fakes`), `test_sana_gpu.py` and `test_bloomset_gpu.py` are `@pytest.mark.gpu` (skipped without CUDA)
- `.github/workflows/`: `ci.yml` (PR + main; 3.11/3.13 checks, Coveralls upload from 3.13, wheel size/import job), `release.yml` (tag `v*`, name registered on PyPI)

## Commands

- `uv sync`: install deps and dev group
- `just check`: ruff check, ruff format --check, ty check, pytest -q with `--cov=bloomset` (80% gate, writes `coverage.lcov`; GPU tests skip)
- `uv run pytest -q -m gpu`: GPU tests, downloads weights
- `just build`: `uv build`
- `uv run python -m experiments.beans.data --out beans_subset`, then `... .run --data beans_subset --variant sana-0.6b --fold 0 --out results/` (per variant and fold 0..4), then `... .summarize --results results/`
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
