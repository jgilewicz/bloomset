import io
import json
from pathlib import Path
from typing import Any

import diffusers.utils.logging as diffusers_logging
import huggingface_hub.utils as hub_utils
import pytest
import transformers.utils.logging as transformers_logging
from fakes import FakeModel
from PIL import Image
from rich.console import Console

from bloomset import AugmentedDataset, Bloomset
from bloomset.store import LocalStore


@pytest.fixture
def src_dir(tmp_path: Path) -> Path:
    src = tmp_path / "src"
    for cls, color in (("rose", "red"), ("tulip", "yellow")):
        (src / cls).mkdir(parents=True)
        for i in range(2):
            Image.new("RGB", (32, 32), color).save(src / cls / f"{i}.png")
    return src


def _patch_load(
    monkeypatch: pytest.MonkeyPatch, calls: list[tuple[str, str]]
) -> list[FakeModel]:
    models: list[FakeModel] = []

    def _fake_load(
        name: str, device: str = "cuda", reporter: object = None
    ) -> FakeModel:
        calls.append((name, device))
        model = FakeModel()
        models.append(model)
        return model

    monkeypatch.setattr("bloomset.bloomset.load_model", _fake_load)
    return models


def test_fit_writes_artifacts_and_augment_reuses_model(
    src_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, str]] = []
    _patch_load(monkeypatch, calls)
    out = tmp_path / "out"
    store = LocalStore(out)
    bs = Bloomset("sana-0.6b", out, "cpu", steps=2, num_steps=3, resolution=16)
    bs.fit(src_dir)
    assert store.config_path.is_file() and store.adapter_dir.is_dir()
    assert (
        len(store.loss_log_path.read_text(encoding="utf-8").splitlines()) == 2
    )
    ds = bs.augment(per_class=3)
    assert isinstance(ds, AugmentedDataset)
    assert len(ds) == 10 and len(ds.synthetic_subset()) == 6
    assert calls == [("sana-0.6b", "cpu")]


def test_augment_in_fresh_instance_and_run(
    src_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, str]] = []
    models = _patch_load(monkeypatch, calls)
    out = tmp_path / "out"
    Bloomset("sana-0.6b", out, "cpu", steps=2, resolution=16).fit(src_dir)
    ds = Bloomset("sana-0.6b", out, "cpu").augment(per_class=2)
    assert len(ds) == 8 and len(ds.synthetic_subset()) == 4
    assert calls == [("sana-0.6b", "cpu")] * 2
    assert models[1].loaded is not None
    with pytest.raises(ValueError, match="overrides"):
        Bloomset("sana-0.6b", out, "cpu", num_steps=4).augment(1)
    with pytest.raises(ValueError, match="model"):
        Bloomset("sana-1.6b", out, "cpu").augment(1)
    out2 = tmp_path / "out2"
    ds2 = Bloomset(output_dir=out2, device="cpu", steps=1, resolution=16).run(
        src_dir, per_class=1
    )
    assert len(ds2) == 6 and len(calls) == 3


def test_fit_rejects_bad_data_before_loading_weights(
    src_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, str]] = []
    _patch_load(monkeypatch, calls)
    out = tmp_path / "out"
    (out / "train").mkdir(parents=True)
    (out / "train" / "keep.txt").write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="not empty"):
        Bloomset("sana-0.6b", out, "cpu").fit(src_dir)
    assert calls == []


def test_override_mapping_and_unknown_error(tmp_path: Path) -> None:
    bs = Bloomset(
        output_dir=tmp_path / "out",
        device="cpu",
        caption_template="macro of {class_name}",
        steps=10,
        num_steps=4,
        resolution=256,
        batch_size=3,
        seed=7,
    )
    assert bs.config.data.caption_template == "macro of {class_name}"
    assert bs.config.finetune.steps == 10 and bs.config.generate.num_steps == 4
    for sec in (bs.config.finetune, bs.config.generate):
        assert (sec.resolution, sec.batch_size, sec.seed) == (256, 3, 7)
    with pytest.raises(ValueError, match="bogus_option"):
        Bloomset(bogus_option=1)
    for model, steps in (("sana-0.6b", 2400), ("sana-1.6b", 2400)):
        assert Bloomset(model, device="cpu").config.finetune.steps == steps


def test_steps_override_beats_variant_default() -> None:
    bs = Bloomset("sana-1.6b", device="cpu", steps=10)
    assert bs.config.finetune.steps == 10


def test_augment_applies_transforms(
    src_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_load(monkeypatch, [])
    bs = Bloomset("sana-0.6b", tmp_path / "out", "cpu", steps=1, resolution=16)
    bs.fit(src_dir)
    ds = bs.augment(
        per_class=1,
        transform=lambda img: ("real", img.size),
        synthetic_transform=lambda img: ("synth", img.size),
    )
    tags = {(ds.is_synthetic(i), ds[i][0][0]) for i in range(len(ds))}
    assert tags == {(False, "real"), (True, "synth")}


@pytest.mark.parametrize("with_config", [False, True])
def test_augment_before_fit_raises(tmp_path: Path, with_config: bool) -> None:
    out = tmp_path / "run"
    if with_config:
        out.mkdir()
        (out / "config.json").write_text(json.dumps({"model": "sana-0.6b"}))
    with pytest.raises(ValueError, match=r"fit\(\)"):
        Bloomset(output_dir=out, device="cpu").augment(2)


def test_reproducible_metadata_same_seed(
    src_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_load(monkeypatch, [])

    def _run(name: str, seed: int) -> list[dict[str, object]]:
        out = tmp_path / name
        Bloomset(
            "sana-0.6b",
            out,
            "cpu",
            steps=2,
            resolution=16,
            seed=seed,
        ).run(src_dir, per_class=2)
        lines = (
            LocalStore(out)
            .samples_metadata_path.read_text(encoding="utf-8")
            .splitlines()
        )
        return [json.loads(line) for line in lines]

    first = _run("run_a", seed=7)
    second = _run("run_b", seed=7)
    other = _run("run_c", seed=99)
    assert first and first == second
    assert [r["seed"] for r in first] != [r["seed"] for r in other]


def _captured() -> tuple[Console, io.StringIO]:
    buffer = io.StringIO()
    return Console(file=buffer, force_terminal=False, width=100), buffer


def test_run_shows_stages_in_order_and_summarizes_paths(
    src_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_load(monkeypatch, [])
    console, buffer = _captured()
    out = tmp_path / "out"
    Bloomset("sana-0.6b", out, "cpu", console, steps=4, resolution=16).run(
        src_dir, per_class=3
    )
    text = buffer.getvalue()
    stages = [
        "✓ prepare training set: 4 images, 2 classes",
        "✓ encode cache: 4 images, 2 captions",
        "finetune 4/4 loss",
        "✓ finetune: 4 steps",
        "generate 6/6 class tulip",
        "✓ generate: 6 images",
        "summary",
    ]
    positions = [text.index(stage) for stage in stages]
    assert positions == sorted(positions)
    summary = text.split("summary\n")[1]
    assert str(out / "adapter") in summary and str(out / "samples") in summary
    assert text.count("summary\n") == 1


def test_fit_summary_lists_only_its_own_stages(
    src_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_load(monkeypatch, [])
    console, buffer = _captured()
    bs = Bloomset(
        "sana-0.6b", tmp_path / "out", "cpu", console, steps=1, resolution=16
    )
    bs.fit(src_dir)
    bs.augment(per_class=1)
    first, second = buffer.getvalue().split("summary\n")[1:]
    assert "finetune" in first and "generate" not in first.split("adapter")[0]
    assert "finetune" not in second and "generate" in second


@pytest.mark.parametrize("fails", [False, True])
def test_hf_state_is_restored_after_fit(
    src_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fails: bool,
) -> None:
    diffusers_logging.set_verbosity_info()
    transformers_logging.set_verbosity_warning()
    hub_utils.enable_progress_bars()
    seen: list[int] = []

    def _load(name: str, device: str = "cuda", reporter: object = None) -> Any:
        seen.append(diffusers_logging.get_verbosity())
        if fails:
            raise RuntimeError("weights unavailable")
        return FakeModel()

    monkeypatch.setattr("bloomset.bloomset.load_model", _load)
    console, _ = _captured()
    bs = Bloomset(
        "sana-0.6b", tmp_path / "out", "cpu", console, steps=1, resolution=16
    )
    if fails:
        with pytest.raises(RuntimeError, match="weights unavailable"):
            bs.fit(src_dir)
    else:
        bs.fit(src_dir)
    assert seen == [diffusers_logging.ERROR]
    assert diffusers_logging.get_verbosity() == diffusers_logging.INFO
    assert transformers_logging.get_verbosity() == transformers_logging.WARNING
    assert not hub_utils.are_progress_bars_disabled()
