import json
from pathlib import Path

import pytest
from fakes import FakeModel
from PIL import Image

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

    def _fake_load(name: str, device: str = "cuda") -> FakeModel:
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
    bs = Bloomset(
        "sana-sprint-0.6b", out, "cpu", steps=2, num_steps=3, resolution=16
    )
    bs.fit(src_dir)
    assert store.config_path.is_file() and store.adapter_dir.is_dir()
    assert (
        len(store.loss_log_path.read_text(encoding="utf-8").splitlines()) == 2
    )
    ds = bs.augment(per_class=3)
    assert isinstance(ds, AugmentedDataset)
    assert len(ds) == 10 and len(ds.synthetic_subset()) == 6
    assert calls == [("sana-sprint-0.6b", "cpu")]


def test_augment_in_fresh_instance_and_run(
    src_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, str]] = []
    models = _patch_load(monkeypatch, calls)
    out = tmp_path / "out"
    Bloomset("sana-sprint-0.6b", out, "cpu", steps=2, resolution=16).fit(
        src_dir
    )
    ds = Bloomset("sana-sprint-0.6b", out, "cpu").augment(per_class=2)
    assert len(ds) == 8 and len(ds.synthetic_subset()) == 4
    assert calls == [("sana-sprint-0.6b", "cpu")] * 2
    assert models[1].loaded is not None
    with pytest.raises(ValueError, match="overrides"):
        Bloomset("sana-sprint-0.6b", out, "cpu", num_steps=4).augment(1)
    with pytest.raises(ValueError, match="model"):
        Bloomset("sana-sprint-1.6b", out, "cpu").augment(1)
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
        Bloomset("sana-sprint-0.6b", out, "cpu").fit(src_dir)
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
    for model, steps in (("sana-sprint-0.6b", 75), ("sana-sprint-1.6b", 150)):
        assert Bloomset(model, device="cpu").config.finetune.steps == steps


def test_steps_override_beats_variant_default() -> None:
    bs = Bloomset("sana-sprint-1.6b", device="cpu", steps=10)
    assert bs.config.finetune.steps == 10


def test_augment_applies_transforms(
    src_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_load(monkeypatch, [])
    bs = Bloomset(
        "sana-sprint-0.6b", tmp_path / "out", "cpu", steps=1, resolution=16
    )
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
        (out / "config.json").write_text(
            json.dumps({"model": "sana-sprint-0.6b"})
        )
    with pytest.raises(ValueError, match=r"fit\(\)"):
        Bloomset(output_dir=out, device="cpu").augment(2)


def test_reproducible_metadata_same_seed(
    src_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_load(monkeypatch, [])

    def _run(name: str, seed: int) -> list[dict[str, object]]:
        out = tmp_path / name
        Bloomset(
            "sana-sprint-0.6b",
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
