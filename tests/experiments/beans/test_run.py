import json
from pathlib import Path

import pytest
from fakes import FakeModel

from experiments.beans.run import BeansRun, RunSettings


def test_run_writes_json_with_all_arms_and_skips_when_present(
    beans_folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WANDB_MODE", "disabled")
    loads: list[str] = []

    def _fake_load(name: str, device: str = "cuda") -> FakeModel:
        loads.append(name)
        return FakeModel()

    monkeypatch.setattr("bloomset.bloomset.load_model", _fake_load)
    settings = RunSettings(
        device="cpu",
        epochs=1,
        per_class=2,
        overrides={"steps": 2, "num_steps": 3, "resolution": 16},
    )
    out = tmp_path / "results"
    runner = BeansRun(beans_folder, out, settings)

    path = runner.run("sana-sprint-0.6b", fold=1)

    result = json.loads(path.read_text())
    assert set(result["accuracies"]) == {"original", "classic", "synthetic"}
    assert result["config"]["n_train"] == 24 and result["config"]["n_test"] == 6
    assert result["peak_vram_gb"] is None
    runner.run("sana-sprint-0.6b", fold=1)
    assert loads == ["sana-sprint-0.6b"]
