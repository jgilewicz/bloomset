import json
from pathlib import Path

import pytest
from scipy import stats

from experiments.beans.constants import ARMS, COMPARISONS
from experiments.beans.summarize import Summary

ORIGINAL = [0.70, 0.72, 0.68, 0.71, 0.69]
CLASSIC = [0.75, 0.74, 0.76, 0.73, 0.77]
SYNTHETIC = [0.80, 0.83, 0.79, 0.82, 0.81]
CLASSIC_SYNTHETIC = [0.84, 0.86, 0.83, 0.85, 0.87]


def _write_runs(
    results: Path, variant: str, same: bool = False, seed: int = 0
) -> None:
    results.mkdir(exist_ok=True)
    for fold, (o, c, s, cs) in enumerate(
        zip(ORIGINAL, CLASSIC, SYNTHETIC, CLASSIC_SYNTHETIC, strict=True)
    ):
        accuracies = {
            "original": o,
            "classic": c,
            "synthetic": o if same else s,
            "classic_synthetic": cs,
        }
        run = {
            "variant": variant,
            "fold": fold,
            "accuracies": accuracies,
            "config": {"n_folds": 5, "seed": seed},
        }
        (results / f"{variant}-fold{fold}.json").write_text(json.dumps(run))


def test_summary_computes_means_and_paired_ttests(tmp_path: Path) -> None:
    _write_runs(tmp_path, "sana-sprint-0.6b")
    Summary(tmp_path).write()
    data = json.loads((tmp_path / "results.json").read_text())
    variant = data["sana-sprint-0.6b"]
    assert set(variant["arms"]) == set(ARMS)
    assert variant["arms"]["synthetic"]["mean"] == pytest.approx(0.81)
    assert variant["arms"]["classic_synthetic"]["mean"] == pytest.approx(0.85)
    ttests = variant["ttests"]
    assert set(ttests) == {f"{a}_vs_{b}" for a, b in COMPARISONS}
    exp = stats.ttest_rel(SYNTHETIC, ORIGINAL).pvalue
    assert ttests["synthetic_vs_original"]["p"] == pytest.approx(exp)
    assert ttests["synthetic_vs_original"]["significant"]
    exp_cs = stats.ttest_rel(CLASSIC_SYNTHETIC, CLASSIC).pvalue
    assert ttests["classic_synthetic_vs_classic"]["p"] == pytest.approx(exp_cs)
    md = (tmp_path / "results.md").read_text()
    assert "sana-sprint-0.6b" in md and "classic_synthetic" in md
    assert (tmp_path / "results.png").stat().st_size > 0


def test_summary_marks_identical_arms_as_undefined(tmp_path: Path) -> None:
    _write_runs(tmp_path, "sana-sprint-1.6b", same=True)
    variant = Summary(tmp_path).variants["sana-sprint-1.6b"]
    assert variant["ttests"]["synthetic_vs_original"]["p"] is None
    assert not variant["ttests"]["synthetic_vs_original"]["significant"]


def test_summary_rejects_empty_results_dir(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no run JSONs"):
        Summary(tmp_path)


def test_summary_rejects_missing_fold(tmp_path: Path) -> None:
    _write_runs(tmp_path, "sana-sprint-0.6b")
    (tmp_path / "sana-sprint-0.6b-fold3.json").unlink()
    with pytest.raises(ValueError, match="expected"):
        Summary(tmp_path)


def test_summary_ignores_stray_files_but_rejects_mixed_configs(
    tmp_path: Path,
) -> None:
    _write_runs(tmp_path, "sana-sprint-0.6b")
    stale = tmp_path / "sana-sprint-0.6b-fold0.json"
    (tmp_path / "sana-sprint-0.6b-fold0-old.json").write_text(stale.read_text())
    assert Summary(tmp_path).variants["sana-sprint-0.6b"]["n_folds"] == 5
    run = json.loads(stale.read_text())
    run["config"]["seed"] = 1
    stale.write_text(json.dumps(run))
    with pytest.raises(ValueError, match="different configs"):
        Summary(tmp_path)
