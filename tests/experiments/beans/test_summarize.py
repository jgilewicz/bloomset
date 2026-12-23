import json
from pathlib import Path

import pytest
from scipy import stats

from experiments.beans.summarize import Summary

ORIGINAL = [0.70, 0.72, 0.68, 0.71, 0.69]
CLASSIC = [0.75, 0.74, 0.76, 0.73, 0.77]
SYNTHETIC = [0.80, 0.83, 0.79, 0.82, 0.81]


def _write_runs(results: Path, variant: str, same: bool = False) -> None:
    results.mkdir(exist_ok=True)
    for fold, (o, c, s) in enumerate(
        zip(ORIGINAL, CLASSIC, SYNTHETIC, strict=True)
    ):
        accuracies = {
            "original": o,
            "classic": c,
            "synthetic": o if same else s,
        }
        run = {"variant": variant, "fold": fold, "accuracies": accuracies}
        (results / f"{variant}-fold{fold}.json").write_text(json.dumps(run))


def test_summary_computes_means_and_paired_ttests(tmp_path: Path) -> None:
    _write_runs(tmp_path, "sana-sprint-0.6b")
    Summary(tmp_path).write()
    data = json.loads((tmp_path / "results.json").read_text())
    variant = data["sana-sprint-0.6b"]
    assert variant["arms"]["synthetic"]["mean"] == pytest.approx(0.81)
    expected = stats.ttest_rel(SYNTHETIC, ORIGINAL).pvalue
    assert variant["ttests"]["original"]["p"] == pytest.approx(expected)
    assert variant["ttests"]["original"]["significant"]
    assert "sana-sprint-0.6b" in (tmp_path / "results.md").read_text()
    assert (tmp_path / "results.png").stat().st_size > 0


def test_summary_marks_identical_arms_as_undefined(tmp_path: Path) -> None:
    _write_runs(tmp_path, "sana-sprint-1.6b", same=True)
    variant = Summary(tmp_path).variants["sana-sprint-1.6b"]
    assert variant["ttests"]["original"]["p"] is None
    assert not variant["ttests"]["original"]["significant"]


def test_summary_rejects_empty_results_dir(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no run JSONs"):
        Summary(tmp_path)
