import io
from pathlib import Path

import pytest
from rich.console import Console

from bloomset.progress import Reporter


def _reporter(*, terminal: bool = False) -> tuple[Reporter, io.StringIO]:
    buffer = io.StringIO()
    console = Console(file=buffer, force_terminal=terminal, width=100)
    return Reporter(console), buffer


def test_stage_prints_start_and_done_lines_without_tty() -> None:
    reporter, buffer = _reporter()
    with reporter.stage("load model", "sana on cpu") as stage:
        stage.detail = "sana on cuda"
    lines = buffer.getvalue().splitlines()
    assert lines[0] == "load model: sana on cpu ..."
    assert lines[1].startswith("✓ load model: sana on cuda (")


def test_bar_prints_about_ten_lines_and_reaches_total() -> None:
    reporter, buffer = _reporter()
    with reporter.bar("finetune", 100) as advance:
        for _ in range(100):
            advance("loss 0.5", 1)
    lines = [ln for ln in buffer.getvalue().splitlines() if "/100" in ln]
    assert 10 <= len(lines) <= 12
    assert lines[-1] == "finetune 100/100 loss 0.5"


def test_bar_on_a_terminal_draws_and_finishes() -> None:
    reporter, buffer = _reporter(terminal=True)
    with reporter.bar("generate", 4) as advance:
        for _ in range(4):
            advance("class rose", 1)
    assert "✓ generate: 4 steps" in buffer.getvalue()


def test_summary_lists_stages_paths_and_peak_vram(tmp_path: Path) -> None:
    reporter, buffer = _reporter()
    with reporter.stage("encode cache"):
        pass
    reporter.peak_vram_gb = 12.34
    reporter.summary({"adapter": tmp_path / "adapter"})
    summary = buffer.getvalue().split("summary\n")[1]
    assert "encode cache" in summary and "total" in summary
    assert str(tmp_path / "adapter") in summary
    assert "12.3 GB" in summary


def test_non_tty_output_has_no_control_sequences(tmp_path: Path) -> None:
    reporter, buffer = _reporter()
    with reporter.stage("load model", "sana on cpu"):
        pass
    with reporter.bar("finetune", 25) as advance:
        for _ in range(25):
            advance("loss 0.5", 1)
    reporter.summary({"adapter": tmp_path})
    assert "\x1b" not in buffer.getvalue() and "\r" not in buffer.getvalue()


def test_non_tty_bar_logs_near_ten_lines_for_any_total() -> None:
    reporter, buffer = _reporter()
    with reporter.bar("generate", 97) as advance:
        for _ in range(97):
            advance("class rose", 1)
    lines = [ln for ln in buffer.getvalue().splitlines() if "/97" in ln]
    assert len(lines) <= 11 and lines[-1] == "generate 97/97 class rose"


@pytest.mark.parametrize("terminal", [False, True])
def test_raising_bar_is_closed_and_not_marked_done(terminal: bool) -> None:
    reporter, buffer = _reporter(terminal=terminal)
    with pytest.raises(RuntimeError, match="boom"):
        with reporter.bar("finetune", 10) as advance:
            advance("loss 0.5", 1)
            raise RuntimeError("boom")
    with reporter.stage("generate"):
        pass
    out = buffer.getvalue()
    assert "✓ finetune" not in out and "✓ generate" in out
    if terminal:
        assert "\x1b[?25h" in out


@pytest.mark.parametrize("terminal", [False, True])
def test_raising_stage_is_not_marked_done(terminal: bool) -> None:
    reporter, buffer = _reporter(terminal=terminal)
    with pytest.raises(RuntimeError, match="boom"):
        with reporter.stage("load model"):
            raise RuntimeError("boom")
    with reporter.stage("generate"):
        pass
    out = buffer.getvalue()
    assert "✓ load model" not in out and "✓ generate" in out
