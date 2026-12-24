import math
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    ProgressColumn,
    SpinnerColumn,
    Task,
    TextColumn,
    TimeRemainingColumn,
)
from rich.text import Text

from bloomset.constants import (
    NON_TTY_LINES_PER_BAR,
    PROGRESS_REFRESH_PER_SECOND,
)


@dataclass
class Stage:
    name: str
    detail: str = ""

    @property
    def label(self) -> str:
        return f"{self.name}: {self.detail}" if self.detail else self.name


class _Speed(ProgressColumn):
    def render(self, task: Task) -> Text:
        speed = task.finished_speed or task.speed
        return Text("-- it/s" if speed is None else f"{speed:.2f} it/s")


class Reporter:
    def __init__(self, console: Console | None = None) -> None:
        self.console = console or Console()
        self.peak_vram_gb: float | None = None
        self._timings: list[tuple[str, float]] = []

    @contextmanager
    def stage(
        self, name: str, detail: str = ""
    ) -> Generator[Stage, None, None]:
        stage = Stage(name, detail)
        start = time.perf_counter()
        if self.console.is_terminal:
            with self.console.status(stage.label):
                yield stage
        else:
            self._line(f"{stage.label} ...")
            yield stage
        self._finish(stage, time.perf_counter() - start)

    @contextmanager
    def bar(
        self, name: str, total: int, unit: str = "steps"
    ) -> Generator[Callable[[str, int], None], None, None]:
        stage = Stage(name, f"{total} {unit}")
        start = time.perf_counter()
        interactive = self.console.is_terminal
        progress = Progress(
            SpinnerColumn(),
            TextColumn("{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TextColumn("{task.fields[info]}"),
            _Speed(),
            TimeRemainingColumn(),
            console=self.console,
            refresh_per_second=PROGRESS_REFRESH_PER_SECOND,
            transient=True,
            disable=not interactive,
        )
        every = max(1, math.ceil(total / NON_TTY_LINES_PER_BAR))
        completed = 0
        with progress:
            task = progress.add_task(name, total=total, info="")

            def advance(info: str, n: int = 1) -> None:
                nonlocal completed
                progress.update(task, advance=n, info=info)
                completed += n
                crossed = completed // every > (completed - n) // every
                if not interactive and (crossed or completed == total):
                    self._line(f"{name} {completed}/{total} {info}")

            yield advance
        self._finish(stage, time.perf_counter() - start)

    def summary(self, paths: dict[str, Path]) -> None:
        total = sum(seconds for _, seconds in self._timings)
        self._line("summary")
        rows = [(name, self._format(sec)) for name, sec in self._timings]
        rows.append(("total", self._format(total)))
        rows.extend((label, str(path)) for label, path in paths.items())
        if self.peak_vram_gb is not None:
            rows.append(("peak vram", f"{self.peak_vram_gb:.1f} GB"))
        width = max(len(label) for label, _ in rows) + 2
        for label, value in rows:
            self._line(f"  {label:<{width}}{value}")

    def reset(self) -> None:
        self._timings.clear()
        self.peak_vram_gb = None

    def _finish(self, stage: Stage, seconds: float) -> None:
        self._timings.append((stage.name, seconds))
        self._line(f"✓ {stage.label} ({self._format(seconds)})", "green")

    def _line(self, text: str, style: str | None = None) -> None:
        self.console.print(
            text, style=style, markup=False, highlight=False, soft_wrap=True
        )

    @staticmethod
    def _format(seconds: float) -> str:
        minutes, rest = divmod(seconds, 60)
        return f"{int(minutes)}m{rest:04.1f}s" if minutes else f"{rest:.1f}s"
