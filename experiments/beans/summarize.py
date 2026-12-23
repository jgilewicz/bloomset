import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.figure import Figure
from scipy import stats

from experiments.beans.constants import ALPHA, ARMS

COMPARISONS = ("original", "classic")


class Summary:
    def __init__(self, results: Path) -> None:
        self.results = results
        runs = [
            json.loads(path.read_text(encoding="utf-8"))
            for path in sorted(results.glob("*-fold*.json"))
        ]
        if not runs:
            raise ValueError(
                f"no run JSONs (*-fold*.json) in {results}; "
                "run experiments.beans.run first"
            )
        self.variants: dict[str, dict[str, Any]] = {}
        for variant in sorted({run["variant"] for run in runs}):
            mine = sorted(
                (r for r in runs if r["variant"] == variant),
                key=lambda r: r["fold"],
            )
            self.variants[variant] = self._summarize_variant(mine)

    def write(self) -> None:
        (self.results / "results.json").write_text(
            json.dumps(self.variants, indent=2) + "\n", encoding="utf-8"
        )
        (self.results / "results.md").write_text(
            self._markdown(), encoding="utf-8"
        )
        self._chart().savefig(self.results / "results.png", dpi=150)

    @staticmethod
    def _summarize_variant(runs: list[dict[str, Any]]) -> dict[str, Any]:
        scores = {arm: [run["accuracies"][arm] for run in runs] for arm in ARMS}
        summary: dict[str, Any] = {
            "n_folds": len(runs),
            "arms": {
                arm: {
                    "mean": float(np.mean(values)),
                    "std": float(np.std(values, ddof=1))
                    if len(values) > 1
                    else None,
                    "values": values,
                }
                for arm, values in scores.items()
            },
            "ttests": {},
        }
        for other in COMPARISONS:
            test = stats.ttest_rel(scores["synthetic"], scores[other])
            p_value = None if math.isnan(test.pvalue) else float(test.pvalue)
            summary["ttests"][other] = {
                "t": None
                if math.isnan(test.statistic)
                else float(test.statistic),
                "p": p_value,
                "significant": p_value is not None and p_value < ALPHA,
            }
        return summary

    def _markdown(self) -> str:
        rows = [
            "| variant | folds | original | classic | synthetic "
            "| p (syn vs orig) | p (syn vs classic) |",
            "|---|---|---|---|---|---|---|",
        ]
        for variant, data in self.variants.items():
            cells = [self._format_arm(data["arms"][arm]) for arm in ARMS] + [
                self._format_p(data["ttests"][o]) for o in COMPARISONS
            ]
            rows.append(
                f"| {variant} | {data['n_folds']} | " + " | ".join(cells) + " |"
            )
        rows.append("")
        rows.append(f"Paired t-test, `*` = p < {ALPHA}.")
        return "\n".join(rows) + "\n"

    @staticmethod
    def _format_arm(arm: dict[str, Any]) -> str:
        std = "n/a" if arm["std"] is None else f"{arm['std']:.3f}"
        return f"{arm['mean']:.3f} ± {std}"

    @staticmethod
    def _format_p(test: dict[str, Any]) -> str:
        if test["p"] is None:
            return "n/a"
        return f"{test['p']:.3f}{'*' if test['significant'] else ''}"

    def _chart(self) -> Figure:
        figure = Figure(figsize=(6, 4))
        axes = figure.subplots()
        width = 0.8 / len(ARMS)
        for i, arm in enumerate(ARMS):
            means = [d["arms"][arm]["mean"] for d in self.variants.values()]
            errors = [
                d["arms"][arm]["std"] or 0.0 for d in self.variants.values()
            ]
            positions = [x + i * width for x in range(len(self.variants))]
            axes.bar(positions, means, width, yerr=errors, label=arm, capsize=3)
        axes.set_xticks(
            [x + width for x in range(len(self.variants))],
            list(self.variants),
        )
        axes.set_ylabel("test accuracy")
        axes.set_ylim(0, 1)
        axes.legend()
        figure.tight_layout()
        return figure


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    Summary(parser.parse_args().results).write()


if __name__ == "__main__":
    main()
