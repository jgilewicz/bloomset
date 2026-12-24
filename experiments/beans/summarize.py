import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.figure import Figure
from scipy import stats

from experiments.beans.constants import ALPHA, ARMS, COMPARISONS


class Summary:
    _FILENAME = re.compile(r"(?P<variant>.+)-fold(?P<fold>\d+)\.json")

    def __init__(self, results: Path) -> None:
        self.results = results
        by_variant: dict[str, dict[int, dict[str, Any]]] = {}
        for path in sorted(results.glob("*-fold[0-9]*.json")):
            match = self._FILENAME.fullmatch(path.name)
            if match is None:
                continue
            variant, fold = match["variant"], int(match["fold"])
            run = json.loads(path.read_text(encoding="utf-8"))
            if run["variant"] != variant or run["fold"] != fold:
                raise ValueError(
                    f"{path} holds variant {run['variant']!r} fold "
                    f"{run['fold']}, filename says {variant!r} fold {fold}"
                )
            by_variant.setdefault(variant, {})[fold] = run
        if not by_variant:
            raise ValueError(
                f"no run JSONs (<variant>-fold<k>.json) in {results}; "
                "run experiments.beans.run first"
            )
        self.variants: dict[str, dict[str, Any]] = {
            variant: self._summarize_variant(variant, by_variant[variant])
            for variant in sorted(by_variant)
        }

    def write(self) -> None:
        (self.results / "results.json").write_text(
            json.dumps(self.variants, indent=2) + "\n", encoding="utf-8"
        )
        (self.results / "results.md").write_text(
            self._markdown(), encoding="utf-8"
        )
        self._chart().savefig(self.results / "results.png", dpi=150)

    @staticmethod
    def _summarize_variant(
        variant: str, by_fold: dict[int, dict[str, Any]]
    ) -> dict[str, Any]:
        runs = [by_fold[fold] for fold in sorted(by_fold)]
        configs = [json.dumps(run["config"], sort_keys=True) for run in runs]
        if len(set(configs)) > 1:
            raise ValueError(
                f"{variant}: folds were run with different configs, "
                "rerun them with the same settings"
            )
        expected = set(range(runs[0]["config"]["n_folds"]))
        if set(by_fold) != expected:
            raise ValueError(
                f"{variant}: found folds {sorted(by_fold)}, expected "
                f"{sorted(expected)}, rerun the missing ones first"
            )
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
        for arm, baseline in COMPARISONS:
            test = stats.ttest_rel(scores[arm], scores[baseline])
            t_stat = Summary._finite(test.statistic)
            p_value = Summary._finite(test.pvalue)
            summary["ttests"][f"{arm}_vs_{baseline}"] = {
                "t": t_stat,
                "p": p_value,
                "significant": p_value is not None and p_value < ALPHA,
            }
        return summary

    @staticmethod
    def _finite(value: float) -> float | None:
        return float(value) if math.isfinite(value) else None

    def _markdown(self) -> str:
        headers = [
            "variant",
            "folds",
            *ARMS,
            *(f"p ({a} vs {b})" for a, b in COMPARISONS),
        ]
        rows = [
            "| " + " | ".join(headers) + " |",
            "|" + "---|" * len(headers),
        ]
        for variant, data in self.variants.items():
            cells = [self._format_arm(data["arms"][arm]) for arm in ARMS] + [
                self._format_p(data["ttests"][f"{a}_vs_{b}"])
                for a, b in COMPARISONS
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
            [
                x + (len(ARMS) - 1) * width / 2
                for x in range(len(self.variants))
            ],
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
