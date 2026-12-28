"""Compare expression-model metric files and write JSON/Markdown summaries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from common.labels import LABELS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        action="append",
        required=True,
        metavar="NAME=METRICS_JSON",
        help="Named metrics file; repeat for multiple runs.",
    )
    parser.add_argument("--baseline", default=None, help="Run name used for deltas.")
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def load_runs(values: list[str]) -> dict[str, dict[str, Any]]:
    runs: dict[str, dict[str, Any]] = {}
    for value in values:
        name, separator, path_value = value.partition("=")
        if not separator or not name or not path_value:
            raise ValueError(f"Expected NAME=METRICS_JSON, received: {value}")
        path = Path(path_value)
        with path.open(encoding="utf-8") as stream:
            metrics = json.load(stream)
        runs[name] = metrics
    return runs


def render_markdown(
    runs: dict[str, dict[str, Any]],
    baseline_name: str,
) -> str:
    baseline = runs[baseline_name]
    lines = [
        "# Expression Model Comparison",
        "",
        "The official FER-2013 test split is identical for every run.",
        "",
        "## Core metrics",
        "",
        "| Run | Accuracy | Accuracy delta | Macro-F1 | Macro-F1 delta | Weighted-F1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, metrics in runs.items():
        lines.append(
            "| {name} | {accuracy:.4f} | {accuracy_delta:+.4f} | "
            "{macro_f1:.4f} | {macro_delta:+.4f} | {weighted_f1:.4f} |".format(
                name=name,
                accuracy=metrics["accuracy"],
                accuracy_delta=metrics["accuracy"] - baseline["accuracy"],
                macro_f1=metrics["macro_f1"],
                macro_delta=metrics["macro_f1"] - baseline["macro_f1"],
                weighted_f1=metrics["weighted_f1"],
            )
        )

    lines.extend(
        [
            "",
            "## Per-class F1",
            "",
            "| Run | " + " | ".join(LABELS) + " |",
            "| --- | " + " | ".join("---:" for _ in LABELS) + " |",
        ]
    )
    for name, metrics in runs.items():
        values = [metrics["per_class"][label]["f1"] for label in LABELS]
        lines.append(f"| {name} | " + " | ".join(f"{value:.4f}" for value in values) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    runs = load_runs(args.run)
    baseline_name = args.baseline or next(iter(runs))
    if baseline_name not in runs:
        raise ValueError(f"Unknown baseline run: {baseline_name}")

    summary = {
        "baseline": baseline_name,
        "runs": {
            name: {
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"],
                "weighted_f1": metrics["weighted_f1"],
                "accuracy_delta": metrics["accuracy"] - runs[baseline_name]["accuracy"],
                "macro_f1_delta": metrics["macro_f1"] - runs[baseline_name]["macro_f1"],
                "per_class_f1": {
                    label: metrics["per_class"][label]["f1"] for label in LABELS
                },
            }
            for name, metrics in runs.items()
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "comparison.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2)
    (args.output_dir / "comparison.md").write_text(
        render_markdown(runs, baseline_name),
        encoding="utf-8",
    )
    print(args.output_dir / "comparison.md")


if __name__ == "__main__":
    main()
