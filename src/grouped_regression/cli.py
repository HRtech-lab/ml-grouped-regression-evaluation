"""Run a paired comparison and write its results."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .analysis import compare, read_groups, summarise

LABELS = {
    "row_mae": "MAE, equal weight per row",
    "row_rmse": "RMSE, equal weight per row",
    "group_mae": "MAE, equal weight per group",
    "group_rmse": "RMSE, equal weight per group",
}


def markdown(summary: dict) -> str:
    bootstrap = summary["bootstrap"]
    text = [
        "# Grouped Regression Evaluation for Machine Learning",
        "",
        f"{summary['rows']:,} predictions · {summary['groups']:,} groups · "
        f"{summary['folds']:,} folds",
        "",
        f"{bootstrap['draws']:,} paired group resamples. "
        "A negative difference favours the candidate.",
        "",
        "| Metric | Baseline | Candidate | Difference | "
        f"{bootstrap['confidence_level']:.1%} interval |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for metric, result in summary["metrics"].items():
        lower, upper = result["percentile_interval"]
        text.append(
            f"| {LABELS[metric]} | {result['baseline']:.5g} | {result['candidate']:.5g} | "
            f"{result['delta_candidate_minus_baseline']:+.5g} | [{lower:+.5g}, {upper:+.5g}] |"
        )
    text.extend(
        (
            "",
            "Intervals describe variability across groups for the supplied predictions. "
            "Training and split variability are outside their scope.",
            "",
        )
    )
    return "\n".join(text)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="grouped-regression", description=__doc__)
    parser.add_argument("predictions", type=Path, help="CSV with paired predictions")
    parser.add_argument("--output", type=Path, required=True, help="new output directory")
    parser.add_argument("--draws", type=int, default=2000, help="paired resamples [2000]")
    parser.add_argument("--seed", type=int, default=7351, help="bootstrap seed [7351]")
    parser.add_argument("--confidence", type=float, default=0.95, help="interval level [0.95]")
    options = parser.parse_args(argv)
    if not 100 <= options.draws <= 100_000:
        parser.error("--draws must be between 100 and 100000")
    if not 0 < options.confidence < 1:
        parser.error("--confidence must be between 0 and 1")
    output = options.output.absolute()
    if output.exists() or output.is_symlink():
        parser.error(f"output already exists: {output}")
    try:
        groups = read_groups(options.predictions)
        summary = compare(groups, options.draws, options.seed, options.confidence)
        with TemporaryDirectory(prefix=".grouped-regression-", dir=output.parent) as directory:
            stage = Path(directory) / "results"
            stage.mkdir()
            (stage / "summary.json").write_text(
                json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
            (stage / "report.md").write_text(markdown(summary), encoding="utf-8")
            with (stage / "groups.tsv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
                writer.writerow(
                    (
                        "group_id",
                        "fold",
                        "rows",
                        "baseline_mae",
                        "candidate_mae",
                        "baseline_rmse",
                        "candidate_rmse",
                    )
                )
                for name, group in groups.items():
                    result = summarise([group])
                    writer.writerow(
                        (name, group.fold, group.size, *result["row_mae"], *result["row_rmse"])
                    )
            stage.rename(output)
    except (OSError, ValueError, OverflowError, csv.Error) as error:
        parser.exit(2, f"grouped-regression: {error}\n")
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
