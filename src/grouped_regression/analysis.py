"""Paired regression losses and a group-level bootstrap."""

import csv
import math
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

COLUMNS = ("sample_id", "group_id", "fold", "target", "baseline", "candidate")
METRICS = ("row_mae", "row_rmse", "group_mae", "group_rmse")


@dataclass
class Group:
    fold: str
    size: int = 0
    base_absolute: float = 0.0
    candidate_absolute: float = 0.0
    base_squared: float = 0.0
    candidate_squared: float = 0.0

    def add(self, target: float, baseline: float, candidate: float) -> None:
        first, second = abs(baseline - target), abs(candidate - target)
        self.size += 1
        self.base_absolute += first
        self.candidate_absolute += second
        self.base_squared += first * first
        self.candidate_squared += second * second
        if not math.isfinite(self.base_squared) or not math.isfinite(self.candidate_squared):
            raise ValueError("squared errors exceed the finite numeric range")

    def sums(self) -> tuple[float, float, float, float]:
        return (
            self.base_absolute,
            self.candidate_absolute,
            self.base_squared,
            self.candidate_squared,
        )


def read_groups(path: Path) -> dict[str, Group]:
    groups: dict[str, Group] = {}
    samples = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        header = reader.fieldnames or []
        if len(header) != len(set(header)) or set(COLUMNS).difference(header):
            raise ValueError("expected unique CSV columns including " + ", ".join(COLUMNS))
        for row in reader:
            where = f"CSV line {reader.line_num}"
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"{where}: row has a different number of fields than the header")
            sample, name, fold = (row[key].strip() for key in COLUMNS[:3])
            if not all((sample, name, fold)):
                raise ValueError(f"{where}: sample, group and fold identifiers are required")
            if sample in samples:
                raise ValueError(f"{where}: duplicate sample identifier {sample!r}")
            samples.add(sample)
            group = groups.setdefault(name, Group(fold))
            if group.fold != fold:
                raise ValueError(
                    f"{where}: group {name!r} occurs in folds {group.fold!r} and {fold!r}"
                )
            try:
                target, baseline, candidate = (float(row[key]) for key in COLUMNS[3:])
                if not all(map(math.isfinite, (target, baseline, candidate))):
                    raise ValueError("predictions and targets must be finite")
                group.add(target, baseline, candidate)
            except ValueError as error:
                raise ValueError(f"{where}: {error}") from error
    if len(groups) < 2 or len({item.fold for item in groups.values()}) < 2:
        raise ValueError("at least two groups in different folds are required")
    return dict(sorted(groups.items()))


def summarise(groups: list[Group]) -> dict[str, tuple[float, float]]:
    # Sum group totals for the row-weighted view and group means for the group-weighted view.
    rows = sum(group.size for group in groups)
    raw = [group.sums() for group in groups]
    means = [tuple(value / group.size for value in group.sums()) for group in groups]
    row = tuple(math.fsum(values) / rows for values in zip(*raw))
    equal_group = tuple(math.fsum(values) / len(groups) for values in zip(*means))
    return {
        "row_mae": row[:2],
        "row_rmse": (math.sqrt(row[2]), math.sqrt(row[3])),
        "group_mae": equal_group[:2],
        "group_rmse": (math.sqrt(equal_group[2]), math.sqrt(equal_group[3])),
    }


def quantile(ordered: list[float], probability: float) -> float:
    point = probability * (len(ordered) - 1)
    lower = math.floor(point)
    upper = math.ceil(point)
    weight = point - lower
    return (1 - weight) * ordered[lower] + weight * ordered[upper]


def compare(groups: dict[str, Group], draws: int, seed: int, level: float) -> dict:
    ordered = list(groups.values())
    point = summarise(ordered)
    deltas = {metric: [] for metric in METRICS}
    rng = random.Random(seed)
    for _ in range(draws):
        # Each sampled group supplies both models' errors and all its rows.
        replicate = summarise(rng.choices(ordered, k=len(ordered)))
        for metric, (baseline, candidate) in replicate.items():
            deltas[metric].append(candidate - baseline)
    tail = (1 - level) / 2
    comparisons = {}
    for metric, (baseline, candidate) in point.items():
        values = sorted(deltas[metric])
        comparisons[metric] = {
            "baseline": baseline,
            "candidate": candidate,
            "delta_candidate_minus_baseline": candidate - baseline,
            "percentile_interval": [quantile(values, tail), quantile(values, 1 - tail)],
        }
    folds = defaultdict(list)
    for group in ordered:
        folds[group.fold].append(group)
    return {
        "rows": sum(group.size for group in ordered),
        "groups": len(groups),
        "folds": len(folds),
        "bootstrap": {"draws": draws, "seed": seed, "confidence_level": level},
        "metrics": comparisons,
        "by_fold": {
            fold: {
                "rows": sum(group.size for group in members),
                "groups": len(members),
                "metrics": summarise(members),
            }
            for fold, members in sorted(folds.items())
        },
    }
