"""Print descriptive statistics for the tracked Moving AI map and scenario data."""

from __future__ import annotations

import csv
import statistics
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from budgetick.data import ManifestEntry, load_map, load_scenarios, read_manifest

_DATA = Path(__file__).resolve().parents[1] / "data"


@dataclass(frozen=True, slots=True)
class EdaMetric:
    """One descriptive-statistics row for a family and metric."""

    family: str
    metric: str
    observations: int
    total: float
    mean: float
    median: float
    p95: float
    minimum: float
    maximum: float


def _summarize(family: str, metric: str, values: list[float]) -> EdaMetric:
    if not values:
        raise ValueError(f"{family}: no observations for {metric}")
    ordered = sorted(values)
    p95 = (
        statistics.quantiles(ordered, n=100, method="inclusive")[94]
        if len(ordered) > 1
        else ordered[0]
    )
    return EdaMetric(
        family=family,
        metric=metric,
        observations=len(ordered),
        total=sum(ordered),
        mean=statistics.mean(ordered),
        median=statistics.median(ordered),
        p95=p95,
        minimum=ordered[0],
        maximum=ordered[-1],
    )


def _family_metrics(data_root: Path, family: str, entries: list[ManifestEntry]) -> list[EdaMetric]:
    map_entries = [entry for entry in entries if entry.kind == "map"]
    scenario_entries = [entry for entry in entries if entry.kind == "scen"]
    maps = [load_map(data_root / "maps" / family / entry.local_name) for entry in map_entries]
    scenario_files = [
        load_scenarios(data_root / "scenarios" / family / entry.local_name)
        for entry in scenario_entries
    ]
    scenarios = [scenario for file_scenarios in scenario_files for scenario in file_scenarios]
    values_by_metric = [
        ("map_count", [float(len(maps))]),
        ("map_width_cells", [float(grid.width) for grid in maps]),
        ("map_height_cells", [float(grid.height) for grid in maps]),
        ("map_area_cells", [float(grid.width * grid.height) for grid in maps]),
        ("passable_percent_per_map", [float(grid.passable.mean() * 100.0) for grid in maps]),
        ("scenario_count", [float(len(scenarios))]),
        ("scenario_optimal_length", [scenario.optimal_length for scenario in scenarios]),
        (
            "coincident_endpoints_per_scenario",
            [float(scenario.start == scenario.goal) for scenario in scenarios],
        ),
    ]
    metrics = [_summarize(family, name, values) for name, values in values_by_metric]
    bucket_counts = [
        float(count) for count in Counter(scenario.bucket for scenario in scenarios).values()
    ]
    metrics.append(_summarize(family, "scenario_count_per_bucket", bucket_counts))
    return metrics


def analyze_data(data_root: Path) -> list[EdaMetric]:
    """Summarize map structure, passability and scenario path lengths by family."""
    entries = read_manifest(data_root / "manifest.csv")
    metrics: list[EdaMetric] = []
    for family in sorted({entry.family for entry in entries}):
        family_entries = [entry for entry in entries if entry.family == family]
        metrics.extend(_family_metrics(data_root, family, family_entries))
    return metrics


def main() -> None:
    """Print the EDA metrics as CSV to standard output."""
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        ("family", "metric", "observations", "total", "mean", "median", "p95", "minimum", "maximum")
    )
    for metric in analyze_data(_DATA):
        writer.writerow(
            (
                metric.family,
                metric.metric,
                metric.observations,
                metric.total,
                metric.mean,
                metric.median,
                metric.p95,
                metric.minimum,
                metric.maximum,
            )
        )


if __name__ == "__main__":
    main()
