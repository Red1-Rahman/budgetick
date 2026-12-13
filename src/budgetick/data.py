# src/budgetick/data.py
"""Read Moving AI Lab .map and .scen files and the data manifest.

This module acts as a strict data parser, translating raw text files from disk
into validated, immutable Python objects (`GridMap`, `Scenario`, `ManifestEntry`).
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from budgetick._types import BoolArray

__all__ = [
    "GridMap",
    "ManifestEntry",
    "Scenario",
    "load_map",
    "load_scenarios",
    "make_synthetic_map",
    "read_manifest",
]

# passable and blocked characters from data/readme.md. W (water) counts as blocked here.
_PASSABLE = np.frombuffer(b".GS", dtype=np.uint8)
_KNOWN = np.frombuffer(b".GS@OTW", dtype=np.uint8)
_HEADER_LINES = 4
_SCENARIO_FIELDS = 9


@dataclass(frozen=True, slots=True)
class GridMap:
    """one map file: its name, size and passable cells."""

    name: str
    width: int
    height: int
    passable: BoolArray


@dataclass(frozen=True, slots=True)
class Scenario:
    """one start and goal problem from a .scen file."""

    bucket: str
    map_name: str
    width: int
    height: int
    start: tuple[int, int]
    goal: tuple[int, int]
    optimal_length: float


@dataclass(frozen=True, slots=True)
class ManifestEntry:
    """one row of data/manifest.csv. width and height are empty for scenario rows."""

    family: str
    kind: Literal["map", "scen"]
    local_name: str
    width: int | None
    height: int | None


def _header_value(line: str, key: str, path: Path) -> int:
    parts = line.split()
    if len(parts) != 2 or parts[0] != key:
        raise ValueError(f"{path}: expected '{key} <number>'")
    try:
        value = int(parts[1])
    except ValueError as error:
        raise ValueError(f"{path}: {key} must be a whole number") from error
    if value <= 0:
        raise ValueError(f"{path}: {key} must be positive, got {value}")
    return value


def load_map(path: Path) -> GridMap:
    """Read a moving ai .map file into a passable grid."""
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) < _HEADER_LINES:
        raise ValueError(f"{path}: map file needs a four line header")
    if lines[0].strip() != "type octile":
        raise ValueError(f"{path}: first line must be 'type octile'")
    height = _header_value(lines[1], "height", path)
    width = _header_value(lines[2], "width", path)
    if lines[3].strip() != "map":
        raise ValueError(f"{path}: fourth line must be 'map'")
    rows = lines[_HEADER_LINES:]
    if len(rows) != height:
        raise ValueError(f"{path}: header says height {height}, found {len(rows)} rows")
    if any(len(row) != width for row in rows):
        raise ValueError(f"{path}: every row must be {width} characters wide")
    flat = np.frombuffer("".join(rows).encode("ascii"), dtype=np.uint8)
    cells = flat.reshape((height, width))
    unknown = set(np.unique(cells).tolist()) - set(_KNOWN.tolist())
    if unknown:
        chars = ", ".join(repr(chr(code)) for code in sorted(unknown))
        raise ValueError(f"{path}: unknown terrain {chars}")
    passable = np.isin(cells, _PASSABLE)
    name = path.name.removesuffix(".map")
    return GridMap(name=name, width=width, height=height, passable=passable)


def _parse_scenario(line: str, path: Path, number: int) -> Scenario:
    fields = line.split()
    if len(fields) != _SCENARIO_FIELDS:
        raise ValueError(f"{path}:{number}: expected {_SCENARIO_FIELDS} fields")
    try:
        width, height, start_x, start_y, goal_x, goal_y = (int(v) for v in fields[2:8])
        optimal_length = float(fields[8])
    except ValueError as error:
        raise ValueError(f"{path}:{number}: fields 3 to 9 must be numbers") from error
    if width <= 0 or height <= 0:
        raise ValueError(f"{path}:{number}: width and height must be positive")
    if not (0 <= start_x < width and 0 <= start_y < height):
        raise ValueError(f"{path}:{number}: start ({start_x}, {start_y}) is off the map")
    if not (0 <= goal_x < width and 0 <= goal_y < height):
        raise ValueError(f"{path}:{number}: goal ({goal_x}, {goal_y}) is off the map")
    if not math.isfinite(optimal_length) or optimal_length < 0:
        raise ValueError(f"{path}:{number}: optimal length must be finite and non-negative")
    return Scenario(
        bucket=fields[0],
        map_name=fields[1],
        width=width,
        height=height,
        start=(start_x, start_y),
        goal=(goal_x, goal_y),
        optimal_length=optimal_length,
    )


def _check_version(line: str, path: Path) -> None:
    parts = line.split()
    if len(parts) != 2 or parts[0] != "version":
        raise ValueError(f"{path}: first line must be 'version 1'")
    try:
        version = float(parts[1])
    except ValueError as error:
        raise ValueError(f"{path}: unsupported scenario version {parts[1]!r}") from error
    if version != 1.0:
        raise ValueError(f"{path}: unsupported scenario version {parts[1]!r}")


def load_scenarios(path: Path) -> list[Scenario]:
    """Read a moving ai .scen file into a list of problems."""
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines:
        raise ValueError(f"{path}: scenario file is empty")
    _check_version(lines[0], path)
    return [_parse_scenario(line, path, number) for number, line in enumerate(lines[1:], start=2)]


def _optional_int(value: str) -> int | None:
    return int(value) if value else None


def make_synthetic_map(width: int, height: int, obstacle_density: float, seed: int) -> GridMap:
    """Return a random passable grid with the requested obstacle density.

    A cell is blocked when a fixed-seed uniform draw falls below
    ``obstacle_density``, so the same seed always returns the same map.
    Connectivity between passable cells is not guaranteed.
    """
    if width <= 0:
        raise ValueError(f"width must be positive, got {width}")
    if height <= 0:
        raise ValueError(f"height must be positive, got {height}")
    if not 0.0 <= obstacle_density <= 1.0:
        raise ValueError(f"obstacle_density must be in [0, 1], got {obstacle_density}")
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")
    rng = np.random.default_rng(seed)
    passable = rng.random((height, width)) >= obstacle_density
    return GridMap(name="synthetic", width=width, height=height, passable=passable)


def read_manifest(path: Path) -> list[ManifestEntry]:
    """Read data/manifest.csv into typed entries."""
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    entries = []
    for row in rows:
        kind = row["kind"]
        if kind == "map":
            entry_kind: Literal["map", "scen"] = "map"
        elif kind == "scen":
            entry_kind = "scen"
        else:
            raise ValueError(f"{path}: unknown kind {kind!r}, expected 'map' or 'scen'")
        entries.append(
            ManifestEntry(
                family=row["family"],
                kind=entry_kind,
                local_name=row["local_name"],
                width=_optional_int(row["width"]),
                height=_optional_int(row["height"]),
            )
        )
    return entries
