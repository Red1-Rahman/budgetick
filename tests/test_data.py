"""tests for reading .map, .scen and manifest files."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from budgetick.data import load_map, load_scenarios, read_manifest

_DATA = Path(__file__).resolve().parent.parent / "data"
_NEEDS_DATA = pytest.mark.skipif(
    not (_DATA / "manifest.csv").is_file(), reason="downloaded data files are missing"
)


def _write_map(tmp_path: Path, rows: list[str], header_height: int | None = None) -> Path:
    height = len(rows) if header_height is None else header_height
    text = f"type octile\nheight {height}\nwidth {len(rows[0])}\nmap\n" + "\n".join(rows) + "\n"
    path = tmp_path / "test.map"
    path.write_text(text, encoding="utf-8")
    return path


def test_load_map_reads_terrain(tmp_path):
    path = _write_map(tmp_path, [".GS", "@TW"])

    grid = load_map(path)

    assert grid.name == "test"
    assert (grid.width, grid.height) == (3, 2)
    assert grid.passable.dtype == np.bool_
    assert grid.passable.tolist() == [[True, True, True], [False, False, False]]


def test_load_map_rejects_unknown_terrain(tmp_path):
    path = _write_map(tmp_path, [".X"])

    with pytest.raises(ValueError, match="unknown terrain"):
        load_map(path)


def test_load_map_rejects_wrong_row_width(tmp_path):
    path = _write_map(tmp_path, [".G", "."])

    with pytest.raises(ValueError, match="characters wide"):
        load_map(path)


def test_load_map_rejects_wrong_height(tmp_path):
    path = _write_map(tmp_path, [".G"], header_height=2)

    with pytest.raises(ValueError, match="height"):
        load_map(path)


def test_load_map_rejects_bad_header(tmp_path):
    path = tmp_path / "bad.map"
    path.write_text("type grid\nheight 1\nwidth 1\nmap\n.\n", encoding="utf-8")

    with pytest.raises(ValueError, match="octile"):
        load_map(path)


def test_load_scenarios_reads_problems(tmp_path):
    path = tmp_path / "test.map.scen"
    path.write_text(
        "version 1\n0\ttest.map\t4\t3\t0\t0\t2\t1\t2.41421356\n",
        encoding="utf-8",
    )

    scenarios = load_scenarios(path)

    assert len(scenarios) == 1
    scenario = scenarios[0]
    assert scenario.bucket == "0"
    assert scenario.map_name == "test.map"
    assert (scenario.width, scenario.height) == (4, 3)
    assert scenario.start == (0, 0)
    assert scenario.goal == (2, 1)
    assert scenario.optimal_length == pytest.approx(2.41421356)


def test_load_scenarios_rejects_out_of_bounds_start(tmp_path):
    path = tmp_path / "test.map.scen"
    path.write_text("version 1\n0\ttest.map\t4\t3\t4\t0\t2\t1\t2.0\n", encoding="utf-8")

    with pytest.raises(ValueError, match="start"):
        load_scenarios(path)


def test_load_scenarios_accepts_spaces_and_version_1_0(tmp_path):
    path = tmp_path / "test.map.scen"
    path.write_text("version 1.0\n0 test.map 4 3 0 0 2 1 2.41421356\n", encoding="utf-8")

    scenarios = load_scenarios(path)

    assert len(scenarios) == 1
    assert scenarios[0].goal == (2, 1)


@pytest.mark.parametrize("header", ["version 2", "version x", "version", "version 1 2"])
def test_load_scenarios_rejects_bad_version(tmp_path, header):
    path = tmp_path / "test.map.scen"
    path.write_text(f"{header}\n0\ttest.map\t4\t3\t0\t0\t2\t1\t2.0\n", encoding="utf-8")

    with pytest.raises(ValueError, match="version"):
        load_scenarios(path)


@pytest.mark.parametrize("value", ["-1.0", "nan", "inf", "-inf"])
def test_load_scenarios_rejects_bad_optimal_length(tmp_path, value):
    path = tmp_path / "test.map.scen"
    path.write_text(f"version 1\n0\ttest.map\t4\t3\t0\t0\t2\t1\t{value}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="optimal length"):
        load_scenarios(path)


def test_load_scenarios_allows_zero_for_coincident_endpoints(tmp_path):
    path = tmp_path / "test.map.scen"
    path.write_text("version 1\n0\ttest.map\t4\t3\t1\t1\t1\t1\t0.0\n", encoding="utf-8")

    scenarios = load_scenarios(path)

    assert scenarios[0].optimal_length == 0.0


def test_read_manifest_reads_rows(tmp_path):
    path = tmp_path / "manifest.csv"
    path.write_text(
        "family,kind,original_name,local_name,width,height\n"
        "dao,map,Arena.map,arena.map,49,49\n"
        "dao,scen,arena.map.scen,arena.map.scen,,\n",
        encoding="utf-8",
    )

    entries = read_manifest(path)

    assert [(e.family, e.kind, e.local_name) for e in entries] == [
        ("dao", "map", "arena.map"),
        ("dao", "scen", "arena.map.scen"),
    ]
    assert (entries[0].width, entries[0].height) == (49, 49)
    assert (entries[1].width, entries[1].height) == (None, None)


@pytest.mark.data
@_NEEDS_DATA
def test_every_manifest_map_loads():
    entries = read_manifest(_DATA / "manifest.csv")

    maps = [entry for entry in entries if entry.kind == "map"]
    assert maps
    for entry in maps:
        grid = load_map(_DATA / "maps" / entry.family / entry.local_name)
        assert (grid.width, grid.height) == (entry.width, entry.height)
        assert grid.passable.shape == (entry.height, entry.width)
        assert grid.passable.any()


@pytest.mark.data
@_NEEDS_DATA
def test_every_manifest_scenario_loads():
    entries = read_manifest(_DATA / "manifest.csv")

    scenarios = [entry for entry in entries if entry.kind == "scen"]
    assert scenarios
    for entry in scenarios:
        problems = load_scenarios(_DATA / "scenarios" / entry.family / entry.local_name)
        assert problems
        for problem in problems:
            assert problem.map_name.lower() == entry.local_name.removesuffix(".scen")
            assert 0 <= problem.start[0] < problem.width
            assert 0 <= problem.start[1] < problem.height
            assert 0 <= problem.goal[0] < problem.width
            assert 0 <= problem.goal[1] < problem.height
            assert problem.optimal_length >= 0
