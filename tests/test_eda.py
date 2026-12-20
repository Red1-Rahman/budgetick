"""tests for the dataset exploratory summary."""

from __future__ import annotations

from pathlib import Path

from scripts.eda import EdaMetric, analyze_data, main


def _write_map(path: Path, rows: list[str]) -> None:
    text = f"type octile\nheight {len(rows)}\nwidth {len(rows[0])}\nmap\n" + "\n".join(rows) + "\n"
    path.write_text(text, encoding="utf-8")


def test_analyze_data_summarizes_map_and_scenario_metrics(tmp_path: Path) -> None:
    (tmp_path / "maps" / "dao").mkdir(parents=True)
    (tmp_path / "scenarios" / "dao").mkdir(parents=True)
    _write_map(tmp_path / "maps" / "dao" / "small.map", [".@", "G@"])
    _write_map(tmp_path / "maps" / "dao" / "large.map", ["...", "..."])
    (tmp_path / "scenarios" / "dao" / "small.map.scen").write_text(
        "version 1\n0\tsmall.map\t2\t2\t0\t0\t1\t0\t1.0\n1\tsmall.map\t2\t2\t0\t0\t0\t0\t0.0\n",
        encoding="utf-8",
    )
    (tmp_path / "manifest.csv").write_text(
        "family,kind,original_name,local_name,width,height\n"
        "dao,map,small.map,small.map,2,2\n"
        "dao,map,large.map,large.map,3,2\n"
        "dao,scen,small.map.scen,small.map.scen,,\n",
        encoding="utf-8",
    )

    metrics = analyze_data(tmp_path)
    by_name = {metric.metric: metric for metric in metrics}

    assert by_name["map_count"].mean == 2.0
    assert by_name["map_width_cells"].minimum == 2.0
    assert by_name["map_width_cells"].maximum == 3.0
    assert by_name["passable_percent_per_map"].mean == 75.0
    assert by_name["scenario_count"].mean == 2.0
    assert by_name["scenario_optimal_length"].median == 0.5
    assert by_name["scenario_optimal_length"].p95 == 0.95
    assert by_name["coincident_endpoints_per_scenario"].total == 1.0
    assert by_name["scenario_count_per_bucket"].total == 2.0


def test_main_emits_csv_without_blank_lines(monkeypatch, capsys) -> None:
    metric = EdaMetric("dao", "map_count", 1, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    monkeypatch.setattr("scripts.eda.analyze_data", lambda _data_root: [metric])

    main()

    assert "\r" not in capsys.readouterr().out
