"""tests for the benchmark harness."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from budgetick.harness import (
    BenchmarkRow,
    BenchmarkSpec,
    HardwareInfo,
    _background_load,
    hardware_info,
    run_repeats,
    write_results,
)


def _spec(**changes: object) -> BenchmarkSpec:
    values: dict[str, object] = {
        "experiment": "e1",
        "backend": "serial",
        "workers": 1,
        "input_size": 4,
        "seed": 7,
        "warmup": 2,
        "repeats": 30,
    }
    values.update(changes)
    return BenchmarkSpec(**values)


def _hardware() -> HardwareInfo:
    return HardwareInfo(
        machine_id="test-machine",
        cpu_model="test-cpu",
        physical_cores=4,
        logical_cores=8,
        memory_bytes=16_000_000_000,
        os_name="test-os",
        python_version="3.12.0",
        numpy_version="2.0.0",
        numba_version="0.60.0",
        numba_threading_layer="workqueue",
        power_plan="test-plan",
        numba_num_threads=8,
        numba_boundscheck=False,
        numba_debug=False,
    )


def test_run_repeats_times_each_phase_and_skips_warmup():
    times = iter(range(180))
    order: list[str] = []

    def clock() -> int:
        return next(times)

    def setup() -> int:
        order.append("setup")
        return 1

    def compute(value: int) -> object:
        order.append("compute")
        return value

    def teardown(value: int) -> None:
        order.append("teardown")

    rows = run_repeats(_spec(), setup, compute, teardown, clock)

    assert order == ["setup", "compute", "teardown"] * 32
    assert len(rows) == 30
    assert [row.repeat for row in rows] == list(range(30))
    assert [row.setup_ns for row in rows] == [1] * 30
    assert [row.compute_ns for row in rows] == [1] * 30
    assert [row.teardown_ns for row in rows] == [1] * 30
    assert rows[0].experiment == "e1"
    assert rows[0].backend == "serial"
    assert rows[0].workers == 1
    assert rows[0].input_size == 4
    assert rows[0].seed == 7


def test_run_repeats_records_background_load(monkeypatch):
    monkeypatch.setattr("budgetick.harness._background_load", lambda: 42.5)
    times = iter(range(180))

    def clock() -> int:
        return next(times)

    rows = run_repeats(_spec(), lambda: 1, lambda value: value, lambda value: None, clock)

    assert [row.background_cpu_percent for row in rows] == [42.5] * 30


def test_background_load_is_sampled_from_the_system():
    assert _background_load() >= 0.0


def test_run_repeats_without_warmup_records_all_rows():
    times = iter(range(180))

    def clock() -> int:
        return next(times)

    rows = run_repeats(
        _spec(warmup=0),
        lambda: None,
        lambda _: None,
        lambda _: None,
        clock,
    )

    assert len(rows) == 30
    assert rows[0].setup_ns == 1
    assert rows[0].compute_ns == 1
    assert rows[0].teardown_ns == 1


@pytest.mark.parametrize("warmup", [0, 1])
def test_run_repeats_tears_down_when_compute_fails(warmup: int) -> None:
    calls: list[str] = []

    def setup() -> int:
        calls.append("setup")
        return 1

    def compute(value: int) -> None:
        calls.append("compute")
        raise RuntimeError("compute failed")

    def teardown(value: int) -> None:
        calls.append("teardown")

    with pytest.raises(RuntimeError, match="compute failed"):
        run_repeats(_spec(warmup=warmup), setup, compute, teardown)

    assert calls == ["setup", "compute", "teardown"]


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("experiment", "", "experiment"),
        ("workers", 0, "workers"),
        ("input_size", -1, "input_size"),
        ("seed", -1, "seed"),
        ("warmup", -1, "warmup"),
        ("repeats", 29, "repeats"),
    ],
)
def test_benchmark_spec_rejects_invalid_values(field: str, value: object, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _spec(**{field: value})


def test_benchmark_spec_accepts_zero_seed_and_warmup():
    spec = _spec(seed=0, warmup=0)

    assert spec.seed == 0
    assert spec.warmup == 0


def test_hardware_info_has_required_facts():
    info = hardware_info()

    assert info.machine_id
    assert info.cpu_model
    assert info.physical_cores >= 0
    assert info.logical_cores >= 1
    assert info.memory_bytes > 0
    assert info.os_name
    assert info.python_version
    assert info.numpy_version
    assert info.numba_version
    assert info.numba_threading_layer
    assert info.power_plan
    assert info.numba_num_threads >= 1
    assert isinstance(info.numba_boundscheck, bool)
    assert isinstance(info.numba_debug, bool)


def test_write_results_writes_csv_and_metadata(tmp_path: Path):
    row = BenchmarkRow(
        experiment="e1",
        backend="serial",
        workers=1,
        input_size=4,
        repeat=0,
        seed=7,
        background_cpu_percent=12.5,
        setup_ns=10,
        compute_ns=20,
        teardown_ns=30,
    )
    csv_path = tmp_path / "raw" / "run.csv"
    metadata_path = tmp_path / "raw" / "run.metadata.json"

    write_results([row], _hardware(), csv_path, metadata_path)

    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    assert reader.fieldnames == [
        "experiment",
        "backend",
        "workers",
        "input_size",
        "repeat",
        "seed",
        "background_cpu_percent",
        "setup_ns",
        "compute_ns",
        "teardown_ns",
    ]
    assert rows == [
        {
            "experiment": "e1",
            "backend": "serial",
            "workers": "1",
            "input_size": "4",
            "repeat": "0",
            "seed": "7",
            "background_cpu_percent": "12.5",
            "setup_ns": "10",
            "compute_ns": "20",
            "teardown_ns": "30",
        }
    ]
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata == {
        "machine_id": "test-machine",
        "cpu_model": "test-cpu",
        "physical_cores": 4,
        "logical_cores": 8,
        "memory_bytes": 16_000_000_000,
        "os_name": "test-os",
        "python_version": "3.12.0",
        "numpy_version": "2.0.0",
        "numba_version": "0.60.0",
        "numba_threading_layer": "workqueue",
        "power_plan": "test-plan",
        "numba_num_threads": 8,
        "numba_boundscheck": False,
        "numba_debug": False,
    }


def test_write_results_writes_header_when_no_rows(tmp_path: Path):
    csv_path = tmp_path / "run.csv"
    metadata_path = tmp_path / "run.metadata.json"

    write_results([], _hardware(), csv_path, metadata_path)

    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == [
            "experiment",
            "backend",
            "workers",
            "input_size",
            "repeat",
            "seed",
            "background_cpu_percent",
            "setup_ns",
            "compute_ns",
            "teardown_ns",
        ]
        assert list(reader) == []
    assert metadata_path.is_file()
