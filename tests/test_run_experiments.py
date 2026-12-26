"""tests for the experiment runner (scripts/run_experiments.py)."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

_ROOT = Path(__file__).resolve().parent.parent
_SCRIPT = _ROOT / "scripts" / "run_experiments.py"


def _entry(**fields: object) -> dict[str, object]:
    """One experiment block with defaults a test can override by keyword."""
    block: dict[str, object] = {
        "id": "E1",
        "label": "one",
        "kind": "repeat",
        "kernel": "influence",
        "backends": {"serial": [1]},
        "sizes": [16],
    }
    block.update(fields)
    return block


def _config(*experiments: dict[str, object], **top: object) -> dict[str, object]:
    """A minimal config dict; top-level keywords override the defaults."""
    values: dict[str, object] = {
        "seed": 7,
        "repeats": 30,
        "warmup": 1,
        "kernel_defaults": {
            "steps": 3,
            "side_weight": 0.2,
            "actions": 4,
            "considerations": 3,
            "grid": 64,
        },
        "experiments": list(experiments),
    }
    values.update(top)
    return values


def _run(config: Path, output: Path) -> subprocess.CompletedProcess[str]:
    """Start the runner as a real subprocess, the way a person would."""
    return subprocess.run(
        [
            sys.executable,
            str(_SCRIPT),
            "--config",
            str(config),
            "--output",
            str(output),
        ],
        capture_output=True,
        text=True,
        cwd=_ROOT,
        timeout=300,
        check=False,
    )


def _write(tmp_path: Path, config: dict[str, object]) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return path


_SMOKE_EXPERIMENTS: tuple[dict[str, object], ...] = (
    # every kind of run: three kernels, weak scaling, a probe, a real map
    _entry(
        label="strong",
        kernel="influence",
        backends={"serial": [1], "threads": [1, 2]},
        sizes=[32],
    ),
    _entry(
        label="strong",
        kernel="utility",
        backends={"serial": [1], "threads": [1, 2], "processes": [2]},
        sizes=[64],
    ),
    _entry(
        label="strong",
        kernel="astar",
        backends={"serial": [1], "threads": [1, 2]},
        sizes=[40],
    ),
    _entry(
        id="E2",
        label="weak-scaling",
        kernel="utility",
        backends={"serial": [1], "threads": [2]},
        weak_base=32,
        sizes=[],
    ),
    _entry(
        id="E7",
        label="cold",
        kind="probe",
        kernel="influence",
        backends={},
        sizes=[16],
        repeats=2,
    ),
    _entry(
        id="V",
        label="sc1",
        kernel="astar",
        backends={"serial": [1], "threads": [2]},
        sizes=[10],
        maps=["sc1/aftershock.map"],
    ),
)


@pytest.fixture(scope="module")
def smoke(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Run the smoke config once and return its output folder."""
    tmp = tmp_path_factory.mktemp("smoke")
    config = _write(tmp, _config(*_SMOKE_EXPERIMENTS))
    output = tmp / "out"
    result = _run(config, output)
    assert result.returncode == 0, result.stderr
    return output


def _rows(output: Path, name: str) -> list[dict[str, str]]:
    with (output / f"{name}.csv").open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_smoke_run_writes_one_csv_per_experiment(smoke: Path) -> None:
    expected = {
        "e1_influence_strong": 90,  # 3 backend-worker configs x 30 repeats
        "e1_utility_strong": 120,  # 4 configs x 30
        "e1_astar_strong": 90,  # 3 configs x 30
        "e2_utility_weak_scaling": 60,  # 2 configs x 30
        "e7_influence_cold": 2,  # 2 probe repeats
        "v_astar_sc1_aftershock": 60,  # 2 configs x 30
    }
    for name, count in expected.items():
        rows = _rows(smoke, name)
        assert len(rows) == count, name
        assert {row["experiment"] for row in rows} == {name}
        assert all(int(row["compute_ns"]) > 0 for row in rows), name
        metadata = json.loads((smoke / f"{name}.json").read_text(encoding="utf-8"))
        assert metadata["python_version"], name


def test_weak_scaling_size_grows_with_workers(smoke: Path) -> None:
    rows = _rows(smoke, "e2_utility_weak_scaling")
    sizes = {(row["backend"], row["workers"]): int(row["input_size"]) for row in rows}
    assert sizes == {("serial", "1"): 32, ("threads", "2"): 64}


def test_probe_rows_time_only_the_first_call(smoke: Path) -> None:
    rows = _rows(smoke, "e7_influence_cold")
    assert len(rows) == 2
    assert all(row["backend"] == "serial" for row in rows)
    assert all(int(row["setup_ns"]) == 0 for row in rows)
    assert all(int(row["teardown_ns"]) == 0 for row in rows)
    assert all(int(row["compute_ns"]) > 0 for row in rows)


@pytest.mark.parametrize(
    ("config", "message"),
    [
        pytest.param(
            _config(
                _entry(kernel="astar", backends={"serial": [1], "processes": [2]}),
            ),
            "processes",
            id="processes-only-for-utility",
        ),
        pytest.param(
            _config(_entry(), warmup=0),
            "warmup",
            id="warmup-at-least-one",
        ),
        pytest.param(
            _config(_entry(backends={"serial": [1], "threads": [9999]})),
            "NUMBA_NUM_THREADS",
            id="workers-above-thread-limit",
        ),
        pytest.param(
            _config(_entry(backends={"gpu": [1]})),
            "backend",
            id="unknown-backend",
        ),
    ],
)
def test_bad_config_fails_before_running(
    tmp_path: Path, config: dict[str, object], message: str
) -> None:
    path = _write(tmp_path, config)
    result = _run(path, tmp_path / "out")
    assert result.returncode != 0
    assert message in result.stderr
