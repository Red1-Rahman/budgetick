# src/budgetick/harness.py
"""Time benchmark runs and save timing rows with the hardware that produced them."""

from __future__ import annotations

import csv
import json
import os
import platform
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal, TypeAlias, TypeVar

import numba
import numpy as np
import psutil

__all__ = [
    "Backend",
    "BenchmarkRow",
    "BenchmarkSpec",
    "HardwareInfo",
    "hardware_info",
    "run_repeats",
    "write_results",
]

Backend: TypeAlias = Literal["serial", "threads", "processes"]

MIN_REPEATS: Final = 30
_LOAD_SAMPLE_SECONDS: Final = 0.1

_ROW_FIELDS = (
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
)
_T = TypeVar("_T")


@dataclass(frozen=True, slots=True)
class BenchmarkSpec:
    """One benchmark configuration, without the function that will be timed."""

    experiment: str
    backend: Backend
    workers: int
    input_size: int
    seed: int
    warmup: int
    repeats: int

    def __post_init__(self) -> None:
        if not self.experiment:
            raise ValueError("experiment must not be empty")
        if self.workers < 1:
            raise ValueError(f"workers must be at least 1, got {self.workers}")
        if self.input_size < 0:
            raise ValueError(f"input_size must be non-negative, got {self.input_size}")
        if self.seed < 0:
            raise ValueError(f"seed must be non-negative, got {self.seed}")
        if self.warmup < 0:
            raise ValueError(f"warmup must be non-negative, got {self.warmup}")
        if self.repeats < MIN_REPEATS:
            raise ValueError(f"repeats must be at least {MIN_REPEATS}, got {self.repeats}")


@dataclass(frozen=True, slots=True)
class BenchmarkRow:
    """One measured repeat. All times are nanoseconds."""

    experiment: str
    backend: Backend
    workers: int
    input_size: int
    repeat: int
    seed: int
    background_cpu_percent: float
    setup_ns: int
    compute_ns: int
    teardown_ns: int


@dataclass(frozen=True, slots=True)
class HardwareInfo:
    """Facts about the machine and libraries used for a run."""

    machine_id: str
    cpu_model: str
    physical_cores: int
    logical_cores: int
    memory_bytes: int
    os_name: str
    python_version: str
    numpy_version: str
    numba_version: str
    numba_threading_layer: str
    power_plan: str
    numba_num_threads: int
    numba_boundscheck: bool
    numba_debug: bool


def _power_plan() -> str:
    """Return the active power plan or CPU governor, when the OS exposes it."""
    if os.name == "nt":
        try:
            result = subprocess.run(
                ["powercfg", "/getactivescheme"],
                capture_output=True,
                text=True,
                check=False,
            )
        except OSError:
            return "unknown"
        return result.stdout.strip() or "unknown"
    governor = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    try:
        return "cpu governor: " + governor.read_text(encoding="utf-8").strip()
    except OSError:
        return "unknown"


def _numba_threading_layer() -> str:
    """Return the active numba layer, or the configured one before first use."""
    # numba's stubs do not export threading_layer, but the function is public.
    try:
        layer_attribute = "threading_layer"
        get_layer = getattr(numba, layer_attribute)
        return str(get_layer())
    except (AttributeError, ValueError):
        return str(getattr(numba.config, "THREADING_LAYER", "unknown"))


def hardware_info() -> HardwareInfo:
    """Return the hardware and library facts saved next to every result file."""
    return HardwareInfo(
        machine_id=platform.node() or "unknown",
        cpu_model=platform.processor() or "unknown",
        physical_cores=psutil.cpu_count(logical=False) or 0,
        logical_cores=psutil.cpu_count(logical=True) or 0,
        memory_bytes=psutil.virtual_memory().total,
        os_name=platform.platform(),
        python_version=platform.python_version(),
        numpy_version=np.__version__,
        numba_version=numba.__version__,
        numba_threading_layer=_numba_threading_layer(),
        power_plan=_power_plan(),
        # getattr: numba.config values are set at import time and untyped
        numba_num_threads=int(getattr(numba.config, "NUMBA_NUM_THREADS", 0)),
        numba_boundscheck=bool(getattr(numba.config, "NUMBA_BOUNDSCHECK", False)),
        numba_debug=bool(getattr(numba.config, "NUMBA_DEBUG", False)),
    )


def _background_load() -> float:
    """Return the system CPU use sampled just before a run starts."""
    return psutil.cpu_percent(interval=_LOAD_SAMPLE_SECONDS)


def _time_call(action: Callable[[], _T], clock: Callable[[], int]) -> tuple[_T, int]:
    """Return one callback's result and elapsed nanoseconds."""
    start = clock()
    result = action()
    return result, clock() - start


def _time_phase(action: Callable[[_T], object], value: _T, clock: Callable[[], int]) -> int:
    """Return one value-taking callback's elapsed nanoseconds."""
    start = clock()
    action(value)
    return clock() - start


def _write_metadata(hardware: HardwareInfo, path: Path) -> None:
    """Write hardware facts as an adjacent JSON file."""
    metadata = {
        "machine_id": hardware.machine_id,
        "cpu_model": hardware.cpu_model,
        "physical_cores": hardware.physical_cores,
        "logical_cores": hardware.logical_cores,
        "memory_bytes": hardware.memory_bytes,
        "os_name": hardware.os_name,
        "python_version": hardware.python_version,
        "numpy_version": hardware.numpy_version,
        "numba_version": hardware.numba_version,
        "numba_threading_layer": hardware.numba_threading_layer,
        "power_plan": hardware.power_plan,
        "numba_num_threads": hardware.numba_num_threads,
        "numba_boundscheck": hardware.numba_boundscheck,
        "numba_debug": hardware.numba_debug,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def run_repeats(
    spec: BenchmarkSpec,
    setup: Callable[[], _T],
    compute: Callable[[_T], object],
    teardown: Callable[[_T], None],
    clock: Callable[[], int] = time.perf_counter_ns,
) -> list[BenchmarkRow]:
    """Time setup, compute and teardown for every measured repeat.

    ``setup`` runs before ``compute`` and its return value is passed to both
    ``compute`` and ``teardown``. Warm-up runs are not recorded. The compute
    timer stops when ``compute`` returns, so a threaded or process backend must
    join or wait inside that function. ``clock`` is injectable for tests.

    This function only times. The caller must compare the output with the serial
    result before accepting the timings.
    """
    background = _background_load()
    for _ in range(spec.warmup):
        value = setup()
        try:
            compute(value)
        finally:
            teardown(value)
    rows: list[BenchmarkRow] = []
    for repeat in range(spec.repeats):
        value, setup_ns = _time_call(setup, clock)
        try:
            compute_ns = _time_phase(compute, value, clock)
        finally:
            teardown_ns = _time_phase(teardown, value, clock)
        rows.append(
            BenchmarkRow(
                experiment=spec.experiment,
                backend=spec.backend,
                workers=spec.workers,
                input_size=spec.input_size,
                repeat=repeat,
                seed=spec.seed,
                background_cpu_percent=background,
                setup_ns=setup_ns,
                compute_ns=compute_ns,
                teardown_ns=teardown_ns,
            )
        )
    return rows


def write_results(
    rows: list[BenchmarkRow],
    hardware: HardwareInfo,
    csv_path: Path,
    metadata_path: Path,
) -> None:
    """Write timing rows to CSV and hardware facts to JSON.

    Parent folders are created. The CSV always has a header, even when ``rows``
    is empty. The metadata is a separate file because it describes the machine,
    not one timing row.
    """
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=_ROW_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "experiment": row.experiment,
                    "backend": row.backend,
                    "workers": row.workers,
                    "input_size": row.input_size,
                    "repeat": row.repeat,
                    "seed": row.seed,
                    "background_cpu_percent": row.background_cpu_percent,
                    "setup_ns": row.setup_ns,
                    "compute_ns": row.compute_ns,
                    "teardown_ns": row.teardown_ns,
                }
            )
    _write_metadata(hardware, metadata_path)
