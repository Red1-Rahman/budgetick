# scripts/run_experiments.py
"""Run the experiments from a YAML config and save raw timing rows.

Each experiment block becomes one result file: <output>/<id>_<kernel>_<label>.csv
with a hardware JSON next to it. Experiment E3 (frame budget capacity) and E4
(overhead breakdown) are derived from the E1 and E5 rows during analysis, so
they are not run here. Run it from the repository root:

    python scripts/run_experiments.py             # every experiment
    python scripts/run_experiments.py --only E1   # one experiment id
    python scripts/run_experiments.py --output temp/trial
"""

from __future__ import annotations

import argparse
import math
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypeAlias, TypeVar

import numba
import numpy as np
import yaml

from budgetick._types import BoolArray, FloatArray, IntArray
from budgetick.astar import shortest_path_lengths
from budgetick.backends import (
    Schedule,
    UtilityProcessRun,
    astar_threads,
    influence_threads,
    utility_processes_compute,
    utility_processes_setup,
    utility_processes_teardown,
    utility_threads,
)
from budgetick.data import GridMap, Scenario, load_map, load_scenarios
from budgetick.harness import (
    MIN_REPEATS,
    Backend,
    BenchmarkRow,
    BenchmarkSpec,
    HardwareInfo,
    _background_load,
    hardware_info,
    run_repeats,
    write_results,
)
from budgetick.influence_map import diffuse_influence
from budgetick.utility_ai import UtilityResult, score_actions

_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_CONFIG = _ROOT / "configs" / "experiments.yaml"
_MAPS = _ROOT / "data" / "maps"
_SCENARIOS = _ROOT / "data" / "scenarios"

_KERNELS = ("influence", "utility", "astar")
_KINDS = ("repeat", "probe")
_BACKENDS = ("serial", "threads", "processes")
_SCHEDULES = ("static", "chunked")

Kernel: TypeAlias = Literal["influence", "utility", "astar"]
Kind: TypeAlias = Literal["repeat", "probe"]
InfluenceInputs: TypeAlias = tuple[BoolArray, FloatArray, int, float]
UtilityInputs: TypeAlias = tuple[FloatArray, FloatArray]
AstarInputs: TypeAlias = tuple[BoolArray, IntArray, IntArray]
CaseInputs: TypeAlias = InfluenceInputs | UtilityInputs | AstarInputs
_T = TypeVar("_T")


@dataclass(frozen=True, slots=True)
class Entry:
    """One experiment block from the YAML config, checked and typed."""

    id: str
    label: str
    kind: Kind
    kernel: Kernel
    backends: dict[Backend, tuple[int, ...]]
    sizes: tuple[int, ...]
    weak_base: int | None
    schedule: Schedule
    maps: tuple[str, ...]
    repeats: int | None


@dataclass(frozen=True, slots=True)
class RunConfig:
    """The whole config file: shared settings plus every experiment."""

    seed: int
    repeats: int
    warmup: int
    output: Path
    steps: int
    side_weight: float
    actions: int
    considerations: int
    grid: int
    entries: tuple[Entry, ...]


@dataclass(frozen=True, slots=True)
class Case:
    """One timed configuration: result file, backend, worker count and size."""

    name: str
    backend: Backend
    workers: int
    size: int
    inputs: CaseInputs


def _mapping(value: object, where: str) -> dict[object, object]:
    if not isinstance(value, dict):
        raise ValueError(f"{where}: expected a mapping, got {value!r}")
    return value


def _field(data: dict[object, object], key: str, where: str) -> object:
    if key not in data:
        raise ValueError(f"{where}: missing {key!r}")
    return data[key]


def _text(value: object, where: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{where}: expected non-empty text, got {value!r}")
    return value


def _whole(value: object, where: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{where}: expected a whole number, got {value!r}")
    return value


def _number(value: object, where: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{where}: expected a number, got {value!r}")
    return float(value)


def _optional(value: object, where: str) -> int | None:
    """An integer field that may be left out of the config."""
    return None if value is None else _whole(value, where)


def _sequence(value: object, where: str) -> list[object]:
    if not isinstance(value, list):
        raise ValueError(f"{where}: expected a list, got {value!r}")
    return value


def _pick(value: str, allowed: tuple[str, ...], where: str) -> str:
    if value not in allowed:
        raise ValueError(f"{where}: expected one of {', '.join(allowed)}, got {value!r}")
    return value


def _parse_backends(raw: object, where: str) -> dict[Backend, tuple[int, ...]]:
    """Read the backend to worker-count mapping of one experiment block."""
    data = _mapping(raw, where)
    backends: dict[Backend, tuple[int, ...]] = {}
    for name, counts in data.items():
        key = _pick(_text(name, f"{where} keys"), _BACKENDS, f"{where} keys")
        values = tuple(
            _whole(count, f"{where}.{key}") for count in _sequence(counts, f"{where}.{key}")
        )
        backends[key] = values
    return backends


def _parse_entry(raw: object, index: int) -> Entry:
    """Convert one experiment block from the YAML into a checked Entry."""
    where = f"experiments[{index}]"
    data = _mapping(raw, where)
    entry = Entry(
        id=_text(_field(data, "id", where), f"{where}.id"),
        label=_text(_field(data, "label", where), f"{where}.label"),
        kind=_pick(_text(_field(data, "kind", where), f"{where}.kind"), _KINDS, f"{where}.kind"),
        kernel=_pick(
            _text(_field(data, "kernel", where), f"{where}.kernel"), _KERNELS, f"{where}.kernel"
        ),
        backends=_parse_backends(data.get("backends", {}), f"{where}.backends"),
        sizes=tuple(
            _whole(size, f"{where}.sizes")
            for size in _sequence(data.get("sizes", []), f"{where}.sizes")
        ),
        weak_base=_optional(data.get("weak_base"), f"{where}.weak_base"),
        schedule=_pick(
            _text(data.get("schedule", "static"), f"{where}.schedule"),
            _SCHEDULES,
            f"{where}.schedule",
        ),
        maps=tuple(
            _text(name, f"{where}.maps")
            for name in _sequence(data.get("maps", []), f"{where}.maps")
        ),
        repeats=_optional(data.get("repeats"), f"{where}.repeats"),
    )
    _check_entry(entry, where)
    return entry


def _check_entry(entry: Entry, where: str) -> None:
    """Reject combinations the kernels or the harness cannot run, before any timing."""
    if entry.kind == "probe":
        if entry.backends or entry.maps or entry.weak_base is not None:
            raise ValueError(f"{where}: a probe entry takes only sizes and repeats")
        if not entry.sizes:
            raise ValueError(f"{where}: a probe entry needs at least one size")
        if entry.repeats is not None and entry.repeats < 1:
            raise ValueError(f"{where}.repeats: must be at least 1, got {entry.repeats}")
        return
    if not entry.backends:
        raise ValueError(f"{where}: a repeat entry needs at least one backend")
    if "processes" in entry.backends and entry.kernel != "utility":
        raise ValueError(f"{where}: the processes backend only works for utility scoring")
    if entry.maps:
        if entry.weak_base is not None:
            raise ValueError(f"{where}: a map entry cannot also set weak_base")
        if entry.kernel == "astar" and not entry.sizes:
            raise ValueError(f"{where}: an astar map entry needs sizes (scenario pairs)")
    elif bool(entry.sizes) == (entry.weak_base is not None):
        raise ValueError(f"{where}: give exactly one of sizes or weak_base")
    if entry.repeats is not None and entry.repeats < MIN_REPEATS:
        raise ValueError(f"{where}.repeats: must be at least {MIN_REPEATS}, got {entry.repeats}")
    if entry.weak_base is not None and entry.weak_base < 1:
        raise ValueError(f"{where}.weak_base: must be at least 1, got {entry.weak_base}")
    for size in entry.sizes:
        if size < 1:
            raise ValueError(f"{where}.sizes: every size must be at least 1, got {size}")
    _check_workers(entry, where)


def _check_workers(entry: Entry, where: str) -> None:
    """Check worker counts against the backend rules and numba's thread limit."""
    limit = int(numba.config.NUMBA_NUM_THREADS)
    for backend, workers in entry.backends.items():
        if not workers:
            raise ValueError(f"{where}: {backend} needs at least one worker count")
        if any(count < 1 for count in workers):
            raise ValueError(f"{where}: {backend} counts must be at least 1, got {list(workers)}")
        if backend == "serial" and workers != (1,):
            raise ValueError(f"{where}: serial runs with workers [1], got {list(workers)}")
        if backend == "threads" and max(workers) > limit:
            raise ValueError(
                f"{where}: threads workers up to {max(workers)} exceed "
                f"NUMBA_NUM_THREADS={limit}; start python with NUMBA_NUM_THREADS "
                "set higher to run these rows"
            )


def _load_config(path: Path) -> RunConfig:
    """Read one YAML config file and return it checked and typed."""
    where = str(path)
    data = _mapping(yaml.safe_load(path.read_text(encoding="utf-8")), where)
    defaults = _mapping(_field(data, "kernel_defaults", where), f"{where}: kernel_defaults")
    experiments = _sequence(_field(data, "experiments", where), f"{where}: experiments")
    warmup = _whole(_field(data, "warmup", where), f"{where}: warmup")
    repeats = _whole(_field(data, "repeats", where), f"{where}: repeats")
    seed = _whole(_field(data, "seed", where), f"{where}: seed")
    if warmup < 1:
        raise ValueError(f"{where}: warmup must be at least 1 so the first run checks the result")
    if repeats < MIN_REPEATS:
        raise ValueError(f"{where}: repeats must be at least {MIN_REPEATS}, got {repeats}")
    if seed < 0:
        raise ValueError(f"{where}: seed must be non-negative, got {seed}")
    output = _text(data.get("output", "results/raw"), f"{where}: output")
    return RunConfig(
        seed=seed,
        repeats=repeats,
        warmup=warmup,
        output=Path(output),
        steps=_whole(_field(defaults, "steps", "kernel_defaults"), "kernel_defaults: steps"),
        side_weight=_number(
            _field(defaults, "side_weight", "kernel_defaults"), "kernel_defaults: side_weight"
        ),
        actions=_whole(_field(defaults, "actions", "kernel_defaults"), "kernel_defaults: actions"),
        considerations=_whole(
            _field(defaults, "considerations", "kernel_defaults"), "kernel_defaults: considerations"
        ),
        grid=_whole(_field(defaults, "grid", "kernel_defaults"), "kernel_defaults: grid"),
        entries=tuple(_parse_entry(item, index) for index, item in enumerate(experiments)),
    )


def _clean_name(text: str) -> str:
    """Make a result name follow the naming rule: one case, underscores only."""
    return text.lower().replace("-", "_")


def _entry_name(entry: Entry) -> str:
    """The experiment column and file stem of one entry, without its map."""
    return _clean_name(f"{entry.id}_{entry.kernel}_{entry.label}")


def _named(entry: Entry) -> list[tuple[str, GridMap | None, list[Scenario] | None]]:
    """One (name, map, scenarios) per result file: one file, or one per map."""
    if not entry.maps:
        return [(_entry_name(entry), None, None)]
    named: list[tuple[str, GridMap | None, list[Scenario] | None]] = []
    for map_ref in entry.maps:
        grid = load_map(_MAPS / map_ref)
        scenarios: list[Scenario] | None = None
        if entry.kernel == "astar":
            scenarios = load_scenarios(_SCENARIOS / f"{map_ref}.scen")
        map_name = _clean_name(Path(map_ref).stem)
        named.append((f"{_entry_name(entry)}_{map_name}", grid, scenarios))
    return named


def _backend_workers(entry: Entry) -> list[tuple[Backend, int]]:
    """Every (backend, worker count) pair to time, in config order."""
    return [(backend, workers) for backend, counts in entry.backends.items() for workers in counts]


def _sizes(entry: Entry, workers: int, grid: GridMap | None) -> tuple[int, ...]:
    """Input sizes for one worker count: fixed, weak-scaled, or from the map."""
    if grid is not None:
        # a real map fixes the grid: astar sweeps pair counts, influence runs once
        return entry.sizes if entry.kernel == "astar" else (grid.width * grid.height,)
    if entry.weak_base is None:
        return entry.sizes
    if entry.kernel == "influence":
        # diffusion work grows with the area, so the side grows with the root
        return (round(entry.weak_base * math.sqrt(workers)),)
    return (entry.weak_base * workers,)


def _build(
    entry: Entry,
    size: int,
    config: RunConfig,
    grid: GridMap | None,
    scenarios: list[Scenario] | None,
) -> CaseInputs:
    """Build the fixed-seed inputs of one case, from a real map or a synthetic grid."""
    rng = np.random.default_rng(config.seed)
    if grid is not None and entry.kernel == "astar":
        if scenarios is None or size > len(scenarios):
            raise ValueError(f"{entry.id}: not enough scenarios for {size} pairs")
        starts = np.array([s.start for s in scenarios[:size]], dtype=np.int64)
        goals = np.array([s.goal for s in scenarios[:size]], dtype=np.int64)
        return grid.passable, starts, goals
    if grid is not None:
        # influence on a real map: one run over the whole grid
        return grid.passable, rng.random(grid.passable.shape), config.steps, config.side_weight
    if entry.kernel == "influence":
        passable = rng.random((size, size)) > 0.25
        return passable, rng.random((size, size)), config.steps, config.side_weight
    if entry.kernel == "utility":
        considerations = rng.random((size, config.actions, config.considerations))
        return considerations, rng.random(config.considerations)
    return _astar_inputs(rng, size, config.grid)


def _astar_inputs(rng: np.random.Generator, size: int, side: int) -> AstarInputs:
    """Fixed-seed grid and pairs: half short trips, half anywhere (uneven work)."""
    passable = rng.random((side, side)) > 0.25
    cells = np.argwhere(passable).astype(np.int64)
    count = len(cells)
    starts_index = rng.integers(0, count, size=size, dtype=np.int64)
    # cells are in row-major order, so a small index step is a short trip
    delta = rng.integers(0, 40, size=size, dtype=np.int64)
    goal_index = np.clip(starts_index + delta, 0, count - 1)
    goal_index[size // 2 :] = rng.integers(0, count, size=size - size // 2, dtype=np.int64)
    starts = cells[starts_index][:, ::-1]
    goals = cells[goal_index][:, ::-1]
    return passable, starts, goals


def _dispatch(
    kernel: Kernel, backend: Backend, workers: int, schedule: Schedule, inputs: CaseInputs
) -> object:
    """Call one kernel with one backend; each branch unpacks its own input shape.

    The processes backend never lands here: it is split into setup, compute and
    teardown by _time_case.
    """
    if kernel == "influence":
        passable, initial, steps, side_weight = inputs
        if backend == "serial":
            return diffuse_influence(passable, initial, steps, side_weight)
        return influence_threads(passable, initial, steps, side_weight, workers)
    if kernel == "utility":
        considerations, weights = inputs
        if backend == "serial":
            return score_actions(considerations, weights)
        if backend == "threads":
            return utility_threads(considerations, weights, workers)
        raise ValueError(f"{backend} is timed as setup, compute and teardown, not one call")
    passable, starts, goals = inputs
    if backend == "serial":
        return shortest_path_lengths(passable, starts, goals)
    return astar_threads(passable, starts, goals, workers, schedule)


def _same(first: object, second: object) -> bool:
    """Compare two results: arrays element by element, utility on both fields."""
    if isinstance(first, UtilityResult) and isinstance(second, UtilityResult):
        return bool(
            np.array_equal(first.best_action, second.best_action)
            and np.array_equal(first.best_score, second.best_score)
        )
    return bool(np.array_equal(first, second))


def _compare_first(
    inner: Callable[[_T], object], expected: object, name: str
) -> Callable[[_T], object]:
    """Wrap compute so its first call is compared with the serial result.

    The first call happens during warm-up, so the measured repeats only time
    the backend itself.
    """
    checked = False

    def compute(value: _T) -> object:
        nonlocal checked
        result = inner(value)
        if not checked:
            checked = True
            if not _same(result, expected):
                raise RuntimeError(f"{name}: backend result differs from the serial result")
        return result

    return compute


def _time_case(entry: Entry, case: Case, config: RunConfig) -> list[BenchmarkRow]:
    """Time one case; setup, compute and teardown are measured separately."""
    spec = BenchmarkSpec(
        experiment=case.name,
        backend=case.backend,
        workers=case.workers,
        input_size=case.size,
        seed=config.seed,
        warmup=config.warmup,
        repeats=entry.repeats if entry.repeats is not None else config.repeats,
    )
    expected = _dispatch(entry.kernel, "serial", 1, entry.schedule, case.inputs)
    if case.backend == "processes":
        # a processes entry is always utility scoring, checked when config loads
        considerations, weights = case.inputs

        def setup() -> UtilityProcessRun:
            return utility_processes_setup(considerations, weights, case.workers)

        checked = _compare_first(utility_processes_compute, expected, case.name)
        return run_repeats(spec, setup, checked, utility_processes_teardown)

    def inner(_value: None) -> object:
        return _dispatch(entry.kernel, case.backend, case.workers, entry.schedule, case.inputs)

    checked = _compare_first(inner, expected, case.name)
    # serial and threads need no setup: their inputs are already built
    return run_repeats(spec, lambda: None, checked, lambda _: None)


def _run_repeat(entry: Entry, config: RunConfig, output: Path, hardware: HardwareInfo) -> None:
    """Time every case of one repeat entry and write one CSV per result file."""
    for name, grid, scenarios in _named(entry):
        rows: list[BenchmarkRow] = []
        for backend, workers in _backend_workers(entry):
            for size in _sizes(entry, workers, grid):
                inputs = _build(entry, size, config, grid, scenarios)
                case = Case(name, backend, workers, size, inputs)
                print(f"{name} {backend} workers={workers} size={size}", flush=True)
                rows.extend(_time_case(entry, case, config))
        write_results(rows, hardware, output / f"{name}.csv", output / f"{name}.json")


def _probe_once(config_path: Path, name: str, size: int) -> int:
    """Start a fresh interpreter and return its first kernel call in nanoseconds."""
    child = subprocess.run(
        [sys.executable, str(Path(__file__)), "--probe", str(config_path), name, str(size)],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    if child.returncode != 0:
        raise RuntimeError(f"probe {name} size {size} failed: {child.stderr.strip()}")
    return int(child.stdout.strip())


def _run_probe(
    entry: Entry, config: RunConfig, config_path: Path, output: Path, hardware: HardwareInfo
) -> None:
    """Time the first kernel call in a fresh process, for every repeat and size."""
    name = _entry_name(entry)
    repeats = entry.repeats if entry.repeats is not None else config.repeats
    background = _background_load()
    rows: list[BenchmarkRow] = []
    for size in entry.sizes:
        print(f"{name} probe size={size} x{repeats}", flush=True)
        for repeat in range(repeats):
            rows.append(
                BenchmarkRow(
                    experiment=name,
                    backend="serial",
                    workers=1,
                    input_size=size,
                    repeat=repeat,
                    seed=config.seed,
                    background_cpu_percent=background,
                    setup_ns=0,  # the fresh child process is the setup
                    compute_ns=_probe_once(config_path, name, size),
                    teardown_ns=0,
                )
            )
    write_results(rows, hardware, output / f"{name}.csv", output / f"{name}.json")


def _probe_child(config_path: Path, name: str, size: int) -> None:
    """Print the first-call nanoseconds of one kernel in this fresh process."""
    config = _load_config(config_path)
    entry = next(
        (item for item in config.entries if item.kind == "probe" and _entry_name(item) == name),
        None,
    )
    if entry is None:
        raise ValueError(f"{config_path}: no probe entry named {name!r}")
    inputs = _build(entry, size, config, None, None)
    # nothing has called a kernel yet in this process, so this call compiles
    start = time.perf_counter_ns()
    _dispatch(entry.kernel, "serial", 1, entry.schedule, inputs)
    print(time.perf_counter_ns() - start)


def main(argv: Sequence[str] | None = None) -> None:
    """Parse the command line, then run every selected experiment."""
    parser = argparse.ArgumentParser(description="run budgetick experiments from a YAML config")
    parser.add_argument("--config", type=Path, default=_DEFAULT_CONFIG, help="config file")
    parser.add_argument("--output", type=Path, default=None, help="overrides config output")
    parser.add_argument(
        "--only", nargs="*", default=None, metavar="ID", help="experiment ids, for example E1"
    )
    parser.add_argument(
        "--probe", nargs=3, default=None, metavar=("CONFIG", "NAME", "SIZE"), help=argparse.SUPPRESS
    )
    args = parser.parse_args(argv)

    if args.probe is not None:
        _probe_child(Path(args.probe[0]), args.probe[1], int(args.probe[2]))
        return

    config = _load_config(args.config)
    if args.only is not None and not any(item.id in args.only for item in config.entries):
        raise ValueError(f"no experiment with an id in {args.only}")
    output = args.output if args.output is not None else config.output
    hardware = hardware_info()
    for entry in config.entries:
        if args.only is not None and entry.id not in args.only:
            continue
        if entry.kind == "probe":
            _run_probe(entry, config, args.config, output, hardware)
        else:
            _run_repeat(entry, config, output, hardware)


# spawn re-imports this file in every worker, so nothing may run at import time
if __name__ == "__main__":
    main()
