# conventions

## naming

One case per name, so the project behaves the same on every operating system. Windows and macOS file systems ignore case, so `Budgetick.py` and `budgetick.py` would clash.

| item | rule | example |
|---|---|---|
| repo, package, folders, files | lowercase, underscores if needed | `budgetick`, `influence_map.py` |
| functions and variables | lowercase with underscores | `compute_influence`, `frame_budget_ms` |
| constants | all uppercase with underscores | `FRAME_BUDGET_MS`, `NUM_REPEATS` |
| private names | one leading underscore | `_apply_stencil`, `_timing.py`, `_DEFAULT_SEED` |
| config keys and csv columns | lowercase with underscores | `worker_count`, `p99_ms` |
| classes | avoid where possible, use functions and dataclasses; if needed, lowercase with underscores | `benchmark_result` |

Notes:

- list public names of a module in `__all__`
- never use a double leading underscore, and never invent names with double underscores on both sides
- an underscore is a signal, not a lock: tests may import private names, but prefer testing through public functions
- some file names are conventional all uppercase (`README.md`, `LICENSE`, `CITATION.cff`). that still satisfies "single case per name"
- map and scenario files are stored lowercased. the original names are kept in `data/manifest.csv`
- ruff: do not enable the pep8-naming rules, or disable N801 and N802, because lowercase class and function names are intentional

## units and measurements

- time in milliseconds unless a name says otherwise. put the unit in the name: `p99_ms`, `setup_ns`, `compute_ms`
- take timestamps with `time.perf_counter_ns`
- sizes in cells for grids, agents for populations, bytes for memory
- every result row records: experiment id, backend, worker count, input size, repeat number, seed
- every random generator uses a fixed, recorded seed
- every result file is saved with a hardware metadata json (cpu model, physical and logical cores, memory, operating system, python, numba and numpy versions, numba threading layer, power plan)
- the frame budget is a configuration value. 16.67 ms is a full 60 FPS frame, and 2 ms is the assumed ai slice. state the assumption wherever it is used

## git

Commit messages use `type(scope): subject`:

```text
feat(kernels): add batch a star kernel
docs(data): add credits, citation, usage terms and rebuild steps
```

| type | use for |
|---|---|
| feat | new functionality |
| fix | bug fix |
| docs | documentation only |
| test | tests only |
| refactor | code change without behaviour change |
| perf | performance change |
| build | packaging, dependencies, environment files |
| ci | continuous integration files |
| chore | everything else (ignore files, housekeeping) |

| scope | covers |
|---|---|
| data | `data/` folder, manifest, readme, loaders |
| kernels | `budgetick/kernels/` |
| backends | `budgetick/backends/` |
| harness | `budgetick/harness/` |
| analysis | `budgetick/analysis/` |
| reporting | figures and tables code |
| cli | command line and config |
| docs | `docs/` folder |
| ci | workflow files |

Rules:

- imperative present tense ("add", not "added")
- subject line about 72 characters or fewer, lowercase, no trailing full stop
- one logical change per commit
- do not commit: downloaded zips, `temp/`, large raw result files, virtual environments
- the map and scenario files in `data/` are committed only unchanged and always with the attribution in `data/readme.md`

## testing

- pytest, with tests in `tests/`
- kernel tests compare the parallel output with the serial output
- a* tests compare path lengths with the optimal lengths in the scenario files, using the same movement rules as the benchmark (sqrt(2) diagonal cost, no cutting corners through walls)
- timer and statistics code get unit tests with known inputs
- tests must not depend on timing. never assert that something is faster

## code quality

- ruff for linting and formatting
- import-linter for the layer rules in `architecture.md`
- type hints on public functions
- numba code stays in small functions with arrays in and arrays out, so it can be tested without the harness
- python on windows starts processes by spawn, so entry points need `if __name__ == "__main__":` and worker functions must be importable at module level

## report and figures

- figures are vector files (pdf or svg). no screenshots and no png
- numbers use thousand separators (1,000,000) and are right aligned in tables
- write the full form of every abbreviation at first use (A*, SSSP, JIT, SIMD, IPC, p99)
- refer to every figure and table by number in the text
- one reference style for the whole report (ACM or APA7), and every listed reference is discussed in the text
- verify every reference on the publisher page before citing it
- write all report, proposal and review text yourself. the course checks similarity (below 4 percent) and AI use

## portability

- every commit must pass `setup`, `lint` and `test` on windows and linux (ci checks both). details in `portability.md`
- put logic in python, not in shell scripts. shell files are thin launchers only
- shell scripts are plain posix sh (they also run in bash and zsh), powershell scripts stay ascii
- use `pathlib` and build paths from the project root. no absolute paths, no hardcoded separators
- tests must pass without the downloaded maps. mark tests that need them with `@pytest.mark.data`
- start processes with the spawn method explicitly so both systems behave the same
- result files go under `results/raw/<machine_id>/` with their hardware metadata

## documentation

- every folder with code has a short note in `codebase.md`
- decisions that change the plan go into `plan.md` with the date
- `data/readme.md` is the single place for data sources, credits, citation and usage terms