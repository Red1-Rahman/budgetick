# architecture

budgetick is a headless benchmark: it times sequential and parallel versions of three
game AI kernels and measures how far each backend scales inside a real-time frame
budget. no game, engine or renderer is built.

## components

```mermaid
flowchart TB
    runner["scripts/run_experiments.py<br/>experiment runner cli"] --> cfg["configs/experiments.yaml"]
    runner --> harness["harness.py<br/>timing, repeats, result files"]
    runner --> data["data.py<br/>maps, scenarios, synthetic input"]
    runner --> backends["backends.py<br/>threads and processes execution"]
    runner --> kernels

    subgraph kernels_layer["kernels (numpy and numba only)"]
        influence_map["influence_map.py"]
        utility_ai["utility_ai.py"]
        astar["astar.py"]
    end

    backends --> kernels_layer
    harness --> types["_types.py<br/>array type aliases"]
    kernels_layer --> types
    data --> types

    runner --> results[("results/raw<br/>csv + hardware json")]
    tests["tests<br/>140 tests"] -. checks .-> kernels_layer
    tests -. checks .-> backends
    tests -. checks .-> harness
```

| component | what it does |
|---|---|
| `_types.py` | array type aliases (`BoolArray`, `FloatArray`, `IntArray`) used by every module |
| `influence_map.py` | `diffuse_influence`: a fixed number of numba steps, each cell takes influence from its four neighbours |
| `utility_ai.py` | `score_actions`: weighted sum of considerations for every action of every agent, returns best action and score |
| `astar.py` | `shortest_path_length` (one pair) and `shortest_path_lengths` (a batch) A* on a grid with a binary heap |
| `backends.py` | how a kernel runs: `influence_threads`, `utility_threads`, `astar_threads` (numba `prange`, static or chunked schedule), and for utility only `utility_processes_setup/compute/teardown` (spawn pool plus shared memory) |
| `data.py` | reads `.map` and `.scen` files (`load_map`, `load_scenarios`), builds `make_synthetic_map` input, reads `read_manifest` |
| `harness.py` | `run_repeats`: warm-up then at least 30 timed repeats with setup, compute and teardown timed separately; `hardware_info` and `write_results` save a csv plus a hardware json |
| `scripts/run_experiments.py` | the command line runner: reads the yaml, validates it fail-fast, builds fixed-seed inputs, checks the first backend call against the serial result, writes one csv and json per experiment (`--only`, `--output`, hidden `--probe` mode for E7) |
| `configs/experiments.yaml` | what to measure: E1 strong scaling, E2 weak scaling, E5 threads vs processes, E6 load imbalance, E7 jit cold start, plus the sc1 validation runs |
| `scripts/dev.py` | development commands: `setup`, `test`, `safetest`, `lint`, `mistakes`, `check` |
| `scripts/check_mistakes.py` | checks M001 to M020, one rule for each mistake already made; runs in CI on every push |
| `tests/` | 140 tests covering the three kernels, all backends, data loaders, the harness and the runner |

## dependency rules

Arrows point one way. The four contracts below live in `pyproject.toml` and are
enforced on every push by import-linter (`lint-imports`):

- the three kernels import nothing from `harness`, `backends` or `data`
- `backends` knows kernels only, never `harness` or `data`
- `data` knows nothing above it
- `harness` reaches kernels only through `backends` (today it imports neither, which
  satisfies the rule trivially; the runner does the dispatch)

This keeps the kernels testable on their own and keeps measurement code out of the
algorithms.

## one experiment run

```mermaid
sequenceDiagram
    autonumber
    actor you as researcher
    participant cli as run_experiments.py
    participant hb as harness.run_repeats
    participant bk as backends.py
    participant kn as kernel
    participant io as write_results

    you->>cli: python scripts/run_experiments.py --only E1
    cli->>cli: _load_config: read yaml, fail fast checks (warmup, repeats, worker limits)
    cli->>cli: hardware_info() once
    loop each experiment entry, one result file per map
        cli->>cli: _build inputs from the fixed seed, or load map and scenarios
        cli->>bk: _dispatch serial once (correctness oracle)
        bk->>kn: serial kernel call
        kn-->>cli: oracle result
        loop each backend, worker count and input size
            cli->>hb: run_repeats(spec, setup, compute, teardown)
            Note over hb: warm-up runs, not recorded
            hb->>hb: first compute call is _compare_first, checked against the oracle
            hb-->>cli: RuntimeError if the backend result differs
            loop repeats, 30 or more
                hb->>hb: time setup_ns
                hb->>bk: compute(value), joins or waits inside
                hb->>hb: time compute_ns, then teardown_ns in finally
                hb->>hb: append one BenchmarkRow
            end
            hb-->>cli: rows
        end
        cli->>io: write_results(rows, hardware, name.csv, name.json)
        io-->>you: results/raw/E1_..._....csv plus hardware json
    end
```

- fail-fast happens in `_load_config`, before anything is timed: warm-up at least 1,
  repeats at least 30, serial runs with workers `[1]`, processes only for utility
  scoring, exactly one of `sizes` or `weak_base`, threads workers at most
  `NUMBA_NUM_THREADS`.
- the serial oracle runs once per case in `_time_case`. The first backend call is a
  warm-up call (warm-up is at least 1), so the measured repeats only time the
  backend itself.
- the compute timer stops when `compute` returns, so a threads or processes backend
  must join or wait inside that function.
- for the processes backend, setup builds shared memory and a spawn pool whose
  workers compile the kernel first; teardown closes and joins the pool, then closes
  and unlinks the shared memory.
- E7 (jit cold start) skips `run_repeats`: every repeat starts a fresh
  `python scripts/run_experiments.py --probe ...` child process, times only its
  first serial kernel call, and records `setup_ns = 0`, `teardown_ns = 0`.

## design decisions

| decision | reason |
|---|---|
| the sequential baseline is the same compiled numba code on one thread | comparing against pure python would inflate speedups by 50 to 100 times |
| a pure python version exists only as a correctness oracle | it checks results, never timings |
| every backend result is checked against the serial output | a fast wrong answer must fail the run, not enter the results |
| results are plain csv plus a hardware metadata json | analysis can be rerun without rerunning experiments, and the data follows the FAIR principles |
| the frame budget is a parameter, not a constant | the assumed ai slice of a frame (for example 2 ms of 16.67 ms) is an assumption and must be easy to change and report |
| map and scenario files are tracked in git, unchanged, with attribution | the lab permitted redistribution with clear attribution on 2026-11-04, see `data/readme.md` |
| processes are only available for utility scoring | the other two kernels move too little data per agent for a process pool to be meaningful |

## not built yet

`analysis.py` (statistics, scaling, frame budget capacity) and `figures.py` (pdf and
svg figures) come after the experiment runs. E3 (frame budget capacity) and E4
(overhead breakdown) are computed from the E1 and E5 rows during analysis, so the
config has no entries for them.
