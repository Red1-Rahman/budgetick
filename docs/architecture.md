# architecture

budgetick is a headless benchmark harness. It runs sequential and parallel versions of game AI kernels on map and agent data, times them with a controlled method, and turns the timings into scaling and frame budget results. No game, engine or rendering is involved.

## layers

```mermaid
flowchart TB
    user["researcher"] --> cli["cli.py"]
    yaml_cfg["configs (yaml)"] --> config["config.py"]
    cli --> config
    cli --> runner

    subgraph data_layer["data"]
        map_loader["map_loader.py"]
        scenario_loader["scenario_loader.py"]
        synthetic["synthetic.py"]
    end

    subgraph harness_layer["harness"]
        runner["runner.py"]
        timer["timer.py"]
        hardware_info["hardware_info.py"]
        system_metrics["system_metrics.py"]
        result_writer["_result_writer.py"]
    end

    subgraph backends_layer["backends"]
        serial["serial.py"]
        threads["threads.py"]
        processes["processes.py"]
        gpu_backend["gpu.py (optional)"]
    end

    subgraph kernels_layer["kernels"]
        influence_map["influence_map.py"]
        utility_ai["utility_ai.py"]
        astar_batch["astar_batch.py"]
        delta_stepping["delta_stepping.py (optional)"]
        gpu_influence["gpu_influence.py (optional)"]
    end

    runner --> data_layer
    runner --> backends_layer
    runner --> timer
    runner --> hardware_info
    runner --> system_metrics
    runner --> result_writer
    backends_layer --> kernels_layer

    result_writer --> results_store[("results csv and metadata json")]

    subgraph analysis_layer["analysis"]
        stats["stats.py"]
        scaling["scaling.py"]
        frame_budget["frame_budget.py"]
        eda["eda.py"]
    end

    subgraph reporting_layer["reporting"]
        figures["figures.py"]
        tables["tables.py"]
    end

    results_store --> analysis_layer
    analysis_layer --> reporting_layer
    reporting_layer --> outputs[("vector figures pdf and svg, tables")]

    tests["tests"] -. checks .-> kernels_layer
    tests -. checks .-> backends_layer
```

## what each layer does

| layer | responsibility | knows about |
|---|---|---|
| cli, config | read an experiment config, start a run | harness |
| data | load maps and scenario files, generate synthetic maps and agents | nothing else in budgetick |
| harness | run experiments: timing, repeats, warmup, hardware and system metrics, result files | data, backends |
| backends | decide how a kernel is executed (serial, threads, processes, gpu) | kernels |
| kernels | the algorithms themselves, working on plain arrays | numpy and numba only |
| analysis | statistics, scaling metrics, frame budget capacity, exploratory analysis | result files on disk |
| reporting | vector figures and tables | analysis |

## dependency rules

- arrows point one way only
- kernels import nothing from harness, backends, data, analysis or reporting
- backends import kernels, and nothing above them
- the harness imports data and backends
- analysis reads result files from disk and never imports the harness
- reporting imports analysis only

These rules keep the kernels testable on their own and keep measurement code from leaking into the algorithms. Enforce them in CI with import-linter. A starting configuration for `pyproject.toml` (check the syntax against the import-linter documentation when you add it):

```toml
[tool.importlinter]
root_package = "budgetick"

[[tool.importlinter.contracts]]
name = "layers"
type = "layers"
layers = [
    "budgetick.cli",
    "budgetick.harness",
    "budgetick.backends",
    "budgetick.kernels",
]

[[tool.importlinter.contracts]]
name = "kernels stay independent"
type = "forbidden"
source_modules = ["budgetick.kernels"]
forbidden_modules = ["budgetick.data", "budgetick.analysis", "budgetick.reporting"]

[[tool.importlinter.contracts]]
name = "analysis reads files only"
type = "forbidden"
source_modules = ["budgetick.analysis", "budgetick.reporting"]
forbidden_modules = ["budgetick.harness", "budgetick.backends", "budgetick.kernels"]
```

## design decisions

| decision | reason |
|---|---|
| the sequential baseline is the same compiled numba code on one thread | comparing against pure python would inflate speedups by 50 to 100 times |
| a pure python version exists only as a correctness oracle | it checks results, never timings |
| every run is checked against the serial output | a fast wrong answer must fail the run, not enter the results |
| results are plain csv plus a hardware metadata json | analysis can be rerun without rerunning experiments, and the data follows the FAIR principles |
| the frame budget is a parameter, not a constant | the assumed ai slice of a frame (for example 2 ms of 16.67 ms) is an assumption and must be easy to change and report |
| map and scenario files are tracked in git, unchanged, with attribution | the lab permitted redistribution with clear attribution on 2026-11-04, see `data/readme.md` |

## sequence of one experiment run

```mermaid
sequenceDiagram
    autonumber
    actor you as researcher
    participant cli as cli.py
    participant config as config.py
    participant runner as runner.py
    participant data as data loaders
    participant backend as backend
    participant kernel as kernel
    participant timer as timer.py
    participant metrics as system_metrics.py
    participant writer as result writer
    participant analysis as analysis
    participant reporting as reporting

    you->>cli: budgetick run configs/influence.yaml
    cli->>config: load and validate yaml
    config-->>cli: experiment settings
    cli->>runner: start experiment
    runner->>writer: save hardware metadata
    runner->>data: load maps and scenarios or build synthetic input
    data-->>runner: input arrays
    runner->>backend: run serial backend once as correctness oracle
    backend->>kernel: compute
    kernel-->>runner: oracle output

    loop each worker count and input size
        runner->>backend: set up workers and shared memory
        runner->>backend: warmup runs (excluded, jit compile timed separately)
        loop at least 30 repeats
            runner->>timer: start
            runner->>backend: run
            backend->>kernel: compute
            kernel-->>backend: output
            backend-->>runner: output
            runner->>timer: stop
            runner->>metrics: sample cpu and memory
            alt output differs from oracle
                runner->>writer: log failure
                runner-->>cli: abort with error
            else output matches
                runner->>writer: append timing row
            end
        end
        runner->>backend: tear down workers
    end

    writer-->>runner: csv and metadata saved
    runner-->>cli: done
    you->>analysis: run analysis
    analysis->>analysis: median, iqr, p95, p99, confidence intervals
    analysis->>analysis: speedup, efficiency, karp flatt, gustafson
    analysis->>analysis: frame budget capacity
    analysis-->>reporting: processed tables
    reporting-->>you: vector figures and tables
```