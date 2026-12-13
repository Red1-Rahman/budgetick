# codebase

The repository as a tree, generated from `git ls-files` (565 tracked files, minus the
535 bulk data files). Local-only folders are not shown.

```text
budgetick/
├── README.md                    project summary, research question, architecture
├── pyproject.toml               package metadata, ruff, mypy strict, import-linter
├── .gitattributes
├── .github/
│   └── workflows/
│       ├── tests.yml            lint, test and safetest on windows and linux, python 3.11
│       └── mistakes.yml         runs scripts/check_mistakes.py on every push and PR
├── configs/
│   └── experiments.yaml         E1, E2, E5, E6, E7 and the sc1 validation runs
├── src/
│   └── budgetick/
│       ├── __init__.py          package docstring
│       ├── _types.py            array type aliases: BoolArray, FloatArray, IntArray
│       ├── influence_map.py     kernel: diffuse_influence
│       ├── utility_ai.py        kernel: score_actions, UtilityResult
│       ├── astar.py             kernel: shortest_path_length, shortest_path_lengths
│       ├── backends.py          threads (prange) and processes (shared memory pool)
│       ├── data.py              .map / .scen loaders, synthetic maps, manifest
│       └── harness.py           timer, repeats, hardware info, csv and json writer
├── scripts/
│   ├── dev.py                   setup, test, safetest, lint, mistakes, check
│   ├── run_experiments.py       experiment runner cli (config in, csv out)
│   └── check_mistakes.py        checks M001 to M020, one rule per past mistake
├── tests/
│   ├── test_influence_map.py    217 lines
│   ├── test_utility_ai.py       173 lines
│   ├── test_astar.py            317 lines
│   ├── test_backends.py         214 lines, includes 7 process tests
│   ├── test_data.py             232 lines
│   ├── test_harness.py          274 lines
│   └── test_run_experiments.py  206 lines, runs the runner as a subprocess
├── data/                        536 tracked files, read only
│   ├── readme.md                attribution and usage terms (Moving AI Lab)
│   ├── manifest.csv             family, kind, size for every file below
│   ├── maps/                    dao 156, sc1 75, wc3 36
│   └── scenarios/               267 .map.scen files (one per map)
└── docs/
    ├── architecture.md          this document's sibling: how the system fits together
    ├── conventions.md           naming, commit and testing rules
    ├── method.md                measurement method
    ├── tech_stack.md            why numba, pyyaml, psutil and friends
    └── developer_journal/       student notes
```

Sizes of the code:

```text
src/budgetick/   1236 lines total   astar 248, backends 286, harness 286,
                                     data 206, influence_map 105, utility_ai 90,
                                     _types 13, __init__ 2
scripts/         1185 lines total   run_experiments 565, check_mistakes 390, dev 230
tests/           1633 lines total   140 tests
```

Dependencies between the modules (arrows point from user to used; enforced in CI by
the four import-linter contracts in `pyproject.toml`):

```mermaid
flowchart TB
    runner["scripts/run_experiments.py"]
    dev["scripts/dev.py"]
    mistakes["scripts/check_mistakes.py"]

    subgraph package["src/budgetick"]
        harness["harness.py"]
        backends["backends.py"]
        data["data.py"]
        subgraph kernels["kernels"]
            influence["influence_map.py"]
            utility["utility_ai.py"]
            astar["astar.py"]
        end
        types["_types.py"]
    end

    runner --> harness
    runner --> backends
    runner --> data
    runner --> kernels
    runner --> types
    backends --> kernels
    backends --> types
    data --> types
    influence --> types
    utility --> types
    astar --> types

    tests["tests/"] -. verifies .-> package
    dev -. runs .-> mistakes
    dev -. runs .-> runner
```

Notes:

- `harness.py` imports nothing from budgetick: it times whatever callable it is
  given, so measurement code never sees a kernel directly.
- `scripts/` files are outside the package; they may print, the library may not
  (check M007).
- third-party dependencies: numpy, numba, scipy, pandas, pyyaml, psutil, plus dev
  tools pytest, ruff, mypy and import-linter. No code imports scipy or pandas yet;
  they are installed for the analysis that comes after the runs. No GPU libraries.
