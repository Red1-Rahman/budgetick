# budgetick
Frame-Budget Profiler for Parallel Game AI Algorithms

## Project summary
This project benchmarks sequential and parallel versions of three game AI workloads on real game maps. It measures how many agents, or how large a map, each parallel backend can handle inside a real-time frame budget, and it explains what limits scaling in each case.
This is a performance analysis study. No playable game, game engine, graphics or game design is built. The workloads run headless on array data. A "frame" is one call to a kernel, and the "frame budget" is a number that measured timings are compared against.
## Core research question
For each game AI workload, how many agents or how large a map can each parallel backend handle inside a real-time frame budget, and what limits its scaling: serial fraction, memory bandwidth, load imbalance, or overhead?

# Architecture
```mermaid
flowchart TD

subgraph group_run["Experiment execution"]
  node_config["Experiment config<br/>[experiments.yaml]"]
  node_runner["Experiment runner<br/>[run_experiments.py]"]
  node_backend["Execution backends<br/>[backends.py]"]
end

subgraph group_workloads["AI workloads"]
  node_astar["A-star pathfinding<br/>[astar.py]"]
  node_influence["Influence diffusion<br/>[influence_map.py]"]
  node_utility["Utility scoring<br/>[utility_ai.py]"]
  node_array_types["Array type aliases<br/>[_types.py]"]
end

subgraph group_inputs["Benchmark inputs"]
  node_data_parser["Map and scenario parser<br/>[data.py]"]
  node_game_data[("Maps and scenarios")]
end

subgraph group_measurement["Measurement"]
  node_harness["Timing harness<br/>[harness.py]"]
  node_results["Timing and hardware records<br/>[harness.py]"]
end

node_researcher(("Researcher"))

node_researcher -.->|"sets parameters"| node_config
node_config -->|"configures run"| node_runner
node_runner -->|"dispatches workload"| node_backend
node_runner -.->|"prepares inputs"| node_data_parser
node_game_data -->|"parses maps"| node_data_parser
node_backend -.->|"executes kernel"| node_astar
node_backend -.->|"executes kernel"| node_influence
node_backend -.->|"executes kernel"| node_utility
node_runner -->|"times runs"| node_harness
node_harness -->|"writes records"| node_results

click node_config "https://github.com/red1-rahman/budgetick/blob/main/configs/experiments.yaml"
click node_runner "https://github.com/red1-rahman/budgetick/blob/main/scripts/run_experiments.py"
click node_backend "https://github.com/red1-rahman/budgetick/blob/main/src/budgetick/backends.py"
click node_astar "https://github.com/red1-rahman/budgetick/blob/main/src/budgetick/astar.py"
click node_influence "https://github.com/red1-rahman/budgetick/blob/main/src/budgetick/influence_map.py"
click node_utility "https://github.com/red1-rahman/budgetick/blob/main/src/budgetick/utility_ai.py"
click node_data_parser "https://github.com/red1-rahman/budgetick/blob/main/src/budgetick/data.py"
click node_game_data "https://github.com/red1-rahman/budgetick/tree/main/data"
click node_array_types "https://github.com/red1-rahman/budgetick/blob/main/src/budgetick/_types.py"
click node_harness "https://github.com/red1-rahman/budgetick/blob/main/src/budgetick/harness.py"
click node_results "https://github.com/red1-rahman/budgetick/blob/main/src/budgetick/harness.py"

classDef oiBlue fill:#0072B2,stroke:#000000,stroke-width:1.5px,color:#FFFFFF
classDef oiOrange fill:#E69F00,stroke:#000000,stroke-width:1.5px,color:#000000
classDef oiGreen fill:#009E73,stroke:#000000,stroke-width:1.5px,color:#FFFFFF
classDef oiPurple fill:#CC79A7,stroke:#000000,stroke-width:1.5px,color:#000000
classDef oiSky fill:#56B4E9,stroke:#000000,stroke-width:1.5px,color:#000000
class node_config,node_runner,node_backend oiBlue
class node_astar,node_influence,node_utility,node_array_types oiOrange
class node_data_parser,node_game_data oiGreen
class node_harness,node_results oiPurple
class node_researcher oiSky
```
