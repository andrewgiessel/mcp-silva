# Silva

Silva is an MCP server for explicit state/action tree planning.

The core idea is "model to world model": an LLM works with a user to turn a planning problem into a small executable world model, then Silva runs MCTS against that model offline. Silva keeps the search tree, applies UCT bookkeeping, expands legal actions, applies declared transitions, evaluates terminal/reward rules, and returns the best current plan.

Silva is not web search, project planning, or generic "structured reasoning." It is an algorithmic planning/search workbench for JSON-serializable states and actions.

## Why It Exists

Most users can describe a planning problem, and LLMs can often help formalize that problem. Far fewer users want to implement MCTS correctly. Silva separates those jobs:

- The user and LLM define the world model: state, actions, transitions, terminal conditions, rewards, and optional priors.
- Silva runs the search: persistent tree state, selection, expansion, evaluation, backpropagation, async search runs, and best-plan extraction.
- For domains that cannot yet be expressed declaratively, Silva still supports manual interactive tools where the client supplies actions, transitions, and evaluations step by step.

The current engine implements UCT MCTS. Future versions can add A*, beam search, PUCT, stochastic outcome branches, richer world-model operations, and export formats.

## Relationship To Other Tools

Silva was inspired by the TypeScript `mcp-reasoner` project, but it is a clean Python design. `mcp-reasoner` is useful attribution context for beam/MCTS-style reasoning traces, while Silva is focused on explicit state/action planning and executable world models.

Compared with `mcts-mcp-server`, `saplings`, and project-planning MCPs, Silva's boundary is narrower and more algorithmic: it does not plan projects, search the web, or score text thoughts as a substitute for domain state. It maintains explicit search trees over JSON states and actions.

Silva is intended to sit beside:

- `mcp-ortools`: deterministic constraint optimization.
- `mcp-cathedral`: future probabilistic modeling and inference.
- `mcp-silva`: sequential decision/search/planning over explicit state/action trees.

## Installation

```bash
uv sync
```

## MCP Configuration

Example MCP server configuration:

```json
{
  "mcpServers": {
    "silva": {
      "command": "uv",
      "args": ["run", "mcp-silva"],
      "cwd": "/Users/andrewgiessel/_repos/mcp-silva"
    }
  }
}
```

## Tools

Primary autonomous search tools:

- `create_problem`: create a persistent search session with an initial state, search config, and optional executable world model.
- `start_search`: start an async MCTS run for a problem with an executable world model.
- `search_status`: poll a run for status, iterations completed, current best path, and tree summary.
- `stop_search`: request cancellation for a running search.
- `list_search_runs`: list known search runs, optionally filtered by problem.
- `best_action`: return the current best action/path by visits or mean value.
- `tree_summary`: return compact node, value, frontier, and terminal stats.
- `reset_problem`: delete a search session.

Advanced/manual tools:

- `expand_node`: add candidate actions to a node, optionally with priors and metadata.
- `record_transition`: record the resulting state for an action and link a child node.
- `evaluate_node`: assign a value/reward and terminal status, then backpropagate through ancestors.
- `run_mcts`: run UCT bookkeeping until client/domain input is needed.

## World Model Usage Flow

1. User describes a problem.
2. The LLM translates it into a Silva world model.
3. The client calls `create_problem` with `initial_state` and `domain`.
4. The client calls `start_search`.
5. The client polls `search_status`.
6. The client calls `best_action` when it wants the current best plan.

Example problem: move from position `0` to position `3`.

```json
{
  "problem_id": "line-world",
  "initial_state": {"position": 0},
  "config": {"exploration_constant": 1.41421356237},
  "domain": {
    "actions": [
      {
        "action_id": "right",
        "action": {"move": 1},
        "effects": [{"op": "increment", "path": "/position", "value": 1}],
        "prior": 0.8
      },
      {
        "action_id": "left",
        "action": {"move": -1},
        "effects": [{"op": "decrement", "path": "/position", "value": 1}],
        "prior": 0.2,
        "when": {"all": [{"path": "/position", "op": "gt", "value": 0}]}
      }
    ],
    "terminal": {
      "all": [{"path": "/position", "op": "gte", "value": 3}]
    },
    "reward": {
      "default": -0.01,
      "terminal": 1.0
    }
  }
}
```

Start a search run:

```json
{
  "problem_id": "line-world",
  "node_id": "root",
  "iterations": 1000,
  "time_limit_ms": 1000
}
```

Poll status:

```json
{
  "problem_id": "line-world",
  "run_id": "run-id"
}
```

Get the best plan:

```json
{
  "problem_id": "line-world",
  "node_id": "root",
  "criterion": "visits",
  "max_depth": 10
}
```

## Declarative Domain MVP

The current world model language is intentionally small:

- State is a JSON object.
- Actions are explicit JSON action entries.
- Optional `when` predicates control legal actions.
- Effects support `set`, `increment`, `decrement`, and `append`.
- Paths use JSON Pointer style, such as `/position` or `/agent/x`.
- Terminal and reward rules use predicates with `eq`, `ne`, `lt`, `lte`, `gt`, `gte`, and `contains`.
- Rewards support a default value, a terminal bonus, and conditional additive rules.

This is not a general programming language. It is a first executable substrate that lets the LLM and user define simple deterministic planning worlds without Python callbacks.

## Manual Mode

For arbitrary domains that cannot yet fit the declarative world model, use the lower-level interactive loop:

1. `create_problem` with only an initial state.
2. `expand_node` with candidate actions.
3. `run_mcts` to ask Silva what it wants next.
4. `record_transition` or `evaluate_node` when Silva requests domain input.
5. `best_action` to extract the current best plan.

In manual mode Silva will not invent transitions or rewards. It returns structured requests like `needs_expansion`, `needs_transition`, or `needs_evaluation`.

## Benchmarks

Silva includes a small deterministic planning benchmark for the executable world-model engine:

```bash
uv run mcp-silva-bench
uv run mcp-silva-bench --json
```

The initial suite lives in `src/mcp_silva/benchmarks/scenarios.json`. It contains hand-authored world models with known expected behavior, such as:

- `line_reach_3`: reach a target position without illegal negative moves.
- `trap_detour`: prefer a safer route over a tempting high-prior trap route.
- `key_door`: collect a key before entering the locked goal room.

Each scenario is scored on:

- Search completion.
- Whether a plan was found.
- Expected first action.
- Terminal goal reach.
- Maximum acceptable plan length.
- Minimum expected value.

This is the **Silva engine score**: it answers whether the search engine behaves well when the world model is already correct.

Silva also includes a first **LLM world-model authoring benchmark** scaffold:

```bash
uv run mcp-silva-authoring-bench --export-prompts
uv run mcp-silva-authoring-bench --references
uv run mcp-silva-authoring-bench --submissions submissions.json
```

The authoring benchmark lives in `src/mcp_silva/benchmarks/authoring_scenarios.json`. It gives the LLM natural-language planning tasks and asks it to return Silva `domain` JSON. The benchmark then runs Silva against the submitted domain and scores the resulting plan with the same objective checks as the engine benchmark.

Expected submission format:

```json
{
  "line_reach_3_nl": {
    "actions": [
      {
        "action_id": "right",
        "action": {"move": 1},
        "effects": [{"op": "increment", "path": "/position", "value": 1}]
      }
    ],
    "terminal": {"all": [{"path": "/position", "op": "gte", "value": 3}]},
    "reward": {"default": -0.01, "terminal": 1.0}
  }
}
```

For paper-style evaluation, keep three scoreboards separate:

- **LLM alone:** ask the model for a final plan directly, then score the plan with a reference evaluator.
- **Structured LLM:** ask the model to reason in a structured format, but without Silva search.
- **LLM + Silva:** ask the model to author a Silva world model, run Silva, and score Silva's best path.

The current repository implements the engine score and the LLM+Silva domain-submission score. The LLM-alone and structured-LLM arms should use the same natural-language prompts and independent reference checks so the comparison measures planning quality rather than prompt formatting.

## Development

```bash
uv run pytest
uv run ruff check .
uv run pyright
```

The package layout keeps the engine independent from MCP:

```text
src/mcp_silva/
  server.py
  models.py
  engine/
    domain.py
    runner.py
    types.py
    tree.py
    mcts.py
    policies.py
```

The `engine/` layer can be imported and tested as a normal Python library.
