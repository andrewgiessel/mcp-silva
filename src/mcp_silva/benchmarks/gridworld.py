from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from importlib import resources
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from mcp_silva.engine import MCTSRunner, SearchConfig, SearchTree
from mcp_silva.models import DeclarativeDomainModel


class BenchmarkScenario(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    description: str
    initial_state: Any
    domain: DeclarativeDomainModel
    iterations: int = Field(ge=1)
    expected_first_action: str
    expected_terminal: bool
    expected_max_steps: int = Field(ge=1)
    expected_min_value: float


@dataclass(frozen=True)
class BenchmarkResult:
    name: str
    description: str
    score: float
    passed: bool
    checks: dict[str, bool]
    iterations: int
    best_path: list[dict[str, Any]]
    best_value: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "score": self.score,
            "passed": self.passed,
            "checks": self.checks,
            "iterations": self.iterations,
            "best_path": self.best_path,
            "best_value": self.best_value,
        }


@dataclass(frozen=True)
class BenchmarkSuiteResult:
    score: float
    passed: bool
    results: list[BenchmarkResult]

    def as_dict(self) -> dict[str, Any]:
        return {
            "score": self.score,
            "passed": self.passed,
            "results": [result.as_dict() for result in self.results],
        }


def load_scenarios() -> list[BenchmarkScenario]:
    scenario_text = resources.files("mcp_silva.benchmarks").joinpath("scenarios.json").read_text()
    raw_scenarios = json.loads(scenario_text)
    return [BenchmarkScenario.model_validate(item) for item in raw_scenarios]


def run_scenario(scenario: BenchmarkScenario) -> BenchmarkResult:
    tree = SearchTree(scenario.initial_state)
    domain = scenario.domain.to_engine()
    runner = MCTSRunner(domain, SearchConfig())
    run_result = runner.run(tree, iterations=scenario.iterations)
    best_path = tree.best_path(tree.root_id, criterion="visits", max_depth=scenario.expected_max_steps + 5)
    best_value = best_path[-1]["mean_value"] if best_path else tree.root.mean_value
    first_action = best_path[0]["action_id"] if best_path else None
    terminal = bool(best_path and best_path[-1]["terminal"])

    checks = {
        "search_completed": run_result.iterations_completed == scenario.iterations,
        "has_plan": bool(best_path),
        "first_action": first_action == scenario.expected_first_action,
        "terminal": terminal is scenario.expected_terminal,
        "max_steps": bool(best_path) and len(best_path) <= scenario.expected_max_steps,
        "min_value": best_value >= scenario.expected_min_value,
    }

    score = sum(1 for passed in checks.values() if passed) / len(checks)
    return BenchmarkResult(
        name=scenario.name,
        description=scenario.description,
        score=score,
        passed=all(checks.values()),
        checks=checks,
        iterations=run_result.iterations_completed,
        best_path=best_path,
        best_value=best_value,
    )


def run_suite(scenarios: list[BenchmarkScenario] | None = None) -> BenchmarkSuiteResult:
    selected = scenarios or load_scenarios()
    results = [run_scenario(scenario) for scenario in selected]
    score = sum(result.score for result in results) / len(results) if results else 0.0
    return BenchmarkSuiteResult(score=score, passed=all(result.passed for result in results), results=results)


def format_text_report(suite: BenchmarkSuiteResult) -> str:
    lines = [
        f"Silva benchmark score: {suite.score:.3f}",
        f"Suite passed: {suite.passed}",
        "",
    ]
    for result in suite.results:
        status = "PASS" if result.passed else "FAIL"
        actions = [step["action_id"] for step in result.best_path]
        lines.extend(
            [
                f"{status} {result.name}: score={result.score:.3f}, value={result.best_value:.3f}",
                f"  {result.description}",
                f"  best_actions={actions}",
                f"  checks={result.checks}",
                "",
            ]
        )
    return "\n".join(lines).rstrip()


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the Silva deterministic planning benchmark.")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    args = parser.parse_args()

    suite = run_suite()
    if args.json:
        print(json.dumps(suite.as_dict(), indent=2, sort_keys=True))
    else:
        print(format_text_report(suite))
    return 0 if suite.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
