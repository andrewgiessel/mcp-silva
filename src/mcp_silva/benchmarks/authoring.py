from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any, cast

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from mcp_silva.benchmarks.gridworld import BenchmarkResult, BenchmarkScenario, run_scenario
from mcp_silva.models import DeclarativeDomainModel


class AuthoringScenario(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    prompt: str
    initial_state: Any
    reference_domain: DeclarativeDomainModel
    iterations: int = Field(ge=1)
    expected_first_action: str
    expected_terminal: bool
    expected_max_steps: int = Field(ge=1)
    expected_min_value: float

    def with_domain(self, domain: DeclarativeDomainModel) -> BenchmarkScenario:
        return BenchmarkScenario(
            name=self.name,
            description=self.prompt,
            initial_state=self.initial_state,
            domain=domain,
            iterations=self.iterations,
            expected_first_action=self.expected_first_action,
            expected_terminal=self.expected_terminal,
            expected_max_steps=self.expected_max_steps,
            expected_min_value=self.expected_min_value,
        )

    def prompt_payload(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "prompt": self.prompt,
            "initial_state": self.initial_state,
            "instructions": (
                "Return a Silva domain JSON object with actions, effects, optional priors, terminal predicates, "
                "and reward rules. Do not include Python callbacks."
            ),
        }


@dataclass(frozen=True)
class AuthoringEvaluation:
    name: str
    valid_submission: bool
    result: BenchmarkResult | None = None
    error: str | None = None

    @property
    def score(self) -> float:
        return self.result.score if self.result is not None else 0.0

    @property
    def passed(self) -> bool:
        return self.result.passed if self.result is not None else False

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "valid_submission": self.valid_submission,
            "score": self.score,
            "passed": self.passed,
            "error": self.error,
            "result": self.result.as_dict() if self.result is not None else None,
        }


@dataclass(frozen=True)
class AuthoringSuiteResult:
    score: float
    passed: bool
    evaluations: list[AuthoringEvaluation]

    def as_dict(self) -> dict[str, Any]:
        return {
            "score": self.score,
            "passed": self.passed,
            "evaluations": [evaluation.as_dict() for evaluation in self.evaluations],
        }


def load_authoring_scenarios() -> list[AuthoringScenario]:
    scenario_text = resources.files("mcp_silva.benchmarks").joinpath("authoring_scenarios.json").read_text()
    raw_scenarios = json.loads(scenario_text)
    return [AuthoringScenario.model_validate(item) for item in raw_scenarios]


def export_prompts(scenarios: list[AuthoringScenario] | None = None) -> list[dict[str, Any]]:
    selected = scenarios or load_authoring_scenarios()
    return [scenario.prompt_payload() for scenario in selected]


def load_submissions(path: Path) -> dict[str, Any]:
    raw: Any = json.loads(path.read_text())
    if isinstance(raw, dict):
        return cast(dict[str, Any], raw)
    if isinstance(raw, list):
        submissions: dict[str, Any] = {}
        raw_items = cast(list[Any], raw)
        for item in raw_items:
            if not isinstance(item, dict):
                raise ValueError("Submission list entries must be objects")
            item_dict = cast(dict[str, Any], item)
            submissions[str(item_dict["name"])] = item_dict["domain"]
        return submissions
    raise ValueError("Submissions must be a JSON object keyed by scenario name or a list of name/domain objects")


def evaluate_authoring(
    submissions: dict[str, Any] | None = None,
    *,
    use_references: bool = False,
    scenarios: list[AuthoringScenario] | None = None,
) -> AuthoringSuiteResult:
    selected = scenarios or load_authoring_scenarios()
    evaluations: list[AuthoringEvaluation] = []

    for scenario in selected:
        try:
            if use_references:
                domain = scenario.reference_domain
            else:
                if submissions is None or scenario.name not in submissions:
                    raise ValueError(f"Missing submission for {scenario.name}")
                domain = DeclarativeDomainModel.model_validate(submissions[scenario.name])

            result = run_scenario(scenario.with_domain(domain))
            evaluations.append(AuthoringEvaluation(name=scenario.name, valid_submission=True, result=result))
        except (KeyError, TypeError, ValueError, ValidationError) as exc:
            evaluations.append(AuthoringEvaluation(name=scenario.name, valid_submission=False, error=str(exc)))

    score = sum(evaluation.score for evaluation in evaluations) / len(evaluations) if evaluations else 0.0
    return AuthoringSuiteResult(score=score, passed=all(evaluation.passed for evaluation in evaluations), evaluations=evaluations)


def format_authoring_report(suite: AuthoringSuiteResult) -> str:
    lines = [
        f"Silva authoring benchmark score: {suite.score:.3f}",
        f"Suite passed: {suite.passed}",
        "",
    ]
    for evaluation in suite.evaluations:
        status = "PASS" if evaluation.passed else "FAIL"
        lines.append(f"{status} {evaluation.name}: score={evaluation.score:.3f}")
        if evaluation.error is not None:
            lines.append(f"  error={evaluation.error}")
        elif evaluation.result is not None:
            actions = [step["action_id"] for step in evaluation.result.best_path]
            lines.append(f"  best_actions={actions}")
            lines.append(f"  checks={evaluation.result.checks}")
        lines.append("")
    return "\n".join(lines).rstrip()


def main() -> int:
    parser = argparse.ArgumentParser(description="Run or export the Silva LLM world-model authoring benchmark.")
    parser.add_argument("--export-prompts", action="store_true", help="Emit natural-language benchmark prompts as JSON.")
    parser.add_argument("--submissions", type=Path, help="Path to a JSON file containing submitted Silva domains.")
    parser.add_argument("--references", action="store_true", help="Score the built-in reference domains.")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    args = parser.parse_args()

    if args.export_prompts:
        print(json.dumps(export_prompts(), indent=2, sort_keys=True))
        return 0

    submissions = load_submissions(args.submissions) if args.submissions is not None else None
    suite = evaluate_authoring(submissions, use_references=args.references)
    if args.json:
        print(json.dumps(suite.as_dict(), indent=2, sort_keys=True))
    else:
        print(format_authoring_report(suite))
    return 0 if suite.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
