from __future__ import annotations

from mcp_silva.benchmarks.authoring import (
    evaluate_authoring,
    export_prompts,
    format_authoring_report,
    load_authoring_scenarios,
)


def test_reference_authoring_benchmark_passes() -> None:
    suite = evaluate_authoring(use_references=True)

    assert suite.passed is True
    assert suite.score == 1.0
    assert len(suite.evaluations) >= 3


def test_authoring_benchmark_exports_prompts_without_reference_domains() -> None:
    prompts = export_prompts()

    assert prompts
    assert "prompt" in prompts[0]
    assert "initial_state" in prompts[0]
    assert "reference_domain" not in prompts[0]


def test_authoring_benchmark_scores_missing_submission_as_zero() -> None:
    scenario = load_authoring_scenarios()[0]
    suite = evaluate_authoring({}, scenarios=[scenario])

    assert suite.passed is False
    assert suite.score == 0.0
    assert suite.evaluations[0].valid_submission is False


def test_authoring_benchmark_scores_submitted_domain() -> None:
    scenario = load_authoring_scenarios()[0]
    suite = evaluate_authoring(
        {scenario.name: scenario.reference_domain.model_dump(mode="json")},
        scenarios=[scenario],
    )

    assert suite.passed is True
    assert suite.score == 1.0


def test_authoring_report_contains_scores() -> None:
    suite = evaluate_authoring(use_references=True)
    report = format_authoring_report(suite)

    assert "Silva authoring benchmark score" in report
    assert "line_reach_3_nl" in report
