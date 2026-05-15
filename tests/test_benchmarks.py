from __future__ import annotations

from mcp_silva.benchmarks.gridworld import BenchmarkScenario, format_text_report, load_scenarios, run_scenario, run_suite


def test_included_benchmark_suite_passes() -> None:
    suite = run_suite()

    assert suite.passed is True
    assert suite.score == 1.0
    assert len(suite.results) >= 3
    assert all(result.best_path for result in suite.results)


def test_benchmark_result_detects_wrong_expected_action() -> None:
    base = load_scenarios()[0]
    scenario = BenchmarkScenario.model_validate(
        {
            **base.model_dump(mode="json"),
            "expected_first_action": "not_the_best_action",
        }
    )

    result = run_scenario(scenario)

    assert result.passed is False
    assert result.checks["first_action"] is False
    assert result.score < 1.0


def test_text_report_contains_scenario_names() -> None:
    suite = run_suite()
    report = format_text_report(suite)

    assert "Silva benchmark score" in report
    assert "line_reach_3" in report
    assert "trap_detour" in report
