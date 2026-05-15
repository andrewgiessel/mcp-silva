from __future__ import annotations

import asyncio

from mcp_silva.models import CreateProblemRequest, ListSearchRunsRequest, SearchStatusRequest, StartSearchRequest, StopSearchRequest
from mcp_silva.server import ProblemStore


def domain_payload() -> dict[str, object]:
    return {
        "actions": [
            {
                "action_id": "right",
                "action": {"move": 1},
                "effects": [{"op": "increment", "path": "/position", "value": 1}],
                "prior": 1.0,
            }
        ],
        "terminal": {"all": [{"path": "/position", "op": "gte", "value": 2}]},
        "reward": {"default": -0.01, "terminal": 1.0},
    }


def test_search_run_can_start_and_complete() -> None:
    async def run_test() -> None:
        store = ProblemStore()
        store.create_problem(
            CreateProblemRequest.model_validate(
                {
                    "problem_id": "line",
                    "initial_state": {"position": 0},
                    "domain": domain_payload(),
                }
            )
        )

        started = store.start_search(StartSearchRequest(problem_id="line", iterations=5))
        run_id = started["run_id"]
        task = store.runs[run_id].task
        assert task is not None
        await task

        status = store.search_status(SearchStatusRequest(problem_id="line", run_id=run_id))

        assert status["status"] == "completed"
        assert status["iterations_completed"] == 5
        assert status["summary"]["node_count"] >= 2

    asyncio.run(run_test())


def test_search_run_can_be_stopped_and_listed() -> None:
    async def run_test() -> None:
        store = ProblemStore()
        store.create_problem(
            CreateProblemRequest.model_validate(
                {
                    "problem_id": "line",
                    "initial_state": {"position": 0},
                    "domain": domain_payload(),
                }
            )
        )

        started = store.start_search(StartSearchRequest(problem_id="line", iterations=100_000))
        run_id = started["run_id"]
        stopped = store.stop_search(StopSearchRequest(problem_id="line", run_id=run_id))
        task = store.runs[run_id].task
        assert task is not None
        await task

        listed = store.list_search_runs(ListSearchRunsRequest(problem_id="line"))
        status = store.search_status(SearchStatusRequest(problem_id="line", run_id=run_id))

        assert stopped["status"] in {"queued", "stopping", "running"}
        assert status["status"] in {"cancelled", "completed"}
        assert listed["runs"][0]["run_id"] == run_id

    asyncio.run(run_test())
