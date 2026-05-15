from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

import mcp.server.stdio
import mcp.types as types
from mcp.server import NotificationOptions, Server
from mcp.server.models import InitializationOptions
from mcp.shared.exceptions import McpError
from pydantic import ValidationError

from . import __version__
from .engine import Action, DomainError, MCTSOrchestrator, MCTSRunner, SearchConfig, SearchSession
from .engine.tree import TreeError
from .models import (
    BestActionRequest,
    CreateProblemRequest,
    EvaluateNodeRequest,
    ExpandNodeRequest,
    ListSearchRunsRequest,
    RecordTransitionRequest,
    ResetProblemRequest,
    RunMCTSRequest,
    SearchStatusRequest,
    StartSearchRequest,
    StopSearchRequest,
    TreeSummaryRequest,
)

logger = logging.getLogger(__name__)


def mcp_error(code: int, message: str, data: Any | None = None) -> McpError:
    return McpError(types.ErrorData(code=code, message=message, data=data))


def json_content(payload: Any) -> list[types.TextContent]:
    return [types.TextContent(type="text", text=json.dumps(payload, indent=2, sort_keys=True))]


def _best_path_payload() -> list[dict[str, Any]]:
    return []


def _summary_payload() -> dict[str, Any]:
    return {}


@dataclass
class SearchRun:
    run_id: str
    problem_id: str
    root_node_id: str
    requested_iterations: int
    time_limit_ms: int | None
    status: str = "queued"
    iterations_completed: int = 0
    stopped_reason: str | None = None
    error: str | None = None
    best_path: list[dict[str, Any]] = field(default_factory=_best_path_payload)
    summary: dict[str, Any] = field(default_factory=_summary_payload)
    started_at: float | None = None
    finished_at: float | None = None
    stop_event: asyncio.Event = field(default_factory=asyncio.Event)
    task: asyncio.Task[None] | None = None


class ProblemStore:
    """In-memory search-session registry for the MCP server process."""

    def __init__(self) -> None:
        self.sessions: dict[str, SearchSession] = {}
        self.runs: dict[str, SearchRun] = {}

    def create_problem(self, request: CreateProblemRequest) -> dict[str, Any]:
        problem_id = request.problem_id or f"problem-{uuid4().hex}"
        if problem_id in self.sessions:
            raise TreeError(f"Problem already exists: {problem_id}")

        session = SearchSession(
            problem_id=problem_id,
            initial_state=request.initial_state,
            config=SearchConfig(exploration_constant=request.config.exploration_constant),
            domain=request.domain.to_engine() if request.domain is not None else None,
            metadata=request.metadata,
        )
        self.sessions[problem_id] = session
        return {
            "problem_id": problem_id,
            "root_id": session.tree.root_id,
            "config": {"exploration_constant": session.config.exploration_constant},
            "has_domain": session.domain is not None,
        }

    def expand_node(self, request: ExpandNodeRequest) -> dict[str, Any]:
        session = self._session(request.problem_id)
        actions = [
            Action(
                action_id=item.action_id or "",
                action=item.action,
                prior=item.prior,
                metadata=item.metadata,
            )
            for item in request.actions
        ]
        added = session.tree.add_actions(request.node_id, actions)
        return {
            "problem_id": request.problem_id,
            "node_id": request.node_id,
            "actions": [self._action_payload(action) for action in added],
        }

    def record_transition(self, request: RecordTransitionRequest) -> dict[str, Any]:
        session = self._session(request.problem_id)
        child = session.tree.record_transition(
            request.node_id,
            request.action_id,
            request.resulting_state,
            terminal=request.terminal,
            metadata=request.metadata,
        )
        return {
            "problem_id": request.problem_id,
            "parent_id": request.node_id,
            "action_id": request.action_id,
            "node": self._node_payload(child),
        }

    def evaluate_node(self, request: EvaluateNodeRequest) -> dict[str, Any]:
        session = self._session(request.problem_id)
        updated_nodes = session.tree.evaluate_node(
            request.node_id,
            request.value,
            terminal=request.terminal,
            metadata=request.metadata,
        )
        node = session.tree.get_node(request.node_id)
        return {
            "problem_id": request.problem_id,
            "node_id": request.node_id,
            "updated_nodes": updated_nodes,
            "visits": node.visits,
            "total_reward": node.total_reward,
            "mean_value": node.mean_value,
        }

    def run_mcts(self, request: RunMCTSRequest) -> dict[str, Any]:
        session = self._session(request.problem_id)
        orchestrator = MCTSOrchestrator(session.config)
        requests = [orchestrator.next_request(session.tree, request.node_id).as_dict() for _ in range(request.max_steps)]
        return {
            "problem_id": request.problem_id,
            "requests": requests,
        }

    def start_search(self, request: StartSearchRequest) -> dict[str, Any]:
        session = self._session(request.problem_id)
        if session.domain is None:
            raise TreeError("Problem has no executable world model; use manual tools or recreate it with a domain")

        session.tree.get_node(request.node_id)
        run_id = f"run-{uuid4().hex}"
        run = SearchRun(
            run_id=run_id,
            problem_id=request.problem_id,
            root_node_id=request.node_id,
            requested_iterations=request.iterations,
            time_limit_ms=request.time_limit_ms,
        )
        self.runs[run_id] = run
        run.task = asyncio.create_task(self._run_search(run))
        return self._run_payload(run)

    def search_status(self, request: SearchStatusRequest) -> dict[str, Any]:
        return self._run_payload(self._run(request.problem_id, request.run_id))

    def stop_search(self, request: StopSearchRequest) -> dict[str, Any]:
        run = self._run(request.problem_id, request.run_id)
        run.stop_event.set()
        if run.task is not None and not run.task.done():
            run.status = "stopping"
        return self._run_payload(run)

    def list_search_runs(self, request: ListSearchRunsRequest) -> dict[str, Any]:
        runs = [
            run
            for run in self.runs.values()
            if request.problem_id is None or run.problem_id == request.problem_id
        ]
        return {"runs": [self._run_payload(run) for run in runs]}

    def best_action(self, request: BestActionRequest) -> dict[str, Any]:
        session = self._session(request.problem_id)
        action, child = session.tree.best_action(request.node_id, criterion=request.criterion)
        return {
            "problem_id": request.problem_id,
            "node_id": request.node_id,
            "criterion": request.criterion,
            "action": self._action_payload(action),
            "child": self._node_payload(child),
            "path": session.tree.best_path(
                request.node_id,
                criterion=request.criterion,
                max_depth=request.max_depth,
            ),
        }

    def tree_summary(self, request: TreeSummaryRequest) -> dict[str, Any]:
        session = self._session(request.problem_id)
        return {
            "problem_id": request.problem_id,
            "summary": session.tree.summary(request.node_id),
        }

    def reset_problem(self, request: ResetProblemRequest) -> dict[str, Any]:
        self._session(request.problem_id)
        for run in self.runs.values():
            if run.problem_id == request.problem_id:
                run.stop_event.set()
        del self.sessions[request.problem_id]
        return {"problem_id": request.problem_id, "reset": True}

    async def _run_search(self, run: SearchRun) -> None:
        session = self._session(run.problem_id)
        if session.domain is None:
            run.status = "failed"
            run.error = "Problem has no executable world model"
            run.finished_at = time.time()
            return

        runner = MCTSRunner(session.domain, session.config)
        run.status = "running"
        run.started_at = time.time()
        deadline = time.monotonic() + (run.time_limit_ms / 1000) if run.time_limit_ms is not None else None

        try:
            while run.iterations_completed < run.requested_iterations:
                if run.stop_event.is_set():
                    run.status = "cancelled"
                    run.stopped_reason = "cancelled"
                    break

                remaining = run.requested_iterations - run.iterations_completed
                batch_size = min(remaining, 100)
                remaining_ms = None
                if deadline is not None:
                    remaining_ms = max(0, int((deadline - time.monotonic()) * 1000))
                    if remaining_ms <= 0:
                        run.status = "completed"
                        run.stopped_reason = "time_limit"
                        break

                result = runner.run(
                    session.tree,
                    root_node_id=run.root_node_id,
                    iterations=batch_size,
                    time_limit_ms=remaining_ms,
                    should_stop=run.stop_event,
                )
                run.iterations_completed += result.iterations_completed
                run.stopped_reason = result.stopped_reason
                run.best_path = result.best_path
                run.summary = result.summary

                if result.stopped_reason in {"cancelled", "time_limit"}:
                    run.status = "cancelled" if result.stopped_reason == "cancelled" else "completed"
                    break

                await asyncio.sleep(0)
            else:
                run.status = "completed"
                run.stopped_reason = "iterations_complete"
        except Exception as exc:
            logger.exception("Search run failed")
            run.status = "failed"
            run.error = str(exc)
        finally:
            if run.status == "running":
                run.status = "completed"
            run.finished_at = time.time()

    def _session(self, problem_id: str) -> SearchSession:
        try:
            return self.sessions[problem_id]
        except KeyError as exc:
            raise TreeError(f"Unknown problem: {problem_id}") from exc

    def _run(self, problem_id: str, run_id: str) -> SearchRun:
        try:
            run = self.runs[run_id]
        except KeyError as exc:
            raise TreeError(f"Unknown search run: {run_id}") from exc
        if run.problem_id != problem_id:
            raise TreeError(f"Search run {run_id} does not belong to problem {problem_id}")
        return run

    @staticmethod
    def _run_payload(run: SearchRun) -> dict[str, Any]:
        return {
            "run_id": run.run_id,
            "problem_id": run.problem_id,
            "root_node_id": run.root_node_id,
            "status": run.status,
            "requested_iterations": run.requested_iterations,
            "iterations_completed": run.iterations_completed,
            "stopped_reason": run.stopped_reason,
            "error": run.error,
            "best_path": run.best_path,
            "summary": run.summary,
            "started_at": run.started_at,
            "finished_at": run.finished_at,
        }

    @staticmethod
    def _action_payload(action: Action) -> dict[str, Any]:
        return {
            "action_id": action.action_id,
            "action": action.action,
            "prior": action.prior,
            "metadata": action.metadata,
            "child_id": action.child_id,
        }

    @staticmethod
    def _node_payload(node: Any) -> dict[str, Any]:
        return {
            "node_id": node.node_id,
            "state": node.state,
            "parent_id": node.parent_id,
            "incoming_action_id": node.incoming_action_id,
            "visits": node.visits,
            "total_reward": node.total_reward,
            "mean_value": node.mean_value,
            "terminal": node.terminal,
            "expanded": node.expanded,
            "metadata": node.metadata,
        }


def tool(name: str, description: str, request_model: type[Any]) -> types.Tool:
    return types.Tool(name=name, description=description, inputSchema=request_model.model_json_schema())


async def serve() -> None:
    logger.info("Starting Silva MCP server")

    server = Server("silva")
    store = ProblemStore()

    @server.list_tools()
    async def list_tools() -> list[types.Tool]:  # pyright: ignore[reportUnusedFunction]
        return [
            tool(
                "create_problem",
                "Create a persistent state/action search problem with an initial JSON state.",
                CreateProblemRequest,
            ),
            tool(
                "expand_node",
                "Add candidate actions to a node, optionally including priors and metadata.",
                ExpandNodeRequest,
            ),
            tool(
                "record_transition",
                "Record the resulting state from taking an action, linking it as a child node.",
                RecordTransitionRequest,
            ),
            tool(
                "evaluate_node",
                "Record a value/reward for a node and backpropagate it through ancestors.",
                EvaluateNodeRequest,
            ),
            tool(
                "run_mcts",
                "Run UCT bookkeeping until domain input is needed, returning structured requests.",
                RunMCTSRequest,
            ),
            tool(
                "start_search",
                "Start an async MCTS search run using the problem's executable world model.",
                StartSearchRequest,
            ),
            tool(
                "search_status",
                "Return current status, stats, and best path for an async search run.",
                SearchStatusRequest,
            ),
            tool(
                "stop_search",
                "Request cancellation for a running async search.",
                StopSearchRequest,
            ),
            tool(
                "list_search_runs",
                "List async search runs, optionally filtered by problem.",
                ListSearchRunsRequest,
            ),
            tool(
                "best_action",
                "Return the current best action and path by visits or mean value.",
                BestActionRequest,
            ),
            tool(
                "tree_summary",
                "Return compact tree statistics, root children, frontier nodes, and terminals.",
                TreeSummaryRequest,
            ),
            tool(
                "reset_problem",
                "Delete one persistent search problem/session.",
                ResetProblemRequest,
            ),
        ]

    @server.call_tool()
    async def handle_call_tool(  # pyright: ignore[reportUnusedFunction]
        name: str,
        arguments: dict[str, Any] | None,
    ) -> list[types.TextContent]:
        logger.debug("Tool call: %s with arguments %s", name, arguments)
        args = arguments or {}

        try:
            match name:
                case "create_problem":
                    return json_content(store.create_problem(CreateProblemRequest.model_validate(args)))
                case "expand_node":
                    return json_content(store.expand_node(ExpandNodeRequest.model_validate(args)))
                case "record_transition":
                    return json_content(store.record_transition(RecordTransitionRequest.model_validate(args)))
                case "evaluate_node":
                    return json_content(store.evaluate_node(EvaluateNodeRequest.model_validate(args)))
                case "run_mcts":
                    return json_content(store.run_mcts(RunMCTSRequest.model_validate(args)))
                case "start_search":
                    return json_content(store.start_search(StartSearchRequest.model_validate(args)))
                case "search_status":
                    return json_content(store.search_status(SearchStatusRequest.model_validate(args)))
                case "stop_search":
                    return json_content(store.stop_search(StopSearchRequest.model_validate(args)))
                case "list_search_runs":
                    return json_content(store.list_search_runs(ListSearchRunsRequest.model_validate(args)))
                case "best_action":
                    return json_content(store.best_action(BestActionRequest.model_validate(args)))
                case "tree_summary":
                    return json_content(store.tree_summary(TreeSummaryRequest.model_validate(args)))
                case "reset_problem":
                    return json_content(store.reset_problem(ResetProblemRequest.model_validate(args)))
                case _:
                    raise mcp_error(types.METHOD_NOT_FOUND, f"Tool {name} not found")
        except ValidationError as exc:
            raise mcp_error(types.INVALID_PARAMS, "Invalid tool arguments", exc.errors()) from exc
        except (DomainError, TreeError) as exc:
            raise mcp_error(types.INVALID_PARAMS, str(exc)) from exc
        except McpError:
            raise
        except Exception as exc:
            logger.exception("Error in %s", name)
            raise mcp_error(types.INTERNAL_ERROR, str(exc)) from exc

    async with mcp.server.stdio.stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream,
            write_stream,
            InitializationOptions(
                server_name="silva",
                server_version=__version__,
                capabilities=server.get_capabilities(
                    notification_options=NotificationOptions(),
                    experimental_capabilities={},
                ),
            ),
        )


def main() -> int:
    try:
        asyncio.run(serve())
        return 0
    except KeyboardInterrupt:
        logger.info("Server stopped by user")
        return 0
    except Exception:
        logger.exception("Server error")
        return 1


if __name__ == "__main__":
    main()
