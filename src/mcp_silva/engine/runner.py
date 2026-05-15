from __future__ import annotations

import time
from dataclasses import dataclass

from .domain import DeclarativeDomain
from .policies import choose_uct_child, choose_unexpanded_action
from .tree import SearchTree
from .types import JsonValue, SearchConfig


@dataclass(frozen=True)
class RunResult:
    iterations_completed: int
    stopped_reason: str
    elapsed_ms: int
    best_path: list[dict[str, JsonValue]]
    summary: dict[str, JsonValue]


class MCTSRunner:
    """Runs bounded UCT MCTS iterations against an executable world model."""

    def __init__(self, domain: DeclarativeDomain, config: SearchConfig | None = None) -> None:
        self.domain = domain
        self.config = config or SearchConfig()

    def run(
        self,
        tree: SearchTree,
        *,
        root_node_id: str = SearchTree.root_id,
        iterations: int,
        time_limit_ms: int | None = None,
        should_stop: object | None = None,
    ) -> RunResult:
        started = time.monotonic()
        completed = 0
        stopped_reason = "iterations_complete"

        for _ in range(iterations):
            if self._should_stop(should_stop):
                stopped_reason = "cancelled"
                break
            if time_limit_ms is not None and self._elapsed_ms(started) >= time_limit_ms:
                stopped_reason = "time_limit"
                break

            self.iterate(tree, root_node_id=root_node_id)
            completed += 1

        return RunResult(
            iterations_completed=completed,
            stopped_reason=stopped_reason,
            elapsed_ms=self._elapsed_ms(started),
            best_path=tree.best_path(root_node_id, criterion="visits"),
            summary=tree.summary(root_node_id),
        )

    def iterate(self, tree: SearchTree, *, root_node_id: str = SearchTree.root_id) -> str:
        node = tree.get_node(root_node_id)

        while True:
            if node.terminal or self.domain.is_terminal(node.state):
                node.terminal = True
                tree.evaluate_node(node.node_id, self.domain.evaluate(node.state, terminal=True), terminal=True)
                return node.node_id

            if not node.expanded:
                actions = self.domain.legal_actions(node.state)
                if not actions:
                    tree.evaluate_node(node.node_id, self.domain.evaluate(node.state, terminal=True), terminal=True)
                    node.terminal = True
                    return node.node_id
                tree.add_actions(node.node_id, actions)

            unexpanded = node.unexpanded_actions
            if unexpanded:
                action = choose_unexpanded_action(unexpanded)
                next_state = self.domain.apply(node.state, action.action_id)
                terminal = self.domain.is_terminal(next_state)
                child = tree.record_transition(
                    node.node_id,
                    action.action_id,
                    next_state,
                    terminal=terminal,
                    metadata={"generated_by": "declarative_domain"},
                )
                value = self.domain.evaluate(next_state, terminal=terminal)
                tree.evaluate_node(child.node_id, value, terminal=terminal)
                return child.node_id

            children = tree.linked_children(node.node_id)
            if not children:
                tree.evaluate_node(node.node_id, self.domain.evaluate(node.state, terminal=True), terminal=True)
                node.terminal = True
                return node.node_id

            _, node = choose_uct_child(node, children, self.config.exploration_constant)

    @staticmethod
    def _elapsed_ms(started: float) -> int:
        return int((time.monotonic() - started) * 1000)

    @staticmethod
    def _should_stop(should_stop: object | None) -> bool:
        if should_stop is None:
            return False
        is_set = getattr(should_stop, "is_set", None)
        return bool(is_set()) if callable(is_set) else False
