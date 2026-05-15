from __future__ import annotations

from collections.abc import Iterable

from .domain import DeclarativeDomain
from .types import Action, JsonValue, Node, SearchConfig


class TreeError(ValueError):
    """Raised when a search-tree operation is invalid."""


class SearchTree:
    """Persistent state/action search tree for one planning problem."""

    root_id = "root"

    def __init__(self, initial_state: JsonValue, root_metadata: dict[str, JsonValue] | None = None) -> None:
        self.nodes: dict[str, Node] = {
            self.root_id: Node(node_id=self.root_id, state=initial_state, metadata=root_metadata or {})
        }
        self._next_node_index = 1

    @property
    def root(self) -> Node:
        return self.nodes[self.root_id]

    def get_node(self, node_id: str) -> Node:
        try:
            return self.nodes[node_id]
        except KeyError as exc:
            raise TreeError(f"Unknown node: {node_id}") from exc

    def add_actions(self, node_id: str, actions: Iterable[Action]) -> list[Action]:
        node = self.get_node(node_id)
        if node.terminal:
            raise TreeError(f"Cannot expand terminal node: {node_id}")

        added: list[Action] = []
        for action in actions:
            action_id = action.action_id or self._next_action_id(node)
            if action_id in node.actions:
                raise TreeError(f"Action already exists on {node_id}: {action_id}")
            if action.prior is not None and action.prior < 0:
                raise TreeError("Action prior must be non-negative")
            stored = Action(
                action_id=action_id,
                action=action.action,
                prior=action.prior,
                metadata=dict(action.metadata),
                child_id=action.child_id,
            )
            node.actions[action_id] = stored
            added.append(stored)

        node.expanded = True
        return added

    def record_transition(
        self,
        node_id: str,
        action_id: str,
        resulting_state: JsonValue,
        *,
        terminal: bool = False,
        metadata: dict[str, JsonValue] | None = None,
    ) -> Node:
        parent = self.get_node(node_id)
        if action_id not in parent.actions:
            raise TreeError(f"Unknown action on {node_id}: {action_id}")

        action = parent.actions[action_id]
        if action.child_id is not None:
            raise TreeError(f"Action already has a recorded transition: {action_id}")

        child_id = self._next_node_id()
        child = Node(
            node_id=child_id,
            state=resulting_state,
            parent_id=node_id,
            incoming_action_id=action_id,
            metadata=metadata or {},
            terminal=terminal,
        )
        self.nodes[child_id] = child
        action.child_id = child_id
        return child

    def evaluate_node(
        self,
        node_id: str,
        value: float,
        *,
        terminal: bool | None = None,
        metadata: dict[str, JsonValue] | None = None,
    ) -> list[str]:
        node = self.get_node(node_id)
        if terminal is not None:
            node.terminal = terminal
        if metadata:
            node.metadata.update(metadata)

        visited: list[str] = []
        current: Node | None = node
        while current is not None:
            current.visits += 1
            current.total_reward += value
            visited.append(current.node_id)
            current = self.nodes[current.parent_id] if current.parent_id is not None else None
        return visited

    def linked_children(self, node_id: str) -> list[tuple[Action, Node]]:
        node = self.get_node(node_id)
        children: list[tuple[Action, Node]] = []
        for action in node.actions.values():
            if action.child_id is not None:
                children.append((action, self.get_node(action.child_id)))
        return children

    def best_action(self, node_id: str, *, criterion: str = "visits") -> tuple[Action, Node]:
        children = self.linked_children(node_id)
        if not children:
            raise TreeError(f"Node has no child transitions: {node_id}")

        if criterion == "visits":
            return max(children, key=lambda item: (item[1].visits, item[1].mean_value))
        if criterion == "value":
            return max(children, key=lambda item: (item[1].mean_value, item[1].visits))
        raise TreeError(f"Unknown best-action criterion: {criterion}")

    def best_path(self, node_id: str, *, criterion: str = "visits", max_depth: int = 10) -> list[dict[str, JsonValue]]:
        path: list[dict[str, JsonValue]] = []
        current_id = node_id
        for _ in range(max_depth):
            try:
                action, child = self.best_action(current_id, criterion=criterion)
            except TreeError:
                break
            path.append(
                {
                    "action_id": action.action_id,
                    "action": action.action,
                    "node_id": child.node_id,
                    "state": child.state,
                    "visits": child.visits,
                    "mean_value": child.mean_value,
                    "terminal": child.terminal,
                }
            )
            if child.terminal:
                break
            current_id = child.node_id
        return path

    def summary(self, node_id: str | None = None) -> dict[str, JsonValue]:
        root = self.get_node(node_id or self.root_id)
        root_children = [
            {
                "action_id": action.action_id,
                "action": action.action,
                "prior": action.prior,
                "child_id": action.child_id,
                "visits": self.nodes[action.child_id].visits if action.child_id else 0,
                "mean_value": self.nodes[action.child_id].mean_value if action.child_id else 0.0,
            }
            for action in root.actions.values()
        ]
        frontier_nodes = [
            node.node_id
            for node in self.nodes.values()
            if not node.terminal and (not node.expanded or node.unexpanded_actions or node.visits == 0)
        ]
        terminal_nodes = [node.node_id for node in self.nodes.values() if node.terminal]

        return {
            "root_id": root.node_id,
            "node_count": len(self.nodes),
            "root_visits": root.visits,
            "root_total_reward": root.total_reward,
            "root_mean_value": root.mean_value,
            "root_children": root_children,
            "frontier_nodes": frontier_nodes,
            "terminal_nodes": terminal_nodes,
        }

    def _next_node_id(self) -> str:
        node_id = f"n{self._next_node_index}"
        self._next_node_index += 1
        return node_id

    @staticmethod
    def _next_action_id(node: Node) -> str:
        return f"a{len(node.actions) + 1}"


class SearchSession:
    """One named planning problem/session."""

    def __init__(
        self,
        problem_id: str,
        initial_state: JsonValue,
        *,
        config: SearchConfig | None = None,
        domain: DeclarativeDomain | None = None,
        metadata: dict[str, JsonValue] | None = None,
    ) -> None:
        self.problem_id = problem_id
        self.config = config or SearchConfig()
        self.domain = domain
        self.tree = SearchTree(initial_state, root_metadata=metadata)
