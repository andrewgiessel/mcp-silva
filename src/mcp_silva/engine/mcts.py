from __future__ import annotations

from dataclasses import dataclass

from .policies import choose_uct_child, choose_unexpanded_action
from .tree import SearchTree
from .types import Action, JsonValue, Node, SearchConfig


@dataclass(frozen=True)
class MCTSRequest:
    """Structured request for the client when domain input is required."""

    status: str
    node_id: str
    message: str
    action_id: str | None = None
    action: JsonValue | None = None
    state: JsonValue | None = None
    path: list[dict[str, JsonValue]] | None = None

    def as_dict(self) -> dict[str, JsonValue]:
        return {
            "status": self.status,
            "node_id": self.node_id,
            "message": self.message,
            "action_id": self.action_id,
            "action": self.action,
            "state": self.state,
            "path": self.path or [],
        }


class MCTSOrchestrator:
    """UCT MCTS bookkeeping for trees whose domain semantics live with the client."""

    def __init__(self, config: SearchConfig | None = None) -> None:
        self.config = config or SearchConfig()

    def next_request(self, tree: SearchTree, start_node_id: str = SearchTree.root_id) -> MCTSRequest:
        """Select a promising frontier and report the next required client action."""

        node = tree.get_node(start_node_id)
        path: list[dict[str, JsonValue]] = []

        while True:
            if node.terminal:
                return MCTSRequest(
                    status="terminal",
                    node_id=node.node_id,
                    state=node.state,
                    path=path,
                    message="Selected node is terminal; no further expansion is needed.",
                )

            if node.parent_id is not None and node.visits == 0:
                return MCTSRequest(
                    status="needs_evaluation",
                    node_id=node.node_id,
                    state=node.state,
                    path=path,
                    message="Evaluate this unevaluated state and call evaluate_node.",
                )

            if not node.expanded:
                return MCTSRequest(
                    status="needs_expansion",
                    node_id=node.node_id,
                    state=node.state,
                    path=path,
                    message="Provide candidate actions for this state by calling expand_node.",
                )

            unexpanded = node.unexpanded_actions
            if unexpanded:
                action = choose_unexpanded_action(unexpanded)
                return self._transition_request(node, action, path)

            linked_children = tree.linked_children(node.node_id)
            if not linked_children:
                return MCTSRequest(
                    status="needs_expansion",
                    node_id=node.node_id,
                    state=node.state,
                    path=path,
                    message="Node has no available child transitions; provide actions with expand_node.",
                )

            action, child = choose_uct_child(node, linked_children, self.config.exploration_constant)
            path.append(self._path_step(action, child))
            node = child

    @staticmethod
    def _transition_request(node: Node, action: Action, path: list[dict[str, JsonValue]]) -> MCTSRequest:
        return MCTSRequest(
            status="needs_transition",
            node_id=node.node_id,
            action_id=action.action_id,
            action=action.action,
            state=node.state,
            path=path,
            message="Apply this action in the domain and call record_transition with the resulting state.",
        )

    @staticmethod
    def _path_step(action: Action, child: Node) -> dict[str, JsonValue]:
        return {
            "action_id": action.action_id,
            "action": action.action,
            "node_id": child.node_id,
            "state": child.state,
            "visits": child.visits,
            "mean_value": child.mean_value,
            "terminal": child.terminal,
        }
