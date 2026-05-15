from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

JsonValue = Any


def _metadata() -> dict[str, JsonValue]:
    return {}


def _actions() -> dict[str, "Action"]:
    return {}


@dataclass(frozen=True)
class SearchConfig:
    """Search configuration shared by a problem/session."""

    exploration_constant: float = 2**0.5


@dataclass
class Action:
    """A candidate action from a node, optionally linked to a child state."""

    action_id: str
    action: JsonValue
    prior: float | None = None
    metadata: dict[str, JsonValue] = field(default_factory=_metadata)
    child_id: str | None = None

    @property
    def is_expanded(self) -> bool:
        return self.child_id is not None


@dataclass
class Node:
    """A state in a persistent state/action search tree."""

    node_id: str
    state: JsonValue
    parent_id: str | None = None
    incoming_action_id: str | None = None
    metadata: dict[str, JsonValue] = field(default_factory=_metadata)
    actions: dict[str, Action] = field(default_factory=_actions)
    visits: int = 0
    total_reward: float = 0.0
    terminal: bool = False
    expanded: bool = False

    @property
    def mean_value(self) -> float:
        if self.visits == 0:
            return 0.0
        return self.total_reward / self.visits

    @property
    def unexpanded_actions(self) -> list[Action]:
        return [action for action in self.actions.values() if not action.is_expanded]

    @property
    def child_action_ids(self) -> list[str]:
        return [action_id for action_id, action in self.actions.items() if action.child_id is not None]
