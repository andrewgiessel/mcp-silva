from __future__ import annotations

import math

from .types import Action, Node


def uct_score(parent_visits: int, child: Node, exploration_constant: float) -> float:
    """Upper Confidence Bounds for Trees score for a child node."""

    if child.visits == 0:
        return math.inf

    exploration = exploration_constant * math.sqrt(math.log(max(parent_visits, 1)) / child.visits)
    return child.mean_value + exploration


def choose_uct_child(parent: Node, children: list[tuple[Action, Node]], exploration_constant: float) -> tuple[Action, Node]:
    """Choose a linked child using UCT, breaking ties by prior then action id."""

    if not children:
        raise ValueError("Cannot choose a UCT child without child nodes")

    return max(
        children,
        key=lambda item: (
            uct_score(parent.visits, item[1], exploration_constant),
            item[0].prior or 0.0,
            item[0].action_id,
        ),
    )


def choose_unexpanded_action(actions: list[Action]) -> Action:
    """Choose an unexpanded action, preferring higher priors when provided."""

    if not actions:
        raise ValueError("Cannot choose from an empty action list")
    return max(actions, key=lambda action: (action.prior or 0.0, action.action_id))
