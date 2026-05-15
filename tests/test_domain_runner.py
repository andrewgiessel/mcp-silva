from __future__ import annotations

import pytest

from mcp_silva.engine import MCTSRunner, SearchConfig, SearchTree
from mcp_silva.engine.domain import (
    Condition,
    DeclarativeDomain,
    DomainAction,
    DomainError,
    Effect,
    Predicate,
    RewardSpec,
)


def line_world() -> DeclarativeDomain:
    return DeclarativeDomain(
        actions=[
            DomainAction(
                action_id="right",
                action={"move": 1},
                effects=[Effect(op="increment", path="/position", value=1)],
                prior=0.9,
            ),
            DomainAction(
                action_id="left",
                action={"move": -1},
                effects=[Effect(op="decrement", path="/position", value=1)],
                prior=0.1,
                when=Condition(all=[Predicate(path="/position", op="gt", value=0)]),
            ),
        ],
        terminal=Condition(all=[Predicate(path="/position", op="gte", value=2)]),
        reward=RewardSpec(default=-0.01, terminal=1.0),
    )


def test_domain_generates_legal_actions() -> None:
    domain = line_world()

    root_actions = domain.legal_actions({"position": 0})
    moved_actions = domain.legal_actions({"position": 1})

    assert [action.action_id for action in root_actions] == ["right"]
    assert {action.action_id for action in moved_actions} == {"left", "right"}


def test_domain_applies_transitions_and_rewards() -> None:
    domain = line_world()

    next_state = domain.apply({"position": 1}, "right")

    assert next_state == {"position": 2}
    assert domain.is_terminal(next_state) is True
    assert abs(domain.evaluate(next_state) - 0.99) < 1e-9


def test_domain_rejects_duplicate_action_ids() -> None:
    with pytest.raises(DomainError):
        DeclarativeDomain(
            actions=[
                DomainAction("same", {"move": 1}, [Effect("increment", "/position", 1)]),
                DomainAction("same", {"move": 2}, [Effect("increment", "/position", 2)]),
            ]
        )


def test_runner_completes_iterations_without_client_input() -> None:
    tree = SearchTree({"position": 0})
    runner = MCTSRunner(line_world(), SearchConfig(exploration_constant=1.0))

    result = runner.run(tree, iterations=20)

    assert result.iterations_completed == 20
    assert result.stopped_reason == "iterations_complete"
    assert tree.root.visits == 20
    assert tree.root.actions["right"].child_id is not None
    assert result.best_path
    assert result.summary["terminal_nodes"]
