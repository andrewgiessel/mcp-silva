from __future__ import annotations

import math

import pytest

from mcp_silva.engine import Action, MCTSOrchestrator, SearchConfig, SearchSession, SearchTree
from mcp_silva.engine.policies import choose_uct_child
from mcp_silva.engine.tree import TreeError


def test_create_session_has_root_state() -> None:
    session = SearchSession("p1", {"position": 0})

    assert session.problem_id == "p1"
    assert session.tree.root.node_id == "root"
    assert session.tree.root.state == {"position": 0}
    assert session.tree.root.visits == 0


def test_add_actions_records_candidate_actions() -> None:
    tree = SearchTree({"position": 0})
    added = tree.add_actions(
        "root",
        [
            Action(action_id="left", action={"move": -1}, prior=0.25),
            Action(action_id="right", action={"move": 1}, prior=0.75),
        ],
    )

    assert [action.action_id for action in added] == ["left", "right"]
    assert tree.root.expanded is True
    assert tree.root.actions["right"].prior == 0.75


def test_record_transition_creates_linked_child() -> None:
    tree = SearchTree({"position": 0})
    tree.add_actions("root", [Action(action_id="right", action={"move": 1})])

    child = tree.record_transition("root", "right", {"position": 1}, metadata={"source": "test"})

    assert child.parent_id == "root"
    assert child.incoming_action_id == "right"
    assert child.state == {"position": 1}
    assert child.metadata == {"source": "test"}
    assert tree.root.actions["right"].child_id == child.node_id


def test_evaluate_node_backpropagates_to_ancestors() -> None:
    tree = SearchTree({"position": 0})
    tree.add_actions("root", [Action(action_id="right", action={"move": 1})])
    child = tree.record_transition("root", "right", {"position": 1})

    updated = tree.evaluate_node(child.node_id, 0.8, terminal=True)

    assert updated == [child.node_id, "root"]
    assert child.terminal is True
    assert child.visits == 1
    assert abs(child.total_reward - 0.8) < 1e-9
    assert tree.root.visits == 1
    assert abs(tree.root.mean_value - 0.8) < 1e-9


def test_uct_selection_prefers_unvisited_children() -> None:
    tree = SearchTree({"position": 0})
    tree.add_actions(
        "root",
        [
            Action(action_id="visited", action={"move": 1}),
            Action(action_id="unvisited", action={"move": 2}),
        ],
    )
    visited = tree.record_transition("root", "visited", {"position": 1})
    unvisited = tree.record_transition("root", "unvisited", {"position": 2})
    tree.evaluate_node(visited.node_id, 0.9)

    action, child = choose_uct_child(tree.root, tree.linked_children("root"), math.sqrt(2))

    assert action.action_id == "unvisited"
    assert child.node_id == unvisited.node_id


def test_best_action_by_visits_and_value() -> None:
    tree = SearchTree({"position": 0})
    tree.add_actions(
        "root",
        [
            Action(action_id="safe", action={"move": 1}),
            Action(action_id="risky", action={"move": 2}),
        ],
    )
    safe = tree.record_transition("root", "safe", {"position": 1})
    risky = tree.record_transition("root", "risky", {"position": 2})
    tree.evaluate_node(safe.node_id, 0.5)
    tree.evaluate_node(safe.node_id, 0.5)
    tree.evaluate_node(risky.node_id, 0.9)

    by_visits, _ = tree.best_action("root", criterion="visits")
    by_value, _ = tree.best_action("root", criterion="value")

    assert by_visits.action_id == "safe"
    assert by_value.action_id == "risky"


def test_mcts_orchestrator_reports_needed_domain_inputs() -> None:
    tree = SearchTree({"position": 0})
    orchestrator = MCTSOrchestrator(SearchConfig())

    first = orchestrator.next_request(tree)
    assert first.status == "needs_expansion"
    assert first.node_id == "root"

    tree.add_actions("root", [Action(action_id="right", action={"move": 1}, prior=0.9)])
    second = orchestrator.next_request(tree)
    assert second.status == "needs_transition"
    assert second.action_id == "right"

    child = tree.record_transition("root", "right", {"position": 1})
    third = orchestrator.next_request(tree)
    assert third.status == "needs_evaluation"
    assert third.node_id == child.node_id


def test_sessions_are_isolated() -> None:
    session_a = SearchSession("a", {"position": 0})
    session_b = SearchSession("b", {"position": 10})

    session_a.tree.add_actions("root", [Action(action_id="right", action={"move": 1})])

    assert session_a.tree.root.actions
    assert session_b.tree.root.actions == {}
    assert session_b.tree.root.state == {"position": 10}


def test_invalid_tree_operations_raise_errors() -> None:
    tree = SearchTree({"position": 0})

    with pytest.raises(TreeError):
        tree.record_transition("root", "missing", {"position": 1})
