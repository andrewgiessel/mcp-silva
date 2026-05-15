from __future__ import annotations

import pytest
from pydantic import ValidationError

from mcp_silva.models import ActionInput, CreateProblemRequest, ExpandNodeRequest, RecordTransitionRequest


def test_create_problem_accepts_json_state() -> None:
    request = CreateProblemRequest(initial_state={"agent": {"x": 1}, "inventory": ["key"]})

    assert request.initial_state["agent"]["x"] == 1
    assert request.config.exploration_constant > 0


def test_action_rejects_negative_prior() -> None:
    with pytest.raises(ValidationError):
        ActionInput(action={"move": "left"}, prior=-0.1)


def test_model_rejects_non_json_state() -> None:
    with pytest.raises(ValidationError):
        CreateProblemRequest(initial_state={"bad": object()})


def test_expand_node_requires_actions() -> None:
    with pytest.raises(ValidationError):
        ExpandNodeRequest(problem_id="p1", actions=[])


def test_record_transition_rejects_extra_fields() -> None:
    with pytest.raises(ValidationError):
        RecordTransitionRequest.model_validate(
            {
                "problem_id": "p1",
                "action_id": "a1",
                "resulting_state": {"ok": True},
                "unexpected": True,
            }
        )
