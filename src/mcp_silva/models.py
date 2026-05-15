from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .engine.domain import (
    Condition,
    DeclarativeDomain,
    DomainAction,
    Effect,
    Predicate,
    RewardRule,
    RewardSpec,
)


def _ensure_json_serializable(value: Any) -> Any:
    try:
        json.dumps(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("Value must be JSON serializable") from exc
    return value


def _predicate_models() -> list["PredicateModel"]:
    return []


def _reward_rule_models() -> list["RewardRuleModel"]:
    return []


class SilvaModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class SearchConfigModel(SilvaModel):
    exploration_constant: float = Field(default=2**0.5, ge=0)


class PredicateModel(SilvaModel):
    path: str = Field(pattern=r"^/")
    op: Literal["eq", "ne", "lt", "lte", "gt", "gte", "contains"]
    value: Any

    @field_validator("value")
    @classmethod
    def validate_json(cls, value: Any) -> Any:
        return _ensure_json_serializable(value)

    def to_engine(self) -> Predicate:
        return Predicate(path=self.path, op=self.op, value=self.value)


class ConditionModel(SilvaModel):
    all: list[PredicateModel] = Field(default_factory=_predicate_models)
    any: list[PredicateModel] = Field(default_factory=_predicate_models)

    def to_engine(self) -> Condition:
        return Condition(
            all=[predicate.to_engine() for predicate in self.all],
            any=[predicate.to_engine() for predicate in self.any],
        )


class EffectModel(SilvaModel):
    op: Literal["set", "increment", "decrement", "append"]
    path: str = Field(pattern=r"^/")
    value: Any

    @field_validator("value")
    @classmethod
    def validate_json(cls, value: Any) -> Any:
        return _ensure_json_serializable(value)

    def to_engine(self) -> Effect:
        return Effect(op=self.op, path=self.path, value=self.value)


class DomainActionModel(SilvaModel):
    action_id: str = Field(min_length=1)
    action: Any
    effects: list[EffectModel] = Field(min_length=1)
    prior: float | None = Field(default=None, ge=0)
    when: ConditionModel | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("action", "metadata")
    @classmethod
    def validate_json(cls, value: Any) -> Any:
        return _ensure_json_serializable(value)

    def to_engine(self) -> DomainAction:
        return DomainAction(
            action_id=self.action_id,
            action=self.action,
            effects=[effect.to_engine() for effect in self.effects],
            prior=self.prior,
            when=self.when.to_engine() if self.when is not None else None,
            metadata=self.metadata,
        )


class RewardRuleModel(SilvaModel):
    value: float
    when: ConditionModel | None = None

    def to_engine(self) -> RewardRule:
        return RewardRule(value=self.value, when=self.when.to_engine() if self.when is not None else None)


class RewardSpecModel(SilvaModel):
    default: float = 0.0
    terminal: float = 0.0
    rules: list[RewardRuleModel] = Field(default_factory=_reward_rule_models)

    def to_engine(self) -> RewardSpec:
        return RewardSpec(
            default=self.default,
            terminal=self.terminal,
            rules=[rule.to_engine() for rule in self.rules],
        )


class DeclarativeDomainModel(SilvaModel):
    actions: list[DomainActionModel] = Field(min_length=1)
    terminal: ConditionModel | None = None
    reward: RewardSpecModel = Field(default_factory=RewardSpecModel)

    def to_engine(self) -> DeclarativeDomain:
        return DeclarativeDomain(
            actions=[action.to_engine() for action in self.actions],
            terminal=self.terminal.to_engine() if self.terminal is not None else None,
            reward=self.reward.to_engine(),
        )


class ActionInput(SilvaModel):
    action_id: str | None = Field(default=None, min_length=1)
    action: Any
    prior: float | None = Field(default=None, ge=0)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("action", "metadata")
    @classmethod
    def validate_json(cls, value: Any) -> Any:
        return _ensure_json_serializable(value)


class CreateProblemRequest(SilvaModel):
    problem_id: str | None = Field(default=None, min_length=1)
    initial_state: Any
    config: SearchConfigModel = Field(default_factory=SearchConfigModel)
    domain: DeclarativeDomainModel | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("initial_state", "metadata")
    @classmethod
    def validate_json(cls, value: Any) -> Any:
        return _ensure_json_serializable(value)


class ProblemNodeRequest(SilvaModel):
    problem_id: str = Field(min_length=1)
    node_id: str = Field(default="root", min_length=1)


class ExpandNodeRequest(ProblemNodeRequest):
    actions: list[ActionInput] = Field(min_length=1)


class RecordTransitionRequest(ProblemNodeRequest):
    action_id: str = Field(min_length=1)
    resulting_state: Any
    terminal: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("resulting_state", "metadata")
    @classmethod
    def validate_json(cls, value: Any) -> Any:
        return _ensure_json_serializable(value)


class EvaluateNodeRequest(ProblemNodeRequest):
    value: float
    terminal: bool | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("metadata")
    @classmethod
    def validate_json(cls, value: Any) -> Any:
        return _ensure_json_serializable(value)


class RunMCTSRequest(ProblemNodeRequest):
    max_steps: int = Field(default=1, ge=1, le=100)


class StartSearchRequest(ProblemNodeRequest):
    iterations: int = Field(default=100, ge=1, le=100_000)
    time_limit_ms: int | None = Field(default=None, ge=1)


class SearchStatusRequest(SilvaModel):
    problem_id: str = Field(min_length=1)
    run_id: str = Field(min_length=1)


class StopSearchRequest(SearchStatusRequest):
    pass


class ListSearchRunsRequest(SilvaModel):
    problem_id: str | None = Field(default=None, min_length=1)


class BestActionRequest(ProblemNodeRequest):
    criterion: Literal["visits", "value"] = "visits"
    max_depth: int = Field(default=10, ge=1, le=100)


class TreeSummaryRequest(ProblemNodeRequest):
    pass


class ResetProblemRequest(SilvaModel):
    problem_id: str = Field(min_length=1)
