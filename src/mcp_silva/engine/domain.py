from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Literal, cast

from .types import Action, JsonValue

PredicateOp = Literal["eq", "ne", "lt", "lte", "gt", "gte", "contains"]
EffectOp = Literal["set", "increment", "decrement", "append"]


class DomainError(ValueError):
    """Raised when a declarative domain cannot be evaluated."""


def _predicates() -> list["Predicate"]:
    return []


def _metadata() -> dict[str, JsonValue]:
    return {}


def _reward_rules() -> list["RewardRule"]:
    return []


@dataclass(frozen=True)
class Predicate:
    path: str
    op: PredicateOp
    value: JsonValue

    def matches(self, state: JsonValue) -> bool:
        actual = get_path(state, self.path)
        if self.op == "eq":
            return actual == self.value
        if self.op == "ne":
            return actual != self.value
        if self.op == "lt":
            return actual < self.value
        if self.op == "lte":
            return actual <= self.value
        if self.op == "gt":
            return actual > self.value
        if self.op == "gte":
            return actual >= self.value
        if self.op == "contains":
            return self.value in actual
        raise DomainError(f"Unsupported predicate op: {self.op}")


@dataclass(frozen=True)
class Condition:
    all: list[Predicate] = field(default_factory=_predicates)
    any: list[Predicate] = field(default_factory=_predicates)

    def matches(self, state: JsonValue) -> bool:
        if self.all and not builtins_all(predicate.matches(state) for predicate in self.all):
            return False
        if self.any and not builtins_any(predicate.matches(state) for predicate in self.any):
            return False
        return True


@dataclass(frozen=True)
class Effect:
    op: EffectOp
    path: str
    value: JsonValue


@dataclass(frozen=True)
class DomainAction:
    action_id: str
    action: JsonValue
    effects: list[Effect]
    prior: float | None = None
    when: Condition | None = None
    metadata: dict[str, JsonValue] = field(default_factory=_metadata)

    def is_legal(self, state: JsonValue) -> bool:
        return self.when is None or self.when.matches(state)


@dataclass(frozen=True)
class RewardRule:
    value: float
    when: Condition | None = None

    def matches(self, state: JsonValue) -> bool:
        return self.when is None or self.when.matches(state)


@dataclass(frozen=True)
class RewardSpec:
    default: float = 0.0
    terminal: float = 0.0
    rules: list[RewardRule] = field(default_factory=_reward_rules)

    def evaluate(self, state: JsonValue, *, terminal: bool) -> float:
        reward = self.default + (self.terminal if terminal else 0.0)
        for rule in self.rules:
            if rule.matches(state):
                reward += rule.value
        return reward


@dataclass(frozen=True)
class DeclarativeDomain:
    actions: list[DomainAction]
    terminal: Condition | None = None
    reward: RewardSpec = field(default_factory=RewardSpec)

    def __post_init__(self) -> None:
        action_ids = [action.action_id for action in self.actions]
        if len(action_ids) != len(set(action_ids)):
            raise DomainError("Domain action IDs must be unique")

    def legal_actions(self, state: JsonValue) -> list[Action]:
        return [
            Action(
                action_id=domain_action.action_id,
                action=domain_action.action,
                prior=domain_action.prior,
                metadata=domain_action.metadata,
            )
            for domain_action in self.actions
            if domain_action.is_legal(state)
        ]

    def apply(self, state: JsonValue, action_id: str) -> JsonValue:
        action = self._action(action_id)
        next_state = copy.deepcopy(state)
        for effect in action.effects:
            apply_effect(next_state, effect)
        return next_state

    def is_terminal(self, state: JsonValue) -> bool:
        return self.terminal is not None and self.terminal.matches(state)

    def evaluate(self, state: JsonValue, *, terminal: bool | None = None) -> float:
        is_terminal = self.is_terminal(state) if terminal is None else terminal
        return self.reward.evaluate(state, terminal=is_terminal)

    def _action(self, action_id: str) -> DomainAction:
        for action in self.actions:
            if action.action_id == action_id:
                return action
        raise DomainError(f"Unknown domain action: {action_id}")


def get_path(document: JsonValue, path: str) -> JsonValue:
    current: JsonValue = document
    for part in split_path(path):
        if isinstance(current, dict):
            current = cast(dict[str, JsonValue], current)[part]
        elif isinstance(current, list):
            current = cast(list[JsonValue], current)[int(part)]
        else:
            raise DomainError(f"Cannot traverse path {path!r}")
    return current


def set_path(document: JsonValue, path: str, value: JsonValue) -> None:
    parent, key = parent_for_path(document, path)
    if isinstance(parent, dict):
        parent[key] = value
        return
    if isinstance(parent, list):
        parent[int(key)] = value
        return
    raise DomainError(f"Cannot set path {path!r}")


def parent_for_path(document: JsonValue, path: str) -> tuple[JsonValue, str]:
    parts = split_path(path)
    if not parts:
        raise DomainError("Cannot target document root with an effect")

    current: JsonValue = document
    for part in parts[:-1]:
        if isinstance(current, dict):
            current = cast(dict[str, JsonValue], current)[part]
        elif isinstance(current, list):
            current = cast(list[JsonValue], current)[int(part)]
        else:
            raise DomainError(f"Cannot traverse path {path!r}")
    return current, parts[-1]


def apply_effect(state: JsonValue, effect: Effect) -> None:
    if effect.op == "set":
        set_path(state, effect.path, effect.value)
        return

    current = get_path(state, effect.path)
    if effect.op == "increment":
        set_path(state, effect.path, current + effect.value)
        return
    if effect.op == "decrement":
        set_path(state, effect.path, current - effect.value)
        return
    if effect.op == "append":
        if not isinstance(current, list):
            raise DomainError(f"Append target must be a list: {effect.path}")
        cast(list[JsonValue], current).append(effect.value)
        return

    raise DomainError(f"Unsupported effect op: {effect.op}")


def split_path(path: str) -> list[str]:
    if not path.startswith("/"):
        raise DomainError(f"Path must be a JSON pointer: {path}")
    if path == "/":
        return []
    return [part.replace("~1", "/").replace("~0", "~") for part in path.removeprefix("/").split("/")]


builtins_all = all
builtins_any = any
