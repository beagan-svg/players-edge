"""Validated basic-strategy table loading."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cache
from pathlib import Path

ACTION_SET = {"hit", "stand", "double", "split", "surrender"}


@dataclass(frozen=True)
class BasicStrategyTable:
    name: str
    source: str
    rules: dict[str, str]

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("basic strategy table name cannot be empty")
        if not self.source:
            raise ValueError("basic strategy table source cannot be empty")
        if not self.rules:
            raise ValueError("basic strategy table must contain at least one rule")
        invalid_action_list = sorted({action for action in self.rules.values() if action not in ACTION_SET})
        if invalid_action_list:
            raise ValueError(f"invalid basic strategy actions: {invalid_action_list}")

    def action_for(self, state_list: list[str], legal_action_set: set[str]) -> str | None:
        for state in state_list:
            action = self.rules.get(state)
            if action in legal_action_set:
                return action
        return None


@cache
def load_basic_strategy_table(path: str) -> BasicStrategyTable:
    payload = json.loads(Path(path).read_text())
    return BasicStrategyTable(
        str(payload["name"]),
        str(payload["source"]),
        {str(key): str(value) for key, value in payload["rules"].items()},
    )
