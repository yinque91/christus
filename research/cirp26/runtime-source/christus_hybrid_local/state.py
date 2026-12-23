"""Unified SubjectState view for prompts and UI.

This is a read-only aggregation of the existing runtime state; it does not
replace Subject state and does not write anything.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class SubjectState:
    subject_id: str
    step: int
    turns: int
    started_at: float
    observation: str | None = None
    goal: str | None = None
    affect: dict[str, float] = field(default_factory=dict)
    cognitive: dict[str, Any] = field(default_factory=dict)
    working_memory: dict[str, Any] = field(default_factory=dict)
    memory_index: dict[str, Any] = field(default_factory=dict)
    self_model: dict[str, Any] = field(default_factory=dict)
    social: dict[str, Any] = field(default_factory=dict)
    uncertainty: float | None = None
    resources: dict[str, Any] = field(default_factory=dict)
    permissions: list[str] = field(default_factory=list)
    recent_actions: list[Any] = field(default_factory=list)

    @classmethod
    def from_runtime(cls, state: dict[str, Any], *, observation: str | None = None,
                     goal: str | None = None,
                     permissions: list[str] | None = None) -> "SubjectState":
        affect = {k: round(float(v), 6)
                  for k, v in (state.get("affect") or {}).items()}
        memory = state.get("memory") or {}
        return cls(
            subject_id=str(state.get("subject_id") or "unknown"),
            step=int(state.get("step") or 0),
            turns=int(state.get("turns") or 0),
            started_at=float(state.get("started_at") or time.time()),
            observation=observation,
            goal=goal or state.get("goal"),
            affect=affect,
            cognitive={
                "h_norm": state.get("h_norm"),
                "action": state.get("action"),
                "reward": state.get("reward"),
            },
            working_memory={
                "items": memory.get("working_items"),
                "semantic_contexts": memory.get("semantic_contexts"),
            },
            memory_index={
                "semantic_rules": memory.get("semantic_rules"),
                "revisions": memory.get("revisions"),
                "consolidations": memory.get("consolidations"),
                "summaries": memory.get("summaries"),
            },
            self_model=dict(state.get("self_model") or {}),
            social={},
            uncertainty=None,
            resources={"transformer": (state.get("transformer") or {}).get("available")},
            permissions=list(permissions or []),
            recent_actions=[state.get("action")] if state.get("action") else [],
        )

    def to_context(self) -> dict[str, Any]:
        data = asdict(self)
        data["started_at"] = round(self.started_at, 3)
        return data

    def changed_since(self, other: "SubjectState") -> dict[str, Any]:
        return {
            "step": self.step - other.step,
            "turns": self.turns - other.turns,
            "subject_id_same": self.subject_id == other.subject_id,
            "affect_delta": {k: round(self.affect.get(k, 0.0) - other.affect.get(k, 0.0), 6)
                             for k in set(self.affect) | set(other.affect)},
            "memory_delta": {
                k: (self.memory_index.get(k) or 0) - (other.memory_index.get(k) or 0)
                for k in self.memory_index
            },
        }
