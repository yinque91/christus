"""Unified Subject state: one authoritative snapshot for the integration loop."""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .appraisal import AffectState
from .needs import NeedState


@dataclass
class UnifiedSubjectState:
    subject_id: str
    step: int
    world_state: dict[str, Any] = field(default_factory=dict)
    self_state: dict[str, Any] = field(default_factory=dict)
    need_state: NeedState = field(default_factory=NeedState)
    affect_state: AffectState = field(default_factory=AffectState)
    legacy_affect: dict[str, float] = field(default_factory=dict)
    affect_source: str = "appraisal"       # appraisal | legacy | off | mismatched
    active_goals: list[str] = field(default_factory=list)
    expectations: list[dict] = field(default_factory=list)
    memory_references: list[str] = field(default_factory=list)
    resource_budget: dict[str, float] = field(default_factory=dict)
    pending_questions: list[str] = field(default_factory=list)
    appraisal_history: list[dict] = field(default_factory=list)
    updated_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "subject_id": self.subject_id, "step": self.step,
            "world_state": self.world_state, "self_state": self.self_state,
            "need_state": self.need_state.to_dict(),
            "affect_state": self.affect_state.to_dict(),
            "legacy_affect": {k: round(float(v), 6)
                              for k, v in self.legacy_affect.items()},
            "affect_source": self.affect_source,
            "active_goals": list(self.active_goals),
            "expectations": list(self.expectations),
            "memory_references": list(self.memory_references),
            "resource_budget": dict(self.resource_budget),
            "pending_questions": list(self.pending_questions),
            "appraisal_history": list(self.appraisal_history),
            "updated_at": self.updated_at,
        }

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2),
                       encoding="utf-8")
        tmp.replace(path)

    @classmethod
    def load(cls, path: str | Path) -> "UnifiedSubjectState":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        state = cls(subject_id=str(data["subject_id"]), step=int(data["step"]))
        state.world_state = dict(data.get("world_state") or {})
        state.self_state = dict(data.get("self_state") or {})
        state.need_state = NeedState.from_dict(data.get("need_state") or {})
        affect = data.get("affect_state") or {}
        state.affect_state = AffectState(**{k: float(affect[k]) for k in AffectState.__dataclass_fields__ if k in affect})
        state.legacy_affect = {k: float(v) for k, v in (data.get("legacy_affect") or {}).items()}
        state.affect_source = str(data.get("affect_source") or "appraisal")
        state.active_goals = list(data.get("active_goals") or [])
        state.expectations = list(data.get("expectations") or [])
        state.memory_references = list(data.get("memory_references") or [])
        state.resource_budget = dict(data.get("resource_budget") or {})
        state.pending_questions = list(data.get("pending_questions") or [])
        state.appraisal_history = list(data.get("appraisal_history") or [])
        state.updated_at = float(data.get("updated_at") or time.time())
        return state
