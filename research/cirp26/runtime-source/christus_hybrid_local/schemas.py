"""Structured cognitive request/response for the local engine.

The LLM proposes; the Subject decides. Every field is optional except
`interpretation` and `reply`, and every list is validated to contain strings.
Unknown extra keys are preserved in `raw` but never trusted as facts.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any


class CognitiveValidationError(ValueError):
    pass


def _strings(value: Any, field_name: str) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise CognitiveValidationError(f"{field_name} must be a list")
    out: list[str] = []
    for item in value:
        if isinstance(item, str) and item.strip():
            out.append(item.strip())
        elif isinstance(item, dict):
            # Some models return {"question": "..."} instead of a bare string.
            text = item.get("question") or item.get("text") or item.get("claim")
            if isinstance(text, str) and text.strip():
                out.append(text.strip())
    return out


@dataclass
class CognitiveRequest:
    observation: str
    task: str
    history: list[dict[str, str]] = field(default_factory=list)
    affect: dict[str, float] = field(default_factory=dict)
    state: dict[str, Any] = field(default_factory=dict)
    known_facts: list[str] = field(default_factory=list)
    open_questions: list[str] = field(default_factory=list)
    permissions: list[str] = field(default_factory=list)
    request_id: str = field(default_factory=lambda: "cog_" + uuid.uuid4().hex[:12])

    def to_context(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "observation": self.observation,
            "task": self.task,
            "recent_history": self.history[-6:],
            "affect": self.affect,
            "subject_state": self.state,
            "known_facts": self.known_facts,
            "open_questions": self.open_questions,
            "permissions": self.permissions,
        }


@dataclass
class CognitiveResponse:
    interpretation: str
    reply: str
    known_facts: list[str] = field(default_factory=list)
    hypotheses: list[str] = field(default_factory=list)
    alternatives: list[str] = field(default_factory=list)
    questions: list[str] = field(default_factory=list)
    candidate_goals: list[str] = field(default_factory=list)
    candidate_actions: list[str] = field(default_factory=list)
    memory_candidates: list[str] = field(default_factory=list)
    expected_outcomes: list[str] = field(default_factory=list)
    uncertainty: float = 0.5
    grounding: str = "unknown"
    used_evidence_ids: list[str] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CognitiveResponse":
        interpretation = data.get("interpretation")
        reply = data.get("reply")
        if not isinstance(interpretation, str) or not interpretation.strip():
            raise CognitiveValidationError("interpretation is required")
        if not isinstance(reply, str) or not reply.strip():
            raise CognitiveValidationError("reply is required")
        try:
            uncertainty = float(data.get("uncertainty", 0.5))
        except (TypeError, ValueError) as error:
            raise CognitiveValidationError("uncertainty must be a number") from error
        if not 0.0 <= uncertainty <= 1.0:
            raise CognitiveValidationError("uncertainty must be in [0,1]")
        grounding = str(data.get("grounding", "unknown") or "unknown")
        if grounding not in {"answered_from_evidence", "unknown", "conflict", "open_knowledge"}:
            raise CognitiveValidationError(
                "grounding must be answered_from_evidence/unknown/conflict/open_knowledge")
        used = _strings(data.get("used_evidence_ids"), "used_evidence_ids")
        return cls(
            interpretation=interpretation.strip(),
            reply=reply.strip(),
            known_facts=_strings(data.get("known_facts"), "known_facts"),
            hypotheses=_strings(data.get("hypotheses"), "hypotheses"),
            alternatives=_strings(data.get("alternatives"), "alternatives"),
            questions=_strings(data.get("questions"), "questions"),
            candidate_goals=_strings(data.get("candidate_goals"), "candidate_goals"),
            candidate_actions=_strings(data.get("candidate_actions"), "candidate_actions"),
            memory_candidates=_strings(data.get("memory_candidates"), "memory_candidates"),
            expected_outcomes=_strings(data.get("expected_outcomes"), "expected_outcomes"),
            uncertainty=uncertainty,
            grounding=grounding,
            used_evidence_ids=used,
            raw=dict(data),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "interpretation": self.interpretation,
            "reply": self.reply,
            "known_facts": self.known_facts,
            "hypotheses": self.hypotheses,
            "alternatives": self.alternatives,
            "questions": self.questions,
            "candidate_goals": self.candidate_goals,
            "candidate_actions": self.candidate_actions,
            "memory_candidates": self.memory_candidates,
            "expected_outcomes": self.expected_outcomes,
            "uncertainty": self.uncertainty,
            "grounding": self.grounding,
            "used_evidence_ids": self.used_evidence_ids,
        }
