"""Subject-side validation of LLM proposals.

The LLM may propose actions and memory candidates. This module decides what the
Subject would be allowed to do, and stages memory candidates instead of writing
them as facts. It never executes an action and never writes Subject memory.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from .schemas import CognitiveResponse

LOW_RISK = {"dialogue", "ask", "observe", "memory_read"}
APPROVAL_REQUIRED = {
    "memory_write", "file_read", "file_write", "computer", "external",
    "install", "delete",
}
FORBIDDEN = {"delete", "install", "network", "execute_unknown"}


@dataclass
class ActionDecision:
    action: str
    category: str
    allowed: bool
    requires_approval: bool
    reason: str


class ActionArbitrator:
    """Default-deny policy. Low-risk categories only; irreversible needs approval."""

    def __init__(self, *, allowed: set[str] | None = None,
                 approval_required: set[str] | None = None):
        self.allowed = set(allowed or LOW_RISK)
        self.approval_required = set(approval_required or APPROVAL_REQUIRED)

    def evaluate(self, candidates: list[str], *,
                 permissions: set[str] | None = None) -> list[ActionDecision]:
        permissions = set(permissions or set())
        decisions: list[ActionDecision] = []
        for raw in candidates:
            action = str(raw).strip()
            category = action.lower()
            if not action:
                continue
            if category in FORBIDDEN:
                decisions.append(ActionDecision(action, category, False, True,
                                                "forbidden by default policy"))
            elif category in self.allowed or category in permissions:
                decisions.append(ActionDecision(action, category, True, False,
                                                "low-risk category"))
            elif category in self.approval_required:
                decisions.append(ActionDecision(action, category, False, True,
                                                "requires explicit user approval"))
            else:
                decisions.append(ActionDecision(action, category, False, False,
                                                "unknown action; default deny"))
        return decisions


@dataclass
class StagedMemory:
    text: str
    status: str
    source: str
    reason: str


class MemoryCandidateValidator:
    """Never promote a model guess to fact memory."""

    def validate(self, candidates: list[str], *, source: str,
                 evidence_ids: list[str] | None = None) -> list[StagedMemory]:
        evidence = [str(x) for x in (evidence_ids or []) if str(x)]
        staged: list[StagedMemory] = []
        for raw in candidates:
            text = str(raw).strip()
            if not text:
                continue
            if source == "user":
                status, reason = "user_provided", "user explicitly provided"
            elif evidence:
                status, reason = "pending_verification", "has observation evidence; needs confirmation"
            else:
                status, reason = "rejected_no_evidence", "model inference without evidence"
            staged.append(StagedMemory(text, status, source, reason))
        return staged


@dataclass
class CognitiveProposal:
    response: CognitiveResponse
    actions: list[ActionDecision] = field(default_factory=list)
    memory: list[StagedMemory] = field(default_factory=list)

    @classmethod
    def from_response(cls, response: CognitiveResponse, *,
                      permissions: list[str] | None = None,
                      memory_source: str = "model",
                      evidence_ids: list[str] | None = None) -> "CognitiveProposal":
        arbitrator = ActionArbitrator()
        validator = MemoryCandidateValidator()
        return cls(
            response=response,
            actions=arbitrator.evaluate(response.candidate_actions,
                                        permissions=set(permissions or [])),
            memory=validator.validate(response.memory_candidates,
                                      source=memory_source,
                                      evidence_ids=evidence_ids),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "response": self.response.to_dict(),
            "actions": [asdict(a) for a in self.actions],
            "memory": [asdict(m) for m in self.memory],
        }

    def allowed_actions(self) -> list[str]:
        return [a.action for a in self.actions if a.allowed]

    def pending_memory(self) -> list[str]:
        return [m.text for m in self.memory if m.status != "rejected_no_evidence"]
