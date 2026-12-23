"""Internal action execution with default-deny safety.

Only dialogue, ask, observe and memory_read are executable. `observe` without a
camera returns an explicit unavailable result rather than a fabricated frame.
No shell, file write, install or network action is implemented here.
"""
from __future__ import annotations

from typing import Any

from .memory import LongTermMemory
from .proposal import ActionDecision


class InternalActionExecutor:
    def __init__(self, memory: LongTermMemory):
        self.memory = memory

    def execute(self, decision: ActionDecision | None, proposal: Any, reply: str) -> dict[str, Any]:
        if decision is None:
            return {"executed": False, "kind": None, "reason": "no allowed action"}
        if not decision.allowed:
            return {"executed": False, "kind": decision.category,
                    "reason": decision.reason}
        if decision.category == "dialogue":
            return {"executed": True, "kind": "dialogue", "reply": reply}
        if decision.category == "ask":
            questions = proposal.response.questions[:1] if proposal else []
            return {"executed": True, "kind": "ask", "questions": questions}
        if decision.category == "observe":
            return {"executed": False, "kind": "observe",
                    "reason": "camera_unavailable_in_host"}
        if decision.category == "memory_read":
            query = (proposal.response.interpretation if proposal else None) or reply
            items = self.memory.retrieve(query, k=3)
            return {"executed": True, "kind": "memory_read",
                    "items": [{"id": m["memory_id"], "text": m["text"],
                               "status": m["status"], "score": m["score"]}
                              for m in items]}
        return {"executed": False, "kind": decision.category,
                "reason": "no executor for category"}
