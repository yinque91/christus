"""Context builder with an explicit budget and A0/A1/A2 modes.

A0: no memory, no state.
A1: relevant memory only.
A2: relevant memory + Subject state.

The builder never includes the whole history; it retrieves by the current query.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .memory import LongTermMemory

MODES = {"A0", "A1", "A2"}


@dataclass
class ContextBundle:
    mode: str
    memories: list[dict[str, Any]] = field(default_factory=list)
    facts: list[dict[str, Any]] = field(default_factory=list)
    hypotheses: list[dict[str, Any]] = field(default_factory=list)
    state: dict[str, Any] = field(default_factory=dict)
    chars: int = 0
    tokens: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "memories": self.memories,
            "facts": self.facts,
            "hypotheses": self.hypotheses,
            "state": self.state,
            "chars": self.chars,
            "tokens": self.tokens,
        }


class ContextBuilder:
    def __init__(self, memory: LongTermMemory, *, max_memories: int = 4,
                 max_chars: int = 2400, max_tokens: int | None = None,
                 token_counter=None):
        self.memory = memory
        self.max_memories = int(max_memories)
        self.max_chars = int(max_chars)
        self.max_tokens = int(max_tokens) if max_tokens else None
        self.token_counter = token_counter

    def build(self, query: str, state: dict[str, Any], *, mode: str = "A2") -> ContextBundle:
        if mode not in MODES:
            raise ValueError(f"unknown mode: {mode}")
        affect = state.get("affect") if mode == "A2" else None
        memories = [] if mode == "A0" else self.memory.retrieve(
            query, k=self.max_memories, affect=affect)
        # Source passages get reserved slots: generic retrieval ranks the user's
        # own question and recent hypotheses above ingested documents, which
        # meant factual questions reached the model without any source text.
        if mode != "A0":
            seen = {m["memory_id"] for m in memories}
            documents = [d for d in self.memory.document_context(query, limit=2)
                         if d["memory_id"] not in seen]
            memories = documents + memories
        facts = [m for m in memories if m["kind"] in ("semantic", "procedural") and
                 m["status"] in ("user_reported", "directly_observed",
                                 "externally_verified", "corrected",
                                 "document_reported")]
        hypotheses = [m for m in memories if m not in facts]
        memories.sort(key=lambda m: (0 if m["kind"] == "semantic" else 1,
                                     -float(m.get("score", 0.0))))
        subject_state = {}
        if mode == "A2":
            subject_state = {
                "step": state.get("step"),
                "action": state.get("action"),
                "affect": {k: round(float(v), 3)
                           for k, v in (state.get("affect") or {}).items()},
                "memory": state.get("memory"),
            }
        bundle = ContextBundle(mode=mode, memories=memories, facts=facts,
                               hypotheses=hypotheses, state=subject_state)
        bundle.chars = len(str({"memories": bundle.memories, "facts": bundle.facts,
                                "hypotheses": bundle.hypotheses}))
        if self.token_counter is not None:
            try:
                bundle.tokens = int(self.token_counter(str(bundle.as_dict())))
            except Exception:
                bundle.tokens = max(1, bundle.chars // 2)
        else:
            bundle.tokens = max(1, bundle.chars // 2)
        # Trim by dropping the tail of memories if over budget, but never drop the
        # only relevant memory: a relevant fact is more important than budget.
        def over_budget() -> bool:
            if bundle.chars > self.max_chars:
                return True
            return bool(self.max_tokens and bundle.tokens > self.max_tokens)

        while over_budget() and len(bundle.memories) > 1:
            bundle.memories.pop()
            bundle.facts = [m for m in bundle.memories if m in bundle.facts]
            bundle.hypotheses = [m for m in bundle.memories if m in bundle.hypotheses]
            bundle.chars = len(str({"memories": bundle.memories, "facts": bundle.facts,
                                    "hypotheses": bundle.hypotheses}))
            if self.token_counter is not None:
                try:
                    bundle.tokens = int(self.token_counter(str(bundle.as_dict())))
                except Exception:
                    bundle.tokens = max(1, bundle.chars // 2)
            else:
                bundle.tokens = max(1, bundle.chars // 2)
        return bundle
