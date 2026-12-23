"""Deterministic Subject Executive Controller.

It decides whether to call the local LLM, retrieve first, answer locally, ask,
or wait. It is not a language model prompt: all inputs and scores are explicit.
Safety/permission is NOT decided here; ActionArbitrator remains authoritative.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class TurnFeatures:
    text: str
    is_question: bool
    is_new_task: bool
    novelty: float
    complexity: float
    memory_hits: int
    memory_confidence: float
    pending_question_id: str | None
    requires_factual_answer: bool
    safety_request: bool
    prior_uncertainty: float
    evidence_coverage: float = 0.0
    knowledge_gap: float = 0.0
    expected_information_gain: float = 0.0
    task_complexity: float = 0.0
    expected_resource_cost: float = 0.0


@dataclass
class ResourceBudget:
    max_llm_calls_per_turn: int = 1
    max_prompt_tokens: int = 768
    calls_used: int = 0
    fatigue: float = 0.0
    latency_budget_ms: int = 30000


@dataclass
class ExecutiveDecision:
    decision: str
    language_mode: str
    scores: dict[str, float]
    hard_gate: str | None
    reasons: list[str]
    estimated_prompt_tokens: int
    estimated_latency_ms: int
    retrieve_first: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision,
            "language_mode": self.language_mode,
            "scores": self.scores,
            "hard_gate": self.hard_gate,
            "reasons": self.reasons,
            "estimated_prompt_tokens": self.estimated_prompt_tokens,
            "estimated_latency_ms": self.estimated_latency_ms,
            "retrieve_first": self.retrieve_first,
        }


class ExecutiveController:
    def __init__(self, *, call_threshold: float = 0.32,
                 local_confidence: float = 0.72,
                 fatigue_wait: float = 0.88):
        self.call_threshold = float(call_threshold)
        self.local_confidence = float(local_confidence)
        self.fatigue_wait = float(fatigue_wait)

    def decide(self, features: TurnFeatures, state: dict[str, Any],
               budget: ResourceBudget) -> ExecutiveDecision:
        scores: dict[str, float] = {}
        reasons: list[str] = []
        call = (
            0.34 * features.prior_uncertainty
            + 0.24 * features.novelty
            + 0.20 * features.complexity
            + 0.18 * (1.0 if features.requires_factual_answer else 0.0)
            + 0.10 * (1.0 if features.is_question else 0.0)
            - 0.42 * features.memory_confidence
            - 0.25 * budget.fatigue
        )
        retrieve = (
            0.40 * features.prior_uncertainty
            + 0.25 * min(1.0, features.memory_hits / 3.0)
            + 0.15 * (1.0 if features.requires_factual_answer else 0.0)
            - 0.10 * budget.fatigue
        )
        scores["call_llm"] = round(max(-1.0, min(1.0, call)), 6)
        scores["retrieve_first"] = round(max(-1.0, min(1.0, retrieve)), 6)
        budget_pressure = min(1.0, features.complexity * 0.5 + budget.fatigue * 0.5)
        estimated_tokens = int(180 + 300 * features.complexity)
        estimated_latency = int(3000 + 18000 * features.complexity)

        # Hard gates. Safety does NOT block an explanatory LLM call; it only
        # means the Executive cannot authorize any action.
        if budget.calls_used >= budget.max_llm_calls_per_turn:
            return self._decision("LOCAL_ONLY", "local", scores, "call_budget",
                                  ["LLM call budget exhausted; local response"],
                                  estimated_tokens, estimated_latency, False)
        if budget.fatigue >= self.fatigue_wait:
            mode = "WAIT" if not features.is_question else "LOCAL_ONLY"
            return self._decision(mode, "local", scores, "fatigue",
                                  [f"fatigue={budget.fatigue:.2f} above wait threshold"],
                                  estimated_tokens, estimated_latency, False)
        if features.pending_question_id and not features.is_new_task:
            return self._decision("ASK", "local", scores, "pending_question",
                                  ["pending question; confirm before new work"],
                                  estimated_tokens, estimated_latency, False)
        if features.knowledge_gap >= 0.60 and features.evidence_coverage < 0.30:
            return self._decision("ASK", "local", scores, "knowledge_gap",
                                  ["knowledge gap; ask instead of guessing"],
                                  estimated_tokens, estimated_latency, False)
        if (features.evidence_coverage >= 0.70
                and features.task_complexity < 0.70
                and not features.pending_question_id):
            return self._decision("LOCAL_ONLY", "local", scores, "evidence_coverage",
                                  [f"evidence_coverage={features.evidence_coverage:.2f}"],
                                  estimated_tokens, estimated_latency, False)
        if features.memory_confidence >= self.local_confidence and not features.requires_factual_answer:
            return self._decision("LOCAL_ONLY", "local", scores, "memory_confidence",
                                  [f"memory_confidence={features.memory_confidence:.2f}"],
                                  estimated_tokens, estimated_latency, False)
        if (features.requires_factual_answer and features.memory_hits > 0
                and features.prior_uncertainty >= 0.35):
            return self._decision("RETRIEVE_FIRST", "llm", scores, None,
                                  ["uncertain factual question with memory hits"],
                                  estimated_tokens, estimated_latency, True)
        if scores["call_llm"] >= self.call_threshold:
            return self._decision("CALL_LLM", "llm", scores, None,
                                  ["utility above threshold", f"budget_pressure={budget_pressure:.2f}"],
                                  estimated_tokens, estimated_latency, False)
        if features.requires_factual_answer and features.memory_confidence < 0.30:
            return self._decision("CALL_LLM", "llm", scores, None,
                                  ["factual question without reliable memory"],
                                  estimated_tokens, estimated_latency, False)
        return self._decision("LOCAL_ONLY", "local", scores, None,
                              ["call utility below threshold; local route"],
                              estimated_tokens, estimated_latency, False)

    @staticmethod
    def _decision(decision: str, language_mode: str, scores: dict[str, float],
                  gate: str | None, reasons: list[str], tokens: int,
                  latency: int, retrieve: bool) -> ExecutiveDecision:
        return ExecutiveDecision(
            decision=decision, language_mode=language_mode, scores=scores,
            hard_gate=gate, reasons=reasons, estimated_prompt_tokens=tokens,
            estimated_latency_ms=latency, retrieve_first=retrieve)
