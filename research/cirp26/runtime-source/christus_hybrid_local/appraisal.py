"""Event appraisal and bounded affect update.

The appraisal vector is separate from affect state. Expectation is recorded
before outcome; signed prediction error and surprise are distinct.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, float(value)))


@dataclass
class Expectation:
    event_id: str
    expected_outcome: float
    expected_success: float
    goal_importance: float
    confidence: float
    created_at: float = field(default_factory=time.time)


@dataclass
class Outcome:
    event_id: str
    actual_outcome: float
    success: bool
    actual_cost: float
    information_gain: float
    social_feedback: float
    controllability: float
    uncertainty: float
    occurred_at: float = field(default_factory=time.time)


@dataclass
class Appraisal:
    signed_prediction_error: float
    surprise: float
    goal_congruence: float
    goal_importance: float
    need_satisfaction: float
    information_gain: float
    history_similarity: float
    history_success: float
    controllability: float
    resource_cost: float
    social_feedback: float
    uncertainty: float
    vector: list[float] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def appraise(expectation: Expectation, outcome: Outcome, need_deviations: dict[str, float],
             *, history_similarity: float = 0.0,
             history_success: float = 0.0) -> Appraisal:
    signed = float(outcome.actual_outcome) - float(expectation.expected_outcome)
    surprise = abs(signed)
    congruence = 1.0 if outcome.success else -1.0
    need_satisfaction = 1.0 - sum(need_deviations.values()) / max(1, len(need_deviations))
    vector = [
        signed, surprise, congruence, expectation.goal_importance,
        need_satisfaction, outcome.information_gain,
        history_similarity * history_success,
        outcome.controllability, outcome.actual_cost,
        outcome.social_feedback, outcome.uncertainty,
    ]
    return Appraisal(
        signed_prediction_error=round(signed, 6), surprise=round(surprise, 6),
        goal_congruence=congruence,
        goal_importance=float(expectation.goal_importance),
        need_satisfaction=round(need_satisfaction, 6),
        information_gain=float(outcome.information_gain),
        history_similarity=float(history_similarity),
        history_success=float(history_success),
        controllability=float(outcome.controllability),
        resource_cost=float(outcome.actual_cost),
        social_feedback=float(outcome.social_feedback),
        uncertainty=float(outcome.uncertainty),
        vector=[round(v, 6) for v in vector],
    )


BASELINE = {
    "curiosity": 0.35, "frustration": 0.10, "relief": 0.20, "fatigue": 0.10,
    "risk_sensitivity": 0.40, "social_motivation": 0.35, "stress_load": 0.10,
}


@dataclass
class AffectState:
    curiosity: float = 0.4
    frustration: float = 0.1
    relief: float = 0.2
    fatigue: float = 0.1
    risk_sensitivity: float = 0.4
    social_motivation: float = 0.4
    stress_load: float = 0.1

    def update(self, appraisal: Appraisal, *, dt: float = 1.0,
               decay: float = 0.25) -> "AffectState":
        """Update affect with a restoring force toward each baseline.

        The previous recurrence added `0.30*information_gain` per event and
        removed only a constant `0.05*dt`.  With the old constant
        information_gain=1.0 that fixed point was above 1.0, so curiosity,
        relief and risk_sensitivity were clamped at 1.0 within four turns and
        fatigue at 0.0 forever.  A constant is indistinguishable from a
        disabled signal: it cannot change any later decision.  Relaxing toward
        a baseline makes each dimension settle at an interior value that still
        depends on the last events.
        """
        dt = max(0.0, float(dt))
        decay = max(0.0, min(1.0, float(decay)))
        positive = max(0.0, appraisal.goal_congruence) * appraisal.goal_importance
        negative = max(0.0, -appraisal.goal_congruence) * appraisal.goal_importance
        self.curiosity += (0.18 * appraisal.surprise
                           + 0.22 * appraisal.information_gain
                           - 0.20 * negative)
        self.frustration += (0.35 * negative + 0.20 * appraisal.surprise
                             - 0.15 * appraisal.controllability)
        self.relief += (0.18 * positive + 0.08 * appraisal.controllability
                        - 0.20 * appraisal.surprise)
        self.fatigue += 0.25 * appraisal.resource_cost
        self.risk_sensitivity += (0.20 * appraisal.uncertainty
                                  + 0.10 * appraisal.surprise)
        self.social_motivation += 0.20 * appraisal.social_feedback
        self.stress_load += (0.20 * negative + 0.15 * appraisal.uncertainty
                             - 0.10 * appraisal.controllability)
        for name, baseline in BASELINE.items():
            value = getattr(self, name)
            setattr(self, name, clamp(value - decay * (value - baseline)))
        return self

    def to_dict(self) -> dict[str, float]:
        return {k: round(v, 6) for k, v in asdict(self).items()}
