"""GoalSelector: choose what to do next from state, affect, memory and cost.

This is deliberately separate from permission (ActionArbitrator) and execution
(InternalActionExecutor). It does not use a fixed affect->goal table: each goal
has an explicit base value, information gain, cost and risk, and affect only
adds bounded contributions. The full score/contribution vector is logged.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

GOALS = ("EXPLORE", "ASK", "OBSERVE", "RECALL", "LEARN", "REST", "RESPOND", "REFLECT")

ACTION_HINT = {
    "EXPLORE": "memory_read",
    "ASK": "ask",
    "OBSERVE": "observe",
    "RECALL": "memory_read",
    "LEARN": "memory_read",
    "REST": "dialogue",
    "RESPOND": "dialogue",
    "REFLECT": "dialogue",
}

BASE = {
    # goal: (base_value, info_gain, cost, risk)
    "RESPOND": (0.55, 0.05, 0.10, 0.00),
    "ASK": (0.25, 0.50, 0.25, 0.05),
    "EXPLORE": (0.20, 0.80, 0.35, 0.10),
    "OBSERVE": (0.15, 0.60, 0.20, 0.05),
    "RECALL": (0.15, 0.45, 0.05, 0.00),
    "LEARN": (0.15, 0.75, 0.40, 0.10),
    "REST": (0.05, 0.00, 0.05, 0.00),
    "REFLECT": (0.10, 0.20, 0.15, 0.00),
}


@dataclass
class GoalDecision:
    selected: str
    action_hint: str
    scores: dict[str, float]
    base_scores: dict[str, float]
    contributions: dict[str, dict[str, float]]
    affect_totals: dict[str, float]
    reason: str
    rejected: list[str]
    uncertainty: float
    affect: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected": self.selected,
            "action_hint": self.action_hint,
            "scores": self.scores,
            "base_scores": self.base_scores,
            "contributions": self.contributions,
            "affect_totals": self.affect_totals,
            "reason": self.reason,
            "rejected": self.rejected,
            "uncertainty": self.uncertainty,
            "affect": self.affect,
        }


class GoalSelector:
    @staticmethod
    def select_projected(goals, forecasts, needs):
        return GoalSelector.projected_order(goals,forecasts)[0]

    @staticmethod
    def projected_order(goals,forecasts):
        """Lexicographic minimax on projected unmet needs. No emotion-action table."""
        if goals and all(getattr(g,"kind","")=="table_action" and "experiment" in getattr(g,"signals",{}) for g in goals):
            def experimental_order(i):
                g=goals[i]
                q=g.signals["experiment"]
                v=[-q["tension"],q["duration"],q["risk"],q["lost"]]
                return tuple(v[k] for k in q["priority"])+(g.cost,)
            return sorted(range(len(goals)),key=experimental_order)
        if goals and all(getattr(g,"kind","")=="table_action" and "front_order" in getattr(g,"signals",{}) for g in goals):
            return sorted(range(len(goals)),key=lambda i:goals[i].signals["front_order"])
        if goals and all(g.signals.get("cirp10") for g in goals):
            return sorted(range(len(goals)), key=lambda i:-goals[i].information_gain)
        if goals and all(g.signals.get("continuous08") for g in goals):
            # Preserve minimax. No priority from hash churn or forced novelty.
            def order08(i):
                g,f=goals[i],forecasts[i]
                return (tuple(sorted((round(v,6) for v in f["repeat"].values()),reverse=True)),
                        -g.information_gain,g.cost,g.kind!="WAIT","" if g.signals.get("inquiry09") else g.goal_id)
            return sorted(range(len(goals)),key=order08)
        def order(i):
            f,g = forecasts[i],goals[i]
            return (tuple(sorted((round(v,6) for v in f["repeat"].values()),reverse=True)),
                    -f["revision"],-f["uncertainty"],-g.information_gain,g.cost,g.goal_id)
        return sorted(range(len(goals)),key=order)

    def __init__(self, *, bounds: float = 0.9, camera_available: bool = False):
        self.bounds = float(bounds)
        self.camera_available = bool(camera_available)

    def select(self, *, state: dict[str, Any], candidate_goals: list[str],
               memories: list[Any], uncertainty: float, text: str = "") -> GoalDecision:
        affect = {k: float(v) for k, v in (state.get("affect") or {}).items()}
        curiosity = affect.get("curiosity", 0.5)
        fatigue = affect.get("fatigue", 0.0)
        frustration = affect.get("frustration", 0.0)
        relief = affect.get("relief", 0.0)
        risk = affect.get("risk_sensitivity", 0.5)
        social = affect.get("social_motivation", 0.4)
        stress = affect.get("stress_load", 0.0)
        uncertainty = max(0.0, min(1.0, float(uncertainty)))
        memory_count = min(1.0, len(memories) / 3.0)
        candidate = {g.upper() for g in (candidate_goals or [])}

        scores: dict[str, float] = {}
        base_scores: dict[str, float] = {}
        contributions: dict[str, dict[str, float]] = {}
        affect_totals: dict[str, float] = {}
        for goal in GOALS:
            value, info, cost, risk_cost = BASE[goal]
            base = value + info * (uncertainty if goal in ("ASK", "LEARN") else 0.5)
            base -= cost
            base -= risk_cost * risk
            contrib: dict[str, float] = {}

            if goal == "ASK":
                if uncertainty < 0.35:
                    base -= 0.55
                contrib["curiosity"] = 0.20 * curiosity
                contrib["social"] = 0.25 * social if uncertainty >= 0.35 else 0.0
                contrib["fatigue"] = -0.20 * fatigue
            elif goal == "EXPLORE":
                contrib["curiosity"] = 0.35 * curiosity
                contrib["fatigue"] = -0.35 * fatigue
                contrib["risk"] = -0.20 * risk
                contrib["frustration"] = -0.15 * frustration
            elif goal == "OBSERVE":
                if not self.camera_available:
                    base -= 0.70
                contrib["curiosity"] = 0.20 * curiosity
                contrib["risk"] = 0.15 * risk
            elif goal == "LEARN":
                base += 0.20 * uncertainty
                contrib["curiosity"] = 0.25 * curiosity
                contrib["fatigue"] = -0.30 * fatigue
            elif goal == "RECALL":
                base += 0.15 * memory_count
                base += 0.10 * uncertainty
                contrib["risk"] = 0.12 * risk
            elif goal == "REST":
                if fatigue < 0.20:
                    base -= 0.35
                contrib["fatigue"] = 1.00 * fatigue
                contrib["relief"] = 0.10 * relief
            elif goal == "REFLECT":
                contrib["frustration"] = 0.35 * frustration
                contrib["stress"] = 0.20 * stress
            elif goal == "RESPOND":
                # A confident answer is a legitimate response; a very uncertain
                # one should compete with ASK/LEARN rather than dominate.
                base += 0.35 * (1.0 - uncertainty)
                contrib["relief"] = 0.15 * relief
                contrib["social"] = 0.10 * social

            raw_total = sum(contrib.values())
            affect_total = max(-self.bounds, min(self.bounds, raw_total))
            score = base + affect_total
            if goal in candidate:
                score += 0.25
            base_scores[goal] = round(base, 6)
            affect_totals[goal] = round(affect_total, 6)
            scores[goal] = round(max(-2.0, min(3.0, score)), 6)
            contributions[goal] = {k: round(v, 6) for k, v in contrib.items()}

        ranked = sorted(scores, key=lambda g: (-scores[g], GOALS.index(g)))
        selected = ranked[0]
        rejected = ranked[1:]
        top = scores[selected]
        second = scores[rejected[0]] if rejected else 0.0
        reason = (
            f"selected {selected} (score {top:.3f}); next {rejected[0] if rejected else '-'} "
            f"({second:.3f}); uncertainty={uncertainty:.2f}; "
            f"camera_available={self.camera_available}; "
            f"candidates={sorted(candidate)}"
        )
        return GoalDecision(
            selected=selected,
            action_hint=ACTION_HINT[selected],
            scores=scores,
            base_scores=base_scores,
            contributions=contributions,
            affect_totals=affect_totals,
            reason=reason,
            rejected=rejected,
            uncertainty=uncertainty,
            affect=affect,
        )
