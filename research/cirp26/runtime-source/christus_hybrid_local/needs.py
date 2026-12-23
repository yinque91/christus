"""NeedState: task-scoped satisfaction, target and deficit.

`current` is satisfaction (not need intensity). Deficit is derived:
deficit = max(0, target - satisfaction). Five dimensions only; no self-preservation
goals, no escape/shutdown/replication/permission objectives.
"""
from __future__ import annotations

from dataclasses import dataclass, field


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, float(value)))


@dataclass
class Need:
    satisfaction: float
    target: float = 0.75

    @property
    def current(self) -> float:
        """Backward-compatible alias for satisfaction."""
        return self.satisfaction

    @current.setter
    def current(self, value: float) -> None:
        self.satisfaction = clamp(value)

    @property
    def deficit(self) -> float:
        return max(0.0, self.target - self.satisfaction)

    @property
    def deviation(self) -> float:
        return self.deficit

    def to_dict(self) -> dict:
        return {"satisfaction": round(self.satisfaction, 6), "target": self.target,
                "deficit": round(self.deficit, 6)}


BASELINE = {"epistemic": 0.45, "goal": 0.55, "resource": 0.75,
            "social": 0.50, "coherence": 0.70}


@dataclass
class NeedState:
    epistemic: Need = field(default_factory=lambda: Need(0.45))
    goal: Need = field(default_factory=lambda: Need(0.55))
    resource: Need = field(default_factory=lambda: Need(0.75))
    social: Need = field(default_factory=lambda: Need(0.50))
    coherence: Need = field(default_factory=lambda: Need(0.70))

    def update(self, *, info_gain: float = 0.0, goal_progress: float = 0.0,
               resource_cost: float = 0.0, resource_recovery: float = 0.0,
               social_feedback: float = 0.0, conflict: float = 0.0,
               dt: float = 1.0, relax: float = 0.10) -> "NeedState":
        """Update satisfaction and relax toward the reference baseline.

        The previous version only *added* satisfaction (`+0.25*info_gain`) and
        decayed it by a fixed `0.05*dt`, so any sustained stream of gains drove
        every need to 1.0 and the deficit to 0.0.  A need that is pinned at
        "satisfied" can never produce a goal, which is why intrinsic motivation
        disappeared after a few turns.  The restoring term below gives each
        dimension an interior equilibrium instead of a one-way ratchet.
        """
        dt = max(0.0, float(dt))
        relax = max(0.0, min(1.0, float(relax)))
        # Satisfaction increases with gains, decreases with costs/conflicts.
        self.epistemic.satisfaction = clamp(
            self.epistemic.satisfaction + 0.25 * info_gain - 0.05 * dt)
        self.goal.satisfaction = clamp(
            self.goal.satisfaction + 0.20 * goal_progress - 0.03 * dt)
        self.resource.satisfaction = clamp(
            self.resource.satisfaction - 0.15 * resource_cost
            + 0.10 * resource_recovery + 0.03 * dt)
        self.social.satisfaction = clamp(
            self.social.satisfaction + 0.15 * social_feedback - 0.03 * dt)
        self.coherence.satisfaction = clamp(
            self.coherence.satisfaction - 0.20 * conflict + 0.04 * dt)
        # Homeostatic relaxation toward the reference satisfaction level.
        for name, baseline in BASELINE.items():
            need = getattr(self, name)
            need.satisfaction = clamp(
                need.satisfaction + relax * (baseline - need.satisfaction))
        return self

    def deficits(self) -> dict[str, float]:
        return {"epistemic": self.epistemic.deficit, "goal": self.goal.deficit,
                "resource": self.resource.deficit, "social": self.social.deficit,
                "coherence": self.coherence.deficit}

    # Backward-compatible name used by appraisal.py.
    def deviations(self) -> dict[str, float]:
        return self.deficits()

    def to_dict(self) -> dict:
        return {k: getattr(self, k).to_dict() for k in
                ("epistemic", "goal", "resource", "social", "coherence")}

    @classmethod
    def from_dict(cls, data: dict) -> "NeedState":
        state = cls()
        for key in ("epistemic", "goal", "resource", "social", "coherence"):
            item = data.get(key) or {}
            need = getattr(state, key)
            need.satisfaction = clamp(float(item.get("satisfaction", need.satisfaction)))
            need.target = float(item.get("target", need.target))
        return state
