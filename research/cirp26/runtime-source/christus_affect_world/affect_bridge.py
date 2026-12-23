"""Add-only bridges for the two missing affect paths.

These are composition helpers, not edits to Subject or Memory:

* ActionReadoutBridge makes the existing `CoreActionReadout.action` the
  Subject's action_hook. The readout is learned from observations; this bridge
  does not add a fixed action preference. If the readout returns None, the
  previous hook is used unchanged.
* AffectRetrievalBias re-ranks an existing retrieval result by the current
  affect, using each memory's own `affect_tag`. It never rewrites the stored
  memory and never fabricates a memory.

The bridge is intentionally generic: an experiment can install it on a Subject
and record whether the final action changes, then remove it.
"""
from __future__ import annotations

from typing import Any, Callable


class ActionReadoutBridge:
    def __init__(self, subject: Any, readout: Any):
        self.subject = subject
        self.readout = readout
        self.calls = 0
        self.overrides = 0
        self._previous: Callable[[Any], Any] | None = None
        self._installed = False

    def install(self) -> "ActionReadoutBridge":
        if self._installed:
            return self
        practice = self.subject.registry.get("practice")
        self.readout.attach(self.subject.core, practice)
        self._previous = getattr(self.subject, "action_hook", None)
        self.subject.action_hook = self._hook
        self._installed = True
        return self

    def uninstall(self) -> None:
        if not self._installed:
            return
        self.subject.action_hook = self._previous
        self._installed = False

    def _hook(self, subject: Any):
        self.calls += 1
        result = self.readout.action(subject)
        if result is not None:
            self.overrides += 1
            return result
        if callable(self._previous):
            return self._previous(subject)
        return None

    def metrics(self) -> dict[str, int]:
        return {"calls": self.calls, "overrides": self.overrides}


class AffectRetrievalBias:
    """Bounded re-ranking of an existing retrieval function by current affect."""

    def __init__(self, retrieve: Callable[..., list[dict[str, Any]]],
                 affect: Callable[[], dict[str, float]],
                 *, gain: float = 0.6, minimum: float = 0.4,
                 maximum: float = 1.6):
        self.retrieve = retrieve
        self.affect = affect
        self.gain = float(gain)
        self.minimum = float(minimum)
        self.maximum = float(maximum)
        self.calls = 0

    def __call__(self, query: Any, k: int = 5) -> list[dict[str, Any]]:
        self.calls += 1
        pool = list(self.retrieve(query, k=max(int(k) * 3, int(k))))
        current = self.affect() or {}
        scored: list[tuple[float, dict[str, Any]]] = []
        for item in pool:
            tag = item.get("affect_tag")
            base = float(item.get("importance", 0.5))
            factor = 1.0
            if tag and tag in current:
                factor = 1.0 + self.gain * (float(current[tag]) - 0.5)
            factor = max(self.minimum, min(self.maximum, factor))
            scored.append((base * factor, item))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [item for _, item in scored[: int(k)]]

    def metrics(self) -> dict[str, Any]:
        return {"calls": self.calls, "gain": self.gain,
                "bounds": [self.minimum, self.maximum]}
