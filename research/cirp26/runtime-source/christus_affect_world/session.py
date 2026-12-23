"""Attach an ExperienceLog to a live Subject without editing Subject code.

`ExperienceSession` wraps the existing `subject.publish` method at runtime.
Every emitted Event is copied into the append-only log, with its own event_id
as the deduplication key. Detaching restores the original method.

This is composition, not a second Subject: it observes the same instance and
the same event chain. It does not decide actions or alter affect.
"""
from __future__ import annotations

from typing import Any

from .events import ExperienceEvent, ExperienceLog, Provenance


class ExperienceSession:
    def __init__(self, subject: Any, log: ExperienceLog):
        self.subject = subject
        self.log = log
        self._original_publish = None
        self._last_affect: dict[str, float] = {}

    def attach(self) -> "ExperienceSession":
        if self._original_publish is not None:
            return self
        self._original_publish = self.subject.publish
        self.subject.publish = self._publish
        return self

    def detach(self) -> None:
        if self._original_publish is not None:
            self.subject.publish = self._original_publish
            self._original_publish = None

    def __enter__(self) -> "ExperienceSession":
        return self.attach()

    def __exit__(self, *exc) -> None:
        self.detach()

    def _publish(self, event: Any) -> Any:
        emitted = self._original_publish(event)
        for item in emitted or []:
            self._record(item)
        return emitted

    def _record(self, event: Any) -> None:
        try:
            step = int(getattr(event, "step", 0))
            snapshot = dict(getattr(event, "affect_snapshot", {}) or {})
            before = dict(self._last_affect) if self._last_affect else dict(snapshot)
            action = getattr(event, "action", None) or {}
            action_name = action.get("name") if isinstance(action, dict) else None
            event_type = str(getattr(event, "event_type", "internal"))
            record = ExperienceEvent(
                event_id=str(getattr(event, "event_id", "")),
                ts=float(getattr(event, "timestamp", 0.0)),
                source=str(getattr(event, "source_device", "") or getattr(event, "source", "")),
                provenance=_provenance(event),
                observation=dict(getattr(event, "observation", None) or {}),
                prediction=dict(getattr(event, "expected_outcome", None) or {}),
                prediction_confidence=_confidence(getattr(event, "confidence", None)),
                outcome=dict(getattr(event, "actual_outcome", None) or {}),
                prediction_error=_number(getattr(event, "prediction_error", None)),
                affect_before=before,
                affect_after=dict(snapshot),
                memory_ids=[str(x) for x in (getattr(event, "memory_refs", ()) or ())],
                action=action_name,
                action_source=str(getattr(event, "provenance", "") or ""),
                result=dict(getattr(event, "actual_outcome", None) or {}),
                uncertainty=_uncertainty(getattr(event, "confidence", None)),
                step=step,
                parent_event_id=(getattr(event, "context", None) or {}).get("parent_event_id"),
            )
            if record.event_id:
                self.log.record(record)
            self._last_affect = dict(snapshot)
        except Exception:
            # Logging must never break the Subject's event loop.
            return


def _provenance(event: Any) -> str:
    source = getattr(event, "source", "")
    source = str(getattr(source, "value", source))
    device = str(getattr(event, "source_device", ""))
    event_type = getattr(event, "event_type", "")
    event_type = str(getattr(event_type, "value", event_type))
    if source.upper() == "SIMULATED":
        return Provenance.SIMULATED
    if source == "USER_PROVIDED":
        return Provenance.USER_PROVIDED
    if event_type == "language_claim" and source != "SIMULATED":
        return Provenance.USER_PROVIDED
    if event_type == "observation" and device in ("camera", "camera_screen"):
        return Provenance.DIRECT_OBSERVATION
    if event_type in ("prediction", "internal"):
        return Provenance.MODEL_INFERENCE
    return Provenance.DIRECT_OBSERVATION


def _confidence(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return max(0.0, min(1.0, number))


def _uncertainty(value: Any) -> float | None:
    confidence = _confidence(value)
    return None if confidence is None else round(1.0 - confidence, 6)


def _number(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
