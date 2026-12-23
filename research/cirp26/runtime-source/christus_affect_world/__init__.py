"""CHRISTUS-AFFECT-WORLD-01 — add-only modules for the experience loop.

This package is additive: it does not modify any existing CHRISTUS file.
It provides the storage and sensor boundary needed before wiring a Subject:

* ExperienceLog   — one row per experience, provenance and revisions kept apart.
* PersonInteractionModel — user-confirmed identity, preferences, corrections,
  predictions with confidence; never infers identity from appearance.
* CameraSensor    — opt-in, local-only camera boundary; no raw frame persistence.
* VisionAdapter   — semantic adapters; a missing model returns *no detections*
  with an explicit "no_model" status rather than fabricated labels.

The live Subject wiring (event subscriber + affect-conditioned retrieval/action)
is intentionally not in this package yet: it must be added as a subclass or a
new runner so that no existing module is modified.
"""
from .events import ExperienceEvent, ExperienceLog, Provenance
from .person import PersonInteractionModel
from .camera import CameraSensor, CameraUnavailable, Frame
from .vision import (
    Detection, NullVision, UserLabelVision, OnnxYoloVision,
    ModelNotConfigured, COCO80, build_observation,
)
from .session import ExperienceSession
from .affect_bridge import ActionReadoutBridge, AffectRetrievalBias

__all__ = [
    "ExperienceEvent",
    "ExperienceLog",
    "Provenance",
    "PersonInteractionModel",
    "CameraSensor",
    "CameraUnavailable",
    "Frame",
    "Detection",
    "NullVision",
    "UserLabelVision",
    "OnnxYoloVision",
    "ModelNotConfigured",
    "COCO80",
    "build_observation",
    "ExperienceSession",
    "ActionReadoutBridge",
    "AffectRetrievalBias",
]
