"""Frozen visual prediction vs a neutral VL description."""
from __future__ import annotations

import json

from christus_hybrid_local.memory import LongTermMemory
from christus_hybrid_local.session import HybridSession
from christus_hybrid_local.unified_state import UnifiedSubjectState


class _Lang:
    name = "fake"


class _Runtime:
    def __init__(self):
        self.language = _Lang()

    def public_state(self):
        return {"subject_id": "t", "step": 0, "affect": {}}


class _Log:
    def record(self, event):
        pass


class _Sensor:
    def __init__(self, path, *, allowed=True):
        self.path = str(path)
        self.enabled = allowed
        self.authorized_until = 10 ** 12 if allowed else 0.0
        self.frames_remaining = 1

    def capture(self):
        if not self.enabled:
            raise PermissionError("camera authorization expired")
        return {"observation_id": "obs_test_visual", "timestamp": 1.0,
                "path": self.path, "width": 64, "height": 48,
                "mean_bgr": [1, 2, 3], "brightness": 50.0,
                "sharpness": 10.0, "motion_from_previous": 0.0,
                "semantic_model": None, "objects": []}


def _session(tmp_path, sensor, analyzer):
    memory = LongTermMemory(tmp_path / "m.db")
    runtime = _Runtime()
    session = HybridSession(runtime, runtime.language, memory, _Log())
    session.unified = UnifiedSubjectState(subject_id="t", step=1)
    session.vision = sensor
    session.vision_analyzer = analyzer
    return memory, session


def _image(tmp_path):
    path = tmp_path / "frame.jpg"
    path.write_bytes(b"test-frame-bytes")
    return path


def test_visual_attributes_are_structured_by_observable_type():
    from christus_hybrid_local.session import structure_visual_attribute

    assert structure_visual_attribute("深色桌面")["type"] == "color"
    assert structure_visual_attribute("木质框架")["type"] == "material"
    assert structure_visual_attribute("三张纸")["type"] == "count"
    assert structure_visual_attribute("在椅子上面")["type"] == "position"


def test_visual_prediction_comparison_is_not_independent_verification(tmp_path):
    memory, session = _session(tmp_path, _Sensor(_image(tmp_path)), lambda p: {})
    result = session._compare_visual_prediction(
        ["深色", "金属"],
        [{"label": "椅子", "attribute": "深色"},
         {"label": "椅子", "attribute": "金属"}])
    assert result["status"] == "prediction_supported"
    assert result["matched"] == 2
    assert result["basis"] == "structured_attribute_match"


def test_visual_prediction_contradiction_detected(tmp_path):
    memory, session = _session(tmp_path, _Sensor(_image(tmp_path)), lambda p: {})
    result = session._compare_visual_prediction(
        ["深色"], [{"label": "椅子", "attribute": "浅色"}])
    assert result["status"] == "prediction_contradicted"
    assert result["contradictions"]


def test_subject_can_generate_target_specific_visual_hypothesis(tmp_path):
    from christus_hybrid_local.autonomous import GoalGenerator

    memory = LongTermMemory(tmp_path / "m.db")
    memory.upsert_concept(
        "椅子", "椅子是一种家具。", status="document_reported",
        provenance="external_document",
        attributes=["深色", "金属"],
        metadata={"source": "external_document"})
    state = UnifiedSubjectState(subject_id="t", step=1)
    state.self_state["vision_authorized_until"] = 10 ** 12
    state.self_state["vision_frames_remaining"] = 1
    goals = GoalGenerator(memory, state).candidates()
    hypothesis = next((g for g in goals
                       if g.goal_id.startswith("visual_hypothesis:")), None)
    assert hypothesis is not None
    assert hypothesis.kind == "inspect_visual"
    assert hypothesis.signals["target_concept"] == "椅子"
    assert hypothesis.signals["expected_attributes"] == ["深色", "金属"]
    assert hypothesis.signals["requires_authorization"] is True


def test_standing_consent_allows_intent_without_time_window(tmp_path):
    from christus_hybrid_local.autonomous import GoalGenerator

    memory = LongTermMemory(tmp_path / "m.db")
    memory.upsert_concept(
        "椅子", "椅子是一种家具。", status="document_reported",
        provenance="external_document",
        attributes=["深色", "金属"],
        metadata={"source": "external_document"})
    state = UnifiedSubjectState(subject_id="t", step=1)
    state.self_state["vision_standing_consent"] = True
    goals = GoalGenerator(memory, state).candidates()
    assert any(g.goal_id.startswith("visual_hypothesis:") for g in goals)
    intent = memory.visual_intents(status="pending_review")[0]
    assert intent["blocked_reason"] == ""
    assert memory.visual_predictions(1) == []


def test_blocked_visual_intent_persists_without_authorization(tmp_path):
    from christus_hybrid_local.autonomous import GoalGenerator

    memory = LongTermMemory(tmp_path / "m.db")
    memory.upsert_concept(
        "椅子", "椅子是一种家具。", status="document_reported",
        provenance="external_document",
        attributes=["深色", "金属"],
        metadata={"source": "external_document"})
    state = UnifiedSubjectState(subject_id="t", step=1)
    goals = GoalGenerator(memory, state).candidates()
    assert not any(g.goal_id.startswith("visual_hypothesis:") for g in goals)
    intents = memory.visual_intents(status="blocked")
    assert len(intents) == 1
    intent = intents[0]
    assert intent["target_concept"] == "椅子"
    assert intent["expected_attributes"] == ["深色", "金属"]
    assert intent["blocked_reason"] == "camera_not_authorized"
    assert intent["next_evaluation_condition"]
    # Refreshing the candidate must not create duplicate intents.
    GoalGenerator(memory, state).candidates()
    assert len(memory.visual_intents(status="blocked")) == 1


def test_blocked_intent_is_reconsidered_after_authorization_not_auto_run(tmp_path):
    from christus_hybrid_local.autonomous import GoalGenerator

    memory = LongTermMemory(tmp_path / "m.db")
    memory.upsert_concept(
        "椅子", "椅子是一种家具。", status="document_reported",
        provenance="external_document",
        attributes=["深色", "金属"],
        metadata={"source": "external_document"})
    state = UnifiedSubjectState(subject_id="t", step=1)
    GoalGenerator(memory, state).candidates()
    blocked = memory.visual_intents(status="blocked")
    assert blocked and blocked[0]["status"] == "blocked"
    intent_id = blocked[0]["intent_id"]

    state.self_state["vision_authorized_until"] = 10 ** 12
    state.self_state["vision_frames_remaining"] = 1
    goals = GoalGenerator(memory, state).candidates()
    assert any(g.goal_id.startswith("visual_hypothesis:") for g in goals)
    reconsidered = memory.visual_intents(status="pending_review")
    assert len(reconsidered) == 1
    assert reconsidered[0]["intent_id"] == intent_id, \
        "authorization must update the existing intention, not duplicate it"
    assert memory.visual_predictions(1) == [], \
        "authorization alone must not capture or run a prediction"


def test_visual_observe_records_unavailable_prediction_without_capture(tmp_path):
    memory, session = _session(tmp_path, _Sensor(_image(tmp_path), allowed=False),
                               lambda p: {})
    result = session.visual_observe(
        analyze=True, decision_id="d1", goal_id="inspect:visual",
        target_concept="椅子", expected_attributes=["深色"],
        prediction_rationale="text attributes need visual evidence")
    assert result["status"] == "observation_unavailable"
    prediction = memory.visual_prediction(result["prediction_id"])
    assert prediction["status"] == "observation_unavailable"
    assert prediction["frozen"] == 1
    assert prediction["expected_attributes"] == ["深色"]
    assert prediction["observation_id"] == ""


def test_visual_observe_compares_frozen_prediction_and_updates_concept(tmp_path):
    memory = LongTermMemory(tmp_path / "m.db")
    memory.upsert_concept("椅子", "椅子是一种家具。", status="document_reported",
                          provenance="external_document",
                          attributes=["深色", "金属"])
    image = _image(tmp_path)
    parsed = {"scene": "室内", "objects": [
        {"label": "椅子", "visible_attributes": ["深色（新）", "金属（新）"],
         "uncertainty": 0.2}], "spatial_relations": [],
        "observable_changes": [], "unknown": [], "uncertainty": 0.2}
    analyzer = lambda path: {"parsed": parsed, "model": "test-vl",
                             "response_file": "r.json"}
    runtime = _Runtime()
    session = HybridSession(runtime, runtime.language, memory, _Log())
    session.unified = UnifiedSubjectState(subject_id="t", step=1)
    session.vision = _Sensor(image)
    session.vision_analyzer = analyzer
    result = session.visual_observe(
        analyze=True, decision_id="d1", goal_id="inspect:visual",
        target_concept="椅子", expected_attributes=["深色", "金属"],
        prediction_rationale="test")
    assert result["status"] == "semantic_observation"
    prediction = memory.visual_prediction(result["prediction_id"])
    assert prediction["status"] == "prediction_supported"
    assert prediction["image_hash"]
    assert prediction["model_version"] == "test-vl"
    assert prediction["verification_basis"] == "vision_model_description"
    concept = memory.concept("椅子")
    assert concept["applied_count"] == 0
    assert concept["understanding"] == 0.0
    assert concept["attributes"]
    details = concept.get("attribute_details") or []
    assert any(d.get("attribute_name") in ("color", "other") for d in details)
    assert session.unified.self_state["last_visual_prediction_evaluation"][
        "independent_verification"] is False



