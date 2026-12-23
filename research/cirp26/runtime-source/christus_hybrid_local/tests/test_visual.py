"""Real-observation representation: entities, time, changes, links."""
from __future__ import annotations

import json

from christus_hybrid_local.memory import LongTermMemory
from christus_hybrid_local.session import HybridSession
from christus_hybrid_local.unified_state import UnifiedSubjectState


class FakeVision:
    def __init__(self, tmp_path, parsed):
        self.tmp_path = tmp_path
        self.parsed = parsed
        self.calls = 0

    def capture(self):
        self.calls += 1
        image = self.tmp_path / f"frame_{self.calls}.jpg"
        image.write_bytes(b"\xff\xd8\xff\xd9")
        return {"observation_id": f"obs_{self.calls}", "timestamp": 1.0,
                "path": str(image), "width": 640, "height": 480,
                "mean_bgr": [1.0, 2.0, 3.0], "brightness": 10.0,
                "sharpness": 5.0, "motion_from_previous": 0.0}


class FakeLanguage:
    name = "fake-language"
    context_builder = None
    context_mode = "A2"

    def respond(self, text, **kwargs):
        return "no", []


class FakeRuntime:
    def __init__(self, language):
        self.language = language

    def public_state(self):
        return {"subject_id": "test", "step": 0, "affect": {}}


class FakeLog:
    def record(self, event):
        return None


def _session(tmp_path, parsed):
    memory = LongTermMemory(tmp_path / "memory.db")
    language = FakeLanguage()
    session = HybridSession(FakeRuntime(language), language, memory, FakeLog())
    session.unified = UnifiedSubjectState(subject_id="test", step=0)
    session.vision = FakeVision(tmp_path, parsed)
    session.vision_analyzer = lambda path: {
        "response": json.dumps(parsed, ensure_ascii=False), "parsed": parsed,
        "response_file": "resp.json", "model": "fake-vl", "mmproj": "fake-mmproj"}
    return session, memory


PARSED = {
    "scene": "室内", "environment": "昏暗",
    "objects": [
        {"label": "椅子", "visible_attributes": ["黄色", "靠背"], "uncertainty": 0.2},
        {"label": "纸袋", "visible_attributes": ["棕色"], "uncertainty": 0.3},
    ],
    "spatial_relations": [{"subject": "纸袋", "relation": "位于", "object": "椅子旁"}],
    "observable_changes": [], "unknown": [], "uncertainty": 0.2,
}


def test_semantic_observation_creates_entities_and_events(tmp_path):
    session, memory = _session(tmp_path, PARSED)
    result = session.visual_observe(analyze=True)
    assert result["status"] == "semantic_observation", result
    entities = memory.visual_entities()
    assert len(entities) == 2
    labels = {e["label"] for e in entities}
    assert labels == {"椅子", "纸袋"}
    assert all(e["entity_id"].startswith("ent_") for e in entities)
    assert all(e["first_seen"] and e["last_seen"] for e in entities)
    assert all(e["observation_count"] >= 1 for e in entities)
    events = memory.visual_events()
    assert any(e["event_type"] == "first_sighting" for e in events)
    assert memory.visual_relations(), "spatial relations must be stored"
    assert session.unified.self_state["last_vision_understanding"]["status"] == "model_inferred"


def test_second_observation_links_entity_and_records_change(tmp_path):
    session, memory = _session(tmp_path, PARSED)
    session.visual_observe(analyze=True)
    second = {
        "scene": "室内", "environment": "昏暗",
        "objects": [{"label": "椅子", "visible_attributes": ["黄色", "靠背", "被移动"],
                     "uncertainty": 0.2}],
        "spatial_relations": [], "observable_changes": ["椅子位置改变"],
        "unknown": [], "uncertainty": 0.2,
    }
    session.vision.parsed = second
    session.vision_analyzer = lambda path: {
        "response": json.dumps(second, ensure_ascii=False), "parsed": second,
        "response_file": "resp2.json", "model": "fake-vl", "mmproj": "fake-mmproj"}
    session.visual_observe(analyze=True)
    chairs = [e for e in memory.visual_entities() if e["label"] == "椅子"]
    assert len(chairs) == 1, "same label with overlapping attributes stays one entity"
    assert chairs[0]["observation_count"] >= 2
    events = memory.visual_events()
    assert any(e["event_type"] == "attribute_difference"
               and "被移动" in (e["after"] or []) for e in events)


def test_visual_link_uses_language_concept_and_gap_when_missing(tmp_path):
    session, memory = _session(tmp_path, PARSED)
    memory.upsert_concept("椅子", "椅子是供人坐的家具",
                          status="model_prior", provenance="model_prior",
                          attributes=["有座位", "有靠背"])
    session.visual_observe(analyze=True)
    chair = next(e for e in memory.visual_entities() if e["label"] == "椅子")
    linked = session.visual_link(chair["entity_id"])
    assert linked["status"] == "linked", linked
    assert memory.visual_concept_links()

    bag = next(e for e in memory.visual_entities() if e["label"] == "纸袋")
    missing = session.visual_link(bag["entity_id"])
    assert missing["status"] == "no_language_concept"
    gaps = [g for g in memory.knowledge_gaps() if g.get("source") == "visual_unknown"]
    assert gaps and "纸袋" in gaps[0]["concept"]


def test_raw_observation_can_skip_the_vision_model(tmp_path):
    session, memory = _session(tmp_path, PARSED)
    result = session.visual_observe(analyze=False)
    assert result["status"] == "directly_observed"
    assert session.vision.calls == 1
    assert not memory.visual_entities()
    assert memory.visual_objects() == []
