"""Knowledge-use events must reach the Subject once, and only once."""
from __future__ import annotations

import json

from christus_hybrid_local.memory import LongTermMemory
from christus_hybrid_local.session import HybridSession
from christus_hybrid_local.unified_state import UnifiedSubjectState


class FakeLanguage:
    name = "fake-language"


class FakeRuntime:
    def __init__(self, language):
        self.language = language

    def public_state(self):
        return {"subject_id": "test", "step": 0, "affect": {"curiosity": 0.5,
                                                            "fatigue": 0.3}}


class FakeLog:
    def record(self, event):
        return None


def _session(tmp_path):
    memory = LongTermMemory(tmp_path / "memory.db")
    memory.upsert_concept("桌·類型", "桌子是一种家具。",
                          status="document_reported", provenance="external_document",
                          attributes=["桌面通常为平面"])
    memory.record_visual_observation({
        "observation_id": "obs_t", "image": "f.jpg", "memory_id": "m1",
        "parsed": {"scene": "s", "objects": [{"label": "桌子",
                   "visible_attributes": ["深色"]}], "spatial_relations": [],
                   "unknown": [], "uncertainty": 0.2}})
    entity = next(e for e in memory.visual_entities() if e["label"] == "桌子")
    memory.link_visual_entity(entity["entity_id"], "桌·類型",
                              link_type="observed_instance_source_backed",
                              uncertainty=0.55)
    session = HybridSession(FakeRuntime(FakeLanguage()), FakeLanguage(),
                            memory, FakeLog())
    session.unified = UnifiedSubjectState(subject_id="test", step=1)
    return session, memory


def test_use_is_evaluated_once_and_updates_subject(tmp_path):
    session, memory = _session(tmp_path)
    meta = {"concept_id": "concept_x", "concept_name": "桌·類型",
            "attributes": ["桌面通常为平面"],
            "link": {"status": "candidate", "uncertainty": 0.55, "link_id": "l1"},
            "gap": {"concept": "桌子", "status": "candidate_linked"}}
    memory.record_knowledge_use("桌子有什么用？", [meta], stage="evidence_used",
                                inference="回答使用概念")
    before = session.unified.affect_state.to_dict()
    evaluated = session._evaluate_knowledge_uses(
        "桌子有什么用？", "桌子是一种家具。", 0.0, "decision_1")
    assert len(evaluated) == 1
    assert evaluated[0]["stage"] == "evidence_used"
    after = session.unified.affect_state.to_dict()
    assert after != before, "appraisal must reach affect"
    assert session.unified.self_state["last_knowledge_evaluation"]["events"]
    assert memory.unevaluated_knowledge_uses(0.0) == []
    again = session._evaluate_knowledge_uses(
        "桌子有什么用？", "桌子是一种家具。", 0.0, "decision_2")
    assert again == [], "same event must not be appraised twice"
    followups = [i for i in memory.inferences(50)
                 if i["originating_task"] == "knowledge_use:桌·類型"]
    assert followups, "candidate-link use leaves one open inference"
    assert followups[0]["source_visual_objects"]
