"""Visual knowledge gap -> acquire -> study -> link, without forced curriculum."""
from __future__ import annotations

import json

from christus_hybrid_local.knowledge_sources import ingest_directory
from christus_hybrid_local.memory import LongTermMemory
from christus_hybrid_local.session import HybridSession
from christus_hybrid_local.unified_state import UnifiedSubjectState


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


PARSED = {
    "scene": "室内", "environment": "书桌旁",
    "objects": [{"label": "桌子", "visible_attributes": ["深色", "有纸张"],
                 "uncertainty": 0.2}],
    "spatial_relations": [], "observable_changes": [], "unknown": [],
    "uncertainty": 0.2,
}


def _setup(tmp_path):
    memory = LongTermMemory(tmp_path / "memory.db")
    session = HybridSession(FakeRuntime(FakeLanguage()), FakeLanguage(),
                            memory, FakeLog())
    session.unified = UnifiedSubjectState(subject_id="test", step=0)
    memory.record_visual_observation({
        "observation_id": "obs_test", "image": "frame.jpg", "memory_id": "mem_x",
        "parsed": PARSED, "process": {"pid": 1, "started_at": 1.0,
                                      "code_mtime": 1.0}})
    entity = next(e for e in memory.visual_entities() if e["label"] == "桌子")
    return session, memory, entity


def _fake_acquire(tmp_path, memory):
    knowledge = tmp_path / "knowledge"
    source = knowledge / "General" / "家具.md"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text(
        "# 家具\n\n## 桌子\n"
        "桌子是带有平面和支撑结构的家具，用于放置物品、书写或进餐。\n"
        "属性：桌面通常为平面，高度适合坐姿使用。\n",
        encoding="utf-8")
    source.with_name(source.name + ".meta.json").write_text(json.dumps({
        "url": "https://example.invalid/table", "license": "CC BY-SA 4.0",
        "query": "桌子"}), encoding="utf-8")
    ingest_directory(memory, knowledge)

    def acquire(query, **kwargs):
        return {"source": "network", "status": "source_acquired",
                "document": source.name, "url": "https://example.invalid/table",
                "license": "CC BY-SA 4.0", "sha256": "deadbeef" * 8,
                "chunks": 1}
    return acquire


def test_research_visual_closes_gap_with_source(tmp_path):
    session, memory, entity = _setup(tmp_path)
    session.acquire_source = _fake_acquire(tmp_path, memory)
    result = session.research_visual(entity["entity_id"])
    assert result["status"] == "researched_linked", result
    assert "桌子" in result["concept"]
    assert memory.concept(result["concept"]) is not None
    links = [l for l in memory.visual_concept_links()
             if l["link_type"] == "observed_instance_source_backed"]
    assert links, "the visual entity must be linked to the new concept"
    inference = next(i for i in memory.inferences(20)
                     if i["inference_id"] == result["inference_id"])
    assert "https://example.invalid/table" in inference["content"]
    assert "CC BY-SA 4.0" in inference["content"]


def test_research_visual_reports_blocked_source(tmp_path):
    session, memory, entity = _setup(tmp_path)
    session.acquire_source = lambda query, **kwargs: {"source": "network",
                                                      "status": "network_unavailable",
                                                      "errors": ["offline"]}
    result = session.research_visual(entity["entity_id"])
    assert result["status"] == "no_source"
    gaps = [g for g in memory.knowledge_gaps()
            if g.get("source") == "visual_research_blocked"]
    assert gaps and "桌子" in gaps[0]["concept"]


def test_source_relevance_rejects_wrong_hit():
    from christus_hybrid_local.knowledge_fetch import _relevant
    assert not _relevant("桌子", "Chinese grammar", "English grammar article")
    assert _relevant("桌子", "桌", "桌子是一种家具，用于放置物品。")
    assert _relevant("self model", "Self-model theory", "A self model is ...")


def test_weak_match_creates_possible_same_as_candidate(tmp_path):
    memory = LongTermMemory(tmp_path / "memory.db")
    first = {"scene": "s", "objects": [{"label": "杯子",
                                        "visible_attributes": ["白色", "有把手"]}],
             "spatial_relations": [], "unknown": [], "uncertainty": 0.2}
    memory.record_visual_observation({"observation_id": "o1", "image": "a.jpg",
                                      "parsed": first})
    second = {"scene": "s", "objects": [{"label": "杯子",
                                         "visible_attributes": ["白色", "有盖子"]}],
              "spatial_relations": [], "unknown": [], "uncertainty": 0.2}
    stored = memory.record_visual_observation({"observation_id": "o2", "image": "b.jpg",
                                               "parsed": second})
    assert stored["possible_same_as"], "weak overlap must not be merged"
    cups = [e for e in memory.visual_entities() if e["label"] == "杯子"]
    assert len(cups) == 2
    events = [e for e in memory.visual_events()
              if e["event_type"] == "possible_same_as"]
    assert events and events[0]["after"]
