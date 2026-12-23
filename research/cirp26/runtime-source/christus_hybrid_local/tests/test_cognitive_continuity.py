"""Cross-modal retrieval: visual label -> concept -> evidence context."""
from __future__ import annotations

from christus_hybrid_local.evidence import EvidenceBuilder
from christus_hybrid_local.memory import LongTermMemory


def _setup(tmp_path):
    memory = LongTermMemory(tmp_path / "memory.db")
    memory.upsert_concept(
        "桌·類型", "桌子是一种家具，用于放置物品、书写或进餐。",
        status="document_reported", provenance="external_document",
        attributes=["桌面通常为平面", "高度适合坐姿使用"])
    memory.record_visual_observation({
        "observation_id": "obs_table", "image": "frame.jpg", "memory_id": "mem_t",
        "parsed": {"scene": "室内",
                   "objects": [{"label": "桌子",
                                "visible_attributes": ["深色", "有纸张"],
                                "uncertainty": 0.2}],
                   "spatial_relations": [], "unknown": [], "uncertainty": 0.2}})
    entity = next(e for e in memory.visual_entities() if e["label"] == "桌子")
    memory.link_visual_entity(entity["entity_id"], "桌·類型",
                              link_type="observed_instance_source_backed",
                              uncertainty=0.55)
    memory.add_knowledge_gap("桌子", "视觉缺概念", source="visual_unknown")
    memory.resolve_gap("桌子", evidence="old, too strong")
    return memory


def test_visual_label_retrieves_concept_and_context(tmp_path):
    memory = _setup(tmp_path)
    top = memory.concept_search("桌子一般有什么用途？", limit=3)
    assert top and top[0]["name"] == "桌·類型"
    context = memory.knowledge_context("桌子一般有什么用途？", limit=2)[0]
    assert context["aliases"] == ["桌子"]
    assert context["link"]["status"] == "candidate"
    assert context["visual"][0]["observation_id"] == "obs_table"
    assert context["gap"]["status"] == "resolved"


def test_evidence_contains_candidate_visual_link(tmp_path):
    memory = _setup(tmp_path)
    bundle = EvidenceBuilder(memory, max_prompt_tokens=800).build("桌子一般有什么用途？")
    items = [i for i in bundle.items if i.source == "concept+visual"]
    assert items, "concept context must reach evidence"
    claim = items[0].claim
    assert "候选关联" in claim and "桌·類型" in claim
    assert items[0].status == "document_reported"


def test_resolved_gap_is_corrected_to_candidate_linked(tmp_path):
    memory = _setup(tmp_path)
    corrected = memory.reconcile_visual_gaps()
    assert corrected == 1
    gap = memory.gap_for("桌子", include_resolved=True)
    assert gap["status"] == "candidate_linked"
    history = memory.gap_status_history("桌子")
    assert any(h["to_status"] == "candidate_linked" for h in history)
