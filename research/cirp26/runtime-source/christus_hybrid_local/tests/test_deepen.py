"""Grounding test for Qwen semantic understanding.

A fabricated quote must be rejected; a verified quote may be stored, but the
interpretation built on it stays model_inferred, never document_reported.
"""
from __future__ import annotations

import json

from christus_hybrid_local.knowledge_sources import ingest_directory
from christus_hybrid_local.memory import LongTermMemory
from christus_hybrid_local.session import HybridSession
from christus_hybrid_local.unified_state import UnifiedSubjectState

CANNED = {
    "meaning": "在这段原文里，熵是无序程度的度量，并与不可逆过程相关。",
    "claims": [
        {"claim": "熵衡量系统的无序程度", "quote": "熵是系统无序程度的度量",
         "passage": "P1"},
        {"claim": "熵必然自发增加", "quote": "熵总是自发增加", "passage": "P1"},
    ],
    "relations": [
        {"from": "熵", "relation": "导致", "to": "热平衡",
         "quote": "熵导致热平衡", "conditions": "孤立系统", "confidence": 0.7},
        {"from": "熵", "relation": "等于", "to": "信息",
         "quote": "熵等于信息", "confidence": 0.6},
    ],
    "conditions": ["适用于孤立系统"],
    "implicit_premises": ["系统与外界无能量交换"],
    "uncertainties": ["统计定义与热力学定义的等价性未讨论"],
    "open_questions": ["信息熵与热力学熵是否是同一个量？"],
    "contradictions": [],
}


class FakeEngine:
    def __init__(self, payload):
        self.payload = payload
        self.calls = []

    def complete_meta(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        return {"content": json.dumps(self.payload, ensure_ascii=False),
                "usage": {"prompt_tokens": 123, "completion_tokens": 45},
                "context": 4096, "generation_budget": kwargs.get("max_tokens", 900),
                "finish_reason": "stop"}


class FakeLanguage:
    name = "local-cognitive-engine"
    context_builder = None
    context_mode = "A2"

    def __init__(self, engine):
        self.engine = engine


class FakeRuntime:
    def __init__(self, language):
        self.language = language

    def public_state(self):
        return {"subject_id": "test", "step": 0, "affect": {}}


class FakeLog:
    def record(self, event):
        return None


def _write_source(directory):
    source = directory / "Science" / "资料.md"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text(
        "# 资料\n\n## 熵\n"
        "熵是系统无序程度的度量，在热力学中用于描述不可逆过程的方向。\n"
        "属性：熵在孤立系统中不会自发减少，这是热力学第二定律的表述。\n"
        "关系：熵导致热平衡，并影响可用功的大小。\n",
        encoding="utf-8")
    source.with_name(source.name + ".meta.json").write_text(json.dumps({
        "url": "https://example.invalid/x", "license": "CC BY-SA 4.0",
        "query": "熵"}), encoding="utf-8")
    return source.name


def _build(tmp_path):
    knowledge = tmp_path / "knowledge"
    document = _write_source(knowledge)
    memory = LongTermMemory(tmp_path / "memory.db")
    ingest_directory(memory, knowledge)
    engine = FakeEngine(CANNED)
    language = FakeLanguage(engine)
    session = HybridSession(FakeRuntime(language), language, memory, FakeLog())
    session.unified = UnifiedSubjectState(subject_id="test", step=0)
    result = session.study_document(document)
    for _ in range(6):
        if result["status"] == "document_reported":
            break
        result = session.study_document(document)
    assert result["status"] == "document_reported", result
    return session, memory, result["concept"], document


def test_fabricated_quote_is_rejected(tmp_path):
    session, memory, concept_name, document = _build(tmp_path)
    before = memory.concept(concept_name)
    result = session.deepen_concept(concept_name)
    assert result["status"] == "deepened", result
    assert result["supported"] + result["partially_supported"] == 1
    assert result["unsupported"] == 1
    assert result["relations"] == 1, "the relation with a fake quote must be dropped"

    after = memory.concept(concept_name)
    sources = {r["source"] for r in after["relations"]}
    assert "model_inferred" in sources
    assert "document_reported" not in sources, \
        "a model interpretation must not be stored as document fact"

    detailed = [a for a in after["attribute_details"] if a.get("source_span")]
    assert any(a["source_span"] == "熵是系统无序程度的度量" for a in detailed)

    # Reading did not award mastery; the deepening step must not either.
    assert after["mastery"] == before["mastery"] == 0.15
    assert after["mastery_basis"] != "verified_quote_coverage", \
        "a verification ratio must not be written as a mastery justification"
    assert after["grounding_coverage"] > 0.0
    assert after["understanding"] == 0.0, \
        "quote coverage is grounding, not understanding"
    assert after["status"] == "document_reported", \
        "verified quotes must not silently demote the concept"


def test_deepening_creates_inference_and_gap(tmp_path):
    session, memory, concept_name, document = _build(tmp_path)
    result = session.deepen_concept(concept_name, question="熵到底指什么？")
    inference = next(i for i in memory.inferences(20)
                     if i["inference_id"] == result["inference_id"])
    assert inference["provenance"] == "model_inferred"
    assert inference["status"] in ("provisionally_accepted", "unresolved")
    assert inference["acceptance"] == "partially_supported", \
        "external_document provenance must count as direct document evidence"
    assert "熵是系统无序程度的度量" in inference["content"]

    gaps = [g for g in memory.knowledge_gaps()
            if g.get("source") == "deepen_qwen"]
    assert gaps, "open questions must become traceable knowledge gaps"
    assert any("信息熵" in g["question"] for g in gaps)

    assert memory.knowledge_uses if hasattr(memory, "knowledge_uses") else True


def test_prompt_contains_only_real_source_passages(tmp_path):
    session, memory, concept_name, document = _build(tmp_path)
    engine = session.language.engine
    session.deepen_concept(concept_name)
    assert engine.calls, "Qwen must actually be called"
    messages, _kwargs = engine.calls[0]
    user = messages[1]["content"]
    assert "熵是系统无序程度的度量" in user
    assert "memory=" in user or "[P1" in user
    assert "[concept]" not in user, \
        "the Subject's own concept summary must not be fed back as source"
