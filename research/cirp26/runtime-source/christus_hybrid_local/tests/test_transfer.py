"""Understanding/mastery must come from verified use, not from quote coverage."""
from __future__ import annotations

import json

from christus_hybrid_local.knowledge_sources import ingest_directory
from christus_hybrid_local.memory import LongTermMemory
from christus_hybrid_local.session import HybridSession, assess_support
from christus_hybrid_local.unified_state import UnifiedSubjectState

CLAIM = "熵在孤立系统中不会自发减少"


class FakeEngine:
    def __init__(self, payload):
        self.payload = payload
        self.calls = []

    def complete_meta(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        return {"content": json.dumps(self.payload, ensure_ascii=False),
                "usage": {"prompt_tokens": 100, "completion_tokens": 50},
                "context": 4096, "generation_budget": kwargs.get("max_tokens", 800),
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


def _setup(tmp_path, payload, second_section=None):
    if second_section is None:
        second_section = (
            "孤立系统的熵不会自发减少，系统总是朝熵增加的方向演化，"
            "这一表述与热力学第二定律一致，并说明了不可逆过程的单向性。")
    knowledge = tmp_path / "knowledge"
    source = knowledge / "Science" / "热力学.md"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text(
        "# 热力学\n\n## 熵\n"
        "熵是系统无序程度的度量。\n"
        + CLAIM + "，这是热力学第二定律的表述，也是判断过程方向的依据。\n\n"
        "## 第二定律\n" + second_section + "\n",
        encoding="utf-8")
    memory = LongTermMemory(tmp_path / "memory.db")
    ingest_directory(memory, knowledge)
    memory.upsert_concept(
        "熵", "熵是无序程度的度量",
        status="document_reported", uncertainty=0.3, provenance="external_document",
        attribute_details=[{"attribute": CLAIM, "status": "document_reported",
                            "provenance": "external_document",
                            "source_span": CLAIM, "evidence": "starter",
                            "uncertainty": 0.3}])
    memory.set_grounding("熵", 0.8)
    engine = FakeEngine(payload)
    language = FakeLanguage(engine)
    session = HybridSession(FakeRuntime(language), language, memory, FakeLog())
    session.unified = UnifiedSubjectState(subject_id="test", step=0)
    sections = memory.document_passages_for("熵", limit=5)
    target = next(s for s in sections if s["section"] == "第二定律")
    return session, memory, target


def test_surface_support_classification():
    assert assess_support(CLAIM, "孤立系统的熵不会自发减少")["level"] in (
        "supported", "partially_supported")
    assert assess_support(CLAIM, "熵总是自发增加")["level"] == "contradicted"
    assert assess_support("所有语言都遵循同一语法",
                          "某些语言有独特语法")["level"] != "supported"
    assert assess_support("这是完全无关的句子",
                          "量子色动力学描述强相互作用")["level"] == "unsupported"


def test_transfer_raises_understanding_and_mastery(tmp_path):
    payload = {
        "mappings": [{"prior_claim": CLAIM, "target_quote": "孤立系统的熵不会自发减少",
                      "relation": "supports", "explanation": "同一规律的重述",
                      "missing_context": "未说明统计定义"}],
        "new_questions": ["统计熵与热力学熵是否等价？"],
        "scope_limits": ["仅适用于孤立系统"],
    }
    session, memory, target = _setup(tmp_path, payload)
    before = memory.concept("熵")
    assert before["understanding"] == 0.0
    result = session.transfer_concept("熵", target_memory_id=target["memory_id"])
    assert result["status"] == "transfer_mapped", result
    assert result["applied"] >= 1
    after = memory.concept("熵")
    assert after["understanding"] == before["understanding"] == 0.0, \
        "text similarity must not raise understanding"
    assert after["applied_count"] == 0
    assert after["mastery"] == before["mastery"]
    assert after["mastery_basis"] != "applied_in_new_context"

    assessments = memory.claim_assessments()
    assert any(a["target_memory_id"] == target["memory_id"] for a in assessments)
    gaps = [g for g in memory.knowledge_gaps() if g.get("source") == "transfer_qwen"]
    assert any("等价" in g["question"] for g in gaps)


def test_transfer_conflict_does_not_raise_understanding(tmp_path):
    payload = {
        "mappings": [{"prior_claim": CLAIM, "target_quote": "熵总是自发增加",
                      "relation": "conflicts", "explanation": "相反说法",
                      "missing_context": ""}],
        "new_questions": [], "scope_limits": [],
    }
    session, memory, target = _setup(
        tmp_path, payload,
        second_section=("有人认为熵总是自发增加，这与热力学第二定律的通常表述相反，"
                        "也与其他实验观察不一致，因此需要进一步核查其条件。"))
    before = memory.concept("熵")
    result = session.transfer_concept("熵", target_memory_id=target["memory_id"])
    assert result["status"] == "transfer_conflict", result
    assert result["conflicts"] >= 1
    after = memory.concept("熵")
    assert after["understanding"] == before["understanding"]
    assert after["applied_count"] == 0
    gaps = [g for g in memory.knowledge_gaps() if g.get("source") == "transfer_conflict"]
    assert gaps
