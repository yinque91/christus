"""Integration test: external document -> ingest -> concept with provenance.

Runs without an LLM; this is the path that must work when the engine is down.
"""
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
    def __init__(self):
        self.language = FakeLanguage()

    def public_state(self):
        return {"subject_id": "test", "step": 0, "affect": {}}


class FakeLog:
    def record(self, event):
        return None


def _write_source(directory):
    source = directory / "Science" / "测试资料.md"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text(
        "# 测试资料\n\n## 熵\n"
        "熵是系统无序程度的度量，在热力学中用于描述不可逆过程的方向。\n"
        "属性：熵在孤立系统中不会自发减少，这是热力学第二定律的表述。\n"
        "关系：熵导致热平衡，并影响可用功的大小。\n\n"
        "## 能量\n"
        "能量是系统做功的能力，可以在不同形式之间转换。\n"
        "属性：能量守恒，孤立系统的总能量保持不变。\n",
        encoding="utf-8")
    source.with_name(source.name + ".meta.json").write_text(json.dumps({
        "title": "测试资料", "url": "https://example.invalid/test",
        "license": "CC BY-SA 4.0", "query": "熵", "retrieved_at": 0,
        "sha256": "deadbeef", "provider": "unit-test",
    }, ensure_ascii=False), encoding="utf-8")
    return source.name


def test_document_becomes_traceable_concept(tmp_path):
    knowledge = tmp_path / "knowledge"
    name = _write_source(knowledge)
    memory = LongTermMemory(tmp_path / "memory.db")
    ingest = ingest_directory(memory, knowledge)
    assert ingest["ok"] and ingest["chunks"] >= 2
    assert memory.documents(), "ingested document must be registered"

    session = HybridSession(FakeRuntime(), FakeLanguage(), memory, FakeLog())
    session.unified = UnifiedSubjectState(subject_id="test", step=0)

    sections = memory.document_sections(name)
    assert len(sections) >= 2
    # The leading title-only chunk is correctly skipped as non-prose.
    first = session.study_document(name)
    for _ in range(10):
        if first["status"] != "skipped_non_prose":
            break
        first = session.study_document(name)
    assert first["status"] == "document_reported", first
    assert first["concept_id"]

    concept = memory.concept(first["concept"])
    assert concept is not None
    assert "熵" in first["concept"], "generic section names must be qualified"
    assert concept["provenance"] == "external_document"
    assert concept["status"] == "document_reported"
    assert concept["attributes"], "document text must yield attributes"
    assert concept["exposure"] >= 1.0, "reading must raise exposure"
    assert concept["mastery_basis"] != "read_document"
    assert concept["mastery"] == 0.15, "reading must not award mastery"
    assert concept["metadata"]["license"] == "CC BY-SA 4.0"
    assert concept["metadata"]["path"].endswith(name)

    detailed = [a for a in concept["attribute_details"] if a.get("source_span")]
    assert detailed, "attributes must keep the source span they came from"

    # The summary is retrievable semantic memory with document provenance, not
    # a model guess (this was the provenance bug being regression-tested).
    stored = memory.get(memory.retrieve(first["concept"], k=1)[0]["memory_id"])
    assert stored["source"] == "document"
    assert stored["status"] == "document_reported"

    second = session.study_document(name)
    for _ in range(10):
        if second["status"] != "skipped_non_prose":
            break
        second = session.study_document(name)
    assert second.get("section") != first["section"], "progress must advance"
    last = second
    for _ in range(20):
        if last["status"] == "already_studied":
            break
        last = session.study_document(name)
    assert last["status"] == "already_studied"
    assert session.unified.self_state["document_progress"][name]


def test_reingest_is_incremental(tmp_path):
    knowledge = tmp_path / "knowledge"
    _write_source(knowledge)
    memory = LongTermMemory(tmp_path / "memory.db")
    first = ingest_directory(memory, knowledge)
    second = ingest_directory(memory, knowledge)
    assert first["chunks"] >= 2
    assert second["chunks"] == 0
    assert second["skipped_unchanged"] >= 1
