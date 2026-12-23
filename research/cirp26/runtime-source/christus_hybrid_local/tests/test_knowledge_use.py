"""Knowledge must reach the answer path, not just the database."""
from __future__ import annotations

from christus_hybrid_local.context import ContextBuilder
from christus_hybrid_local.evidence import EvidenceBuilder
from christus_hybrid_local.knowledge_sources import ingest_directory
from christus_hybrid_local.memory import LongTermMemory


def _doc(tmp_path):
    source = tmp_path / "knowledge" / "Language" / "语法.md"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text(
        "# 语法\n\n## 句法\n"
        "句法是语言中决定词如何组成短语和句子的规则系统。\n"
        "属性：句法规定语序，语序变化会改变句子的意义。\n"
        "## 语义\n语义研究语言表达的意义。\n",
        encoding="utf-8")
    memory = LongTermMemory(tmp_path / "memory.db")
    ingest_directory(memory, tmp_path / "knowledge")
    return memory


def test_context_builder_reserves_slots_for_source_text(tmp_path):
    memory = _doc(tmp_path)
    query = "句法在语言中起什么作用？"
    # A user turn identical to the query used to outrank the source text.
    memory.add(query, kind="episodic", source="user", status="user_reported")
    bundle = ContextBuilder(memory).build(query, {"step": 1, "affect": {}})
    sources = [m.get("source") for m in bundle.memories]
    assert "document" in sources, "source passages must be injected into context"
    text = " ".join(str(m.get("text")) for m in bundle.memories)
    assert "句法是语言中决定词" in text


def test_document_context_prefers_definition_over_history(tmp_path):
    source = tmp_path / "knowledge" / "Language" / "语法.md"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text(
        "# 语法\n\n## 定义\n"
        "语法是语言中词组成短语和句子的规则系统，研究语法结构的学科称为语法学。\n\n"
        "## 历史\n"
        "语法研究的历史可以追溯到古代，语法学在历史中不断演变并形成不同流派。\n",
        encoding="utf-8")
    memory = LongTermMemory(tmp_path / "memory.db")
    ingest_directory(memory, tmp_path / "knowledge")
    hits = memory.document_context("语法是什么", limit=2)
    assert hits, "a definitional question must find a source passage"
    assert hits[0]["section"] == "定义", hits[0]["section"]
    assert hits[0]["score_breakdown"].get("definition_marker") == 0.05
    assert any("history_penalty" in h["score_breakdown"] for h in hits) or \
        all(h["section"] != "历史" for h in hits)


def test_evidence_builder_falls_back_to_document(tmp_path):
    memory = _doc(tmp_path)
    bundle = EvidenceBuilder(memory).build("句法是什么")
    assert bundle.items, "a document passage must count as evidence"
    assert any(item.status == "document_reported" for item in bundle.items)
    assert bundle.query_type == "document_grounded"
    assert "句法" in str([i.claim for i in bundle.items])


def test_evidence_builder_keeps_no_evidence_behaviour(tmp_path):
    memory = _doc(tmp_path)
    bundle = EvidenceBuilder(memory).build("火星上的天气怎么样")
    assert not bundle.items, "unrelated questions must still refuse"
