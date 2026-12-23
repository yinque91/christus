"""Application lifecycle: reasoned transfer is not verified application."""
from __future__ import annotations

import json

from christus_hybrid_local.appraisal import Expectation, Outcome, appraise
from christus_hybrid_local.memory import LongTermMemory
from christus_hybrid_local.session import HybridSession, assess_support
from christus_hybrid_local.unified_state import UnifiedSubjectState


class _Engine:
    def __init__(self, reply: str):
        self.reply = reply

    def complete_meta(self, *args, **kwargs):
        return {"content": self.reply, "finish_reason": "stop", "usage": {},
                "context": 4096, "generation_budget": 512}


class _Lang:
    name = "local-cognitive-engine"

    def __init__(self, reply: str = "x"):
        self.engine = _Engine(reply)


class _Runtime:
    def __init__(self, reply: str = "x"):
        self.language = _Lang(reply)

    def public_state(self):
        return {"subject_id": "t", "step": 0, "affect": {}}


class _Log:
    def record(self, event):
        pass


def _session(tmp_path, reply: str = "x"):
    memory = LongTermMemory(tmp_path / "m.db")
    runtime = _Runtime(reply)
    session = HybridSession(runtime, runtime.language, memory, _Log())
    session.unified = UnifiedSubjectState(subject_id="t", step=1)
    return memory, session


def _concept(memory):
    memory.upsert_concept(
        "语法", "语法是词组成句子的规则系统。",
        status="document_reported", provenance="external_document",
        attributes=["语法是词组成句子的规则系统", "语法具有组合规则"])


def test_transfer_records_surface_application_not_verified(tmp_path):
    from christus_hybrid_local.knowledge_sources import ingest_directory

    memory = LongTermMemory(tmp_path / "m.db")
    knowledge = tmp_path / "k"
    knowledge.mkdir()
    (knowledge / "grammar.md").write_text(
        "# 语法\n\n## 定义\n语法是词组成句子的规则系统。这个系统包含词法和句法两个层面，"
        "词法处理词形变化，句法处理词与词之间的组合关系，两者共同决定句子是否合法。\n\n"
        "## 应用\n在分析新句子时，语法是词组成句子的规则系统这一点仍然适用。"
        "分析者需要先识别词类，再检查短语结构，最后判断整句是否符合组合规则。\n",
        encoding="utf-8")
    ingest_directory(memory, knowledge)
    sections = memory.document_sections("grammar.md")
    assert len(sections) >= 2
    first, second = sections[0], sections[1]
    memory.upsert_concept(
        "语法", "语法是词组成句子的规则系统。", status="document_reported",
        provenance="external_document",
        attribute_details=[{
            "attribute": "语法是词组成句子的规则系统",
            "status": "document_reported",
            "provenance": "external_document",
            "evidence": first["memory_id"],
            "source_span": "语法是词组成句子的规则系统",
            "uncertainty": 0.3}],
        evidence_ids=[first["memory_id"]])
    reply = json.dumps({
        "mappings": [{
            "prior_claim": "C1",
            "target_quote": "语法是词组成句子的规则系统这一点仍然适用",
            "relation": "supports",
            "explanation": "new sentence restates the old claim",
            "missing_context": ""}],
        "new_questions": [], "scope_limits": []}, ensure_ascii=False)
    runtime = _Runtime(reply)
    session = HybridSession(runtime, runtime.language, memory, _Log())
    session.unified = UnifiedSubjectState(subject_id="t", step=1)
    result = session.transfer_concept(
        "语法", target_memory_id=second["memory_id"],
        decision_id="d-transfer", goal_id="transfer:x")
    assert result["status"] == "transfer_mapped"
    application = memory.application(result["application_id"])
    assert application["status"] == "applied_pending_outcome"
    assert application["outcome_verified"] == 0
    assert application["verification_basis"] == "lexical_overlap+source_quote_verified"
    assert application["expected_outcome"]
    assert "surface_matches=" in application["actual_observation"]
    assert memory.concept("语法")["applied_count"] == 0
    assert memory.concept("语法")["understanding"] == 0.0
    inference = [i for i in memory.inferences(20)
                 if i["inference_id"] == result["inference_id"]][0]
    assert inference["support_basis"] == "lexical_overlap+source_quote_verified"


def test_apply_knowledge_records_reasoned_transfer_only(tmp_path):
    reply = ("在当前问题中，语法概念适用于分析句子结构。结论是：该概念可以解释"
             "词序约束，但迁移到新语境时仍需说明适用条件。存在不确定性："
             "没有外部证据验证该新句子。具体来说，主语和谓语的组合规则可以"
             "用来判断一个句子是否合法，但省略、倒装和口语变体可能超出原有"
             "规则的覆盖范围，因此不能把这一次推理当成已验证事实。")
    memory, session = _session(tmp_path, reply)
    _concept(memory)
    result = session.apply_knowledge(
        "语法", "如何用语法分析一个新句子？", decision_id="d1", goal_id="apply:x")
    assert result["status"] == "model_inferred"
    application = memory.application(result["application_id"])
    assert application["status"] == "reasoned_transfer"
    assert application["outcome_verified"] == 0
    assert application["expected_outcome"]
    assert application["actual_observation"] == ""
    assert application["decision_id"] == "d1"
    concept = memory.concept("语法")
    assert concept["applied_count"] == 0
    assert concept["understanding"] == 0.0


def test_application_outcome_gate_and_record_application(tmp_path):
    memory, session = _session(tmp_path)
    _concept(memory)

    surface_id = memory.create_application(
        status="applied_pending_outcome", source_concept="语法",
        target_context="new sentence")
    surface = session.complete_application_outcome(
        surface_id, actual_observation="quote matched", matched=True,
        basis="source_quote_surface")
    assert surface["status"] == "outcome_observed"
    assert memory.concept("语法")["applied_count"] == 0

    verified_id = memory.create_application(
        status="applied_pending_outcome", source_concept="语法",
        target_context="independent check")
    verified = session.complete_application_outcome(
        verified_id, actual_observation="independent check passed",
        matched=True, basis="independent_verification",
        evidence="independent:check-1")
    assert verified["status"] == "outcome_verified"
    concept = memory.concept("语法")
    assert concept["applied_count"] == 1
    assert concept["understanding"] == 0.25
    assert memory.application(verified_id)["outcome_verified"] == 1

    failed_id = memory.create_application(
        status="applied_pending_outcome", source_concept="语法",
        target_context="counterexample")
    failed = session.complete_application_outcome(
        failed_id, actual_observation="the rule did not hold for ellipsis",
        matched=False, basis="independent_verification")
    assert failed["status"] == "application_failed"
    assert memory.concept("语法")["applied_count"] == 1, \
        "a failed application must not award credit"
    boundaries = memory.concept("语法")["metadata"].get("boundary_conditions") or []
    assert boundaries and "ellipsis" in boundaries[-1]["condition"]
    assert any("应用结果与预期不符" in g["question"]
               for g in memory.knowledge_gaps())


def test_verification_without_traceable_evidence_is_rejected(tmp_path):
    memory, session = _session(tmp_path)
    _concept(memory)
    app_id = memory.create_application(
        status="applied_pending_outcome", source_concept="语法",
        target_context="no evidence")
    result = session.complete_application_outcome(
        app_id, actual_observation="a sentence without evidence",
        matched=True, basis="independent_verification", evidence="")
    assert result["status"] == "outcome_observed"
    assert memory.application(app_id)["verification_basis"].endswith("_rejected")
    assert memory.concept("语法")["applied_count"] == 0


def test_assess_support_is_lexical_overlap_not_entailment():
    result = assess_support(
        "语法是词组成句子的规则系统。",
        "语法是词组成句子的规则系统，包括词法和句法。")
    assert result["level"] in ("supported", "partially_supported")
    assert result["support_basis"] == "character_ngram_recall"
    assert result["evidence_quality"] == "lexical_overlap"
    assert result["entailment"] is False


def test_backfill_support_basis_preserves_transfer_record(tmp_path):
    memory = LongTermMemory(tmp_path / "m.db")
    _concept(memory)
    long_content = (
        "把“语法”迁移到新语境：成立 1 条，冲突 0 条，不相关 0 条。"
        "成立：语法是词组成句子的规则系统（新原文：语法是词组成句子的规则系统）。"
        "这是表层字符重合，不是独立验证；需要新的观察才能确认。")
    inference_id = memory.record_inference(
        originating_task="transfer:语法", source_concepts=["语法"],
        source_attributes=[], target_question="旧认识在新语境是否成立？",
        content=long_content, reasoning_basis="surface check",
        applicability="surface only", alternatives="",
        provenance="model_inferred", uncertainty=0.45,
        evidence="mem_test;quote_verified=1", status="model_inferred")
    assert memory.evaluate_inference(inference_id)["acceptance"] == "partially_supported"
    before = memory.inferences(10)[0]
    counts = memory.backfill_support_basis()
    assert counts["transfer"] == 1
    after = memory.inferences(10)[0]
    assert after["content"] == before["content"]
    assert after["evidence"] == before["evidence"]
    assert after["acceptance"] == "theory_only"
    assert after["status"] == "model_inferred"
    assert after["support_basis"] == "lexical_overlap"
    assert "previous acceptance=partially_supported" in after["limitations"]


def test_legacy_applied_credit_is_corrected_without_deletion(tmp_path):
    memory = LongTermMemory(tmp_path / "m.db")
    _concept(memory)
    memory.record_application("语法", basis="independent_verification",
                              evidence="legacy-test")
    memory.record_knowledge_use("语法应用", [{"concept_id": "c1"}],
                                stage="applied", inference="legacy")
    assert memory.concept("语法")["applied_count"] == 1
    result = memory.audit_legacy_applications()
    assert result["concepts"] == 1
    assert result["uses"] == 1
    concept = memory.concept("语法")
    assert concept["applied_count"] == 0
    legacy = concept["metadata"]["legacy_application_credit"]
    assert legacy["old_applied_count"] == 1
    assert concept["understanding_basis"] == "legacy_unverified_application"
    stages = [u["stage"] for u in memory._db.execute(
        "SELECT stage FROM knowledge_uses").fetchall()]
    assert "applied" not in stages
    assert "legacy_surface_transfer" in stages


def test_backfill_application_boundaries_from_failed_record(tmp_path):
    memory = LongTermMemory(tmp_path / "m.db")
    _concept(memory)
    memory.create_application(
        status="application_failed", source_concept="语法",
        actual_observation="the rule failed for a fragment",
        result="contradicted_surface", target_memory_id="mem_x")
    assert memory.backfill_application_boundaries() == 1
    concept = memory.concept("语法")
    boundaries = concept["metadata"].get("boundary_conditions") or []
    assert boundaries and "fragment" in boundaries[-1]["condition"]
    assert any("应用结果与预期不符" in g["question"]
               for g in memory.knowledge_gaps())
    assert memory.concept("语法")["applied_count"] == 0


def test_source_yield_penalizes_unproductive_document(tmp_path):
    from christus_hybrid_local.autonomous import GoalGenerator
    from christus_hybrid_local.knowledge_sources import ingest_directory

    memory = LongTermMemory(tmp_path / "m.db")
    knowledge = tmp_path / "k"
    knowledge.mkdir()
    text = "# 词汇表\n\n" + "\n\n".join(
        f"## 第{i}节\n\nword{i} n.释义{i}" for i in range(1, 21))
    (knowledge / "vocab.md").write_text(text, encoding="utf-8")
    ingest_directory(memory, knowledge)
    document = memory.documents()[0]
    name = document["path"].split("\\")[-1]
    state = UnifiedSubjectState(subject_id="t", step=1)
    state.self_state["source_yield"] = {
        name: {"sections_read": 12, "claim_events": 0,
               "claim_bearing_sections": 0,
               "no_claim_streak": 12, "last_claim_at": 0.0,
               "sha256": document["sha256"]}}
    goals = GoalGenerator(memory, state).candidates()
    goal = next(g for g in goals if g.goal_id == "document:" + name)
    signals = goal.signals["source_yield"]
    assert signals["status"] == "source_exhausted_pending_new_evidence"
    assert signals["yield_penalty"] >= 0.40
    assert goal.value < 0.65


def test_research_plan_lifecycle_suppresses_unchanged_repeat(tmp_path):
    from christus_hybrid_local.autonomous import GoalGenerator, goal_premise_signature

    memory, session = _session(tmp_path)
    memory.upsert_concept(
        "法明頓計劃", "法明頓計劃是美國圖書館合作採訪計劃。",
        status="document_reported", provenance="external_document",
        attributes=["1942-1972", "美國圖書館"],
        metadata={"source": "external_document"})
    state = session.unified
    first = [g for g in GoalGenerator(memory, state).candidates()
             if g.goal_id.startswith("relations:")]
    assert first
    goal = first[0]
    state.self_state["research_plan_lifecycle"] = {
        goal.goal_id: {
            "status": "deferred_no_new_evidence",
            "premise": goal_premise_signature(goal),
            "next_retry_after": 10 ** 12,
            "run_count": 1,
        }}
    second = [g for g in GoalGenerator(memory, state).candidates()
              if g.goal_id == goal.goal_id]
    assert second == []


def test_creator_relationship_is_user_statement_not_visual_identity(tmp_path):
    memory, session = _session(tmp_path)
    original_affect = session.unified.affect_state.to_dict()
    result = session.record_creator_relationship(
        statement="她看到的人是它的创造者",
        speaker="使用者", entity_id="", observation_id="obs_test")
    assert result["status"] == "recorded"
    concept = memory.concept("我的創造者")
    assert concept["status"] == "user_reported"
    assert concept["provenance"] == "user_statement"
    social = session.unified.self_state["social_models"]["creator"]
    assert social["basis"] == "user_statement"
    assert social["status"] == "user_asserted"
    assert social["evidence_ledger"]
    assert social["hypotheses"]
    assert "不能從單張影像確認身份" in " ".join(social["limitations"])
    assert session.unified.self_state["self_model"]["status"] == "evidence_linked"
    assert result["appraisal"]["basis"]["memory_id"] == result["memory_id"]
    assert result["appraisal"]["social_feedback"] is None
    assert session.unified.affect_state.to_dict() == original_affect
    assert not session.unified.self_state.get("perspective_conflicts")
    assert session.unified.self_state["self_model_history"]
    revised = session.record_self_model_revision(
        reason="test: repeated observation without a new hypothesis",
        evidence=["obs_test"],
        limitation_add="需要新的假设或场景才重复观察",
        capability_add="能在重复观察后撤销权限")
    assert revised["status"] == "revised"
    assert revised["revision"] >= 2
    assert len(session.unified.self_state["self_model_history"]) >= 2
    assert "需要新的假设或场景才重复观察" in session.unified.self_state[
        "self_model"]["limitations"]
    assert any("创造者" in str(m.get("text") or "")
               for m in memory.by_subject_key("我的創造者"))


def test_source_yield_migrates_ambiguous_claim_sections(tmp_path):
    memory, session = _session(tmp_path)
    session.unified.self_state["source_yield"] = {
        "doc.md": {"sections_read": 3, "claim_sections": 16,
                   "no_claim_streak": 4, "last_claim_at": 1.0}}
    assert session.normalize_source_yield() >= 1
    entry = session.unified.self_state["source_yield"]["doc.md"]
    assert entry["claim_events"] == 16
    assert entry["claim_sections_legacy"] == 16
    assert entry["claim_bearing_sections"] == 0
    assert entry["no_claim_streak"] == 0
    assert entry["no_claim_streak_legacy"] == 4
    assert entry["streak_baseline_at"]


def test_source_yield_deduplicates_section_and_claim_ids(tmp_path):
    memory, session = _session(tmp_path)
    session._note_source_yield("doc.md", section_read=True,
                               section_id="mem_1", status="section_read")
    session._note_source_yield("doc.md", section_read=True,
                               section_id="mem_1", status="section_read")
    session._note_source_yield("doc.md", claimed=True, claims=2,
                               claim_section_id="doc.md:sec1",
                               status="claim_extracted")
    session._note_source_yield("doc.md", claimed=True, claims=2,
                               claim_section_id="doc.md:sec1",
                               status="claim_extracted")
    entry = session.unified.self_state["source_yield"]["doc.md"]
    assert entry["sections_read"] == 1
    assert entry["claim_events"] == 2
    assert entry["claim_bearing_sections"] == 1


def test_source_yield_streak_resets_on_claim(tmp_path):
    memory, session = _session(tmp_path)
    session._note_source_yield("doc.md", section_read=True, claimed=False,
                               status="no_claim")
    session._note_source_yield("doc.md", section_read=True, claimed=False,
                               status="no_claim")
    entry = session._note_source_yield("doc.md", claimed=True, claims=2,
                                       status="claim_extracted")
    assert entry["no_claim_streak"] == 0
    assert entry["claim_events"] >= 2
    assert entry["claim_bearing_sections"] == 1
