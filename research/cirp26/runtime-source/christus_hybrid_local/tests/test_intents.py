"""Pending cognitive intents survive proposals, save/load and completion."""
from __future__ import annotations

from christus_hybrid_local.autonomous import (ensure_intent_fields,
                                             merge_pending_intents)
from christus_hybrid_local.unified_state import UnifiedSubjectState


class _Goal:
    def __init__(self, topic, text):
        self.topic = topic
        self.text = text


def test_qwen_proposal_does_not_wipe_existing_intents():
    existing = [{"intent_id": "intent_keep", "topic": "桌·類型",
                 "question": "如何确认候选关联？", "status": "pending"}]
    merged = merge_pending_intents(existing, [_Goal("语法", "语法是什么？")])
    assert any(p["intent_id"] == "intent_keep" for p in merged)
    assert any(p["topic"] == "语法" for p in merged)
    merged_again = merge_pending_intents(merged, [])
    assert len(merged_again) == 2, "an empty proposal must not delete intents"


def test_short_complete_research_question_is_kept():
    from christus_hybrid_local.memory import LongTermMemory
    import tempfile

    memory = LongTermMemory(tempfile.mkdtemp() + "/m.db")
    content = ("回答使用了桌子的候选视觉关联，但身份尚未确认；需要独立观察确认"
               "该对象是否同一实体，并说明可见属性是否一致。候选不确定，"
               "不能当作已确认事实。")
    assert 60 <= len(content) < 120
    inf_id = memory.record_inference(
        originating_task="knowledge_use:桌子", source_concepts=["桌子"],
        source_attributes=[], target_question="关联是否成立？", content=content,
        reasoning_basis="knowledge use", applicability="open question",
        alternatives="different object", uncertainty=0.55,
        evidence="knowledge_uses:use_x")
    result = memory.subject_appraise_inference(inf_id)
    assert result["acceptance"] != "rejected_incomplete"


def test_interrupted_dispatch_without_log_is_safe_to_retry():
    restored = ensure_intent_fields([
        {"intent_id": "i1", "topic": "桌", "question": "q",
         "status": "dispatched", "dispatch_id": "d1"}])
    assert restored[0]["status"] == "pending"
    assert "no dispatch record" in restored[0]["recovery_reason"]


def test_dispatch_without_outcome_becomes_outcome_unknown(tmp_path):
    import json

    log = tmp_path / "decisions.jsonl"
    log.write_text(json.dumps({"phase": "dispatch", "decision_id": "d1",
                               "goal_id": "general:桌"}) + "\n", encoding="utf-8")
    restored = ensure_intent_fields([
        {"intent_id": "i1", "topic": "桌", "question": "q",
         "status": "dispatched", "dispatch_id": "d1"}], log)
    assert restored[0]["status"] == "outcome_unknown"
    assert "do not replay" in restored[0]["recovery_reason"]


def test_pending_intent_is_scored_from_its_context(tmp_path):
    from christus_hybrid_local.autonomous import GoalGenerator
    from christus_hybrid_local.memory import LongTermMemory

    memory = LongTermMemory(tmp_path / "m.db")
    memory.upsert_concept("桌·類型", "桌子是一种家具。",
                          status="document_reported", provenance="external_document")
    state = UnifiedSubjectState(subject_id="test", step=1)
    state.self_state["pending_learning_questions"] = ensure_intent_fields([
        {"topic": "桌·類型", "question": "如何确认候选关联？", "source": "knowledge_use",
         "alias": "桌子", "uncertainty": 0.55}])
    goals = GoalGenerator(memory, state).candidates()
    goal = next(g for g in goals if g.goal_id == "general:桌·類型")
    assert goal.value != 0.6, "value must come from context, not a constant"
    assert goal.signals["components"]["evidence_availability"] > 0.30, \
        "an existing document route keeps definition research possible"
    assert goal.signals["components"]["availability_route"] == "existing_document"
    assert "failure_penalty" in goal.signals["components"]
    assert goal.signals["calibration"] == "uncalibrated"
    assert state.self_state["pending_learning_questions"][0]["status"] == "considered"


def test_long_term_link_records_basis():
    from christus_hybrid_local.autonomous import long_term_links
    links, confidence = long_term_links(
        "如何独立确认桌子与视觉对象的关系？", ["认识物理世界", "理解语言"])
    assert links and links[0]["direction"] == "认识物理世界"
    assert links[0]["basis"] in ("shared theme terms", "exact direction phrase")
    assert 0.4 <= confidence <= 0.85


def test_failure_categories_are_distinct(tmp_path):
    from christus_hybrid_local.autonomous import failure_profile
    from christus_hybrid_local.memory import LongTermMemory

    memory = LongTermMemory(tmp_path / "m.db")
    memory.record_source_experience(source_key="zh.wikipedia.org",
                                    provider="wikipedia-zh", query="桌子",
                                    status="error", http_code=429)
    memory.record_source_experience(source_key="en.wikipedia.org",
                                    provider="wikipedia-en", query="桌子",
                                    status="irrelevant")
    profile = failure_profile(memory, "桌子")
    assert profile.get("rate_limited") == 1
    assert profile.get("irrelevant") == 1


def test_strategy_uses_routes_and_failures():
    from christus_hybrid_local.autonomous import research_strategy
    routes = {"routes": [
        {"route": "existing_document", "available": 0.65},
        {"route": "new_visual_observation", "available": 0.30}],
        "blocked_conditions": [{"route": "new_visual_observation"}]}
    plan = research_strategy(routes, {"rate_limited": 2, "irrelevant": 1}, {})
    methods = [m["method"] for m in plan["methods"]]
    assert "retrieve_existing_source" in methods
    assert "switch_provider_or_wait" in methods
    assert "rephrase_query" in methods
    assert "defer_identity_confirmation" in methods
    assert plan["calibration"] == "uncalibrated"


def test_relation_hypotheses_need_shared_attributes():
    from christus_hybrid_local.autonomous import relation_hypotheses
    concepts = [
        {"name": "苹果", "concept_id": "a", "relations": [],
         "attributes": ["苹果是一种可食用的水果，通常呈圆形，外皮为红色或绿色"]},
        {"name": "梨", "concept_id": "b", "relations": [],
         "attributes": ["梨是一种可食用的水果，通常呈圆形，外皮为绿色或黄色"]},
        {"name": "语法", "concept_id": "c", "relations": [],
         "attributes": ["语法是词组成句子的规则系统"]},
    ]
    pairs = relation_hypotheses(concepts, limit=3)
    assert pairs and {pairs[0]["first"]["name"], pairs[0]["second"]["name"]} == {
        "苹果", "梨"}
    assert pairs[0]["similarity"] >= 0.18


def test_dispatch_with_outcome_recovers_completed(tmp_path):
    import json

    log = tmp_path / "d.jsonl"
    log.write_text(
        json.dumps({"phase": "dispatch", "decision_id": "d2",
                    "goal_id": "general:桌"}) + "\n"
        + json.dumps({"phase": "outcome", "decision_id": "d2",
                      "status": "completed", "action": {"reply": "done"}}) + "\n",
        encoding="utf-8")
    restored = ensure_intent_fields([
        {"intent_id": "i2", "topic": "桌", "question": "q",
         "status": "dispatched", "dispatch_id": "d2"}], log)
    assert restored[0]["status"] == "completed"
    assert restored[0]["result_status"] == "completed"


def test_plan_executor_reuses_existing_tools(tmp_path):
    from christus_hybrid_local.knowledge_sources import ingest_directory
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

    memory = LongTermMemory(tmp_path / "m.db")
    knowledge = tmp_path / "knowledge"
    knowledge.mkdir()
    (knowledge / "table.md").write_text(
        "# 桌\n\n## 定义\n桌子是一种家具，用于放置物品、书写或进餐。\n", encoding="utf-8")
    ingest_directory(memory, knowledge)
    session = HybridSession(_Runtime(), _Lang(), memory, type("L", (), {
        "record": lambda self, event: None})())
    session.unified = UnifiedSubjectState(subject_id="t", step=1)
    intent = {
        "alias": "桌子", "question": "桌子是什么？",
        "research_plan": {"methods": [
            {"method": "retrieve_existing_source", "reason": "document"},
            {"method": "defer_identity_confirmation", "reason": "camera"},
            {"method": "compare_evidence", "reason": "keep separate"}]},
    }
    result = session.run_research_plan(intent)
    assert result["status"] == "plan_resolved"
    assert result["resolution"] == "resolved_document_level"
    assert result["scope"] == "definition"
    assert result["identity_blocked"] is True
    assert result["states"]["evidence_found"] is True
    assert result["states"]["evidence_supported"] is True
    assert result["states"]["inference_proposed"]
    assert result["states"]["provisionally_accepted"] is True
    assert result["states"]["confirmed"] is False
    assert result["states"]["outcome_verified"] is False
    assert result["inference"]["added_attributes"] >= 1
    statuses = {s["method"]: s["status"] for s in result["steps"]}
    assert statuses["retrieve_existing_source"] == "completed"
    assert statuses["defer_identity_confirmation"] == "blocked"
    assert all(s["plan_id"] and s["step_id"] and s["function"] for s in result["steps"])
    assert all(s["finished_at"] >= s["started_at"] for s in result["steps"])
    concept = memory.concept("桌子")
    assert concept is not None and concept["status"] == "document_reported"
    assert concept["understanding"] == 0.0, "reading is not understanding"
    assert concept["mastery"] == 0.15, "a source claim does not award mastery"


def test_plan_resume_does_not_rerun_completed_step(tmp_path):
    from christus_hybrid_local.knowledge_sources import ingest_directory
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

    memory = LongTermMemory(tmp_path / "m.db")
    knowledge = tmp_path / "k"
    knowledge.mkdir()
    (knowledge / "table.md").write_text(
        "# 桌\n\n## 定义\n桌子是一种家具，用于放置物品、书写或进餐。\n", encoding="utf-8")
    ingest_directory(memory, knowledge)
    session = HybridSession(_Runtime(), _Lang(), memory, type("L", (), {
        "record": lambda self, event: None})())
    session.unified = UnifiedSubjectState(subject_id="t", step=1)
    plan = {"plan_id": "plan_resume", "version": 1, "kind": "general",
            "topic": "桌子", "question": "桌子是什么？",
            "methods": [{"method": "retrieve_existing_source", "reason": "d"},
                        {"method": "compare_evidence", "reason": "c"}]}
    first = session.run_research_plan({"plan": plan, "topic": "桌子",
                                       "question": "桌子是什么？"})
    assert first["inference"]["inference_id"]

    def _boom(*args, **kwargs):
        raise AssertionError("completed retrieval must not run again")

    memory.document_context = _boom
    second = session.run_research_plan({
        "plan": plan, "topic": "桌子", "question": "桌子是什么？",
        "previous_steps": first["steps"]})
    retrieval = next(s for s in second["steps"]
                     if s["method"] == "retrieve_existing_source")
    assert retrieval["status"] == "skipped"
    assert retrieval["reused"] is True
    assert second["inference"]["inference_id"] == first["inference"]["inference_id"]


def test_failure_rewrites_plan_only_once(tmp_path):
    from christus_hybrid_local.memory import LongTermMemory
    from christus_hybrid_local.session import HybridSession

    class _Lang:
        name = "fake"

    class _Runtime:
        def __init__(self):
            self.language = _Lang()

        def public_state(self):
            return {"subject_id": "t", "step": 0, "affect": {}}

    session = HybridSession(_Runtime(), _Lang(), LongTermMemory(tmp_path / "m.db"),
                            type("L", (), {"record": lambda self, event: None})())
    plan = {"plan_id": "p1", "version": 1, "methods": [
        {"method": "retrieve_existing_source", "reason": "d"}]}
    first = session.adapt_research_plan(
        plan, method="retrieve_existing_source", status="failed",
        reason="no_matching_passage")
    assert first["changed"] is True
    assert plan["version"] == 2
    assert plan["methods"][0]["method"] == "seek_fuller_source_or_narrow"
    second = session.adapt_research_plan(
        plan, method="retrieve_existing_source", status="failed",
        reason="no_matching_passage")
    assert second["changed"] is False
    assert plan["version"] == 2, "the same failure must not rewrite forever"
    assert len(plan["applied_failures"]) == 1


def test_plan_builder_preserves_kind_specific_methods():
    from christus_hybrid_local.autonomous import (LearningGoal,
                                                  research_plan_for)

    def methods(kind: str, topic: str = "语法"):
        goal = LearningGoal(f"{kind}:{topic}", kind, topic, "问题", 0.8, 0.7, 0.2, True, "r")
        return [m["method"] for m in research_plan_for(goal)["methods"]]

    assert "relate_concepts" in methods("relations")
    assert "study_document" in methods("document") and "extract_claims" in methods("document")
    assert "deepen_with_model" in methods("deepen")
    assert "research_visual_context" in methods("research_visual")
    assert "review_inference" in methods("inference_review")


def test_engine_failure_text_is_never_knowledge():
    from christus_hybrid_local.session import is_model_failure

    assert is_model_failure("本地认知引擎这次没有给出可用结果（EngineError）。")
    assert is_model_failure("根据现有记录，我无法确认这一点。")
    assert not is_model_failure("桌子是一种家具，用于放置物品。")


def test_general_learn_engine_failure_writes_no_concept(tmp_path):
    from christus_hybrid_local.memory import LongTermMemory
    from christus_hybrid_local.session import HybridSession
    from christus_hybrid_local.unified_state import UnifiedSubjectState

    class _Engine:
        def complete_meta(self, *args, **kwargs):
            return {"content": "本地认知引擎这次没有给出可用结果（EngineError）。",
                    "finish_reason": "stop", "usage": {}, "context": 4096,
                    "generation_budget": 480}

    class _Lang:
        name = "local-cognitive-engine"

        def __init__(self):
            self.engine = _Engine()

    class _Runtime:
        def __init__(self):
            self.language = _Lang()

        def public_state(self):
            return {"subject_id": "t", "step": 0, "affect": {}}

    memory = LongTermMemory(tmp_path / "m.db")
    session = HybridSession(_Runtime(), _Runtime().language, memory,
                            type("L", (), {"record": lambda self, event: None})())
    session.unified = UnifiedSubjectState(subject_id="t", step=1)
    result = session.general_learn("桌面", "桌面是什么？")
    assert result["status"] == "model_unavailable"
    assert memory.concept("桌面") is None
    assert session.unified.self_state["last_engine_failure"]["where"] in (
        "general_learn_reply", "general_learn")


def test_general_learn_truncated_output_writes_no_concept(tmp_path):
    from christus_hybrid_local.memory import LongTermMemory
    from christus_hybrid_local.session import HybridSession
    from christus_hybrid_local.unified_state import UnifiedSubjectState

    class _Engine:
        def complete_meta(self, *args, **kwargs):
            return {"content": "桌面是一种家具，上面可以放", "finish_reason": "length",
                    "usage": {}, "context": 4096, "generation_budget": 480}

    class _Lang:
        name = "local-cognitive-engine"

        def __init__(self):
            self.engine = _Engine()

    class _Runtime:
        def __init__(self):
            self.language = _Lang()

        def public_state(self):
            return {"subject_id": "t", "step": 0, "affect": {}}

    memory = LongTermMemory(tmp_path / "m.db")
    session = HybridSession(_Runtime(), _Runtime().language, memory,
                            type("L", (), {"record": lambda self, event: None})())
    session.unified = UnifiedSubjectState(subject_id="t", step=1)
    result = session.general_learn("桌面", "桌面是什么？")
    assert result["status"] == "truncated_response"
    assert memory.concept("桌面") is None


def test_model_relation_hypothesis_is_capped_at_theory_only(tmp_path):
    from christus_hybrid_local.memory import LongTermMemory

    memory = LongTermMemory(tmp_path / "m.db")
    memory.upsert_concept("甲", "甲是一种结构。", status="document_reported",
                          provenance="external_document")
    memory.upsert_concept("乙", "乙是一种结构。", status="document_reported",
                          provenance="external_document")
    inference_id = memory.record_inference(
        originating_task="relation_hypothesis:甲|乙",
        source_concepts=["甲", "乙"], source_attributes=[],
        target_question="甲与乙是什么关系？",
        content=("假设：甲与乙可能存在包含关系。依据是两者都描述了结构，"
                 "但这不是直接观察，也没有独立来源说明该关系成立；"
                 "需要新的证据才能确认或否定这一假设，当前只能作为理论候选。"),
        reasoning_basis="model hypothesis", applicability="hypothesis only",
        alternatives="", provenance="model_inferred", uncertainty=0.7,
        evidence="concepts:甲,乙;mem_test", status="model_inferred")
    first = memory.evaluate_inference(inference_id)
    assert first["acceptance"] == "partially_supported"
    assert memory.cap_model_hypothesis_inferences() == 1
    capped = memory.inferences(1)[0]
    assert capped["acceptance"] == "theory_only"
    assert capped["status"] == "model_inferred"
    assert "假设" in capped["content"]


def test_engine_failure_summary_is_quarantined(tmp_path):
    from christus_hybrid_local.memory import LongTermMemory

    memory = LongTermMemory(tmp_path / "m.db")
    memory.upsert_concept("坏概念", "本地认知引擎这次没有给出可用结果（EngineError）。",
                          status="model_inferred", provenance="external_document")
    assert memory.quarantine_engine_failure_concepts() == 1
    concept = memory.concept("坏概念")
    assert concept["status"] == "disputed"
    assert concept["metadata"].get("quarantined") is True


def test_intents_survive_save_and_load(tmp_path):

    state = UnifiedSubjectState(subject_id="test", step=1)
    state.self_state["pending_learning_questions"] = ensure_intent_fields([
        {"topic": "桌·類型", "question": "如何确认候选关联？", "created_at": 1.0}])
    path = tmp_path / "state.json"
    state.save(path)
    loaded = UnifiedSubjectState.load(path)
    pending = loaded.self_state["pending_learning_questions"]
    assert pending and pending[0]["status"] == "pending"
    assert pending[0]["intent_id"].startswith("intent_")
