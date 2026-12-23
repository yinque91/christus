from christus_hybrid_local.executive import (
    ExecutiveController, ResourceBudget, TurnFeatures,
)
from christus_hybrid_local.local_grounded_language import LocalGroundedLanguage
from christus_hybrid_local.memory import LongTermMemory


def _features(**kw):
    base = dict(text="你好", is_question=False, is_new_task=False, novelty=0.2,
                complexity=0.2, memory_hits=0, memory_confidence=0.0,
                pending_question_id=None, requires_factual_answer=False,
                safety_request=False, prior_uncertainty=0.2)
    base.update(kw)
    return TurnFeatures(**base)


def test_high_confidence_memory_goes_local():
    d = ExecutiveController().decide(
        _features(memory_hits=1, memory_confidence=0.9),
        {}, ResourceBudget())
    assert d.decision == "LOCAL_ONLY"
    assert d.language_mode == "local"


def test_uncertain_factual_question_with_memory_retrieves_first():
    d = ExecutiveController().decide(
        _features(is_question=True, requires_factual_answer=True,
                  prior_uncertainty=0.8, memory_hits=2, memory_confidence=0.3),
        {}, ResourceBudget())
    assert d.decision == "RETRIEVE_FIRST"
    assert d.retrieve_first is True


def test_fatigue_waits():
    d = ExecutiveController().decide(
        _features(), {}, ResourceBudget(fatigue=0.95))
    assert d.decision in {"WAIT", "LOCAL_ONLY"}
    assert d.language_mode == "local"


def test_pending_short_reply_asks_confirmation():
    d = ExecutiveController().decide(
        _features(pending_question_id="pq_1", is_new_task=False),
        {}, ResourceBudget())
    assert d.decision == "ASK"


def test_pending_topic_switch_is_not_blocked():
    d = ExecutiveController().decide(
        _features(pending_question_id="pq_1", is_new_task=True,
                  is_question=True, requires_factual_answer=True,
                  prior_uncertainty=0.8, novelty=0.8),
        {}, ResourceBudget())
    assert d.decision != "ASK"


def test_safety_request_does_not_block_explanation():
    d = ExecutiveController().decide(
        _features(safety_request=True, is_question=True,
                  requires_factual_answer=True, prior_uncertainty=0.7,
                  novelty=0.8),
        {}, ResourceBudget())
    # Safety is ActionArbitrator's job; the controller may still call the LLM.
    assert d.decision in {"CALL_LLM", "RETRIEVE_FIRST", "LOCAL_ONLY"}


def test_local_grounded_language_conflict_and_unknown(tmp_path):
    memory = LongTermMemory(tmp_path / "m.db")
    memory.add("口令是 BLUE-7。", kind="semantic", source="user",
               status="user_reported", subject_key="口令")
    memory.add("口令是 RED-2。", kind="semantic", source="user",
               status="user_reported", subject_key="口令")
    language = LocalGroundedLanguage(memory)
    reply, _ = language.respond("口令是什么？", history=[], state={})
    assert "冲突" in reply
    reply2, _ = language.respond("未记录的项目ZZ是什么？", history=[], state={})
    assert "无法确认" in reply2
    memory.close()


def test_evidence_coverage_routes_local():
    d = ExecutiveController().decide(
        _features(evidence_coverage=0.9, task_complexity=0.2,
                  knowledge_gap=0.0, requires_factual_answer=True),
        {}, ResourceBudget())
    assert d.decision == "LOCAL_ONLY"


def test_knowledge_gap_asks():
    d = ExecutiveController().decide(
        _features(evidence_coverage=0.0, knowledge_gap=0.9,
                  is_question=True, requires_factual_answer=True),
        {}, ResourceBudget())
    assert d.decision == "ASK"
