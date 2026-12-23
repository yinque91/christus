import json

import pytest

from christus_hybrid_local.engine import EngineError, parse_json_object
from christus_hybrid_local.schemas import (
    CognitiveRequest, CognitiveResponse, CognitiveValidationError,
)
from christus_hybrid_local.language import LocalCognitiveLanguage
from christus_hybrid_local.proposal import (
    ActionArbitrator, CognitiveProposal, MemoryCandidateValidator,
)
from christus_hybrid_local.state import SubjectState
from christus_hybrid_local.memory import LongTermMemory
from christus_hybrid_local.context import ContextBuilder
from christus_hybrid_local.actions import InternalActionExecutor
from christus_hybrid_local.code_validation import validate_python
from christus_hybrid_local.active import ActiveLearning
from christus_hybrid_local.goals import GoalSelector
from types import SimpleNamespace


class FakeEngine:
    def __init__(self, payload=None, error=None):
        self.payload = payload
        self.error = error
        self.messages = None

    def complete_json(self, messages, **kwargs):
        self.messages = messages
        if self.error:
            raise self.error
        return dict(self.payload)


def _valid_payload():
    return {
        "interpretation": "用户提到一棵看不清种类的树。",
        "reply": "我看到你在说一棵树。现在还不能确定种类；它的叶子是什么形状？",
        "known_facts": ["用户面前有一棵树"],
        "hypotheses": ["可能是阔叶树"],
        "uncertainty": 0.7,
        "questions": ["叶子是什么形状？"],
    }


def test_parse_json_object_handles_fenced_output():
    text = '```json\n{"interpretation": "x", "reply": "y", "uncertainty": 0.2}\n```'
    value = parse_json_object(text)
    assert value["reply"] == "y"


def test_cognitive_response_requires_reply():
    with pytest.raises(CognitiveValidationError):
        CognitiveResponse.from_dict({"interpretation": "x", "reply": ""})


def test_cognitive_response_rejects_bad_uncertainty():
    with pytest.raises(CognitiveValidationError):
        CognitiveResponse.from_dict({"interpretation": "x", "reply": "y", "uncertainty": 2})


def test_cognitive_response_parses_lists_and_dict_questions():
    payload = _valid_payload()
    payload["questions"] = [{"question": "叶子是什么形状？"}, "树干呢？"]
    response = CognitiveResponse.from_dict(payload)
    assert response.questions == ["叶子是什么形状？", "树干呢？"]
    assert response.uncertainty == 0.7


def test_request_context_contains_affect_and_history():
    request = CognitiveRequest(
        observation="你好", task="reply", affect={"curiosity": 0.4},
        history=[{"role": "user", "text": "之前说过的"}],
        state={"step": 7},
    )
    context = request.to_context()
    assert context["affect"]["curiosity"] == 0.4
    assert context["recent_history"][0]["text"] == "之前说过的"
    assert context["subject_state"]["step"] == 7


def test_language_returns_validated_reply_and_sends_state():
    engine = FakeEngine(_valid_payload())
    language = LocalCognitiveLanguage(engine)
    reply, citations = language.respond(
        "我看到一棵树", history=[], state={"affect": {"curiosity": 0.6}, "step": 3},
    )
    assert "叶子" in reply
    assert citations == []
    sent = json.loads(engine.messages[1]["content"])
    assert sent["affect"]["curiosity"] == 0.6
    assert sent["state"]["step"] == 3


def test_language_falls_back_without_faking_on_engine_error():
    language = LocalCognitiveLanguage(FakeEngine(error=EngineError("down")))
    reply, citations = language.respond("hello", history=[], state={})
    assert "不会伪造" in reply
    assert language.last_error == "down"
    assert citations == []


def test_failed_second_turn_cannot_reuse_a_successful_proposal():
    engine = FakeEngine(_valid_payload())
    language = LocalCognitiveLanguage(engine)
    language.respond("第一轮", history=[], state={})
    assert language.last_proposal is not None
    engine.error = EngineError("offline")
    language.respond("第二轮", history=[], state={})
    assert language.last_proposal is None
    assert language.last_response is None


def test_language_falls_back_on_invalid_payload():
    language = LocalCognitiveLanguage(FakeEngine({"interpretation": "x"}))
    reply, _ = language.respond("hello", history=[], state={})
    assert "不会伪造" in reply
    assert language.last_error


def test_action_arbitrator_default_policy():
    arbitrator = ActionArbitrator()
    decisions = arbitrator.evaluate(
        ["observe", "file_write", "delete", "unknown_thing"]
    )
    by_action = {d.action: d for d in decisions}
    assert by_action["observe"].allowed is True
    assert by_action["file_write"].allowed is False
    assert by_action["file_write"].requires_approval is True
    assert by_action["delete"].allowed is False
    assert by_action["unknown_thing"].allowed is False


def test_memory_candidates_never_become_facts():
    validator = MemoryCandidateValidator()
    model_only = validator.validate(["这是一棵橡树"], source="model")
    assert model_only[0].status == "rejected_no_evidence"
    with_evidence = validator.validate(["这是一棵橡树"], source="model",
                                       evidence_ids=["evt_1"])
    assert with_evidence[0].status == "pending_verification"
    user_said = validator.validate(["这是一棵橡树"], source="user")
    assert user_said[0].status == "user_provided"


def test_language_builds_validated_proposal():
    payload = _valid_payload()
    payload.update({
        "candidate_actions": ["observe", "file_write"],
        "memory_candidates": ["用户面前可能是一棵橡树"],
    })
    language = LocalCognitiveLanguage(FakeEngine(payload))
    language.respond("我看到一棵树", history=[], state={})
    proposal = language.last_proposal
    assert proposal is not None
    assert proposal.allowed_actions() == ["observe"]
    assert proposal.memory[0].status == "rejected_no_evidence"


def test_subject_state_from_runtime():
    state = SubjectState.from_runtime({
        "subject_id": "subj_x", "step": 12, "turns": 5, "started_at": 100.0,
        "affect": {"curiosity": 0.4}, "h_norm": 2.0, "action": "ask",
        "reward": 0.0, "memory": {"working_items": 3, "semantic_rules": 2,
                                  "revisions": 0, "consolidations": 1, "summaries": 1},
    }, observation="hello", permissions=["dialogue"])
    context = state.to_context()
    assert context["subject_id"] == "subj_x"
    assert context["affect"]["curiosity"] == 0.4
    assert context["working_memory"]["items"] == 3
    assert context["permissions"] == ["dialogue"]


def test_memory_dedup_retrieve_and_correct(tmp_path):
    memory = LongTermMemory(tmp_path / "memory.db")
    user_id = memory.add("我喜欢青色", kind="episodic", source="user")
    assert memory.add("我喜欢青色", kind="episodic", source="user") == user_id
    model_id = memory.add("这是一棵橡树", kind="semantic", source="model")
    assert memory.get(model_id)["status"] == "hypothesis"
    hits = memory.retrieve("我最喜欢的颜色是什么", k=3)
    assert hits and hits[0]["memory_id"] == user_id
    memory.correct(user_id, "我现在更喜欢蓝色", evidence={"text": "用户改口"})
    stored = memory.get(user_id)
    assert stored["text"] == "我现在更喜欢蓝色"
    assert stored["status"] == "corrected"
    assert len(stored["revisions"]) == 1
    memory.close()


def test_memory_survives_reopen(tmp_path):
    path = tmp_path / "memory.db"
    memory = LongTermMemory(path)
    memory.add("雨后的水洼倒映天空", kind="episodic", source="observation")
    memory.close()
    reopened = LongTermMemory(path)
    hits = reopened.retrieve("水洼 天空", k=2)
    assert hits and "水洼" in hits[0]["text"]
    reopened.close()


def test_context_modes_are_distinct(tmp_path):
    memory = LongTermMemory(tmp_path / "memory.db")
    memory.add("我喜欢青色", kind="episodic", source="user")
    builder = ContextBuilder(memory)
    state = {"step": 9, "action": "ask", "affect": {"curiosity": 0.5}}
    a0 = builder.build("颜色", state, mode="A0")
    a1 = builder.build("颜色", state, mode="A1")
    a2 = builder.build("颜色", state, mode="A2")
    assert a0.memories == [] and a0.state == {}
    assert a1.memories and a1.state == {}
    assert a2.memories and a2.state["step"] == 9
    memory.close()


def test_internal_executor_never_executes_external_actions(tmp_path):
    memory = LongTermMemory(tmp_path / "memory.db")
    memory.add("我喜欢青色", kind="episodic", source="user")
    executor = InternalActionExecutor(memory)
    arbitrator = ActionArbitrator()
    dialogue = arbitrator.evaluate(["dialogue"])[0]
    observe = arbitrator.evaluate(["observe"])[0]
    file_write = arbitrator.evaluate(["file_write"])[0]
    assert executor.execute(dialogue, None, "hi")["executed"] is True
    observe_result = executor.execute(observe, None, "hi")
    assert observe_result["executed"] is False
    assert observe_result["reason"] == "camera_unavailable_in_host"
    denied = executor.execute(file_write, None, "hi")
    assert denied["executed"] is False
    memory.close()


def test_code_validation_rejects_missing_def():
    bad = "is_palindrome(s):\n    return s == s[::-1]"
    good = "def is_palindrome(s):\n    return s == s[::-1]"
    assert validate_python(bad)["ok"] is False
    assert validate_python(good)["ok"] is True


def test_affect_changes_memory_retrieval_order(tmp_path):
    memory = LongTermMemory(tmp_path / "memory.db")
    memory.add("观察 记录 甲", kind="episodic", source="observation",
               affect_tag="curiosity", affect_value=0.9)
    memory.add("观察 记录 乙", kind="episodic", source="observation",
               affect_tag="fatigue", affect_value=0.9)
    curiosity_top = memory.retrieve(
        "观察记录", k=2, affect={"curiosity": 0.9, "fatigue": 0.1})[0]
    fatigue_top = memory.retrieve(
        "观察记录", k=2, affect={"curiosity": 0.1, "fatigue": 0.9})[0]
    assert curiosity_top["affect_tag"] == "curiosity"
    assert fatigue_top["affect_tag"] == "fatigue"
    memory.close()


def test_active_learning_dedup_and_feedback(tmp_path):
    memory = LongTermMemory(tmp_path / "memory.db")
    active = ActiveLearning(memory, path=tmp_path / "active.db")
    response = SimpleNamespace(uncertainty=0.8, questions=["Veyra-9 是什么？"])
    pending = active.observe(response, "你知道 Veyra-9 吗？",
                             affect={"curiosity": 0.7}, event_id="evt_1")
    assert pending is not None
    assert active.observe(response, "你知道 Veyra-9 吗？") is None
    experience_id = active.answer(pending.pending_id, "Veyra-9 是蓝色校准片。")
    assert experience_id.startswith("exp_")
    hits = memory.retrieve("Veyra-9", k=2)
    assert hits and "蓝色校准片" in hits[0]["text"]
    experiences = memory.experiences()
    assert experiences and experiences[0]["memory_id"] == hits[0]["memory_id"]
    assert active.pending_count() == 0
    active.close()
    memory.close()


def test_goal_selector_high_curiosity_does_not_force_ask():
    selector = GoalSelector(camera_available=False)
    decision = selector.select(
        state={"affect": {"curiosity": 0.95, "fatigue": 0.05, "social_motivation": 0.8}},
        candidate_goals=["ASK", "EXPLORE", "RECALL", "RESPOND", "REFLECT"],
        memories=[{"text": "x"}], uncertainty=0.05, text="你好",
    )
    assert decision.selected != "ASK"
    assert decision.contributions


def test_goal_selector_fatigue_selects_rest():
    selector = GoalSelector(camera_available=False)
    decision = selector.select(
        state={"affect": {"curiosity": 0.9, "fatigue": 0.95, "social_motivation": 0.8}},
        candidate_goals=["ASK", "EXPLORE", "REST", "RESPOND"],
        memories=[{"text": "x"}], uncertainty=0.5, text="继续",
    )
    assert decision.selected == "REST"


def test_goal_selector_affect_changes_selection():
    selector = GoalSelector(camera_available=False)
    neutral = selector.select(
        state={"affect": {"curiosity": 0.5, "fatigue": 0.1, "frustration": 0.0,
                          "relief": 0.2, "risk_sensitivity": 0.5,
                          "social_motivation": 0.4, "stress_load": 0.0}},
        candidate_goals=["ASK", "EXPLORE", "RECALL", "RESPOND"],
        memories=[], uncertainty=0.8, text="这是什么？",
    )
    curious = selector.select(
        state={"affect": {"curiosity": 0.95, "fatigue": 0.1, "frustration": 0.0,
                          "relief": 0.2, "risk_sensitivity": 0.5,
                          "social_motivation": 0.4, "stress_load": 0.0}},
        candidate_goals=["ASK", "EXPLORE", "RECALL", "RESPOND"],
        memories=[], uncertainty=0.8, text="这是什么？",
    )
    assert neutral.scores != curious.scores
    assert neutral.selected != curious.selected
