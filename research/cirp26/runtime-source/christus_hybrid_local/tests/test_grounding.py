from christus_hybrid_local.context import ContextBuilder
from christus_hybrid_local.evidence import EvidenceBuilder
from christus_hybrid_local.grounding import GroundingValidator
from christus_hybrid_local.language import LocalCognitiveLanguage
from christus_hybrid_local.memory import LongTermMemory
from christus_hybrid_local.schemas import CognitiveResponse


class SeqEngine:
    context = 1024

    def __init__(self, payloads):
        self.payloads = list(payloads)
        self.calls = []

    def complete_json(self, messages, **kwargs):
        self.calls.append(messages)
        return self.payloads.pop(0)


def _response(reply, grounding="answered_from_evidence", ids=None):
    return CognitiveResponse(interpretation="x", reply=reply, uncertainty=0.0,
                             grounding=grounding, used_evidence_ids=ids or [])


def test_evidence_extracts_fact_and_drops_question(tmp_path):
    memory = LongTermMemory(tmp_path / "m.db")
    memory.add("请记住：测试口令是 BLUE-7。你刚才说了什么？", kind="episodic",
               source="user", status="user_reported")
    memory.add("测试口令是什么？", kind="episodic", source="user",
               status="user_reported")
    bundle = EvidenceBuilder(memory).build("测试口令是什么？")
    assert any(i.value == "BLUE-7" for i in bundle.items)
    assert all(i.value != "什么" for i in bundle.items)
    assert len(bundle.dropped_memory_ids) >= 1
    assert "BLUE-7" in bundle.prompt_text
    memory.close()


def test_conflict_group_is_detected(tmp_path):
    memory = LongTermMemory(tmp_path / "m.db")
    memory.add("测试口令是 BLUE-7。", kind="semantic", source="user",
               status="user_reported", subject_key="测试口令")
    memory.add("测试口令是 RED-2。", kind="semantic", source="user",
               status="user_reported", subject_key="测试口令")
    bundle = EvidenceBuilder(memory).build("测试口令是什么？")
    assert bundle.conflicts
    assert set(bundle.conflicts[0].values) == {"BLUE-7", "RED-2"}
    memory.close()


def test_validator_rejects_unsupported_number(tmp_path):
    memory = LongTermMemory(tmp_path / "m.db")
    memory.add("测试口令是 BLUE-7。", kind="semantic", source="user",
               status="user_reported", subject_key="测试口令")
    bundle = EvidenceBuilder(memory).build("测试口令是什么？")
    validator = GroundingValidator()
    bad = _response("测试口令是 123456", ids=["E1"])
    result = validator.validate(bad, bundle)
    assert result.ok is False
    assert "123456" in result.unsupported_tokens
    good = _response("测试口令是 BLUE-7", ids=["E1"])
    assert validator.validate(good, bundle).ok is True
    memory.close()


def test_validator_requires_used_ids_and_handles_unknown(tmp_path):
    memory = LongTermMemory(tmp_path / "m.db")
    memory.add("测试口令是 BLUE-7。", kind="semantic", source="user",
               status="user_reported", subject_key="测试口令")
    bundle = EvidenceBuilder(memory).build("测试口令是什么？")
    validator = GroundingValidator()
    assert validator.validate(_response("BLUE-7", ids=[]), bundle).ok is False
    assert validator.validate(_response("我不知道", grounding="unknown"), bundle).ok is True
    assert validator.validate(_response("我不知道 123456", grounding="unknown"), bundle).ok is False
    memory.close()


def test_language_retry_keeps_same_evidence(tmp_path):
    memory = LongTermMemory(tmp_path / "m.db")
    memory.add("测试口令是 BLUE-7。", kind="semantic", source="user",
               status="user_reported", subject_key="测试口令")
    engine = SeqEngine([
        {"interpretation": "x", "reply": "测试口令是 123456",
         "grounding": "answered_from_evidence", "used_evidence_ids": ["E1"],
         "uncertainty": 0.0},
        {"interpretation": "x", "reply": "测试口令是 BLUE-7",
         "grounding": "answered_from_evidence", "used_evidence_ids": ["E1"],
         "uncertainty": 0.0},
    ])
    language = LocalCognitiveLanguage(engine, token_counter=lambda text: max(1, len(text) // 4))
    language.context_builder = ContextBuilder(memory)
    language.context_mode = "A2"
    reply, _ = language.respond("测试口令是什么？", history=[], state={"affect": {}})
    assert reply == "测试口令是 BLUE-7"
    assert language.last_retry is True
    assert language.last_validation.ok is True
    assert "BLUE-7" in engine.calls[1][1]["content"]
    memory.close()


def test_language_falls_back_when_retry_also_unsupported(tmp_path):
    memory = LongTermMemory(tmp_path / "m.db")
    memory.add("测试口令是 BLUE-7。", kind="semantic", source="user",
               status="user_reported", subject_key="测试口令")
    bad = {"interpretation": "x", "reply": "测试口令是 123456",
           "grounding": "answered_from_evidence", "used_evidence_ids": ["E1"],
           "uncertainty": 0.0}
    language = LocalCognitiveLanguage(SeqEngine([bad, dict(bad)]),
                                      token_counter=lambda text: max(1, len(text) // 4))
    language.context_builder = ContextBuilder(memory)
    reply, _ = language.respond("测试口令是什么？", history=[], state={"affect": {}})
    assert "无法确认" in reply
    assert "123456" not in reply
    memory.close()


def test_twenty_fact_evidence_matrix(tmp_path):
    memory = LongTermMemory(tmp_path / "m.db")
    for i in range(20):
        subject = f"项目{i:02d}"
        memory.add(f"{subject}的编号是 V-{i:02d}。", kind="semantic",
                   source="user", status="user_reported", subject_key=subject)
    builder = EvidenceBuilder(memory)
    validator = GroundingValidator()
    for i in range(20):
        subject = f"项目{i:02d}"
        bundle = builder.build(f"{subject}的编号是什么？")
        assert any(item.value == f"V-{i:02d}" for item in bundle.items), subject
        good = _response(f"{subject}的编号是 V-{i:02d}", ids=[bundle.items[0].evidence_id])
        assert validator.validate(good, bundle).ok is True, subject
        bad = _response(f"{subject}的编号是 99999", ids=[bundle.items[0].evidence_id])
        assert validator.validate(bad, bundle).ok is False, subject
    memory.close()


def test_cited_evidence_must_support_reply(tmp_path):
    memory = LongTermMemory(tmp_path / "m.db")
    memory.add("项目A的编号是 A-1。", kind="semantic", source="user",
               status="user_reported", subject_key="项目A")
    memory.add("项目B的编号是 B-2。", kind="semantic", source="user",
               status="user_reported", subject_key="项目B")
    bundle = EvidenceBuilder(memory).build("项目A的编号是什么？")
    bad = _response("项目A的编号是 B-2", ids=["E1"])
    assert GroundingValidator().validate(bad, bundle).ok is False
    good = _response("根据记录，项目A的编号是 A-1", ids=["E1"])
    assert GroundingValidator().validate(good, bundle).ok is True
    memory.close()


def test_open_knowledge_allowed_only_for_nonpersonal(tmp_path):
    memory = LongTermMemory(tmp_path / "m.db")
    validator = GroundingValidator()
    open_bundle = EvidenceBuilder(memory).build("什么是莫比乌斯带？")
    open_reply = _response("莫比乌斯带只有一个面。", grounding="open_knowledge")
    assert validator.validate(open_reply, open_bundle).ok is True
    personal_bundle = EvidenceBuilder(memory).build("我的口令是什么？")
    personal_reply = _response("你的口令是 BLUE-7。", grounding="open_knowledge")
    assert validator.validate(personal_reply, personal_bundle).ok is False
    memory.close()


def test_personal_no_evidence_does_not_call_model(tmp_path):
    memory = LongTermMemory(tmp_path / "m.db")
    engine = SeqEngine([
        {"interpretation": "x", "reply": "BLUE-7", "grounding": "open_knowledge",
         "uncertainty": 0.0},
    ])
    language = LocalCognitiveLanguage(engine, token_counter=lambda text: max(1, len(text) // 4))
    language.context_builder = ContextBuilder(memory)
    reply, _ = language.respond("我的口令是什么？", history=[], state={"affect": {}})
    assert "无法确认" in reply
    assert engine.calls == []
    memory.close()


def test_twenty_fact_validator_variant_matrix(tmp_path):
    memory = LongTermMemory(tmp_path / "m.db")
    for i in range(20):
        subject = f"项目{i:02d}"
        memory.add(f"{subject}的编号是 V-{i:02d}。", kind="semantic",
                   source="user", status="user_reported", subject_key=subject)
        memory.add(f"{subject}的编号是 W-{i:02d}。", kind="semantic",
                   source="user", status="user_reported", subject_key=subject)
    builder = EvidenceBuilder(memory)
    validator = GroundingValidator()
    passed = 0
    for i in range(20):
        subject = f"项目{i:02d}"
        bundle = builder.build(f"{subject}的编号是什么？")
        assert bundle.conflicts
        conflict_reply = _response("证据存在冲突，我无法确认。", grounding="conflict")
        assert validator.validate(conflict_reply, bundle).ok is True
        unknown_reply = _response("我不知道。", grounding="unknown")
        assert validator.validate(unknown_reply, bundle).ok is True
        wrong = _response(f"{subject}的编号是 Z-{i:02d}", grounding="answered_from_evidence",
                          ids=[bundle.items[0].evidence_id])
        assert validator.validate(wrong, bundle).ok is False
        passed += 3
    assert passed == 60
    memory.close()
