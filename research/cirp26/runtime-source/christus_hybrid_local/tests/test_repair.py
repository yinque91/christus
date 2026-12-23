from types import SimpleNamespace

import pytest

from christus_hybrid_local.active import ActiveLearning, _normalize
from christus_hybrid_local.memory import LongTermMemory


def _response(question="Veyra-9 是什么？", uncertainty=0.9):
    return SimpleNamespace(uncertainty=uncertainty, questions=[question])


def _setup(tmp_path):
    memory = LongTermMemory(tmp_path / "memory.db")
    active = ActiveLearning(memory, path=tmp_path / "active.db")
    return memory, active


def test_A_normal_answer_is_user_reported(tmp_path):
    memory, active = _setup(tmp_path)
    pending = active.observe(_response(), "不知道 Veyra-9")
    active.submit_answer(pending.pending_id, "Veyra-9 是蓝色校准片。")
    assert memory.count() == 0  # not written before confirmation
    active.confirm_answer(pending.pending_id)
    hits = memory.retrieve("Veyra-9", k=2)
    assert hits and hits[0]["status"] == "user_reported"
    assert hits[0]["status"] != "confirmed_user"
    experience = memory.experiences()[0]
    assert experience["pending_id"] == pending.pending_id
    assert experience["knowledge_status"] == "user_reported"
    active.close()
    memory.close()


def test_B_topic_change_is_not_written(tmp_path):
    memory, active = _setup(tmp_path)
    pending = active.observe(_response(), "不知道 Veyra-9")
    active.submit_answer(pending.pending_id, "今天天气不错。")
    assert active.get(pending.pending_id).state == "awaiting_confirmation"
    assert memory.count() == 0
    active.reject_candidate(pending.pending_id)
    assert active.get(pending.pending_id).state == "open"
    assert memory.count() == 0
    active.close()
    memory.close()


def test_C_unanswered_question_stays_open(tmp_path):
    memory, active = _setup(tmp_path)
    pending = active.observe(_response(), "不知道 Veyra-9")
    assert pending.state == "open"
    assert active.pending_count() == 1
    assert memory.count() == 0
    active.close()
    memory.close()


def test_D_conflict_is_disputed_and_old_kept(tmp_path):
    memory, active = _setup(tmp_path)
    question = "Veyra-9 是什么？"
    old_id = memory.add("Veyra-9 是红色校准片。", kind="semantic", source="user",
                        status="user_reported", subject_key=_normalize(question))
    pending = active.observe(_response(question), "不知道 Veyra-9")
    active.answer(pending.pending_id, "Veyra-9 是蓝色校准片。")
    old = memory.get(old_id)
    assert old["text"] == "Veyra-9 是红色校准片。"
    assert old["status"] == "disputed"
    records = memory.by_subject_key(_normalize(question))
    assert len(records) == 2
    assert any(r["status"] == "disputed" and r["conflicts_with"] == old_id for r in records)
    active.close()
    memory.close()


def test_E_correction_keeps_revision(tmp_path):
    memory, active = _setup(tmp_path)
    memory_id = memory.add("Veyra-9 是红色校准片。", kind="semantic", source="user")
    memory.correct(memory_id, "Veyra-9 是蓝色校准片。")
    record = memory.get(memory_id)
    assert record["text"] == "Veyra-9 是蓝色校准片。"
    assert record["status"] == "corrected"
    assert len(record["revisions"]) == 1
    assert record["revisions"][0]["old_text"] == "Veyra-9 是红色校准片。"
    memory.close()
    active.close()


def test_F_duplicate_answer_is_rejected(tmp_path):
    memory, active = _setup(tmp_path)
    pending = active.observe(_response(), "不知道 Veyra-9")
    active.answer(pending.pending_id, "Veyra-9 是蓝色校准片。")
    with pytest.raises(ValueError):
        active.answer(pending.pending_id, "Veyra-9 是蓝色校准片。")
    assert memory.count() == 1
    active.close()
    memory.close()


def test_G_pending_question_survives_restart(tmp_path):
    memory, active = _setup(tmp_path)
    pending = active.observe(_response(), "不知道 Veyra-9")
    active.close()
    active2 = ActiveLearning(memory, path=tmp_path / "active.db")
    restored = active2.get(pending.pending_id)
    assert restored is not None and restored.state == "open"
    active2.submit_answer(pending.pending_id, "Veyra-9 是蓝色校准片。")
    active2.confirm_answer(pending.pending_id)
    assert memory.retrieve("Veyra-9", k=1)[0]["status"] == "user_reported"
    active2.close()
    memory.close()


def test_unrelated_message_never_auto_writes(tmp_path):
    memory, active = _setup(tmp_path)
    pending = active.observe(_response(), "不知道 Veyra-9")
    # No answer_to: session must not call active.answer at all.
    assert active.latest_pending().pending_id == pending.pending_id
    assert memory.count() == 0
    active.close()
    memory.close()


def test_cancelled_question_rejects_answer(tmp_path):
    memory, active = _setup(tmp_path)
    pending = active.observe(_response(), "不知道 Veyra-9")
    active.cancel(pending.pending_id, "user changed topic")
    with pytest.raises(ValueError):
        active.answer(pending.pending_id, "Veyra-9 是蓝色校准片。")
    assert memory.count() == 0
    active.close()
    memory.close()
