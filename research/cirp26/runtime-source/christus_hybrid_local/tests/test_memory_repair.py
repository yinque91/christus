from christus_hybrid_local.memory import LongTermMemory


def test_protected_semantic_memory_has_no_negative_affect(tmp_path):
    memory = LongTermMemory(tmp_path / "memory.db")
    memory.add("安全 关键 火灾 疏散 出口", kind="semantic", source="observation",
               importance=1.0, affect_tag="curiosity", affect_value=0.9)
    hits = memory.retrieve("火灾 疏散", k=1,
                           affect={"curiosity": 0.1, "fatigue": 0.9})
    item = hits[0]
    assert item["protected"] is True
    assert item["score_breakdown"]["affect_bonus"] == 0.0
    assert item["score_breakdown"]["base"] == item["score"]
    memory.close()


def test_low_relevance_gets_no_affect_bonus(tmp_path):
    memory = LongTermMemory(tmp_path / "memory.db")
    memory.add("完全无关 的 情景", kind="episodic", source="observation",
               affect_tag="curiosity", affect_value=0.9)
    hits = memory.retrieve("火灾 疏散", k=1,
                           affect={"curiosity": 0.9, "fatigue": 0.1})
    if hits:
        assert hits[0]["score_breakdown"]["affect_bonus"] == 0.0
    memory.close()


def test_affect_bonus_is_bounded_and_additive(tmp_path):
    memory = LongTermMemory(tmp_path / "memory.db")
    memory.add("观察 记录 情景", kind="episodic", source="observation",
               affect_tag="curiosity", affect_value=0.9)
    low = memory.retrieve("观察 记录", k=1,
                          affect={"curiosity": 0.0, "fatigue": 1.0})[0]
    high = memory.retrieve("观察 记录", k=1,
                           affect={"curiosity": 1.0, "fatigue": 0.0})[0]
    assert abs(low["score_breakdown"]["affect_bonus"]) <= 0.06
    assert abs(high["score_breakdown"]["affect_bonus"]) <= 0.06
    assert high["score"] > low["score"]
    memory.close()


def test_conflicting_memory_is_not_a_fact(tmp_path):
    memory = LongTermMemory(tmp_path / "memory.db")
    old = memory.add("Veyra-9 是红色。", kind="semantic", source="user",
                     status="user_reported", subject_key="veyra-9")
    memory.mark_disputed(old)
    facts = memory.facts()
    assert all(f["memory_id"] != old for f in facts)
    memory.close()
