"""Mastery must be earned by use, never by reading or by a model ratio."""
from __future__ import annotations

import pytest

from christus_hybrid_local.memory import LongTermMemory


def test_reading_cannot_award_mastery(tmp_path):
    memory = LongTermMemory(tmp_path / "m.db")
    memory.upsert_concept("熵", "熵是无序程度的度量", status="document_reported",
                          provenance="external_document")
    before = memory.concept("熵")["mastery"]
    memory.add_exposure("熵", 3.0)
    with pytest.raises(ValueError):
        memory.award_mastery("熵", 0.1, "read_document")
    with pytest.raises(ValueError):
        memory.award_mastery("熵", 0.1, "")
    after = memory.concept("熵")
    assert after["mastery"] == before
    assert after["exposure"] == 3.0


def test_use_awards_mastery_with_basis(tmp_path):
    memory = LongTermMemory(tmp_path / "m.db")
    memory.upsert_concept("熵", "熵是无序程度的度量", status="document_reported",
                          provenance="external_document")
    before = memory.concept("熵")["mastery"]
    memory.award_mastery("熵", 0.05, "used_in_application")
    after = memory.concept("熵")
    assert after["mastery"] == pytest.approx(before + 0.05)
    assert after["mastery_basis"] == "used_in_application"


def test_understanding_requires_observation_or_independent_check(tmp_path):
    memory = LongTermMemory(tmp_path / "m.db")
    memory.upsert_concept("熵", "熵是无序程度的度量", status="document_reported",
                          provenance="external_document")
    with pytest.raises(ValueError):
        memory.record_application("熵", basis="verified_transfer")
    with pytest.raises(ValueError):
        memory.award_understanding("熵", 0.2, "applied_in_new_context")
    memory.record_application("熵", basis="verified_observation")
    assert memory.concept("熵")["understanding"] > 0.0


def test_understanding_does_not_touch_mastery(tmp_path):
    memory = LongTermMemory(tmp_path / "m.db")
    memory.upsert_concept("熵", "熵是无序程度的度量", status="document_reported",
                          provenance="external_document")
    before = memory.concept("熵")
    memory.set_understanding("熵", 0.9, basis="verified_quote_coverage")
    after = memory.concept("熵")
    assert after["mastery"] == before["mastery"]
    assert after["mastery_basis"] == before["mastery_basis"]
    assert after["understanding"] == 0.9
    assert after["understanding_basis"] == "verified_quote_coverage"
