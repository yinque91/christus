"""Source failure memory: per-source backoff escalates and is remembered."""
from __future__ import annotations

import time

from christus_hybrid_local.memory import LongTermMemory


def test_consecutive_failures_and_gap_lifecycle(tmp_path):
    memory = LongTermMemory(tmp_path / "memory.db")
    future = time.time() + 3600
    memory.record_source_experience(source_key="wikipedia-zh", provider="wikipedia-zh",
                                    query="桌子", status="error", http_code=429,
                                    error="HTTP 429", retry_after=future)
    memory.record_source_experience(source_key="wikipedia-zh", provider="wikipedia-zh",
                                    query="桌子", status="error", http_code=429,
                                    error="HTTP 429", retry_after=future)
    assert memory.consecutive_failures("wikipedia-zh") == 2
    state = memory.source_state("wikipedia-zh")
    assert state["available"] is False
    memory.record_source_experience(source_key="wikipedia-zh", provider="wikipedia-zh",
                                    query="桌子", status="ok")
    assert memory.consecutive_failures("wikipedia-zh") == 0

    memory.add_knowledge_gap("桌子", "视觉缺概念", source="visual_unknown")
    memory.set_gap_status("桌子", "source_unavailable", last_error="429",
                          retry_after=9999999999.0)
    gap = memory.gap_for("桌子")
    assert gap["status"] == "source_unavailable"
    memory.resolve_gap("桌子", evidence="link")
    assert memory.gap_for("桌子") is None
