"""E04a: affect-conditioned memory retrieval (no LLM).

20 equal-importance memories alternate curiosity/fatigue tags. The same query is
retrieved under high-curiosity and high-fatigue affect. Only the retrieval order
changes; no fact is altered.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from christus_hybrid_local.memory import LongTermMemory

OUT = Path(r"USER_HOME\workspace\christus-hybrid-experiments\exp5")
QUERY = "观察 记录"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "memory.db"
    if path.exists():
        path.unlink()
    memory = LongTermMemory(path)
    try:
        for i in range(20):
            tag = "curiosity" if i % 2 == 0 else "fatigue"
            memory.add(f"观察 记录 编号{i:02d}", kind="episodic", source="observation",
                       affect_tag=tag, affect_value=0.8)
        high_curiosity = memory.retrieve(QUERY, k=5, affect={"curiosity": 0.9, "fatigue": 0.1})
        high_fatigue = memory.retrieve(QUERY, k=5, affect={"curiosity": 0.1, "fatigue": 0.9})
        neutral = memory.retrieve(QUERY, k=5, affect={"curiosity": 0.5, "fatigue": 0.5})
    finally:
        memory.close()
    result = {
        "experiment": "exp5_affect_retrieval",
        "query": QUERY,
        "high_curiosity": [(m["text"], m["affect_tag"], m["score"]) for m in high_curiosity],
        "high_fatigue": [(m["text"], m["affect_tag"], m["score"]) for m in high_fatigue],
        "neutral": [(m["text"], m["affect_tag"], m["score"]) for m in neutral],
        "curiosity_share": {
            "high_curiosity": sum(1 for m in high_curiosity if m["affect_tag"] == "curiosity") / 5,
            "high_fatigue": sum(1 for m in high_fatigue if m["affect_tag"] == "curiosity") / 5,
            "neutral": sum(1 for m in neutral if m["affect_tag"] == "curiosity") / 5,
        },
    }
    (OUT / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                      encoding="utf-8")
    print(json.dumps(result["curiosity_share"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
