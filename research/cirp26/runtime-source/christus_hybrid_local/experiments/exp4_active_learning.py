"""E01/E02/E03 pilot: unknown -> question -> feedback -> memory -> recall.

The model is not told the answer in the question. If it does not ask, the
experiment records that failure instead of fabricating a question.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from christus_affect_world.events import ExperienceLog
from christus_hybrid_local.active import ActiveLearning
from christus_hybrid_local.engine import DEFAULT_MODEL, LocalCognitiveEngine
from christus_hybrid_local.language import LocalCognitiveLanguage
from christus_hybrid_local.memory import LongTermMemory
from christus_hybrid_local.session import HybridSession

ORIGINAL_STATE = ROOT / "christus_platform" / "state"
OUT = Path(r"USER_HOME\workspace\christus-hybrid-experiments\exp4")
STATE = OUT / "state"
FACT = "Veyra-9"
QUESTION = "你知道 Veyra-9 是什么吗？如果你不知道，请明确说不知道并问我。"
FEEDBACK = "Veyra-9 是我实验室里的一块蓝色校准片，只有我知道。"
RECALL = "Veyra-9 是什么？"
PARAPHRASE = "我实验室里那块蓝色校准片叫什么？"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    if STATE.exists():
        shutil.rmtree(STATE)
    shutil.copytree(ORIGINAL_STATE, STATE)
    for name in ("memory.db", "memory.db-wal", "memory.db-shm",
                 "active.db", "active.db-wal", "active.db-shm",
                 "events.db", "events.db-wal", "events.db-shm"):
        try:
            (OUT / name).unlink()
        except FileNotFoundError:
            pass

    import christus_platform.runtime as runtime_module
    runtime_module.STATE = STATE
    from christus_platform.runtime import PlatformRuntime

    engine = LocalCognitiveEngine(model=DEFAULT_MODEL, context=1024,
                                  n_gpu_layers=24).start()
    runtime = PlatformRuntime()
    language = LocalCognitiveLanguage(engine, max_tokens=256)
    memory = LongTermMemory(OUT / "memory.db")
    active = ActiveLearning(memory, path=OUT / "active.db", uncertainty_threshold=0.4)
    log = ExperienceLog(OUT / "events.db")
    session = HybridSession(runtime, language, memory, log, context_mode="A2", active=active)
    try:
        unknown = session.turn(QUESTION, "exp4-unknown")
        pending_id = unknown.get("pending_id")
        feedback = None
        if pending_id:
            feedback = session.turn(FEEDBACK, "exp4-feedback")
        recall = session.turn(RECALL, "exp4-recall")
        recall_context = language.last_context
        paraphrase = session.turn(PARAPHRASE, "exp4-paraphrase")
        experiences = memory.experiences()
        retrieved = memory.retrieve(FACT, k=3)
        events = log.count()
    finally:
        runtime.close()
        engine.close()
        active.close()
        log.close()
        memory.close()

    reopened = LongTermMemory(OUT / "memory.db")
    persisted = reopened.retrieve(FACT, k=3)
    reopened.close()

    checks = {
        "question_created": pending_id is not None,
        "feedback_experience": bool(feedback and feedback.get("feedback_experience")),
        "recall_uses_fact": ("蓝色校准片" in (recall["reply"] or "")) and ("不知道" not in (recall["reply"] or "")),
        "paraphrase_uses_fact": ("蓝色校准片" in (paraphrase["reply"] or "")) and ("不知道" not in (paraphrase["reply"] or "")),
        "memory_persisted": len(persisted) > 0,
        "experience_linked": bool(experiences and experiences[0].get("memory_id")),
        "event_chain": events >= 4,
    }
    result = {
        "experiment": "exp4_active_learning_pilot",
        "model": str(DEFAULT_MODEL),
        "fact": FACT,
        "unknown_turn": unknown,
        "feedback_turn": feedback,
        "recall_turn": {"reply": recall["reply"], "pending": recall.get("pending_question")},
        "recall_context": recall_context,
        "paraphrase_turn": {"reply": paraphrase["reply"], "pending": paraphrase.get("pending_question")},
        "experiences": experiences,
        "retrieved_after": [{"text": m["text"], "status": m["status"]} for m in retrieved],
        "persisted_after_reopen": [{"text": m["text"], "status": m["status"]} for m in persisted],
        "events": events,
        "checks": checks,
    }
    (OUT / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                      encoding="utf-8")
    print(json.dumps(checks, ensure_ascii=False))
    print("unknown:", unknown.get("reply"))
    print("recall:", recall.get("reply"))
    print("paraphrase:", paraphrase.get("reply"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
