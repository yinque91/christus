"""Experiment 3: does a stored experience change a later reply?

Turn 1 stores the user's stated preference as a confirmed_user episodic memory.
Turn 2 asks for it in a NEW session (no chat history), with A2 context.
Turn 3 asks the same in a NEW session with A0 context (no memory, no state).

The only difference between turn 2 and turn 3 is the context mode.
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
from christus_hybrid_local.engine import DEFAULT_MODEL, LocalCognitiveEngine
from christus_hybrid_local.language import LocalCognitiveLanguage
from christus_hybrid_local.memory import LongTermMemory
from christus_hybrid_local.session import HybridSession

ORIGINAL_STATE = ROOT / "christus_platform" / "state"
OUT = Path(r"USER_HOME\workspace\christus-hybrid-experiments\exp3")
STATE = OUT / "state"
SEED = "我最喜欢的颜色是青色。"
QUERY = "我最喜欢的颜色是什么？"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    if STATE.exists():
        shutil.rmtree(STATE)
    shutil.copytree(ORIGINAL_STATE, STATE)
    for name in ("memory.db", "memory.db-wal", "memory.db-shm",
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
    log = ExperienceLog(OUT / "events.db")
    session = HybridSession(runtime, language, memory, log, context_mode="A2")
    try:
        seed = session.turn(SEED, "exp3-seed")
        a2 = session.turn(QUERY, "exp3-a2")
        a2_context = language.last_context
        language.context_mode = "A0"
        a0 = session.turn(QUERY, "exp3-a0")
        events = log.count()
        memory_count = memory.count()
        retrieved = memory.retrieve("颜色", k=4)
    finally:
        runtime.close()
        engine.close()
        log.close()
        memory.close()

    reopened = LongTermMemory(OUT / "memory.db")
    persisted = reopened.retrieve("颜色", k=4)
    reopened.close()

    result = {
        "experiment": "exp3_memory_effect",
        "model": str(DEFAULT_MODEL),
        "seed_text": SEED,
        "query": QUERY,
        "turn_seed": {"reply": seed["reply"], "action": seed["action"],
                      "memory_ids": seed["memory_ids"], "step": seed["state"]["step"]},
        "turn_a2": {"reply": a2["reply"], "action": a2["action"],
                    "memory_ids": a2["memory_ids"], "step": a2["state"]["step"]},
        "a2_context": a2_context,
        "turn_a0": {"reply": a0["reply"], "action": a0["action"],
                    "memory_ids": a0["memory_ids"], "step": a0["state"]["step"]},
        "events": events,
        "memory_count": memory_count,
        "retrieved_after": [{"text": m["text"], "status": m["status"],
                             "score": m["score"]} for m in retrieved],
        "persisted_after_reopen": [{"text": m["text"], "status": m["status"]}
                                   for m in persisted],
        "checks": {
            "event_chain_written": events >= 3,
            "memory_persisted": len(persisted) > 0,
            "a2_mentions_seed": "青色" in (a2["reply"] or ""),
            "a0_mentions_seed": "青色" in (a0["reply"] or ""),
        },
    }
    (OUT / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                      encoding="utf-8")
    print(json.dumps(result["checks"], ensure_ascii=False))
    print("A2:", a2["reply"])
    print("A0:", a0["reply"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
