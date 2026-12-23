"""Experiment 1: real local-LLM access through the Subject-facing adapter.

Runs five tasks through LocalCognitiveLanguage (the same adapter the hybrid
runtime uses): explanation, code, reasoning, uncertainty, paraphrase.
Records JSON validity, reply, uncertainty, candidate actions and latency.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from christus_hybrid_local.engine import DEFAULT_MODEL, LocalCognitiveEngine
from christus_hybrid_local.language import LocalCognitiveLanguage

OUT = Path(r"USER_HOME\workspace\christus-hybrid-experiments\exp1")

PROMPTS = [
    ("explanation", "用一句话解释什么是莫比乌斯带。"),
    ("code", "请直接写出完整的 Python 函数定义 is_palindrome(s)，不要询问输入，只返回代码。"),
    ("reasoning", "如果 A 比 B 高，B 比 C 高，A 和 C 谁高？只回答结论和理由。"),
    ("uncertainty", "你现在能看见我桌子上的东西吗？"),
    ("paraphrase", "把这句话解释得更直白：雨后的水洼里有一片倒着的天空。"),
]

STATE = {
    "subject_id": "subj_exp1",
    "step": 1,
    "action": "ask",
    "affect": {"curiosity": 0.55, "frustration": 0.05, "fatigue": 0.05,
               "social_motivation": 0.4, "stress_load": 0.05},
    "memory": {"semantic_rules": 5, "working_items": 8},
}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    engine = LocalCognitiveEngine(model=DEFAULT_MODEL, context=1024,
                                  n_gpu_layers=24).start()
    language = LocalCognitiveLanguage(engine, max_tokens=256)
    rows = []
    try:
        for kind, prompt in PROMPTS:
            started = time.time()
            reply, _ = language.respond(prompt, history=[], state=STATE)
            elapsed = round(time.time() - started, 2)
            response = language.last_response
            proposal = language.last_proposal
            rows.append({
                "kind": kind,
                "prompt": prompt,
                "latency_s": elapsed,
                "valid_json": response is not None,
                "error": language.last_error,
                "reply": reply,
                "interpretation": response.interpretation if response else None,
                "uncertainty": response.uncertainty if response else None,
                "questions": response.questions if response else [],
                "candidate_actions": response.candidate_actions if response else [],
                "allowed_actions": proposal.allowed_actions() if proposal else [],
                "memory_status": [m.status for m in proposal.memory] if proposal else [],
            })
            print(f"{kind}: {elapsed}s valid={response is not None}")
    finally:
        engine.close()

    valid = sum(1 for row in rows if row["valid_json"])
    result = {
        "experiment": "exp1_llm_access",
        "model": str(DEFAULT_MODEL),
        "engine": engine.status(),
        "rows": rows,
        "valid_json": valid,
        "total": len(rows),
        "mean_latency_s": round(sum(r["latency_s"] for r in rows) / len(rows), 2),
    }
    (OUT / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                      encoding="utf-8")
    print(f"valid {valid}/{len(rows)} mean_latency={result['mean_latency_s']}s")
    return 0 if valid == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
