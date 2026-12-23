"""Experiment 2: Subject continuity across close/reopen.

Uses a copy of the platform state (never the live 8765 state). Language is a
fixed adapter so this experiment isolates persistence, not LLM quality.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ORIGINAL_STATE = ROOT / "christus_platform" / "state"
OUT = Path(r"USER_HOME\workspace\christus-hybrid-experiments\exp2")
STATE = OUT / "state"
SESSION = "exp2-continuity"


class FixedLanguage:
    name = "fixed-continuity-test"

    def respond(self, text, *, history, state, knowledge=None, profile=None):
        return f"[fixed] {text[:40]}", []


def make_runtime():
    import christus_platform.runtime as runtime_module
    runtime_module.STATE = STATE
    from christus_platform.runtime import PlatformRuntime
    runtime = PlatformRuntime()
    runtime.language = FixedLanguage()
    return runtime


def snapshot(runtime):
    state = runtime.public_state()
    return {
        "subject_id": state.get("subject_id"),
        "step": int(state.get("step") or 0),
        "turns": int(state.get("turns") or 0),
        "affect": {k: round(float(v), 6) for k, v in (state.get("affect") or {}).items()},
        "memory": dict(state.get("memory") or {}),
        "action": state.get("action"),
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    if STATE.exists():
        shutil.rmtree(STATE)
    shutil.copytree(ORIGINAL_STATE, STATE)

    first = make_runtime()
    try:
        before = snapshot(first)
        first.chat("连续性测试：第一次会话。", session_id=SESSION, user_id="exp2")
        after_first = snapshot(first)
        history_first = len(first.history(SESSION))
    finally:
        first.close()

    second = make_runtime()
    try:
        restored = snapshot(second)
        history_restored = len(second.history(SESSION))
        second.chat("连续性测试：第二次会话。", session_id=SESSION, user_id="exp2")
        after_second = snapshot(second)
        history_second = len(second.history(SESSION))
    finally:
        second.close()

    checks = {
        "subject_id_stable": before["subject_id"] == restored["subject_id"] == after_second["subject_id"],
        "step_monotonic": before["step"] <= after_first["step"] <= after_second["step"],
        "turns_increase": restored["turns"] >= after_first["turns"] and after_second["turns"] > restored["turns"],
        "affect_persisted": set(before["affect"]) == set(restored["affect"]),
        "history_persisted": history_restored >= history_first and history_second > history_restored,
        "memory_visible": isinstance(restored["memory"], dict) and "semantic_rules" in restored["memory"],
    }
    result = {
        "experiment": "exp2_subject_continuity",
        "state_dir": str(STATE),
        "before": before,
        "after_first": after_first,
        "restored": restored,
        "after_second": after_second,
        "history_first": history_first,
        "history_restored": history_restored,
        "history_second": history_second,
        "checks": checks,
        "passed": all(checks.values()),
    }
    (OUT / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                      encoding="utf-8")
    print(json.dumps(checks, ensure_ascii=False))
    print("passed", result["passed"])
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
