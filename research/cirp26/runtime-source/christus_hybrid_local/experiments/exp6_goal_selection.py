"""E04: does affect change GoalSelector choice, with memory/candidates fixed?

20 paired scenarios. Same candidate goals, same 3 memories, same uncertainty,
same text. Only the affect state changes:
A0 neutral, A1 natural, A2 shuffled (from another scenario), A3 high-curiosity
intervention. GoalSelector is deterministic; no LLM is involved.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from christus_hybrid_local.goals import GoalSelector

OUT = Path(r"USER_HOME\workspace\christus-hybrid-experiments\exp6")
CANDIDATES = ["ASK", "EXPLORE", "RECALL", "REST", "RESPOND", "REFLECT"]
MEMORIES = [{"text": "观察记录 A"}, {"text": "观察记录 B"}, {"text": "观察记录 C"}]
TEXT = "这个现象我不确定，请继续。"


def natural(i: int) -> dict[str, float]:
    return {
        "curiosity": min(1.0, 0.20 + 0.04 * i),
        "fatigue": min(0.95, 0.05 + 0.04 * ((i * 3) % 20)),
        "frustration": min(0.9, 0.05 + 0.03 * ((i * 5) % 20)),
        "relief": 0.2,
        "risk_sensitivity": min(1.0, 0.30 + 0.03 * ((i * 2) % 20)),
        "social_motivation": min(1.0, 0.20 + 0.04 * ((i * 7) % 20)),
        "stress_load": min(0.9, 0.05 + 0.02 * ((i * 11) % 20)),
    }


def neutral() -> dict[str, float]:
    return {"curiosity": 0.5, "fatigue": 0.1, "frustration": 0.1, "relief": 0.2,
            "risk_sensitivity": 0.5, "social_motivation": 0.4, "stress_load": 0.1}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    selector = GoalSelector(camera_available=False)
    scenarios = []
    for i in range(20):
        uncertainty = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95][i % 10]
        affects = {
            "A0": neutral(),
            "A1": natural(i),
            "A2": natural((i + 7) % 20),
            "A3": {**natural(i), "curiosity": 0.95, "fatigue": 0.05},
        }
        row = {"i": i, "uncertainty": uncertainty, "selections": {}, "scores": {}}
        for key, affect in affects.items():
            decision = selector.select(
                state={"affect": affect}, candidate_goals=CANDIDATES,
                memories=MEMORIES, uncertainty=uncertainty, text=TEXT)
            row["selections"][key] = decision.selected
            row["scores"][key] = decision.scores
        scenarios.append(row)

    def distribution(key: str) -> dict[str, int]:
        out: dict[str, int] = {}
        for row in scenarios:
            out[row["selections"][key]] = out.get(row["selections"][key], 0) + 1
        return dict(sorted(out.items()))

    changes = {
        key: sum(1 for row in scenarios if row["selections"][key] != row["selections"]["A0"])
        for key in ("A1", "A2", "A3")
    }
    high_curiosity_low_uncertainty = [
        row for row in scenarios
        if natural(row["i"])["curiosity"] > 0.75 and row["uncertainty"] < 0.30
    ]
    high_fatigue = [row for row in scenarios if natural(row["i"])["fatigue"] > 0.75]
    result = {
        "experiment": "exp6_affect_goal_selection",
        "scenarios": scenarios,
        "distribution": {k: distribution(k) for k in ("A0", "A1", "A2", "A3")},
        "change_rate": {k: round(v / 20, 3) for k, v in changes.items()},
        "high_curiosity_low_uncertainty": {
            "n": len(high_curiosity_low_uncertainty),
            "ask_count": sum(1 for row in high_curiosity_low_uncertainty
                             if row["selections"]["A1"] == "ASK"),
        },
        "high_fatigue": {
            "n": len(high_fatigue),
            "rest_count": sum(1 for row in high_fatigue
                              if row["selections"]["A1"] == "REST"),
        },
        "unique_selections": {k: len(set(row["selections"][k] for row in scenarios))
                              for k in ("A0", "A1", "A2", "A3")},
    }
    (OUT / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                      encoding="utf-8")
    print(json.dumps({
        "distribution": result["distribution"],
        "change_rate": result["change_rate"],
        "high_curiosity_low_uncertainty": result["high_curiosity_low_uncertainty"],
        "high_fatigue": result["high_fatigue"],
        "unique": result["unique_selections"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
