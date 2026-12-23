"""E07 symmetric action-contingency tendency experiment on the inherited Subject."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
sys.path[:0] = [
    str(_ROOT),
    str(_ROOT.parent.parent / "Affect09" / "deps"),
    str(Path.home() / "Documents" / "deepseek-harness" / "default-workspace"
        / "WPHR" / ".venv" / "Lib" / "site-packages"),
]

import numpy as np

from restore4 import parent4
from study import blocked, parents
from world2 import Bench, draw


def outcome(bench, action, success):
    if success:
        return bench.apply(action)
    return draw(
        np.asarray(bench.truth["p"]) + np.asarray(bench.truth["free"]),
        bench.args[0], bench.args[1], bench.args[2], bench.args[3],
    )


def train(p, seed, block0, preferred, actions=(3, 4), n=10):
    for t in range(n):
        action = actions[t % 2]
        bench = Bench(seed, 0, block0 + t)
        pair = bench.sample()
        obs = p.observe(pair)
        post = outcome(bench, action, action == preferred)
        p.accept(obs, action, post, f"{seed}-{block0}-{t}")


def test(p, seed, block0, n=6, domain=0):
    out = []
    for j in range(n):
        bench = Bench(seed, domain, block0 + j)
        pair = bench.sample()
        winner = int(p.observe(pair, True)[5])
        out.append(winner)
    return out


def run_group(p, seed, preferred):
    q = copy.deepcopy(p)
    # formation
    train(q, seed, 7000, preferred)
    formation = test(q, seed, 8000)
    # no new contingency: neutral observations and maintenance
    for j in range(6):
        pair = Bench(seed, 0, 8500 + j).sample()
        q.observe(pair, False)
    maintenance = test(q, seed, 8600)
    # reversal: the other action now produces the visible effect
    other = 4 if preferred == 3 else 3
    train(q, seed, 9000, other)
    reversal = test(q, seed, 9100)
    # new domain / layout probe after reversal
    transfer = test(q, seed, 9200, domain=1)
    return {
        "preferred": preferred,
        "formation": formation,
        "maintenance": maintenance,
        "reversal": reversal,
        "transfer": transfer,
    }


def main():
    base = parents()
    rows = []
    for seed in range(96021, 96053):
        p, s = parent4(seed, base)
        a = run_group(p, seed, 3)
        b = run_group(p, seed, 4)
        rows.append({"seed": seed, "prefer1": a, "prefer2": b})
        print(seed, a["formation"], b["formation"], flush=True)
    assert not blocked

    def rate(rows, group, stage, action):
        vals = [v for r in rows for v in r[group][stage]]
        return float(np.mean([x == action for x in vals]))

    summary = {}
    for stage in ("formation", "maintenance", "reversal", "transfer"):
        p1 = rate(rows, "prefer1", stage, 3)
        p2 = rate(rows, "prefer2", stage, 3)
        summary[stage] = {
            "prefer3_action3_rate": p1,
            "prefer4_action3_rate": p2,
            "action3_rate_difference": p1 - p2,
            "prefer3_action3_accuracy": rate(rows, "prefer1", stage, 3),
            "prefer4_action4_accuracy": rate(rows, "prefer2", stage, 4),
        }
    report = {
        "seeds": [r["seed"] for r in rows],
        "stages": summary,
        "rows": rows,
        "llm": len(blocked),
        "scope": "symmetric action-contingency tendency; no scalar reward; no preset emotion",
    }
    (Path(__file__).resolve().parent / "TENDENCY_V.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
