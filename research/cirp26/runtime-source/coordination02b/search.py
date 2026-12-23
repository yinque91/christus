"""Search for a natural T0/T1/T2 trajectory (no manual memory writes).

T0 and T2 use the same observable state. T1 is a natural action at a state in
the same scope. Only environment initial conditions are chosen by the test.
"""
from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import numpy as np

from christus.coordination_runner import make_coordinated_subject
from christus03.world import PhaseSpec

OUT = Path(__file__).resolve().parent
POS = (34.0, 35.0, 36.0)
Y = (31.0, 32.0, 33.0)


def set_state(world, x, y):
    world.p[:] = (x, y)
    world.v[:] = (0.0, 0.0)
    world.tracker.reset()


def dist(world):
    return float(np.linalg.norm(world.p - np.array([32.0, 32.0])))


def one(seed, x0, y0, x1, y1):
    run = OUT / "search_runs" / f"{seed}_{int(x0)}_{int(y0)}_{int(x1)}_{int(y1)}"
    subject, predictor, readout, coord, world = make_coordinated_subject(
        run, seed, reality_gate=True,
        phases=[PhaseSpec("stable", 0, 100, "S1")])
    try:
        set_state(world, x0, y0)
        b0 = dist(world)
        r0 = subject.step()
        a0 = coord.last
        after0 = dist(world)
        good0 = after0 < b0
        subject.step()  # consume T0 outcome; natural next state

        set_state(world, x1, y1)
        b1 = dist(world)
        r1 = subject.step()
        a1 = coord.last
        after1 = dist(world)
        good1 = after1 < b1
        scope0 = a0.get("experience_scope")
        scope1 = a1.get("experience_scope")
        subject.step()  # consume T1 outcome

        set_state(world, x0, y0)
        r2 = subject.step()
        a2 = coord.last
        mem = a2.get("contributions", {}).get("memory", [0.0] * 5)
        return {
            "seed": seed, "s0": [x0, y0], "s1": [x1, y1],
            "scope0": scope0, "scope1": scope1, "same_scope": scope0 == scope1,
            "a0": r0.action, "a1": r1.action, "a2": r2.action,
            "good0": good0, "good1": good1,
            "base0": a0.get("base_scores"), "base1": a1.get("base_scores"),
            "margin0": (lambda vals: max(vals) - sorted(vals)[-2])(
                list((a0.get("base_scores") or {}).values())) if a0.get("base_scores") else None,
            "memory2": mem,
            "mem_a0": mem[["WAIT", "PUSH_LEFT", "PUSH_RIGHT", "PUSH_UP", "PUSH_DOWN"].index(r0.action)],
            "mem_a1": mem[["WAIT", "PUSH_LEFT", "PUSH_RIGHT", "PUSH_UP", "PUSH_DOWN"].index(r1.action)],
            "rules": subject.memory.semantic.rules,
        }
    finally:
        subject.close()


def main():
    results = []
    for seed in (90001,):
        for (x0, y0), (x1, y1) in product(product(POS, Y), repeat=2):
            try:
                r = one(seed, x0, y0, x1, y1)
            except Exception as exc:
                continue
            if (r["same_scope"] and r["a0"] != r["a1"] and not r["good0"] and r["good1"]
                    and r["a2"] == r["a1"] and r["mem_a1"] > 0 and r["mem_a0"] <= 0):
                results.append(r)
                print("CANDIDATE", json.dumps(r, ensure_ascii=False)[:800])
                if len(results) >= 5:
                    break
        if len(results) >= 5:
            break
    (OUT / "search_candidates.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf8")
    print("found", len(results))


if __name__ == "__main__":
    main()
