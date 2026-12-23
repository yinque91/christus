"""COORDINATION-02B: autonomous experience -> future action.

The script never writes a semantic rule, support/counter, memory score, or a
chosen action. It only sets initial BallWorld state and calls Subject.step();
the normal OUTCOME -> PREDICTION -> finish_experience path builds all memory.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np

from christus.coordination_runner import (make_coordinated_subject,
                                          save_coordinated_checkpoint)
from christus03.world import ACTIONS, HiddenParams, PhaseSpec

OUT = Path(__file__).resolve().parent
NEG_SEED = 84001
POS_SEED = 84003
NEG = (37.0, 32.0, 0.0, 0.0)   # natural PUSH_UP / bad at seed 84001
POS = (36.0, 30.0, 0.0, 0.0)   # natural PUSH_LEFT / good at seed 84003


def set_state(world, state):
    world.p[:] = (state[0], state[1])
    world.v[:] = (state[2], state[3])
    world.tracker.reset()


def distance(world):
    return float(np.linalg.norm(world.p - np.array([32.0, 32.0])))


def rules(subject):
    return json.loads(json.dumps(subject.memory.semantic.rules))


def last_view(coord):
    return {
        "chosen": coord.last.get("chosen"),
        "chosen_without_memory": coord.last.get("chosen_without_memory"),
        "scores": coord.last.get("scores"),
        "base_scores": coord.last.get("base_scores"),
        "memory": coord.last.get("contributions", {}).get("memory"),
        "memory_gate_meta": coord.last.get("memory_gate_meta"),
        "scope": coord.last.get("experience_scope"),
        "readout_pred": coord.last.get("readout_pred"),
        "goal": coord.last.get("goal"),
    }


def experience_events(subject):
    subject.flush_events()
    with sqlite3.connect(str(subject.config.resolve_path("paths.database"))) as db:
        return [json.loads(row[0]) for row in db.execute(
            "select payload from events order by timestamp,seq")]


def run_one(run_dir, state, seed, *, memory=True):
    subject, predictor, readout, coord, world = make_coordinated_subject(
        run_dir, seed, reality_gate=True,
        phases=[PhaseSpec("stable", 0, 200, "S1")])
    try:
        set_state(world, state)
        before = distance(world)
        decision = subject.step()
        after = distance(world)
        t0 = last_view(coord)
        # Consume the outcome through a normal autonomous next step. This is
        # not a test-injected action; it is recorded as the intermediate step.
        subject.step()
        experience = experience_events(subject)
        t1 = {
            "rules": rules(subject),
            "experiences": [e["observation"] for e in experience
                            if e.get("modality") == "experience"],
        }
        ck = save_coordinated_checkpoint(subject, world, "02B after T0 experience")
        # T2: same observable state, normal autonomous step.
        set_state(world, state)
        t2_decision = subject.step()
        t2 = last_view(coord)
        t2["action"] = t2_decision.action
        t2["distance_after"] = distance(world)
        all_events = experience_events(subject)
        trace = [{"step": e.get("step"), "type": e.get("event_type"),
                  "modality": e.get("modality"),
                  "prediction_error": e.get("prediction_error"),
                  "payload": e.get("observation") or e.get("actual_outcome")}
                 for e in all_events if e.get("event_type") in
                 ("observation", "action", "outcome", "prediction", "internal")]
        return {
            "state": list(state), "before": before, "after": after,
            "good": after < before, "t0_action": decision.action, "t0": t0,
            "t1": t1, "t2_action": t2_decision.action, "t2": t2,
            "checkpoint": str(ck.path), "checkpoint_sha256": ck.sha256,
            "trace": trace,
        }
    finally:
        subject.close()


def replay(run_dir, state, seed, *, memory):
    subject, predictor, readout, coord, world = make_coordinated_subject(
        run_dir, seed, restore=True, reality_gate=True)
    try:
        coord.cfg["use_memory"] = bool(memory)
        set_state(world, state)
        result = subject.step()
        view = last_view(coord)
        view["action"] = result.action
        view["distance_after"] = distance(world)
        return view
    finally:
        subject.close()


def revision(run_dir, seed):
    """Natural good -> bad environment change at the same state/scope.

    Phase B reverses the evaluator-side impulse sign. The subject sees only the
    resulting motion; no memory label or chosen action is injected.
    """
    subject, predictor, readout, coord, world = make_coordinated_subject(
        run_dir, seed, reality_gate=True,
        phases=[PhaseSpec("stable", 0, 300, "S1")])
    trials = []
    try:
        for phase in ("good", "good", "good"):
            set_state(world, POS)
            before = distance(world)
            res = subject.step()
            after = distance(world)
            view = last_view(coord)
            trials.append({
                "phase": phase, "state": list(POS), "action": res.action,
                "good": after < before, "before": before, "after": after,
                "scope": view["scope"], "memory": view["memory"],
                "scores": view["scores"], "chosen_without_memory": view["chosen_without_memory"],
                "rules": rules(subject),
            })
            subject.step()
        # Environment change: reverse the evaluator-side impulse. The subject
        # is not told; it must observe the changed actual motion.
        world.combos["S1"] = HiddenParams(0.985, -1.0, 0.80)
        world.hidden = world.combos["S1"]
        for phase in ("bad", "bad", "bad"):
            set_state(world, POS)
            before = distance(world)
            res = subject.step()
            after = distance(world)
            view = last_view(coord)
            trials.append({
                "phase": phase, "state": list(POS), "action": res.action,
                "good": after < before, "before": before, "after": after,
                "scope": view["scope"], "memory": view["memory"],
                "scores": view["scores"], "chosen_without_memory": view["chosen_without_memory"],
                "rules": rules(subject),
            })
            subject.step()
        set_state(world, POS)
        res = subject.step()
        final = last_view(coord)
        final["action"] = res.action
        final["rules"] = rules(subject)
        return {"trials": trials, "final": final,
                "environment_change": {"impulse": -1.0, "combo": "S1"}}
    finally:
        subject.close()


def main():
    OUT.mkdir(exist_ok=True)
    for name in ("negative_s84001", "positive_s84001", "positive_s84003", "revision_s84001"):
        p = OUT / name
        if p.exists():
            import shutil
            shutil.rmtree(p)

    negative = run_one(OUT / "negative_s84001", NEG, NEG_SEED)
    negative["replay_on"] = replay(OUT / "negative_s84001", NEG, NEG_SEED, memory=True)
    negative["replay_off"] = replay(OUT / "negative_s84001", NEG, NEG_SEED, memory=False)
    (OUT / "negative_trajectory.json").write_text(
        json.dumps(negative, ensure_ascii=False, indent=2), encoding="utf8")

    positive = run_one(OUT / "positive_s84003", POS, POS_SEED)
    positive["replay_on"] = replay(OUT / "positive_s84003", POS, POS_SEED, memory=True)
    positive["replay_off"] = replay(OUT / "positive_s84003", POS, POS_SEED, memory=False)
    (OUT / "positive_trajectory.json").write_text(
        json.dumps(positive, ensure_ascii=False, indent=2), encoding="utf8")

    rev = revision(OUT / "revision_s84003", POS_SEED)
    (OUT / "revision.json").write_text(
        json.dumps(rev, ensure_ascii=False, indent=2), encoding="utf8")

    print(json.dumps({
        "negative": {"t0": negative["t0_action"], "t2": negative["t2_action"],
                     "replay_on": negative["replay_on"]["action"],
                     "replay_off": negative["replay_off"]["action"],
                     "memory": negative["t2"]["memory"],
                     "action_changed": negative["t2_action"] != negative["t0_action"]},
        "positive": {"t0": positive["t0_action"], "t2": positive["t2_action"],
                     "memory": positive["t2"]["memory"],
                     "replay_on": positive["replay_on"]["action"],
                     "replay_off": positive["replay_off"]["action"]},
        "revision_final": rev["final"]["action"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
