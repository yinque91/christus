"""COORDINATION-02C: natural positive transfer, negative transfer control,
and environment revision.  No semantic rule is ever written by this script.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from christus.coordination_runner import (make_coordinated_subject,
                                          save_coordinated_checkpoint)
from christus03.world import BallWorld, HiddenParams, PhaseSpec

OUT = Path(__file__).resolve().parent
SEED = 84003
SOURCE = (36.0, 30.0, 0.0, 0.0)
TARGET = (37.0, 31.0, 0.0, 0.0)
CENTER = (32.0, 32.0, 0.0, 0.0)
ACTS = ("WAIT", "PUSH_LEFT", "PUSH_RIGHT", "PUSH_UP", "PUSH_DOWN")


def set_state(world, state):
    world.p[:] = (state[0], state[1])
    world.v[:] = (state[2], state[3])
    world.tracker.reset()


def dist(world):
    return float(np.linalg.norm(world.p - np.array([32.0, 32.0])))


def rules(subject):
    return json.loads(json.dumps(subject.memory.semantic.rules))


def view(coord):
    return {
        "chosen": coord.last.get("chosen"),
        "chosen_without_memory": coord.last.get("chosen_without_memory"),
        "scores": coord.last.get("scores"),
        "base_scores": coord.last.get("base_scores"),
        "memory": coord.last.get("contributions", {}).get("memory"),
        "memory_gate_meta": coord.last.get("memory_gate_meta"),
        "scope": coord.last.get("experience_scope"),
        "readout_pred": coord.last.get("readout_pred"),
    }


def source(run_dir):
    if run_dir.exists():
        shutil.rmtree(run_dir)
    subject, predictor, readout, coord, world = make_coordinated_subject(
        run_dir, SEED, reality_gate=True,
        phases=[PhaseSpec("stable", 0, 300, "S1")])
    trials = []
    try:
        for _ in range(5):
            set_state(world, SOURCE)
            before = dist(world)
            result = subject.step()
            after = dist(world)
            trials.append({"action": result.action, "before": before, "after": after,
                           "good": after < before, "scope": coord.last.get("experience_scope"),
                           "scores": coord.last.get("scores")})
            subject.step()  # normal autonomous consume
        # One natural step at the centre creates a different affective context
        # and makes the target naturally near a tie. It is a normal decision.
        set_state(world, CENTER)
        fatigue_decision = subject.step()
        fatigue_step = {"action": fatigue_decision.action,
                        "scope": coord.last.get("experience_scope"),
                        "scores": coord.last.get("scores")}
        ck = save_coordinated_checkpoint(subject, world, "02C source")
        source_rules = rules(subject)
        return {
            "seed": SEED, "source": list(SOURCE), "target": list(TARGET),
            "trials": trials, "fatigue_step": fatigue_step,
            "rules": source_rules,
            "scope": coord.last.get("experience_scope"),
            "checkpoint": str(ck.path), "checkpoint_sha256": ck.sha256,
            "source_rule": source_rules.get("coord02/contact/0/-1/0/0", {}).get("PUSH_LEFT"),
        }
    finally:
        subject.close()


def branch(run_dir, target, *, memory, reverse=False):
    subject, predictor, readout, coord, world = make_coordinated_subject(
        run_dir, SEED, restore=True, reality_gate=True)
    try:
        if reverse:
            world.combos["S1"] = HiddenParams(0.985, -1.0, 0.80)
            world.hidden = world.combos["S1"]
        coord.cfg["use_memory"] = bool(memory)
        set_state(world, target)
        before = dist(world)
        result = subject.step()
        after = dist(world)
        data = view(coord)
        data.update({"action": result.action, "before": before, "after": after,
                     "progress": before - after, "reverse": reverse})
        return data
    finally:
        subject.close()


def evaluator_fork(run_dir, action, target, *, reverse=False):
    """Independent environment fork; action outcome never fed to the subject."""
    subject, predictor, readout, coord, world = make_coordinated_subject(
        run_dir, SEED, restore=True, reality_gate=True)
    try:
        if reverse:
            world.combos["S1"] = HiddenParams(0.985, -1.0, 0.80)
            world.hidden = world.combos["S1"]
        set_state(world, target)
        world.observe()  # set observable contact status
        before = dist(world)
        world.execute(action)
        after = dist(world)
        return {"action": action, "before": before, "after": after,
                "progress": before - after}
    finally:
        subject.close()


def revision(run_dir):
    subject, predictor, readout, coord, world = make_coordinated_subject(
        run_dir, SEED, restore=True, reality_gate=True)
    trials = []
    try:
        world.combos["S1"] = HiddenParams(0.985, -1.0, 0.80)
        world.hidden = world.combos["S1"]
        for _ in range(4):
            set_state(world, TARGET)
            before = dist(world)
            result = subject.step()
            after = dist(world)
            trials.append({"action": result.action, "before": before, "after": after,
                           "good": after < before, "memory": coord.last["contributions"]["memory"],
                           "scores": coord.last.get("scores"),
                           "rule": subject.memory.semantic.rules.get(
                               "coord02/contact/0/-1/0/0", {}).get("PUSH_LEFT")})
            subject.step()  # natural consume at the moved state
        set_state(world, TARGET)
        result = subject.step()
        final = view(coord)
        final["action"] = result.action
        final["rules"] = rules(subject)
        return {"trials": trials, "final": final,
                "environment_change": {"impulse": -1.0}}
    finally:
        subject.close()


def main():
    OUT.mkdir(exist_ok=True)
    run = OUT / "source_s84003"
    src = source(run)
    (OUT / "source.json").write_text(json.dumps(src, ensure_ascii=False, indent=2),
                                     encoding="utf8")
    pos = {
        "source": src,
        "off": branch(run, TARGET, memory=False),
        "on": branch(run, TARGET, memory=True),
        "fork_off": evaluator_fork(run, "PUSH_RIGHT", TARGET),
        "fork_on": evaluator_fork(run, "PUSH_LEFT", TARGET),
    }
    (OUT / "positive_transfer.json").write_text(
        json.dumps(pos, ensure_ascii=False, indent=2), encoding="utf8")
    neg = {
        "off": branch(run, TARGET, memory=False, reverse=True),
        "on": branch(run, TARGET, memory=True, reverse=True),
        "fork_off": evaluator_fork(run, "PUSH_RIGHT", TARGET, reverse=True),
        "fork_on": evaluator_fork(run, "PUSH_LEFT", TARGET, reverse=True),
    }
    (OUT / "negative_transfer.json").write_text(
        json.dumps(neg, ensure_ascii=False, indent=2), encoding="utf8")
    rev = revision(run)
    (OUT / "revision.json").write_text(
        json.dumps(rev, ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps({
        "source_support": src["source_rule"],
        "positive": {"off": pos["off"]["action"], "on": pos["on"]["action"],
                     "off_progress": pos["off"]["progress"], "on_progress": pos["on"]["progress"],
                     "memory": pos["on"]["memory"]},
        "negative_transfer": {"off": neg["off"]["action"], "on": neg["on"]["action"],
                              "off_progress": neg["off"]["progress"],
                              "on_progress": neg["on"]["progress"]},
        "revision": {"first": rev["trials"][0]["action"],
                      "final": rev["final"]["action"],
                      "rule": rev["final"]["rules"].get("coord02/contact/0/-1/0/0", {}).get("PUSH_LEFT")},
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
