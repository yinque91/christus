"""One new seed, matched physics controls and 16-step closed-loop follow-ups."""
import json
import logging
import tempfile
from pathlib import Path

import numpy as np

from christus.coordination_runner import make_coordinated_subject, save_coordinated_checkpoint
from christus03.visual import PUSHER_ANCHOR
from christus03.world import ACTIONS, BallWorld, PhaseSpec

SEED = 83003
HORIZON = 16
PHASES = [PhaseSpec("contact", 0, 1000, "S1")]


def distance(world):
    return float(np.linalg.norm(world.p - PUSHER_ANCHOR))


def impulse_controls(world):
    """Only the first action varies. Every subsequent action is WAIT."""
    state = world.state()
    paths = {}
    for action in ACTIONS:
        clone = BallWorld.from_state(state, phases=world.phases, combos=world.combos)
        assert clone.state() == state
        path = []
        for t in range(HORIZON):
            clone.execute(action if t == 0 else "WAIT")
            path.append(distance(clone))
        paths[action] = path
    assert world.state() == state
    return paths


def train(run_dir):
    subject, _, _, coord, world = make_coordinated_subject(run_dir, SEED, phases=PHASES)
    checkpoints = {}
    trials = []
    found_switch = False
    try:
        for trial in range(1, 25):
            world.p[:] = (39, 32)
            world.v[:] = (-2.5 if trial <= 8 else 2.5, 0)
            world.tracker.reset()
            assert coord.pending is None
            scheduled = trial in (5, 9, 17)
            if scheduled or not found_switch:
                ck = save_coordinated_checkpoint(subject, world, f"before contact {trial}")
            initial = world.state()
            controls = impulse_controls(world)
            chosen = subject.step().action
            decision = coord.last.copy()
            assert abs(distance(world) - controls[chosen][0]) < 1e-12
            alt = decision["chosen_without_memory"]
            if scheduled or (not found_switch and alt != chosen):
                checkpoints[trial] = (ck.checkpoint_id, ck.sha256)
            found_switch |= alt != chosen
            subject.step(forced_action="WAIT")
            scope = decision["experience_scope"]
            rules = subject.memory.semantic.snapshot()["rules"].get(scope, {})
            trials.append(dict(trial=trial, initial=initial, controls=controls, chosen=chosen,
                               alternative=alt, scope=scope, scores=decision["scores"],
                               memory=decision["contributions"]["memory"], rules_after=rules))
        assert not any(m.last_error for m in subject.registry)
        return trials, checkpoints
    finally:
        subject.close()


def follow(run_dir, checkpoint_id, use_memory):
    subject, _, _, coord, world = make_coordinated_subject(
        run_dir, SEED, checkpoint_id=checkpoint_id)
    try:
        start = world.state()
        coord.cfg["use_memory"] = use_memory
        steps = []
        for _ in range(HORIZON):
            action = subject.step().action
            steps.append(dict(action=action, position=world.p.tolist(),
                              distance=distance(world), scores=coord.last["scores"]))
        assert not any(m.last_error for m in subject.registry)
        return start, steps
    finally:
        subject.close()


def run(run_dir):
    trials, checkpoints = train(run_dir)
    pairs = []
    for trial, (ck_id, digest) in checkpoints.items():
        record = trials[trial-1]
        start_on, on = follow(run_dir, ck_id, True)
        start_off, off = follow(run_dir, ck_id, False)
        assert start_on == start_off == record["initial"]
        assert on[0]["action"] == record["chosen"]
        assert off[0]["action"] == record["alternative"]
        assert on[0]["scores"] == record["scores"]
        wait = record["controls"]["WAIT"]
        means = [float(np.mean([x["distance"] for x in path])) for path in (on, off)]
        pairs.append(dict(trial=trial, checkpoint_sha256=digest, on=on, off=off,
                          wait=wait, mean_on=means[0], mean_off=means[1],
                          mean_wait=float(np.mean(wait)), benefit=means[1]-means[0]))
    return dict(seed=SEED, horizon=HORIZON, trials=trials, pairs=pairs)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        try:
            result = run(Path(tmp))
        finally:
            logging.shutdown()
    Path(__file__).with_name("paired.json").write_text(
        json.dumps(result, indent=2), encoding="utf8")
