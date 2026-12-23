"""Fixed acquisition followed by paired autonomous 16-step continuations."""
import hashlib
import json
import logging
import tempfile
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from christus.coordination_runner import make_coordinated_subject, save_coordinated_checkpoint
from coordination03.evaluate import HORIZON, PHASES, distance, impulse_controls

SEED = 85005
# Two observations of every push per regime, bracketed by real WAITs.
BATCHES = [("PUSH_LEFT", "PUSH_RIGHT"), ("PUSH_UP", "PUSH_DOWN")] * 2


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def pose(world, vx):
    world.p[:] = (32, 39)
    world.v[:] = (vx, 0)
    world.tracker.reset()


def acquire(directory):
    subject, _, _, coord, world = make_coordinated_subject(
        directory, SEED, phases=PHASES, observed_wait=True)
    history, forks = [], []
    try:
        for vx in (-2.5, 2.5):
            batches = [("WAIT",)] + [(*pushes, "WAIT") for pushes in BATCHES]
            for batch, actions in enumerate(batches):
                for action in actions:
                    pose(world, vx)
                    assert coord.pending is None
                    # Evaluator fixes only the acquisition selector. Normal
                    # prepare/execute/observe/learn still use the executed action.
                    with patch("christus.observed_drift.choose_probe",
                               return_value=(action, "fixed_acquisition")):
                        assert subject.step().action == action
                    tid = coord.pending["tid"]
                    subject.step(forced_action="WAIT")
                    record = next(r for r in reversed(subject.memory.working) if r.get("tid") == tid)
                    history.append(record)
                if batch:
                    pose(world, vx)
                    ck = save_coordinated_checkpoint(subject, world, "fixed acquisition")
                    forks.append(dict(batch=len(forks)+1, checkpoint=ck.checkpoint_id,
                                      sha256=ck.sha256, history_length=len(history),
                                      initial=world.state(), wait16=impulse_controls(world)["WAIT"]))
        assert not any(m.last_error for m in subject.registry)
    finally:
        subject.close()
    return history, forks


def follow(directory, fork, scoring):
    subject, predictor, _, coord, world = make_coordinated_subject(
        directory, SEED, checkpoint_id=fork["checkpoint"])
    try:
        assert world.state() == fork["initial"]
        restored = digest(dict(core_h=subject.core.h.tolist(), core_c=subject.core.c.tolist(),
                               memory=subject.memory.semantic.snapshot(), drift=coord.snapshot(),
                               predictor=predictor.predictor.snapshot()))
        coord.cfg.update(active_probe=False, use_memory=scoring)
        path = []
        for _ in range(HORIZON):
            action = subject.step().action
            d = coord.last
            assert action == d["ranked"] and d["selection_reason"] == "ranked"
            path.append(dict(action=action, no_memory=d["chosen_without_memory"],
                             scores=d["scores"], contributions=d["contributions"],
                             confidence=d["confidence_by_action"], scope=d["experience_scope"],
                             pos=world.p.tolist(), distance=distance(world)))
        assert not any(m.last_error for m in subject.registry)
        return restored, path
    finally:
        subject.close()


def run(directory):
    history, forks = acquire(directory)
    for fork in forks:
        start, on = follow(directory, fork, True)
        other, off = follow(directory, fork, False)
        assert start == other
        first = next((i for i,(a,b) in enumerate(zip(on, off)) if a["action"] != b["action"]), None)
        for a, b in zip(on[:first+1] if first is not None else on, off):
            assert a["no_memory"] == b["action"]
            assert all(a["contributions"][k] == b["contributions"][k]
                       for k in a["contributions"] if k != "memory")
        means = [mean(row["distance"] for row in path) for path in (on, off)]
        fork.update(start_digest=start, on=on, off=off, mean_on=means[0], mean_off=means[1],
                    benefit=means[1]-means[0], first_difference=None if first is None else first+1)
    return dict(seed=SEED, horizon=HORIZON, history=history, pairs=forks)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        try:
            result = run(Path(tmp))
        finally:
            logging.shutdown()
    Path(__file__).with_name("paired.json").write_text(json.dumps(result, indent=2), encoding="utf8")
