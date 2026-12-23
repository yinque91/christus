"""Single new directed case. Physics interventions exist only in this evaluator."""
import json
import logging
import tempfile
from pathlib import Path
from statistics import mean

from christus.coordination_runner import make_coordinated_subject, save_coordinated_checkpoint
from coordination03.evaluate import HORIZON, PHASES, distance, impulse_controls

SEED = 84004


def follow(directory, checkpoint, scoring, probing):
    subject, _, _, coord, world = make_coordinated_subject(directory, SEED, checkpoint_id=checkpoint)
    try:
        initial = world.state()
        coord.cfg.update(use_memory=scoring, active_probe=probing)
        steps = []
        for _ in range(HORIZON):
            action = subject.step().action
            steps.append(dict(action=action, ranked=coord.last["ranked"],
                              reason=coord.last["selection_reason"], distance=distance(world)))
        assert not any(m.last_error for m in subject.registry)
        return initial, steps
    finally:
        subject.close()


def evaluate(directory):
    subject, _, _, coord, world = make_coordinated_subject(
        directory, SEED, phases=PHASES, observed_wait=True)
    trials, forks = [], {}
    try:
        for trial in range(1, 33):
            assert coord.pending is None
            world.p[:] = (32, 39)
            world.v[:] = (-2.5 if trial <= 12 else 2.5, 0)
            world.tracker.reset()
            if trial in (10, 13, 20, 29):
                ck = save_coordinated_checkpoint(subject, world, f"trial {trial}")
                forks[trial] = (ck.checkpoint_id, ck.sha256)
            initial = world.state()
            controls = impulse_controls(world)
            action = subject.step().action
            tid = coord.pending["tid"]
            decision = coord.last.copy()
            assert distance(world) == controls[action][0]
            # Consume the next frame. The forced flush has no coordinator
            # pending transition and therefore cannot supply a WAIT baseline.
            subject.step(forced_action="WAIT")
            record = next(x for x in reversed(subject.memory.working) if x.get("tid") == tid)
            rules = subject.memory.semantic.snapshot()["rules"].get(decision["experience_scope"], {})
            trials.append(dict(trial=trial, initial=initial, actual=action, decision=decision,
                               experience=record, rules=rules,
                               true_net=controls["WAIT"][0]-controls[action][0],
                               wait16=controls["WAIT"]))
        assert not any(m.last_error for m in subject.registry)
    finally:
        subject.close()
    pairs = []
    for trial, (ck_id, digest) in forks.items():
        paths = {}
        row = trials[trial-1]
        for arm, scoring, probing in (("full", True, True), ("probe_only", False, True),
                                      ("neither", False, False)):
            initial, path = follow(directory, ck_id, scoring, probing)
            assert initial == row["initial"]
            paths[arm] = path
        assert paths["full"][0]["action"] == row["actual"]
        assert paths["probe_only"][0]["action"] == row["decision"]["chosen_without_memory"]
        means = {arm: mean(x["distance"] for x in path) for arm, path in paths.items()}
        means["wait"] = mean(row["wait16"])
        pairs.append(dict(trial=trial, sha256=digest, paths=paths, means=means))
    return dict(seed=SEED, horizon=HORIZON, trials=trials, pairs=pairs)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        try:
            result = evaluate(Path(directory))
        finally:
            logging.shutdown()
    Path(__file__).with_name("paired.json").write_text(json.dumps(result, indent=2), encoding="utf8")
