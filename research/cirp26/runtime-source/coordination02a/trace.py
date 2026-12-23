"""Minimal deterministic trace for COORDINATION-02A.

Three contact trials form real outcomes through the existing Subject, then the
same visible state is evaluated with memory on/off. This is a directed trace,
not a seed sweep and not a formal experiment.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np

from christus.coordination_runner import make_coordinated_subject, save_coordinated_checkpoint
from christus03.world import PhaseSpec

OUT = Path(__file__).resolve().parent
RUN = OUT / "run_s84001"
TRACE = OUT / "trace.jsonl"
CHECKPOINT = OUT / "checkpoint.json"


def _set_state(world, x=36.0, y=32.0, vx=0.0, vy=0.0):
    world.p[:] = (x, y)
    world.v[:] = (vx, vy)
    world.tracker.reset()
    return world.observe()


def _set_predictor_obs(predictor, obs):
    values = list(obs.values)
    meta = dict(obs.meta)
    predictor.current_obs = np.array([
        float(values[0]), float(values[1]), float(values[3]), float(values[4]),
        1.0 if meta.get("visible", False) else 0.0,
        min(float(meta.get("age_since_seen", 0.0)), 20.0) / 10.0,
        float(meta.get("contact_estimate", 0.0)), 1.0,
    ], dtype=np.float64)
    predictor.current_visible = bool(meta.get("visible", False))
    predictor.current_meta = meta


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    subject, predictor, readout, coord, world = make_coordinated_subject(
        RUN, 84001, reality_gate=True,
        phases=[PhaseSpec("contact", 0, 100, "S1")])
    trials = []
    try:
        for trial in range(4):
            obs = _set_state(world)
            _set_predictor_obs(predictor, obs)
            coord.current_values = list(obs.values)
            coord.current_meta = dict(obs.meta)
            result = subject.step()
            # Consume the next frame so the transition gets its real outcome.
            subject.step(forced_action="WAIT")
            trials.append({
                "trial": trial + 1,
                "chosen": result.action,
                "visible": bool(obs.meta.get("visible")),
                "scope": coord._scope(),
                "action": coord.last.get("chosen"),
                "without_memory": coord.last.get("chosen_without_memory"),
            })
        subject.flush_events()
        with sqlite3.connect(str(subject.config.resolve_path("paths.database"))) as db:
            events = [json.loads(row[0]) for row in db.execute(
                "select payload from events order by timestamp,seq")]
        experiences = [e["observation"] for e in events if e.get("modality") == "experience"]
        decisions = [e["observation"] for e in events if e.get("modality") == "decision"]
        with TRACE.open("w", encoding="utf8") as f:
            for e in events:
                if e.get("event_type") in ("observation", "action", "outcome",
                                            "prediction", "internal"):
                    payload = e.get("observation") or e.get("actual_outcome") or {}
                    f.write(json.dumps({
                        "event_id": e.get("event_id"), "step": e.get("step"),
                        "type": e.get("event_type"), "modality": e.get("modality"),
                        "prediction_error": e.get("prediction_error"),
                        "observation": payload,
                    }, ensure_ascii=False) + "\n")

        # Same observable state, memory on/off. This is a counterfactual gate
        # check, not a replayed old run.
        obs = _set_state(world)
        _set_predictor_obs(predictor, obs)
        coord.current_values = list(obs.values)
        coord.current_meta = dict(obs.meta)
        coord.cfg["use_memory"] = True
        subject.clock.step += 1
        coord.action(subject)
        on = {"chosen": coord.last["chosen"],
              "scores": coord.last["scores"],
              "memory": coord.last["contributions"]["memory"],
              "memory_gate_meta": coord.last["memory_gate_meta"]}
        coord.cfg["use_memory"] = False
        subject.clock.step += 1
        coord.action(subject)
        off = {"chosen": coord.last["chosen"],
               "scores": coord.last["scores"],
               "memory": coord.last["contributions"]["memory"]}
        ck = save_coordinated_checkpoint(subject, world, "coordination02a trace")
        rules = subject.memory.semantic.snapshot()
        CHECKPOINT.write_text(json.dumps({
            "checkpoint": str(ck.path), "sha256": ck.sha256,
            "step": ck.step, "rules": rules,
            "experiences": len(experiences), "decisions": len(decisions),
            "memory_on": on, "memory_off": off,
        }, ensure_ascii=False, indent=2), encoding="utf8")
        (OUT / "trace_summary.json").write_text(json.dumps({
            "seed": 84001, "trials": trials,
            "experience_events": len(experiences),
            "decision_events": len(decisions),
            "rules": rules,
            "memory_on": on, "memory_off": off,
            "checkpoint": str(ck.path), "checkpoint_sha256": ck.sha256,
        }, ensure_ascii=False, indent=2), encoding="utf8")
        print(json.dumps({"experiences": len(experiences), "decisions": len(decisions),
                          "memory_on": on["chosen"], "memory_off": off["chosen"],
                          "memory_changed_scores": on["memory"] != off["memory"]},
                         ensure_ascii=False, indent=2))
    finally:
        subject.close()


if __name__ == "__main__":
    main()
