"""Checkpoint/restart verification for COORDINATION-02A gate state."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from christus.coordination_runner import (make_coordinated_subject,
                                          save_coordinated_checkpoint)

OUT = Path(__file__).resolve().parent
SCOPE = "coord02/contact/0/0/0/0"


def preds():
    p = np.zeros((5, 5, 4), dtype=np.float64)
    p[:, :, :2] = 0.5
    p[:, 0, 0] += 0.02
    p[:, 1, 0] -= 0.02
    return p


def main() -> None:
    run = OUT / "checkpoint_run"
    subject, predictor, readout, coord, world = make_coordinated_subject(
        run, 84003, reality_gate=True)
    try:
        for step in range(1, 4):
            subject.memory.semantic.record_evidence(
                SCOPE, "PUSH_RIGHT", 1.0, step=step,
                source="coordination.observed")
        before, conf = coord._experience_scores(subject, SCOPE, preds())
        ck = save_coordinated_checkpoint(subject, world, "02a gate checkpoint")
        rules_before = subject.memory.semantic.snapshot()
        pending_before = json.loads(json.dumps(coord.pending))
        subject.close()
        subject = None
        subject2, _p2, _r2, coord2, _w2 = make_coordinated_subject(
            run, 84003, restore=True, reality_gate=True)
        try:
            after, conf2 = coord2._experience_scores(subject2, SCOPE, preds())
            result = {
                "status": "PASS" if np.allclose(before, after) else "FAIL",
                "checkpoint": str(ck.path),
                "checkpoint_sha256": ck.sha256,
                "score_before": before.tolist(),
                "score_after": after.tolist(),
                "confidence_before": conf.tolist(),
                "confidence_after": conf2.tolist(),
                "rules_equal": rules_before == subject2.memory.semantic.snapshot(),
                "rules_after": subject2.memory.semantic.snapshot(),
                "pending_equal": json.loads(json.dumps(coord2.pending)) == pending_before,
                "gate_after": bool(coord2.cfg["memory_reality_gate"]),
            }
            (OUT / "checkpoint_restore.json").write_text(
                json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8")
            print(json.dumps({"status": result["status"],
                              "score_before": before.tolist(),
                              "score_after": after.tolist(),
                              "gate_after": result["gate_after"]},
                             ensure_ascii=False, indent=2))
        finally:
            subject2.close()
    finally:
        if subject is not None:
            subject.close()


if __name__ == "__main__":
    main()
