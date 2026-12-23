"""Read-only body-error audit for COORDINATION-02A."""
from __future__ import annotations

import json
from pathlib import Path

from christus03.world import BallWorld, smoke_phases

OUT = Path(__file__).resolve().parent


def main() -> None:
    world = BallWorld(seed=84002, phases=smoke_phases(84002))
    observed = world.observe()
    result = world.execute("WAIT")
    truth = world.ground_truth()
    report = {
        "audit": "COORDINATION-02A body error",
        "status": "BLOCKED",
        "code": "BODY-ERROR NOT YET CAUSALLY CONNECTED",
        "reason": (
            "BallWorld has a fixed pusher at (32,32); the subject has no "
            "predicted body displacement or actual body displacement. The only "
            "observable motion is the ball. Adding a body error would require a "
            "new body model, which is outside COORDINATION-02A and would be "
            "fabricated data."
        ),
        "attributes": {
            "has_body": hasattr(world, "body"),
            "has_pred_body": hasattr(world, "pred_body"),
            "has_actual_body": hasattr(world, "actual_body"),
            "has_body_error": hasattr(world, "body_error"),
        },
        "observation_keys": sorted((observed.meta or {}).keys()),
        "result_info_keys": sorted((result.info or {}).keys()),
        "ground_truth_keys": sorted(truth.keys()),
        "body_in_observation": "body" in json.dumps(observed.to_payload()),
        "body_in_result": "body" in json.dumps(result.to_payload()),
        "ground_truth_body": "body" in truth,
    }
    (OUT / "body_audit.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
