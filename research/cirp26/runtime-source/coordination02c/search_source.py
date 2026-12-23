"""Find natural SOURCE states for COORDINATION-02C. No memory writes."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from christus.coordination_runner import make_coordinated_subject
from christus03.world import PhaseSpec

OUT = Path(__file__).resolve().parent
STATES = [(x, y) for x in (34, 35, 36, 37, 38) for y in (30, 31, 32, 33, 34)]


def main():
    candidates = []
    for seed in range(84001, 84009):
        for x, y in STATES:
            run = OUT / "source_search" / f"{seed}_{x}_{y}"
            if run.exists():
                shutil.rmtree(run)
            subject, predictor, readout, coord, world = make_coordinated_subject(
                run, seed, reality_gate=True,
                phases=[PhaseSpec("stable", 0, 200, "S1")])
            try:
                world.p[:] = (x, y)
                world.v[:] = (0.0, 0.0)
                world.tracker.reset()
                before = float(np.linalg.norm(world.p - np.array([32.0, 32.0])))
                result = subject.step()
                after = float(np.linalg.norm(world.p - np.array([32.0, 32.0])))
                scope = coord.last.get("experience_scope")
                action = result.action
                subject.step()  # natural consume; experience is formed by Subject
                rule = (subject.memory.semantic.rules.get(scope, {}) or {}).get(action)
                if scope and after < before and rule and rule["support"] > 0:
                    candidates.append({
                        "seed": seed, "p": [x, y], "scope": scope,
                        "action": action, "before": before, "after": after,
                        "rule": rule,
                    })
            finally:
                subject.close()
    (OUT / "source_candidates.json").write_text(
        json.dumps(candidates, ensure_ascii=False, indent=2), encoding="utf8")
    print("candidates", len(candidates))
    for c in candidates:
        print(json.dumps(c, ensure_ascii=False))


if __name__ == "__main__":
    main()
