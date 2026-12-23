"""E06 internal-state persistence / E07 state-conditioned choice probe."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
sys.path[:0] = [
    str(_ROOT),
    str(_ROOT.parent.parent / "Affect09" / "deps"),
    str(Path.home() / "Documents" / "deepseek-harness" / "default-workspace"
        / "WPHR" / ".venv" / "Lib" / "site-packages"),
]

import numpy as np

from restore4 import parent4
from study import blocked, parents
from world2 import Bench


def state(p):
    return np.concatenate([
        np.asarray(p.b.reg.project(), dtype=float),
        np.asarray(p.b.net.z, dtype=float).ravel(),
        np.asarray(p.b.core, dtype=float).ravel(),
        np.asarray(p.c.h, dtype=float).ravel(),
    ])


def run_seed(p, seed):
    stim = copy.deepcopy(p)
    ctrl = copy.deepcopy(p)
    # 12 novel-enough stimuli, then 12 neutral events; control gets 24 neutral.
    for j in range(12):
        pair = Bench(seed, 2, 4000 + j).sample()
        stim.observe(pair, False)
    for j in range(12):
        pair = Bench(seed, 0, 5000 + j).sample()
        stim.observe(pair, False)
        ctrl.observe(pair, False)
    for j in range(12):
        pair = Bench(seed, 0, 4000 + j).sample()
        ctrl.observe(pair, False)

    s = state(stim)
    c = state(ctrl)
    dist = float(np.linalg.norm(s - c) / max(1.0, np.linalg.norm(c)))
    probes = []
    changes = 0
    for j in range(12):
        pair = Bench(seed, 0, 6000 + j).sample()
        a = stim.observe(pair, True)[5]
        b = ctrl.observe(pair, True)[5]
        probes.append((int(a), int(b)))
        changes += int(a != b)
    return {
        "seed": seed,
        "state_distance": dist,
        "choice_changes": changes,
        "probes": probes,
        "llm": len(blocked),
    }


def main():
    base = parents()
    rows = []
    for seed in range(96021, 96053):
        p, s = parent4(seed, base)
        rows.append(run_seed(p, seed))
        print(seed, round(rows[-1]["state_distance"], 4), rows[-1]["choice_changes"], flush=True)
    assert not blocked
    report = {
        "seeds": [r["seed"] for r in rows],
        "state_distance_mean": float(np.mean([r["state_distance"] for r in rows])),
        "state_distance_sd": float(np.std([r["state_distance"] for r in rows])),
        "choice_changes": int(sum(r["choice_changes"] for r in rows)),
        "probes": int(sum(len(r["probes"]) for r in rows)),
        "rows": rows,
        "llm": len(blocked),
    }
    (Path(__file__).resolve().parent / "STATE_V.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(json.dumps({k: report[k] for k in ("state_distance_mean", "state_distance_sd", "choice_changes", "probes")}, indent=1))


if __name__ == "__main__":
    main()
