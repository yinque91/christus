"""Phase V replication of the Phase IV M/R/K/core causal cuts."""
from __future__ import annotations

import copy
import json
import sys
import time
import zipfile
from pathlib import Path
from statistics import mean

_ROOT = Path(__file__).resolve().parent
sys.path[:0] = [
    str(_ROOT),
    str(_ROOT.parent.parent / "Affect09" / "deps"),
    str(Path.home() / "Documents" / "deepseek-harness" / "default-workspace"
        / "WPHR" / ".venv" / "Lib" / "site-packages"),
]

import numpy as np

from channels4 import learn4, choices, probs, stream
from perform4 import DEST as _PARENT_DEST
from restore4 import parent4
from study import blocked, parents
from clone4 import read4, sha4, write4

ROOT = Path(__file__).resolve().parent
DEST = Path("RESEARCH_ROOT/CHRISTUS_CIRP12_20261221_evidence")
PARENT_EVIDENCE = Path("RESEARCH_ROOT/CHRISTUS_AMD01_20261221_evidence")


def source4(n):
    folder = PARENT_EVIDENCE / "formal4"
    idx = read4(folder / f"{n}.json")
    assert idx["seal"] == sha4(ROOT / "seal4.json") and not idx["llm"]
    assert sha4(folder / idx["file"]) == idx["sha"]
    return zipfile.ZipFile(folder / idx["file"])


def main():
    outdir = DEST / "channels5"
    outdir.mkdir(exist_ok=True)
    base = parents()
    seeds = read4(ROOT / "protocol4.json")["seeds"]
    rows = []
    for seed in seeds:
        item_path = outdir / f"{seed}.json"
        if item_path.exists():
            item = read4(item_path)
            assert sha4(outdir / item["file"]) == item["sha"]
            rows.append(item["cuts"])
            continue
        before = time.time()
        parent = parent4(seed, base)
        path = outdir / f"{seed}-{time.time_ns()}.zip"
        cuts = {}
        with source4(seed) as z, zipfile.ZipFile(
            path, "x", zipfile.ZIP_DEFLATED, compresslevel=1
        ) as out:
            learn = stream(z, "learn")
            tests = stream(z, "novel")
            truth = json.loads(z.read("novel/oracle.json"))
            old = json.loads(z.read("arms/A/train.json"))
            stored = json.loads(z.read("arms/A/test.json"))

            def loss(results):
                return mean(
                    (r - v["role"]) ** 2
                    for r, v in zip(probs(results), truth)
                    if v["kind"] != "C"
                )

            for cut in ("full", "M", "R", "K", "core", "short"):
                u, v, t, internals = learn4(
                    parent, learn, tests, cut, seed, out
                )
                if cut == "full":
                    ref = t
                    refint = internals
                    assert choices(old) == choices(u)
                    assert choices(stored) == choices(v)
                    assert len(ref) == len(t)
                cuts[cut] = {
                    "training_flips": sum(
                        a != b for a, b in zip(choices(old), choices(u))
                    ),
                    "held_flips": sum(
                        a != b for a, b in zip(choices(stored), choices(v))
                    ),
                    "Brier": loss(v),
                    "final_changed": t[-1] != ref[-1],
                    "changes": sum(a != b for a, b in zip(t, ref)),
                    "internal": float(
                        np.mean(np.abs(np.asarray(refint) - np.asarray(internals)))
                    ),
                }
        assert not blocked
        record = {
            "seed": seed,
            "file": path.name,
            "sha": sha4(path),
            "cuts": cuts,
            "seconds": time.time() - before,
            "llm": len(blocked),
        }
        write4(item_path, record)
        rows.append(cuts)
        print(seed, cuts["full"]["Brier"], round(time.time() - before, 2), flush=True)
    report = {
        c: {k: mean(q[c][k] for q in rows) for k in rows[0][c]}
        for c in rows[0]
    }
    report["inherited_phase4"] = json.loads(
        (PARENT_EVIDENCE / "channels4" / "summary.json").read_text(encoding="utf-8")
    )
    report["seeds"] = seeds
    report["llm"] = len(blocked)
    (ROOT / "CHANNEL_ABLATION_V.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
