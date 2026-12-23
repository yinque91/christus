"""Formal E01/E02 causal self-modeling run on the 32 inherited seeds."""
from __future__ import annotations

import hashlib
import json
import sys
import time
import zipfile
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
sys.path[:0] = [
    str(_ROOT),
    str(_ROOT.parent.parent / "Affect09" / "deps"),
    str(Path.home() / "Documents" / "deepseek-harness" / "default-workspace"
        / "WPHR" / ".venv" / "Lib" / "site-packages"),
]

import numpy as np

from causal5 import metrics, run_causal_seed
from restore4 import parent4, past
from study import blocked, parents

ROOT = _ROOT
DEST = Path("RESEARCH_ROOT/CHRISTUS_CIRP12_20261221_evidence")


def sha(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def scalar(rows):
    out = []
    for row in rows:
        out.append({
            k: (v.tolist() if isinstance(v, np.ndarray) else v)
            for k, v in row.items()
            if k not in ("pair", "post")
        })
    return out


def save_arrays(path: Path, rows):
    arrays = {}
    for i, row in enumerate(rows):
        arrays[f"pair_{i}"] = np.asarray(row["pair"], dtype=np.uint8)
        arrays[f"post_{i}"] = np.asarray(row["post"], dtype=np.uint8)
        arrays[f"action_{i}"] = np.asarray(row["action"], dtype=np.int16)
        arrays[f"executed_{i}"] = np.asarray(row["executed"], dtype=np.int8)
        arrays[f"issued_{i}"] = np.asarray(row["issued"], dtype=np.int16)
        arrays[f"p_{i}"] = np.asarray(row["p"], dtype=float)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        import io
        for key, value in arrays.items():
            buf = io.BytesIO()
            np.save(buf, value, allow_pickle=False)
            z.writestr(key + ".npy", buf.getvalue())


def main():
    DEST.mkdir(exist_ok=True)
    outdir = DEST / "causal5"
    outdir.mkdir(exist_ok=True)
    protocol = json.loads((ROOT / "protocol5.json").read_text(encoding="utf-8"))
    assert protocol["code"]["causal5.py"] == sha(ROOT / "causal5.py")
    assert protocol["code"]["phase5_causal.py"] == sha(Path(__file__))
    base = parents()
    seeds = protocol["seeds"]
    all_e01 = []
    all_e02 = []
    all_ret = []
    twins = []
    old_conf = []
    seed_records = []
    for seed in seeds:
        index = outdir / f"{seed}.json"
        archive = outdir / f"{seed}.zip"
        if index.exists():
            row = json.loads(index.read_text(encoding="utf-8"))
            assert row["sha"] == sha(archive)
            seed_records.append(row)
            continue
        p, s = parent4(seed, base)
        z = past(seed, "agency3")
        cases = json.loads(z.read("agency.json"))
        twin_cases = [c for c in cases if c["case"] == 1]
        result = run_causal_seed(p, seed, twin_cases)
        e01 = result.pop("e01_rows")
        e02 = result.pop("e02_rows")
        ret = result.pop("e02_retention_rows")
        record = {
            "seed": seed,
            "e01": result["e01"],
            "e02_full": result["e02_full"],
            "e02_retention": result["e02_retention"],
            "counterfactual_error": result["counterfactual_error"],
            "twins": result["twins"],
            "e01_scalar": scalar(e01),
            "e02_scalar": scalar(e02),
            "retention_scalar": scalar(ret),
            "llm": len(blocked),
        }
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
            pass
        save_arrays(archive, e01)
        # Append E02 arrays into the same archive.
        with zipfile.ZipFile(archive, "a", zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
            import io
            for i, row in enumerate(e02):
                for key in ("pair", "post"):
                    buf = io.BytesIO()
                    np.save(buf, np.asarray(row[key], dtype=np.uint8), allow_pickle=False)
                    zf.writestr(f"e02_{key}_{i}.npy", buf.getvalue())
            for i, row in enumerate(ret):
                buf = io.BytesIO()
                np.save(buf, np.asarray(row["p"], dtype=float), allow_pickle=False)
                zf.writestr(f"ret_p_{i}.npy", buf.getvalue())
        row = {
            "seed": seed,
            "sha": sha(archive),
            "seconds": None,
            "e01": result["e01"],
            "e02_full": result["e02_full"],
            "e02_retention": result["e02_retention"],
            "counterfactual_error": result["counterfactual_error"],
            "llm": len(blocked),
        }
        index.write_text(
            json.dumps(row, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        seed_records.append(row)
        all_e01.extend(e01)
        all_e02.extend(e02)
        all_ret.extend(ret)
        twins.extend(result["twins"])
        old = json.loads((ROOT / "twins4.json").read_text(encoding="utf-8"))["rows"]
        old_conf.extend(r for r in old if r["seed"] == seed)
        print("seed", seed, "e01", result["e01"]["brier"], "twins", len(result["twins"]), flush=True)

    assert not blocked
    report = {
        "seeds": seeds,
        "e01": metrics([{**r} for r in all_e01]),
        "e02_full": metrics([{**r, "p": r["p_cf"]} for r in all_e02]),
        "e02_retention": metrics(all_ret),
        "counterfactual_error": float(
            np.mean([r["counterfactual_error"] for r in seed_records])
        ),
        "twins": {
            "n": len(twins),
            "mean_p_self": float(np.mean([r["p"] for r in twins])),
            "mean_confidence": float(np.mean([r["confidence"] for r in twins])),
            "wrong90": int(sum(r["confidence"] >= 0.9 for r in twins)),
            "at_indifference": int(sum(abs(r["p"] - 0.5) < 1e-12 for r in twins)),
            "old_mean_confidence": float(
                np.mean([max(r["confidence"], 1 - r["confidence"]) for r in old_conf])
            ),
            "old_errors": int(sum(bool(r["external_wrong"]) for r in old_conf)),
        },
        "seed_records": seed_records,
        "llm": len(blocked),
        "code": protocol["code"],
    }
    (ROOT / "CAUSAL_MODEL_V.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(json.dumps({k: report[k] for k in ("e01", "e02_full", "e02_retention", "twins")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
