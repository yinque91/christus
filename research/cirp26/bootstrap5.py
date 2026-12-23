"""Create the CIRP12 branch from the immutable AMD01 snapshot.

No source archive is changed.  Only this branch's own live checkpoint paths and
an inheritance manifest are written.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent / "AMD01"
SOURCE = ROOT.parent


def sha(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def main() -> None:
    # The copied live subject checkpoint table still points at AMD01.
    db = ROOT / "live" / "subject" / "storage" / "wphr.db"
    with sqlite3.connect(db) as con:
        con.execute(
            "UPDATE checkpoints SET path=replace(path, ?, ?)",
            (str(PARENT), str(ROOT)),
        )
        assert con.execute("PRAGMA quick_check").fetchone()[0] == "ok"

    # The unified state stores the current CIRP core checkpoint path as well.
    unified_path = ROOT / "live" / "unified_subject.json"
    unified = json.loads(unified_path.read_text(encoding="utf-8"))
    cirp = unified["self_state"]["self_model"]["cirp10"]
    cirp["path"] = str(cirp["path"]).replace(str(PARENT), str(ROOT))
    assert Path(cirp["path"]).is_file()
    assert sha(Path(cirp["path"])) == cirp["sha"]
    unified_path.write_text(
        json.dumps(unified, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    # The 32 paired Phase V parents are the 32 Phase IV parent identities.
    protocol = json.loads((ROOT / "protocol4.json").read_text(encoding="utf-8"))
    parent_evidence = Path("RESEARCH_ROOT/CHRISTUS_AMD01_20261221_evidence")
    rows = {}
    for seed in protocol["seeds"]:
        rel = f"formal4/{seed}.json"
        row = json.loads((parent_evidence / rel).read_text(encoding="utf-8"))
        rows[str(seed)] = {
            "seed": seed,
            "formal4_index": rel,
            "formal4_archive": row["file"],
            "formal4_sha": row["sha"],
            "seal": row["seal"],
        }
    manifest = {
        "subject": unified["subject_id"],
        "step": 4549,
        "entries": 3596,
        "parent_branch": "AMD01",
        "parent_seal": sha(ROOT / "seal4.json"),
        "parent_unified": "live/unified_subject.json",
        "parent_ledger": "live/long02.db",
        "seeds": rows,
        "phase4_admission": json.loads(
            (parent_evidence / "admission4.json").read_text(encoding="utf-8")
        ),
    }
    (ROOT / "inheritance5.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(
        "CIRP12 bootstrap:",
        "subject", manifest["subject"],
        "step", manifest["step"],
        "entries", manifest["entries"],
        "seeds", len(rows),
        "cirp_path", cirp["path"],
    )


if __name__ == "__main__":
    main()
