"""Write a SHA-256 snapshot manifest for the CIRP12 branch and its evidence."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEST = Path("RESEARCH_ROOT/CHRISTUS_CIRP12_20261221_evidence")


def sha(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def files(root: Path):
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if "__pycache__" in path.parts or path.suffix in (".lock",) or path.name.endswith(("-shm", "-wal")):
            continue
        yield path


def main():
    entries = {}
    for path in files(ROOT):
        if path.name == "SHA256SUMS_V.txt":
            continue
        entries["branch/" + path.relative_to(ROOT).as_posix()] = sha(path)
    for path in files(DEST):
        entries["evidence/" + path.relative_to(DEST).as_posix()] = sha(path)
    lines = [f"{digest}  {name}" for name, digest in entries.items()]
    (ROOT / "SHA256SUMS_V.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (ROOT / "SNAPSHOT_V.json").write_text(
        json.dumps(
            {
                "time": time.time(),
                "files": len(entries),
                "branch": str(ROOT),
                "evidence": str(DEST),
                "manifest": "SHA256SUMS_V.txt",
            },
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )
    print("snapshot", len(entries), "files")


if __name__ == "__main__":
    main()
