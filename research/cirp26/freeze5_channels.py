"""Freeze the E05 channel-replication addendum."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def sha(p: Path) -> str:
    with p.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def main():
    protocol = {
        "title": "CIRP12 Phase V E05 channel-ablation replication",
        "time": time.time(),
        "seeds": list(range(96021, 96053)),
        "design": "repeat Phase IV channel cuts on the CIRP12 parent state with identical inputs",
        "cuts": ["full", "M", "R", "K", "core", "short"],
        "primary": "paired descriptive changes in Brier, held flips and final method change",
        "no_llm": True,
        "code": {"channels5.py": sha(ROOT / "channels5.py")},
        "parent_evidence": "RESEARCH_ROOT/CHRISTUS_AMD01_20261221_evidence",
    }
    (ROOT / "protocol5_channels.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print("frozen", protocol["code"])


if __name__ == "__main__":
    main()
