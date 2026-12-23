"""Freeze the E03/E04 method-space addendum."""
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
        "title": "CIRP12 Phase V E03/E04 method-space addendum",
        "time": time.time(),
        "seeds": list(range(96021, 96053)),
        "design": {
            "old_dsl": "add, subtract, mean, max, min over five visible numeric features",
            "expanded_dsl": "old DSL plus generic product",
            "target": "x0 * x1; target relation is not named to the search",
            "A": "expanded DSL, validation selection",
            "B": "old DSL, validation selection",
            "C": "old DSL, random proposal",
            "D": "expanded DSL, random proposal (no validation)",
            "primary": "held-out test MSE after selection; structure counts",
            "novelty": "structural new operator required, not merely reordering",
            "transfer": "new seed/scale/noise; same feature semantics",
            "expected_limit": "feature-semantic permutation is not claimed to transfer",
        },
        "code": {"methodspace5.py": sha(ROOT / "methodspace5.py")},
        "llm": 0,
    }
    (ROOT / "protocol5_methods.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print("frozen", protocol["code"])


if __name__ == "__main__":
    main()
