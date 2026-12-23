"""Freeze the E07 symmetric action-contingency addendum."""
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
        "title": "CIRP12 Phase V E07 symmetric action-contingency tendency",
        "time": time.time(),
        "seeds": list(range(96021, 96053)),
        "actions": [3, 4],
        "design": "10 alternating training trials with one action producing visible effect and the other none; 6 probes; 6 neutral observations; reverse contingency 10 trials; probes; new-domain probes",
        "no_scalar_reward": True,
        "no_preset_emotion": True,
        "primary": "difference in action-3 selection between counterbalanced contingency groups at formation/maintenance/reversal/transfer",
        "no_llm": True,
        "code": {"tendency5.py": sha(ROOT / "tendency5.py")},
    }
    (ROOT / "protocol5_tendency.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print("frozen", protocol["code"])


if __name__ == "__main__":
    main()
