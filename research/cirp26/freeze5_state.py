"""Freeze the E06/E07 state-persistence addendum."""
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
        "title": "CIRP12 Phase V E06/E07 internal-state persistence and choice probe",
        "time": time.time(),
        "seeds": list(range(96021, 96053)),
        "design": "12 domain-2 stimuli then 12 neutral events vs 24 neutral events; 12 matched probes",
        "primary": "state distance after stimulus removal; choice changes on probes",
        "scope": "E06 tests persistence; E07 is limited to state-conditioned choice change, not a preference-formation test",
        "no_llm": True,
        "code": {"state5.py": sha(ROOT / "state5.py")},
    }
    (ROOT / "protocol5_state.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print("frozen", protocol["code"])


if __name__ == "__main__":
    main()
