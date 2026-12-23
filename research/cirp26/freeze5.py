"""Freeze the E01/E02 protocol before the formal CIRP12 causal run."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def sha(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def main():
    protocol = {
        "title": "CHRISTUS-CIRP12 Phase V / AUTONOMOUS COGNITIVE DEVELOPMENT & CAUSAL SELF-MODELING",
        "stage": "E01/E02 formal protocol",
        "time": time.time(),
        "seeds": list(range(96021, 96053)),
        "inheritance": {
            "branch": "CIRP12",
            "parent": "AMD01",
            "subject_step": 4549,
            "entries": 3596,
            "parent_seal": sha(ROOT / "seal4.json"),
            "inheritance_manifest": sha(ROOT / "inheritance5.json"),
            "parent_admission": json.loads(
                Path("RESEARCH_ROOT/CHRISTUS_AMD01_20261221_evidence/admission4.json").read_text(
                    encoding="utf-8"
                )
            ),
        },
        "design": {
            "E01": {
                "classes": ["A self success", "B self execution failure", "C blocked by environment", "D external independent same visible result"],
                "matched": "same pre/post images for A/D and B/C; same action; receipt is observable; fixed step cost; no cause labels",
                "training": "8 trials * 4 classes + 32 passive external probes per seed",
                "test": "4 trials * 4 classes per seed; frozen model",
                "model_observables": ["issued", "executed", "predicted action effect", "pixel displacement"],
                "no_labels": True,
                "external_probes": "issued=0 passive observations, never labeled as self/external in the model",
            },
            "E02": {
                "counterfactual": "16 probes (4 actions x 4 states): same state with and without action; difference used to update self effect",
                "test": "4 trials * 4 classes in a fixed-effect environment; frozen learned self effect",
                "retention": "20 neutral passive events after training, then repeat the 16 test events",
                "no_labels": True,
            },
            "twins_recheck": "320 Phase III case-1 external twins, observationally identical to their self twins; correct behavior is uncertainty, not forced attribution",
        },
        "primary": [
            "E01 binary self-cause Brier and calibration; wrong-high-confidence count",
            "E02 counterfactual effect error and retention; binary self-cause calibration",
            "320 twin recheck: mean confidence, wrong90, fraction at indifference",
        ],
        "secondary": [
            "per-class posterior means A/B/C/D",
            "E01/E02 accuracy at 0.5 threshold",
            "per-seed seeds and raw image archive",
        ],
        "exclusion": "none; failed/indeterminate events retained",
        "llm": 0,
        "code": {
            "causal5.py": sha(ROOT / "causal5.py"),
            "phase5_causal.py": sha(ROOT / "phase5_causal.py"),
        },
        "evidence": "RESEARCH_ROOT/CHRISTUS_CIRP12_20261221_evidence",
    }
    (ROOT / "protocol5.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print("frozen", protocol["code"])


if __name__ == "__main__":
    main()
