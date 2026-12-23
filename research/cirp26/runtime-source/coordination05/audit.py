"""Read the 04 archive. Reapply affect arbitration to six-decimal contributions."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def resolve(parts, memory):
    base = np.array(parts["world"]) + parts["cognitive"]
    no_affect = base + parts["volition"] + parts["concept"] + memory
    full = no_affect + parts["affect"]
    return full if full.argmax() in (base.argmax(), no_affect.argmax()) else no_affect


def audit():
    archive = json.loads((HERE.parent/"coordination04/paired.json").read_text(encoding="utf8"))
    rows = []
    for trial in archive["trials"]:
        d = trial["decision"]
        parts = d["contributions"]
        names = list(d["scores"])
        on = resolve(parts, parts["memory"])
        off = resolve(parts, 0)
        assert names[on.argmax()] == d["ranked"]
        np.testing.assert_allclose(on, list(d["scores"].values()), atol=4e-6, rtol=0)
        rows.append(dict(trial=trial["trial"], confidence=d["confidence_by_action"][1],
                         left_memory=parts["memory"][1], scores_on=on.tolist(), scores_off=off.tolist(),
                         ranked_on=names[on.argmax()], ranked_off=names[off.argmax()],
                         gap_off=float(np.sort(off)[-1]-np.sort(off)[-2]),
                         gap_on=float(np.sort(on)[-1]-np.sort(on)[-2]),
                         chosen=d["chosen"], chosen_off=d["chosen_without_memory"],
                         reason=d["selection_reason"]))
    return rows


if __name__ == "__main__":
    (HERE/"audit.json").write_text(json.dumps(audit(), indent=2), encoding="utf8")
