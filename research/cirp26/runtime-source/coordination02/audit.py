"""Read-only reduction of the archived run. Run from repository root."""
import csv
import hashlib
import json
import sqlite3
from collections import Counter
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
archive = here.parent / "results/christus_coordination_01/COORD/s72000"
# Verify all ten archived run artifacts against the original file manifest.
for line in (archive.parents[1] / "SHA256SUMS.txt").read_text(encoding="utf-8-sig").splitlines():
    digest, name, size = line.split()
    if "/COORD/s72000/" in name:
        data = (here.parent / name).read_bytes()
        assert len(data) == int(size) and hashlib.sha256(data).hexdigest() == digest, name

def rows(name):
    with (archive / name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

contrib, conflicts = rows("CONTRIBUTIONS.csv"), rows("CONFLICTS.csv")
logs = [json.loads(line) for line in (archive / "events.jsonl").read_text(encoding="utf8").splitlines()]
db = sqlite3.connect((archive / "storage/wphr.db").resolve().as_uri() + "?immutable=1", uri=True)
events = Counter(dict(db.execute("select event_type,count(*) from events group by event_type")))
outcomes = dict(db.execute("select step,payload from events where event_type='outcome'"))
with np.load(next(archive.rglob("*.npz"))) as ck:
    meta = json.loads(str(ck["__meta__"]))
rules = meta["extra"]["memory"]["semantic"]["rules"]
counts = Counter()
with (here/"audit_candidates.csv").open("w", encoding="utf8", newline="") as f:
    writer = csv.writer(f)
    modules = "world cognitive affect memory volition concept".split()
    writer.writerow(["step","action","pred_distance","disagreement",*modules,"total"])
    for c,k,row in zip(contrib, conflicts, logs, strict=True):
        step = int(c["step"])
        assert step == int(k["step"]) == row["step"]
        last = row["coordination"]["last"]
        scores = json.loads(k["scores"])
        assert scores == last["scores"]
        parts = {m:json.loads(c[m]) for m in modules}
        assert last["contributions"] == parts
        assert json.loads(outcomes[step])["actual_outcome"]["reward"] == 0
        for i,(action,total) in enumerate(scores.items()):
            writer.writerow([step,action,last["predicted_distance"][i],last["disagreement"][i],
                             *(parts[m][i] for m in modules),total])
        counts["world_"+list(scores)[np.argmax(parts["world"])]] += 1
        counts["memory_active"] += max(parts["memory"]) > 0
        counts["cognitive_active"] += max(parts["cognitive"]) > 0
        counts["right_of_anchor_visible"] += row["visible"] and row["obs_x"] > .5
        for m in modules:
            counts["winner_changed_without_"+m] += np.argmax(np.array(list(scores.values()))-parts[m]) != 2
print(events, counts, rules)
