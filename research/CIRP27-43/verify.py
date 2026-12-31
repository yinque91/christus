"""Check the released tables with Python 3.9+."""
from pathlib import Path
import json
import hashlib

root = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError("Run without -O")
for line in (root / "SHA256SUMS").read_text().splitlines():
    digest, name = line.split("  ")
    assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest, name
data = json.loads((root / "results.json").read_text())
pairs = [p for p in data["pairs"] if not p["exploratory"]]
assert len(pairs) == 6
for field in ("tiles", "supply", "peer"):
    count = sum(abs(p[field][0] - p[field][1]) > 1e-8 for p in pairs)
    print(field, count, "/", len(pairs))
    assert count == 3
delta = [p["reserve"][0] - p["reserve"][1] for p in pairs]
assert [sum(v > 1e-8 for v in delta), sum(v < -1e-8 for v in delta)] == [1, 2]
episodes = data["episodes"]
assert len(episodes) == 5 and sum(e[1] - e[0] + 1 for e in episodes) == 422
assert all(e[2] == 0 and e[3] < 0 for e in episodes)
tests = {(t["scene"], t["arm"]): t["objectEnergy"] for t in data["tests"]}
assert len(tests) == 63
for step in ("31932", "32768", "35072"):
    row = [tests["home", a + step] for a in "AB"]
    print(step, *row)
    assert all((x > 0) == (step == "32768") for x in row)
assert all(tests[s, a + "32768"] < 0 for s in ("swap4", "swap5") for a in "AB")
print("Verified all summary checks.")
