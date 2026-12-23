"""Independent checks on the stored 05 trial and the read-only 04 reduction."""
import json
from math import dist, isclose
from statistics import mean

from coordination05.audit import HERE, audit, resolve


def test_archive_reduction():
    rows = audit()
    assert rows == json.loads((HERE/"audit.json").read_text())
    assert sum(bool(r["left_memory"]) for r in rows) == 17
    assert all(r["ranked_on"] == r["ranked_off"] and r["chosen"] == r["chosen_off"] for r in rows)


def test_fixed_acquisition_and_matched_rollouts():
    data = json.loads((HERE/"paired.json").read_text())
    history = data["history"]
    actions = ["WAIT"] + ["PUSH_LEFT","PUSH_RIGHT","WAIT","PUSH_UP","PUSH_DOWN","WAIT"] * 2
    assert [r["action"] for r in history] == actions * 2
    confirmed = set()
    origins = {r["tid"]: r for r in history}
    assert len(origins) == len(history)
    for r in history:
        drift = r["drift"]
        for item in drift.get("updates", []):
            assert origins[drift["baseline_tid"]]["action"] == r["action"] == "WAIT"
            assert origins[item["tid"]]["action"] == item["action"]
            assert item["tid"] not in confirmed
            confirmed.add(item["tid"])
    assert len(confirmed) == 16
    pairs = data["pairs"]
    assert [p["history_length"] for p in pairs] == [4,7,10,13,17,20,23,26]
    for p in pairs:
        on, off = p["on"], p["off"]
        assert len(on) == len(off) == 16
        assert len(p["start_digest"]) == 64
        for arm in ("on", "off"):
            path = p[arm]
            for row in path:
                assert isclose(row["distance"], dist(row["pos"], (32,32)))
                assert max(row["scores"], key=row["scores"].get) == row["action"]
            assert isclose(mean(r["distance"] for r in path), p["mean_"+arm])
        assert isclose(p["benefit"], p["mean_off"]-p["mean_on"])
        assert all(not any(r["contributions"]["memory"]) for r in off)
        for a, b in zip(on, off):
            parts = a["contributions"]
            assert all(parts[k] == b["contributions"][k] for k in parts if k != "memory")
            names = list(a["scores"])
            assert names[resolve(parts, 0).argmax()] == b["action"]
            assert names[resolve(parts, parts["memory"]).argmax()] == a["action"]
            if a["action"] != b["action"]:
                break
    assert [p["first_difference"] for p in pairs] == [None]*4 + [1]*4
