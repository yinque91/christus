"""Validate the archived directed run without executing the subject again."""
import json
from math import dist, isclose
from pathlib import Path
from statistics import mean

DATA = json.loads(Path(__file__).with_name("paired.json").read_text(encoding="utf8"))


def test_paired_paths_and_metrics():
    h = DATA["horizon"]
    for pair in DATA["pairs"]:
        trial = DATA["trials"][pair["trial"] - 1]
        for arm, expected in (("on", trial["chosen"]), ("off", trial["alternative"])):
            path = pair[arm]
            assert len(path) == h
            assert path[0]["action"] == expected
            assert path[0]["distance"] == trial["controls"][expected][0]
            for point in path:
                assert isclose(dist(point["position"], (32, 32)), point["distance"])
            assert isclose(mean(x["distance"] for x in path), pair["mean_" + arm])
        assert pair["wait"] == trial["controls"]["WAIT"]
        assert isclose(pair["benefit"], pair["mean_off"] - pair["mean_on"])


def test_rule_evidence_across_reversal():
    trials = DATA["trials"]
    assert len(trials) == 24 and len({r["scope"] for r in trials}) == 1
    for i, r in enumerate(trials):
        assert r["initial"]["v"] == ([-2.5, 0] if i < 8 else [2.5, 0])
        assert len(r["controls"]) == 5
        rule = r["rules_after"][r["chosen"]]
        previous = trials[i-1]["rules_after"].get(r["chosen"], {}) if i else {}
        assert rule["support"] - previous.get("support", 0) == int(i < 8)
        assert rule["counter"] - previous.get("counter", 0) == int(i >= 8)
    assert all(r["rules_after"]["PUSH_DOWN"] == trials[8]["rules_after"]["PUSH_DOWN"]
               for r in trials[9:])
    assert trials[-1]["rules_after"]["PUSH_RIGHT"]["counter"] == 15
