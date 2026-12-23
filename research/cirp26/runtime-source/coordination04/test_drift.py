"""Recheck the archived experiment without rerunning it."""
import json
from math import dist, isclose
from pathlib import Path
from statistics import mean

from christus.observed_drift import choose_probe

DATA = json.loads(Path(__file__).with_name("paired.json").read_text(encoding="utf8"))


def test_net_uses_two_actual_visible_waits_and_no_replayed_outcomes():
    by_id = {}
    evidence = set()
    for trial in DATA["trials"]:
        record = trial["experience"]
        tid = record["tid"]
        assert tid not in by_id
        by_id[tid] = trial
        info = record["drift"]
        if "wait" not in info:
            continue
        assert trial["actual"] == record["outcome"]["action"] == "WAIT"
        current = info["wait"]["delta"]
        for axis in range(2):
            assert isclose(current[axis], 64*(record["actual"][axis]-record["observation"][axis]))
        for update in info.get("updates", []):
            old = by_id[info["baseline_tid"]]
            action = by_id[update["tid"]]
            assert old["actual"] == "WAIT"
            assert old["trial"] < action["trial"] < trial["trial"]
            obs = action["experience"]
            assert old["experience"]["scope"] == obs["scope"] == record["scope"]
            delta = old["experience"]["drift"]["wait"]["delta"]
            baseline = [64*obs["observation"][i]+(delta[i]+current[i])/2 for i in range(2)]
            actual = [64*v for v in obs["actual"][:2]]
            net = dist(baseline, (32,32)) - dist(actual, (32,32))
            assert isclose(net, update["net_pixels"])
            assert net * action["true_net"] > 0
            assert update["tid"] not in evidence
            evidence.add(update["tid"])
    abandoned = DATA["trials"][12]["experience"]["drift"]["discarded"]
    assert len(evidence) == 15 and len(abandoned) == 2
    assert evidence.isdisjoint(abandoned)


def test_reversal_retests_and_signed_evidence():
    rows = DATA["trials"]
    assert rows[12]["experience"]["drift"]["retest_actions"] == ["PUSH_LEFT"]
    retests = [r for r in rows if r["decision"]["selection_reason"] == "retest"]
    assert [r["trial"] for r in retests] == list(range(14, 27, 2))
    assert all(r["actual"] == "PUSH_LEFT" for r in retests)
    rule = rows[-1]["rules"]["PUSH_LEFT"]
    assert (rule["support"], rule["counter"]) == (9, 6)
    # Independently exercise the selector when a stale rule loses the ranking.
    state = {"s": {"wait": {"step": 1}, "pending": [], "review": {"PUSH_LEFT": {}}}}
    assert choose_probe(state, "s", "PUSH_UP", [], 2, 600) == ("PUSH_LEFT", "retest")
    assert choose_probe(state, "unseen", "PUSH_UP", [], 2, 600) == ("WAIT", "measure_drift")


def test_closed_loop_means_and_matched_first_action():
    for pair in DATA["pairs"]:
        trial = DATA["trials"][pair["trial"]-1]
        for arm, path in pair["paths"].items():
            assert len(path) == 16 and mean(x["distance"] for x in path) == pair["means"][arm]
        assert mean(trial["wait16"]) == pair["means"]["wait"]
        assert pair["paths"]["full"][0]["action"] == trial["actual"]
        assert pair["paths"]["probe_only"][0]["action"] == trial["decision"]["chosen_without_memory"]
