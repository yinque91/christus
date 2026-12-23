"""Root-cause regression tests for the autonomous loop.

Each test is a counterfactual: it changes one internal variable and asserts the
final decision changes.  Field-presence assertions are deliberately avoided.
"""
from __future__ import annotations

import time

import pytest

from christus_hybrid_local.appraisal import AffectState, Expectation, Outcome, appraise
from christus_hybrid_local.autonomous import (
    AutonomousLoop, GoalGenerator, LearningGoal, apply_affect,
)
from christus_hybrid_local.needs import NeedState


class FakeAffect:
    def __init__(self, **kw):
        self.curiosity = kw.get("curiosity", 0.35)
        self.frustration = kw.get("frustration", 0.1)
        self.relief = kw.get("relief", 0.2)
        self.fatigue = kw.get("fatigue", 0.1)
        self.risk_sensitivity = kw.get("risk_sensitivity", 0.4)
        self.social_motivation = kw.get("social_motivation", 0.35)
        self.stress_load = kw.get("stress_load", 0.1)

    def to_dict(self):
        return dict(self.__dict__)


class FakeUnified:
    def __init__(self, concepts):
        self.subject_id = "test"
        self.step = 1
        self.need_state = NeedState()
        self.affect_state = FakeAffect()
        self.self_state = {}
        self.active_goals = []
        self.appraisal_history = []
        self._concepts = concepts
        self.saved = 0

    def to_dict(self):
        return {"subject_id": self.subject_id, "step": self.step,
                "self_state": self.self_state,
                "need_state": self.need_state.to_dict(),
                "affect_state": self.affect_state.to_dict()}

    def save(self, path):
        self.saved += 1


class FakeMemory:
    def __init__(self, concepts):
        self._concepts = concepts
        self.gaps = []
        self.conflict_rows = []
        self.experience_rows = []
        self.inference_rows = []
        self.visual_rows = []
        self.document_rows = []
        self.section_rows = []

    def concepts(self):
        return list(self._concepts)

    def concept(self, name):
        return next((c for c in self._concepts if c["name"] == name), None)

    def knowledge_gaps(self):
        return list(self.gaps)

    def researchable_gaps(self):
        return self.knowledge_gaps()

    def visual_intents(self, limit=50):
        return []

    def conflicts(self):
        return list(self.conflict_rows)

    def experiences(self):
        return list(self.experience_rows)

    def inferences(self, limit=20):
        return list(self.inference_rows)[:limit]

    def visual_objects(self):
        return list(self.visual_rows)

    def documents(self):
        return list(self.document_rows)

    def document_sections(self, name):
        return list(self.section_rows)

    def best_restatement_recall(self, name):
        return {"recall": 0.4, "section": "other", "memory_id": "mem_other"}

    def visual_concept_links(self):
        return []

    def visual_entities(self):
        return []


class FakeSession:
    def __init__(self, memory, unified):
        self.memory = memory
        self.unified = unified
        self.language = None
        self.lock = None


def make_concept(mastery=0.15, uncertainty=0.6, attributes=None):
    return {
        "concept_id": "concept_x", "name": "测试概念",
        "mastery": mastery, "uncertainty": uncertainty,
        "attributes": attributes if attributes is not None else ["属性：可被检验"],
        "relations": [], "status": "model_inferred",
        "provenance": "model_prior", "summary": "测试概念摘要",
    }


def make_loop(tmp_path, concepts):
    memory = FakeMemory(concepts)
    unified = FakeUnified(concepts)
    session = FakeSession(memory, unified)
    loop = AutonomousLoop(
        runtime=None, session=session, log=None,
        state_path=tmp_path / "unified_subject.json",
        interval_s=0, max_qwen_calls=99, user_present_fn=lambda: False,
        retry_cooldown_s=900.0)
    return loop, unified, memory


def test_generator_has_candidates_and_respects_floor(tmp_path):
    loop, _, _ = make_loop(tmp_path, [make_concept()])
    goals = loop._generator().candidates()
    assert goals, "a concept with attributes must generate at least one goal"
    assert all(g.score >= 0.15 for g in goals), \
        "a generated goal below the selection floor can never be chosen"


def test_cooldown_then_timeout_reopens_same_goal(tmp_path):
    loop, unified, _ = make_loop(tmp_path, [make_concept()])
    goal_id = "relations:concept_x"
    goal = next(g for g in loop._generator().candidates() if g.goal_id == goal_id)
    concepts = {"concept_x": make_concept()}
    premise = loop._premise(goal, concepts, {})
    loop._note_attempt(goal, "model_inferred", premise)

    loop.choose()
    row = next(r for r in loop._last_ranking if r["goal_id"] == goal_id)
    assert row["exclusion"] == "cooldown"

    # simulate the cooldown having elapsed
    unified.self_state["learning_attempts"][goal_id]["last_at"] = time.time() - 901
    loop.choose()
    row = next(r for r in loop._last_ranking if r["goal_id"] == goal_id)
    assert row["exclusion"] is None, "a tried goal must become eligible again"


def test_premise_change_reopens_immediately(tmp_path):
    loop, unified, _ = make_loop(tmp_path, [make_concept()])
    goal_id = "relations:concept_x"
    goal = next(g for g in loop._generator().candidates() if g.goal_id == goal_id)
    old = {"concept_x": make_concept(mastery=0.15, uncertainty=0.6)}
    loop._note_attempt(goal, "model_inferred", loop._premise(goal, old, {}))

    loop.choose()
    row = next(r for r in loop._last_ranking if r["goal_id"] == goal_id)
    assert row["exclusion"] == "cooldown"

    # learning changed the concept: same goal, new premise -> retry now
    loop.session.memory._concepts[0]["mastery"] = 0.42
    loop.session.memory._concepts[0]["uncertainty"] = 0.31
    loop.choose()
    row = next(r for r in loop._last_ranking
               if r["goal_id"] == goal_id and r["premise_changed"])
    assert row["exclusion"] is None


def test_grounded_concept_generates_transfer_goal(tmp_path):
    concept = make_concept()
    concept.update({"grounding_coverage": 0.8, "applied_count": 0,
                    "understanding": 0.0, "provenance": "external_document"})
    loop, unified, memory = make_loop(tmp_path, [concept])
    goals = loop._generator().candidates()
    kinds = {g.kind for g in goals}
    assert "transfer" in kinds, "grounded but unused knowledge must be transferable"
    assert "deepen" not in kinds, \
        "a grounded concept should not be sent back to deepening"

    memory._concepts[0]["applied_count"] = 1
    kinds_after = {g.kind for g in loop._generator().candidates()}
    assert "transfer" not in kinds_after, "already-applied knowledge is not re-transfered"


def test_equal_scores_prefer_transfer_over_deepen():
    from christus_hybrid_local.autonomous import KIND_TIEBREAK
    transfer = LearningGoal("transfer:x", "transfer", "x", "", 0.9, 0.9, 0.3, True, "")
    deepen = LearningGoal("deepen:x", "deepen", "x", "", 0.9, 0.9, 0.3, True, "")
    assert transfer.score == deepen.score
    ordered = sorted([deepen, transfer],
                     key=lambda g: (-g.score, KIND_TIEBREAK.get(g.kind, 9), g.goal_id))
    assert ordered[0].kind == "transfer", \
        "equal value must prefer using knowledge over acquiring more"


def test_affect_changes_which_goal_wins():
    def pair():
        return [LearningGoal("social:x", "social", "x", "", 0.7, 0.6, 0.2, True, ""),
                LearningGoal("conflict:y", "conflict", "y", "", 0.7, 0.6, 0.2, True, "")]

    social_state = FakeAffect(social_motivation=1.0, frustration=0.0,
                              risk_sensitivity=0.0)
    frustrated_state = FakeAffect(social_motivation=0.0, frustration=1.0,
                                  risk_sensitivity=0.0)
    a = pair(); apply_affect(a, social_state)
    b = pair(); apply_affect(b, frustrated_state)
    a.sort(key=lambda g: -g.score)
    b.sort(key=lambda g: -g.score)
    assert a[0].kind == "social"
    assert b[0].kind == "conflict", "affect must be able to reorder goals"


def test_successful_learning_reopens_the_goal_immediately(tmp_path):
    """The attempt must record the pre-action premise.

    Storing the post-action premise makes every successful step look like "no
    change", so the goal sits in cooldown even though learning did change the
    state.  This was the second half of the permanent-WAIT bug.
    """
    loop, unified, memory = make_loop(tmp_path, [make_concept()])
    unified.self_state["fetch_enabled"] = False   # isolate the concept goal
    chosen, _ = loop.choose()
    assert chosen is not None and chosen.signals.get("concept_id")
    premise_before = loop._selected_premise
    memory._concepts[0]["mastery"] = 0.35   # what learning does
    memory._concepts[0]["uncertainty"] = 0.30
    loop._note_attempt(chosen, "model_inferred", premise_before)

    loop.choose()
    row = next(r for r in loop._last_ranking if r["goal_id"] == chosen.goal_id)
    assert row["premise_changed"] is True
    assert row["exclusion"] is None, "progress must allow the next step at once"


def test_frustration_shortens_retry_cooldown(tmp_path):
    """A frustrated Subject retries a blocked goal sooner."""
    loop, unified, _ = make_loop(tmp_path, [make_concept()])
    goal_id = "relations:concept_x"
    goal = next(g for g in loop._generator().candidates() if g.goal_id == goal_id)
    concepts = {"concept_x": make_concept()}
    loop._note_attempt(goal, "unresolved", loop._premise(goal, concepts, {}))
    unified.self_state["learning_attempts"][goal_id]["last_at"] = time.time() - 500

    unified.affect_state.frustration = 0.1
    loop.choose()
    row = next(r for r in loop._last_ranking if r["goal_id"] == goal_id)
    assert row["exclusion"] == "cooldown"

    unified.affect_state.frustration = 1.0
    loop.choose()
    row = next(r for r in loop._last_ranking if r["goal_id"] == goal_id)
    assert row["exclusion"] is None, "frustration must shorten the retry cooldown"


def test_fatigue_changes_the_chosen_action(tmp_path):
    """Counterfactual: same memory/needs, only fatigue differs."""
    loop, unified, _ = make_loop(tmp_path, [make_concept()])
    unified.affect_state.fatigue = 0.10
    resting = [g for g in loop._generator().candidates() if g.kind == "rest"]
    assert not resting, "a rested Subject should not consider resting"
    chosen, _ = loop.choose()
    assert chosen is not None and chosen.kind != "rest"

    unified.affect_state.fatigue = 1.0
    resting = [g for g in loop._generator().candidates() if g.kind == "rest"]
    assert resting, "a fatigued Subject must be able to choose recovery"
    chosen, _ = loop.choose()
    assert chosen is not None and chosen.kind == "rest"


def test_wait_names_a_cause_and_a_wake_time(tmp_path):
    loop, unified, _ = make_loop(tmp_path, [make_concept()])
    concepts = {"concept_x": make_concept()}
    # Attempt every candidate with its real premise, as the loop does.
    for goal in loop._generator().candidates():
        loop._note_attempt(goal, "unresolved", loop._premise(goal, concepts, {}))
    goal, reason = loop.choose()
    assert goal is None
    assert reason.startswith("all_candidates_blocked:")
    wait = loop.wait_explanation()
    assert wait["blocking"], "a WAIT must report what blocks it"
    assert wait["next_wake_in"] and wait["next_wake_in"] > 0


def test_needs_do_not_pin_at_satisfied():
    state = NeedState()
    for _ in range(40):
        state.update(info_gain=0.30)
    assert state.epistemic.satisfaction < 0.95, \
        "sustained learning must not drive the need to a permanent 1.0"
    assert state.deficits()["epistemic"] > 0.0, \
        "the epistemic deficit must reopen so it can drive future goals"

    idle = NeedState()
    for _ in range(40):
        idle.update(info_gain=0.0)
    assert idle.deficits()["epistemic"] > state.deficits()["epistemic"], \
        "not learning must leave a larger deficit than learning"


def _appraisal(gain, success=True):
    expectation = Expectation(event_id="e", expected_outcome=0.55,
                              expected_success=0.55, goal_importance=0.7,
                              confidence=0.7)
    outcome = Outcome(event_id="e", actual_outcome=1.0 if success else 0.0,
                      success=success, actual_cost=0.35, information_gain=gain,
                      social_feedback=0.0, controllability=0.7, uncertainty=0.5)
    return appraise(expectation, outcome, {"epistemic": 0.2})


def test_surprise_is_not_identically_zero():
    assert _appraisal(0.4, success=False).surprise == pytest.approx(0.55)
    assert _appraisal(0.4, success=True).surprise == pytest.approx(0.45)


def test_affect_does_not_saturate_and_depends_on_events():
    good = AffectState()
    for _ in range(40):
        good.update(_appraisal(0.5, success=True))
    assert good.curiosity < 0.99 and good.fatigue > 0.09, \
        "affect must settle at an interior equilibrium, not a constant"

    bad = AffectState()
    for _ in range(40):
        bad.update(_appraisal(0.0, success=False))
    assert bad.frustration > good.frustration
    assert bad.to_dict() != good.to_dict(), \
        "two different histories must produce different affect"

