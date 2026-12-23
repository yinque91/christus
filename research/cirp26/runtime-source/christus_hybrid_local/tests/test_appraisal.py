from christus_hybrid_local.appraisal import (
    AffectState, Expectation, Outcome, appraise,
)
from christus_hybrid_local.needs import NeedState


def _expect(expected=1.0, success=0.9, importance=0.5):
    return Expectation("e1", expected, success, importance, 0.8)


def _outcome(actual=0.0, success=False, cost=0.2, info=0.3,
             social=0.0, control=0.5, uncertainty=0.5):
    return Outcome("e1", actual, success, cost, info, social, control, uncertainty)


def test_signed_error_and_surprise_are_distinct():
    appraisal = appraise(_expect(expected=1.0), _outcome(actual=0.0),
                         NeedState().deviations())
    assert appraisal.signed_prediction_error == -1.0
    assert appraisal.surprise == 1.0
    assert appraisal.vector[0] == -1.0
    assert appraisal.vector[1] == 1.0


def test_same_failure_different_expectation_changes_surprise():
    low = appraise(_expect(expected=0.2), _outcome(actual=0.0),
                   NeedState().deviations())
    high = appraise(_expect(expected=1.0), _outcome(actual=0.0),
                    NeedState().deviations())
    assert high.surprise > low.surprise


def test_same_success_different_importance_changes_relief_delta():
    low_appraisal = appraise(_expect(success=0.5, importance=0.1),
                             _outcome(actual=1.0, success=True),
                             NeedState().deviations())
    high_appraisal = appraise(_expect(success=0.5, importance=1.0),
                              _outcome(actual=1.0, success=True),
                              NeedState().deviations())
    low = AffectState(relief=0.2).update(low_appraisal)
    high = AffectState(relief=0.2).update(high_appraisal)
    assert high.relief > low.relief


def test_history_changes_appraisal():
    no_history = appraise(_expect(), _outcome(), NeedState().deviations(),
                          history_similarity=0.0, history_success=0.0)
    history = appraise(_expect(), _outcome(), NeedState().deviations(),
                       history_similarity=0.9, history_success=0.2)
    assert history.vector[6] != no_history.vector[6]


def test_affect_update_is_bounded_and_decays():
    affect = AffectState()
    for _ in range(100):
        appraisal = appraise(_expect(expected=0.0, importance=1.0),
                             _outcome(actual=0.0, success=True),
                             {k: 1.0 for k in NeedState().deviations()})
        affect.update(appraisal, dt=1.0, decay=0.05)
    state = affect.to_dict()
    assert all(0.0 <= v <= 1.0 for v in state.values())


def test_need_update_is_bounded_and_directional():
    needs = NeedState()
    before = needs.epistemic.deviation
    needs.update(info_gain=1.0, conflict=1.0, dt=1.0)
    assert needs.epistemic.deviation <= before
    assert needs.coherence.deviation >= 0
    assert all(0.0 <= n.current <= 1.0 for n in
               (needs.epistemic, needs.goal, needs.resource, needs.social, needs.coherence))
