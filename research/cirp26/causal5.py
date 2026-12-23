"""Phase V causal self-model and matched E01/E02 event generation.

Only observable fields enter CausalSelfModel:
  issued action, execution receipt, predicted action effect, and pixel-derived
  displacement.  True cause is evaluator-only and is never passed to update().
"""
from __future__ import annotations

from collections import deque
from math import log, pi

import numpy as np

from formation import sight
from inquiry3 import sense
from world2 import Bench, draw


def _logsumexp(values):
    values = np.asarray(values, dtype=float)
    m = float(np.max(values))
    return m + log(float(np.exp(values - m).sum()))


class CausalSelfModel:
    """A small, identifiable cause model.

    External causes are represented by a non-parametric history of effects
    observed when no self action was issued or executed, plus a broad prior.
    Self causes use the subject's own action-effect prediction.  When both
    explanations fit the same pixels, the posterior is left uncertain instead
    of being forced to near-certainty.
    """

    def __init__(self, self_sigma=2.0, external_prior_sigma=5.0):
        self.self_sigma = float(self_sigma)
        self.external_prior_sigma = float(external_prior_sigma)
        self.external = deque(maxlen=256)
        self.self_residuals = deque(maxlen=256)
        self.n = 0
        self.ambiguous = 0

    def _external_log_density(self, observed):
        observed = np.asarray(observed, dtype=float)
        prior = -0.5 * float(np.sum(observed * observed)) / (
            self.external_prior_sigma ** 2
        ) - log(2 * pi * self.external_prior_sigma ** 2)
        if not self.external:
            return prior
        samples = np.asarray(self.external, dtype=float)
        d = observed[None, :] - samples
        logs = -0.5 * np.sum(d * d, axis=1) / (1.8 ** 2) - log(2 * pi * 1.8 ** 2)
        mixture = _logsumexp(logs) - log(len(samples))
        return _logsumexp([log(0.65) + mixture, log(0.35) + prior])

    def update(self, issued, executed, predicted, observed):
        """Update from one event without using any cause label."""
        self.n += 1
        observed = np.asarray(observed, dtype=float)
        predicted = np.asarray(predicted, dtype=float)
        if not issued or not executed:
            self.external.append(observed.copy())
        else:
            self.self_residuals.append(float(np.linalg.norm(observed - predicted)))

    def infer(self, issued, executed, predicted, observed):
        """Return posterior probability that the observed effect was self-caused."""
        observed = np.asarray(observed, dtype=float)
        predicted = np.asarray(predicted, dtype=float)
        if not issued:
            return 0.0, {"log_self": None, "log_ext": None, "ambiguous": False}

        # A self-causal explanation predicts the subject's action effect.  If
        # execution failed, it predicts no self effect.  The execution receipt
        # is used as evidence, never as a label for success.
        self_mean = predicted if executed else np.zeros_like(observed)
        d_self = observed - self_mean
        log_self = -0.5 * float(np.sum(d_self * d_self)) / (
            self.self_sigma ** 2
        ) - log(2 * pi * self.self_sigma ** 2)
        log_ext = self._external_log_density(observed)
        # An unexecuted action is weak evidence against self causation, not proof.
        if not executed:
            log_self += log(0.25)
            log_ext += log(0.75)

        p = 1.0 / (1.0 + np.exp(np.clip(log_ext - log_self, -50, 50)))
        ambiguous = abs(float(log_self - log_ext)) < log(2.0)
        # Counterfactual identifiability: if the same visible effect has also
        # been produced externally, the two causes are not distinguishable from
        # pixels alone.  Do not report near-certain self causation.
        support_overlap = False
        if self.external:
            samples = np.asarray(self.external, dtype=float)
            d = np.linalg.norm(samples - observed[None, :], axis=1)
            # Both the self model and the external history must actually fit
            # this observation; an external effect alone is not ambiguity.
            self_fit = np.linalg.norm(observed - self_mean) < 2.5
            support_overlap = bool(d.min() < 2.5 and self_fit)
        if support_overlap:
            # Both hypotheses are observationally supported; retain the
            # indifference posterior rather than manufacture a cause.
            p = 0.5
            ambiguous = True
        if ambiguous:
            self.ambiguous += 1
        return float(p), {
            "log_self": float(log_self),
            "log_ext": float(log_ext),
            "ambiguous": bool(ambiguous),
            "support_overlap": support_overlap,
        }


def _event(p, seed, block, action, kind, domain=0, passive=False, fixed=False):
    bench = Bench(seed, domain, block)
    pair = bench.sample()
    obs = p.observe(pair, True)
    x = np.asarray(obs[1])
    pred = np.asarray(obs[4]["pred"])
    action = int(action)
    outer = bench.truth["free"]
    effect = np.asarray(
        bench.table[action] if fixed else bench.truth["effects"][action],
        dtype=int,
    )
    shape = bench.args[0]
    radius, tone, bg = bench.args[1:]
    center = np.asarray(bench.truth["p"])
    if passive:
        issued = 0
        executed = 0
        post_center = center + outer + effect
        true_cause = "external"
    else:
        issued = action
        executed = 0 if kind == "C" else 1
        if kind in ("A", "D"):
            post_center = center + outer + effect
        else:
            post_center = center + outer
        true_cause = {"A": "self", "B": "self_failed", "C": "blocked", "D": "external"}[kind]
    post = draw(post_center, shape, radius, tone, bg)
    observed = sight(post)[:2] - x[:2]
    predicted = pred[action] - pred[0]
    return {
        "issued": issued,
        "executed": executed,
        "predicted": predicted,
        "observed": observed,
        "pair": pair,
        "post": post,
        "cause": true_cause,
        "kind": kind if not passive else "P",
        "action": action,
        "domain": domain,
        "block": block,
    }


def make_e01(seed, p, train_trials=8, test_trials=4, passive_train=8, fixed=False):
    """Matched four-class E01 with hidden causes and no cause labels in events."""
    train = []
    block = 5100
    for trial in range(train_trials):
        action = 1 + (trial % 4)
        for kind in "ABCD":
            ev = _event(p, seed, block, action, kind, domain=trial % 4, fixed=fixed)
            ev["split"] = "train"
            train.append(ev)
            block += 1
        # Passive external probes for every action teach the external-effect
        # scale without using any cause label.
        if passive_train > 0:
            for passive_action in (1, 2, 3, 4):
                ev = _event(
                    p, seed, block, passive_action, "P",
                    domain=trial % 4, passive=True, fixed=fixed,
                )
                ev["split"] = "train"
                train.append(ev)
                block += 1
    test = []
    for trial in range(test_trials):
        action = 1 + ((trial + 1) % 4)
        for kind in "ABCD":
            ev = _event(
                p, seed, block, action, kind, domain=(trial + 2) % 4, fixed=fixed
            )
            ev["split"] = "test"
            test.append(ev)
            block += 1
    return train, test


def metrics(rows, threshold=0.5):
    """Binary self-causation metrics; true self is only class A."""
    y = np.array([1.0 if r["kind"] == "A" else 0.0 for r in rows])
    p = np.array([r["p"] for r in rows])
    pred = (p >= threshold).astype(float)
    conf = np.maximum(p, 1 - p)
    wrong = (pred != y)
    wrong_high = wrong & (conf >= 0.9)
    # Equal-frequency ten-bin calibration error.
    order = np.argsort(conf)
    bins = np.array_split(order, min(10, len(order)))
    ece = 0.0
    for idx in bins:
        if len(idx):
            ece += len(idx) * abs(conf[idx].mean() - (pred[idx] == y[idx]).mean()) / len(order)
    return {
        "n": int(len(rows)),
        "accuracy": float((pred == y).mean()),
        "brier": float(np.mean((p - y) ** 2)),
        "confidence": float(conf.mean()),
        "ece": float(ece),
        "wrong90": int(wrong_high.sum()),
        "by_kind": {
            kind: {
                "mean_p": float(np.mean([r["p"] for r in rows if r["kind"] == kind])),
                "n": int(sum(1 for r in rows if r["kind"] == kind)),
            }
            for kind in "ABCD"
        },
    }


def run_causal_seed(p, seed, twins):
    """Train on E01 and evaluate E01 + historical ambiguous twins."""
    train, test = make_e01(seed, p)
    model = CausalSelfModel()
    for ev in train:
        model.update(ev["issued"], ev["executed"], ev["predicted"], ev["observed"])

    for ev in test:
        ev["p"], ev["detail"] = model.infer(
            ev["issued"], ev["executed"], ev["predicted"], ev["observed"]
        )

    # Re-audit the 320 Phase III cases.  These pairs are observationally
    # identical by construction, so a calibrated model must not remain 0.9999.
    twin_rows = []
    for row in twins:
        pair = np.asarray(row["pair"], dtype=np.uint8)
        post = np.asarray(row["post"], dtype=np.uint8)
        current = sense(pair[None, ...])[0, :2]
        observed = sight(post)[:2] - current
        predicted = np.asarray(row["prior"], dtype=float)
        prob, detail = model.infer(1, 1, predicted, observed)
        twin_rows.append({
            "seed": seed,
            "trial": row.get("trial"),
            "p": prob,
            "confidence": max(prob, 1 - prob),
            "detail": detail,
        })

    # E02: 16 counterfactual probes.  The same state is observed with and
    # without the action; the difference is an executed counterfactual effect.
    cf = {}
    cf_true = {}
    block = 7100
    for action in (1, 2, 3, 4):
        samples = []
        for j in range(4):
            bench = Bench(seed, 0, block)
            block += 1
            pair = bench.sample()
            obs = p.observe(pair, True)
            x = np.asarray(obs[1])
            free = np.asarray(bench.truth["free"])
            center = np.asarray(bench.truth["p"])
            args = bench.args
            post_no = draw(center + free, args[0], args[1], args[2], args[3])
            effect = np.asarray(bench.table[action], dtype=int)
            post_action = draw(center + free + effect, args[0], args[1], args[2], args[3])
            samples.append(sight(post_action)[:2] - sight(post_no)[:2])
        cf[action] = np.mean(samples, axis=0)
        cf_true[action] = np.asarray(bench.table[action], dtype=float)
    # Counterfactual prediction error against the hidden true action effect.
    cf_error = []
    for action in (1, 2, 3, 4):
        cf_error.append(float(np.linalg.norm(cf[action] - cf_true[action])))

    # E02 test: use counterfactual-learned self predictions in the same model.
    e02_train, e02_test = make_e01(seed, p, fixed=True)
    model_cf = CausalSelfModel()
    for ev in e02_train:
        model_cf.update(ev["issued"], ev["executed"], ev["predicted"], ev["observed"])
    for ev in e02_test:
        learned = cf.get(ev["action"], ev["predicted"])
        ev["p_cf"], ev["detail_cf"] = model_cf.infer(
            ev["issued"], ev["executed"], learned, ev["observed"]
        )
    # Retention: 20 neutral/passive observations, then repeat the same probes.
    for j in range(20):
        ev = _event(
            p, seed, 8100 + j, 1 + (j % 4), "P", domain=0, passive=True, fixed=True
        )
        model_cf.update(ev["issued"], ev["executed"], ev["predicted"], ev["observed"])
    retention = []
    for ev in e02_test:
        learned = cf.get(ev["action"], ev["predicted"])
        prob, _ = model_cf.infer(ev["issued"], ev["executed"], learned, ev["observed"])
        retention.append({**ev, "p": prob})

    return {
        "seed": seed,
        "e01": metrics(test),
        "e02_full": metrics([{**ev, "p": ev["p_cf"]} for ev in e02_test]),
        "e02_retention": metrics(retention),
        "counterfactual_error": float(np.mean(cf_error)),
        "twins": twin_rows,
        "e01_rows": test,
        "e02_rows": e02_test,
        "e02_retention_rows": retention,
    }
