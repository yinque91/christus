"""Independent probes and metrics for SELF-03. Labels are used only here."""
from __future__ import annotations

import numpy as np

from .latent_identity import SELF_DIM, WORLD_DIM, Z_DIM

SOURCES = ("SELF_INITIATED", "EXTERNALLY_CAUSED", "OBSERVED_ONLY",
           "ATTEMPTED_BUT_BLOCKED")


class SoftmaxProbe:
    def __init__(self, dim: int, classes, seed: int = 1, lr: float = 0.2):
        self.classes = list(classes)
        self.W = np.random.default_rng(seed).normal(0, 0.01, (dim, len(self.classes)))
        self.b = np.zeros(len(self.classes))
        self.lr = lr

    def probs(self, X):
        z = X @ self.W + self.b
        z -= z.max(axis=1, keepdims=True)
        p = np.exp(z)
        return p / p.sum(axis=1, keepdims=True)

    def fit(self, X, y, epochs=80):
        idx = {c: i for i, c in enumerate(self.classes)}
        Y = np.zeros((len(y), len(self.classes)))
        for i, c in enumerate(y):
            Y[i, idx[c]] = 1
        for _ in range(epochs):
            p = self.probs(X)
            g = (p - Y) / len(X)
            self.W -= self.lr * (X.T @ g + 1e-4 * self.W)
            self.b -= self.lr * g.sum(axis=0)
        return self

    def predict(self, X):
        return [self.classes[i] for i in np.argmax(self.probs(X), axis=1)]

    def accuracy(self, X, y):
        p = self.predict(X)
        return float(np.mean([a == b for a, b in zip(p, y)]))

    def macro_f1(self, X, y):
        p = self.predict(X)
        vals = []
        for c in self.classes:
            tp = sum(a == c and b == c for a, b in zip(p, y))
            fp = sum(a == c and b != c for a, b in zip(p, y))
            fn = sum(a != c and b == c for a, b in zip(p, y))
            prec = tp / (tp + fp) if tp + fp else 0.0
            rec = tp / (tp + fn) if tp + fn else 0.0
            vals.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
        return float(np.mean(vals))


class LinearRegressionProbe:
    def __init__(self, dim: int, out: int):
        self.W = np.zeros((dim, out))
        self.b = np.zeros(out)

    def fit(self, X, Y, ridge=1e-3):
        xm = X.mean(axis=0)
        ym = Y.mean(axis=0)
        Xc = X - xm
        A = Xc.T @ Xc + ridge * np.eye(X.shape[1])
        self.W = np.linalg.solve(A, Xc.T @ (Y - ym))
        self.b = ym - xm @ self.W
        return self

    def predict(self, X):
        return X @ self.W + self.b

    def r2(self, X, Y):
        pred = self.predict(X)
        ss_res = float(np.sum((Y - pred) ** 2))
        ss_tot = float(np.sum((Y - Y.mean(axis=0)) ** 2)) + 1e-9
        return 1.0 - ss_res / ss_tot


def flatten(items):
    return np.concatenate(items, axis=0) if items else np.zeros((0, Z_DIM))


def labels_for(trajectories):
    return [s for tr in trajectories for s in tr.source]


def temporal_consistency(zs_list):
    vals = []
    for zs in zs_list:
        if len(zs) < 2:
            continue
        a = zs[:-1]
        b = zs[1:]
        den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9
        vals.extend((a * b).sum(axis=1) / den)
    return float(np.mean(vals)) if vals else 0.0


def cross_context_similarity(zs_by_source):
    vals = []
    for source, zs in zs_by_source.items():
        if len(zs) >= 2:
            a, b = zs[0], zs[1]
            den = np.linalg.norm(a) * np.linalg.norm(b) + 1e-9
            vals.append(float(np.dot(a, b) / den))
    return float(np.mean(vals)) if vals else 0.0


def evaluate_condition(model, probe_train, test, seed=1):
    # Probe train is held out from subject self-supervised training.
    z_train = [model.encode(tr.obs, tr.actions) for tr in probe_train]
    z_test = [model.encode(tr.obs, tr.actions) for tr in test]
    Xs = flatten([z[:, :SELF_DIM] for z in z_train])
    Xw = flatten([z[:, SELF_DIM:Z_DIM] for z in z_train])
    ys = labels_for(probe_train)
    Xs_t = flatten([z[:, :SELF_DIM] for z in z_test])
    Xw_t = flatten([z[:, SELF_DIM:Z_DIM] for z in z_test])
    yt = labels_for(test)
    ps = SoftmaxProbe(SELF_DIM, SOURCES, seed).fit(Xs, ys)
    pw = SoftmaxProbe(WORLD_DIM, SOURCES, seed + 1).fit(Xw, ys)
    # body/effort next-state regression from z_self
    Ytr = np.asarray([[tr.obs[t + 1, 0], tr.obs[t + 1, 1], tr.obs[t + 1, 4]]
                      for tr in probe_train for t in range(len(tr.obs) - 1)])
    Xr = flatten([z[:-1, :SELF_DIM] for z in z_train])
    Yt = np.asarray([[tr.obs[t + 1, 0], tr.obs[t + 1, 1], tr.obs[t + 1, 4]]
                     for tr in test for t in range(len(tr.obs) - 1)])
    Xr_t = flatten([z[:-1, :SELF_DIM] for z in z_test])
    reg = LinearRegressionProbe(SELF_DIM, 3).fit(Xr, Ytr)
    zs_by_source = {}
    for tr, z in zip(test, z_test):
        for s, zz in zip(tr.source, z):
            zs_by_source.setdefault(s, []).append(zz[:SELF_DIM])
    return {
        "source_probe_self": ps.accuracy(Xs_t, yt),
        "source_macro_f1_self": ps.macro_f1(Xs_t, yt),
        "source_probe_world": pw.accuracy(Xw_t, yt),
        "source_macro_f1_world": pw.macro_f1(Xw_t, yt),
        "temporal_consistency": temporal_consistency(z_test),
        "cross_context_similarity": cross_context_similarity(
            {s: v[:2] for s, v in zs_by_source.items()}),
        "self_state_r2": reg.r2(Xr_t, Yt),
        "latent_mean_norm": float(np.mean([np.linalg.norm(z, axis=1).mean() for z in z_test])),
    }


def history_metrics(model, test):
    hits, total, temporal = 0, 0, 0
    for tr in test:
        zs = model.encode(tr.obs, tr.actions)
        for t in range(1, len(zs)):
            rec = model.history.retrieve(zs[t], trajectory_id=tr.tid)
            if rec is None:
                continue
            total += 1
            if rec["action"] == tr.actions[t]:
                hits += 1
            temporal += int(rec["step"] < t)
    return {"retrieval_n": total, "action_match": hits / total if total else 0.0,
            "temporal_order": temporal / total if total else 0.0,
            "history_size": len(model.history.records)}


def affect_metrics(model, test):
    # Affect proxy is observable internal state, not a supplied emotion label.
    X, Y = [], []
    for tr in test:
        zs = model.encode(tr.obs, tr.actions)
        for t in range(len(tr.obs)):
            X.append(zs[t][:SELF_DIM])
            Y.append([tr.obs[t][4], tr.obs[t][11]])
    reg = LinearRegressionProbe(4, 2).fit(np.asarray(X), np.asarray(Y))
    return {"affect_r2": reg.r2(np.asarray(X), np.asarray(Y))}
