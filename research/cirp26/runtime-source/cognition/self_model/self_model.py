"""SelfModel: self-supervised latent self/world representation.

Training uses only observation/action/continuation sequences. No SELF/EXTERNAL
label is read. The split between z_self and z_world is architectural, not a
label rule.
"""
from __future__ import annotations

import numpy as np

from wphr.core.module import BaseModule

from .latent_identity import SELF_DIM, WORLD_DIM, Z_DIM, split
from .self_history import SelfHistory
from .self_prediction import SelfPrediction
from .self_representation import SelfRepresentation
from .self_state import OBS_DIM
from .self_update import SelfUpdate


class SelfModel:
    def __init__(self, mode: str = "A1", seed: int = 93000):
        self.mode = mode
        self.seed = int(seed)
        self.rep = SelfRepresentation(seed)
        self.pred = SelfPrediction(seed + 1)
        self.history = SelfHistory()
        self.update = SelfUpdate(lr=0.01)
        self.epochs = 0
        self.losses: list[float] = []

    @property
    def params(self):
        return self.rep.params() + self.pred.params()

    def _use_history(self):
        return self.mode in ("A2", "A3", "A4")

    def _use_prev(self):
        return self.mode not in ("A5",)

    def _temporal(self):
        return self.mode in ("A3", "A4")

    def _shuffle(self):
        return self.mode == "A4"

    def _forward(self, obs, actions, prev_override=None, collect=True):
        T = len(obs)
        zs = []
        self._last_hidden = []
        self._last_x = []
        prev = np.zeros(Z_DIM)
        hist = np.zeros(Z_DIM)
        for t in range(T):
            p = prev if self._use_prev() else np.zeros(Z_DIM)
            if prev_override is not None:
                p = np.asarray(prev_override[t], float)
            h = hist if self._use_history() else np.zeros(Z_DIM)
            z, hidden, x = self.rep.forward(obs[t], p, h)
            self._last_hidden.append(hidden)
            self._last_x.append(x)
            zs.append(z)
            if self._use_history():
                hist = 0.8 * hist + 0.2 * z
                if collect:
                    self.history.add(-1 if prev_override is None else -2, t,
                                     z, obs[t], actions[t])
            prev = z
        return np.asarray(zs)

    def _loss_and_grads(self, obs, actions, prev_override=None):
        T = len(obs)
        zs = self._forward(obs, actions, prev_override=prev_override, collect=False)
        Wp, bp, Ws, bs, Ww, bw, Wrec, brec = self.pred.params()
        W1, b1, W2, b2 = self.rep.params()
        dWp = np.zeros_like(Wp); dbp = np.zeros(OBS_DIM)
        dWs = np.zeros_like(Ws); dbs = np.zeros(9)
        dWw = np.zeros_like(Ww); dbw = np.zeros(4)
        dWrec = np.zeros_like(Wrec); dbrec = np.zeros(OBS_DIM)
        dW2 = np.zeros_like(W2); db2 = np.zeros(Z_DIM)
        dW1 = np.zeros_like(W1); db1 = np.zeros_like(b1)
        loss = 0.0
        n = max(1, T - 1)
        for t in range(T - 1):
            z = zs[t]
            zs_self, zs_world = split(z)
            y = obs[t + 1]
            pred = z @ Wp + bp
            err = pred - y
            # Next action is not predictable from the current observation;
            # exclude its five one-hot dimensions from the self-supervised target.
            mask = np.ones(OBS_DIM)
            mask[6:11] = 0.0
            err = err * mask
            loss += float(np.mean(err ** 2))
            dy = (2.0 / (n * OBS_DIM)) * err
            dWp += np.outer(z, dy)
            dbp += dy
            dz = Wp @ dy
            y_self = zs_self @ Ws + bs
            # self-factors: next body/effort/impact + current issued action
            target_self = np.concatenate([y[[0, 1, 4, 11]], obs[t][6:11]])
            es = y_self - target_self
            loss += 0.5 * float(np.mean(es ** 2))
            ds = (0.5 * 2.0 / (n * 9)) * es
            dWs += np.outer(zs_self, ds); dbs += ds
            dz[:SELF_DIM] += Ws @ ds
            y_world = zs_world @ Ww + bw
            target_world = y[[2, 3, 5, 12]]
            ew = y_world - target_world
            loss += 0.5 * float(np.mean(ew ** 2))
            dw = (0.5 * 2.0 / (n * 4)) * ew
            dWw += np.outer(zs_world, dw); dbw += dw
            dz[SELF_DIM:] += Ww @ dw
            rec = z @ Wrec + brec
            er = rec - obs[t]
            loss += 0.5 * float(np.mean(er ** 2))
            dr = (0.5 * 2.0 / (n * OBS_DIM)) * er
            dWrec += np.outer(z, dr); dbrec += dr
            dz += Wrec @ dr
            if self._temporal() and t > 0:
                dz += 0.002 * 2.0 * (z - zs[t - 1]) / n
            dz = dz * (1.0 - z * z)
            dW2 += np.outer(np.tanh(self._last_hidden[t]), dz)
            db2 += dz
            dW1 += np.outer(self._last_x[t], dz @ W2.T *
                            (1.0 - np.tanh(self._last_hidden[t]) ** 2))
            db1 += dz @ W2.T * (1.0 - np.tanh(self._last_hidden[t]) ** 2)
        grads = [dW1, db1, dW2, db2, dWp, dbp, dWs, dbs, dWw, dbw,
                 dWrec, dbrec]
        return loss / max(1, T - 1), grads, zs

    def fit(self, trajectories, epochs: int = 12, shuffle_seed: int = 0):
        trajectories = [tr if isinstance(tr, dict) else
                        {"obs": tr.obs, "actions": tr.actions, "tid": tr.tid}
                        for tr in trajectories]
        rng = np.random.default_rng(shuffle_seed)
        for _ in range(epochs):
            order = rng.permutation(len(trajectories))
            total = 0.0
            for i in order:
                tr = trajectories[int(i)]
                override = None
                if self._shuffle():
                    other = trajectories[int(rng.integers(0, len(trajectories)))]
                    zs_other = self._forward(other["obs"], other["actions"])
                    override = np.roll(zs_other, 3, axis=0)[:len(tr["obs"])]
                    if len(override) < len(tr["obs"]):
                        override = np.vstack([override, np.zeros((len(tr["obs"]) - len(override), Z_DIM))])
                loss, grads, _ = self._loss_and_grads(tr["obs"], tr["actions"], override)
                self._last_hidden = getattr(self, "_last_hidden", [])
                self._last_x = getattr(self, "_last_x", [])
                self.update.step(self.params, grads)
                total += loss
            self.losses.append(total / max(1, len(trajectories)))
            self.epochs += 1
        if self._use_history():
            self.history.records = []
            for tr in trajectories:
                self._forward(tr["obs"], tr["actions"], collect=True)
        return self

    def encode(self, obs, actions, prev_override=None):
        return self._forward(obs, actions, prev_override=prev_override, collect=False)

    def snapshot(self):
        return {
            "mode": self.mode, "seed": self.seed, "epochs": self.epochs,
            "losses": self.losses,
            "W1": self.rep.W1, "b1": self.rep.b1,
            "W2": self.rep.W2, "b2": self.rep.b2,
            "Wp": self.pred.Wp, "bp": self.pred.bp,
            "W_self": self.pred.W_self, "b_self": self.pred.b_self,
            "W_world": self.pred.W_world, "b_world": self.pred.b_world,
            "W_rec": self.pred.W_rec, "b_rec": self.pred.b_rec,
            "history": self.history.snapshot(),
        }

    def restore(self, payload):
        self.mode = payload.get("mode", self.mode)
        self.epochs = int(payload.get("epochs", 0))
        self.losses = list(payload.get("losses", []))
        self.rep.W1 = np.asarray(payload["W1"], float)
        self.rep.b1 = np.asarray(payload["b1"], float)
        self.rep.W2 = np.asarray(payload["W2"], float)
        self.rep.b2 = np.asarray(payload["b2"], float)
        self.pred.Wp = np.asarray(payload["Wp"], float)
        self.pred.bp = np.asarray(payload["bp"], float)
        self.pred.W_self = np.asarray(payload["W_self"], float)
        self.pred.b_self = np.asarray(payload["b_self"], float)
        self.pred.W_world = np.asarray(payload["W_world"], float)
        self.pred.b_world = np.asarray(payload["b_world"], float)
        self.pred.W_rec = np.asarray(payload.get("W_rec", self.pred.W_rec), float)
        self.pred.b_rec = np.asarray(payload.get("b_rec", self.pred.b_rec), float)
        self.history.restore(payload.get("history", {}))


class SelfModelModule(BaseModule):
    name = "self_model"
    group = "fast"

    def reset(self):
        self.model = None
        self._state = {"epochs": 0}

    def attach(self, model: SelfModel):
        self.model = model

    def snapshot(self):
        return self.model.snapshot() if self.model is not None else {}

    def restore(self, payload):
        if self.model is not None and payload:
            self.model.restore(payload)
