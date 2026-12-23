"""Recurrent representation encoder Z_self(t)."""
from __future__ import annotations

import numpy as np

from .latent_identity import Z_DIM, split
from .self_state import OBS_DIM


class SelfRepresentation:
    def __init__(self, seed: int = 93000):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0.0, 0.08, (OBS_DIM + Z_DIM + Z_DIM, 48))
        self.b1 = np.zeros(48)
        self.W2 = rng.normal(0.0, 0.08, (48, Z_DIM))
        self.b2 = np.zeros(Z_DIM)

    def forward(self, obs: np.ndarray, prev_z: np.ndarray, history: np.ndarray):
        x = np.concatenate([np.asarray(obs, float), np.asarray(prev_z, float),
                            np.asarray(history, float)])
        h = np.tanh(x @ self.W1 + self.b1)
        z = np.tanh(h @ self.W2 + self.b2)
        return z, h, x

    def self_part(self, z):
        return split(z)[0]

    def world_part(self, z):
        return split(z)[1]

    def params(self):
        return [self.W1, self.b1, self.W2, self.b2]
