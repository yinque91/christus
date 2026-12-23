"""Prediction heads for next self/world observations."""
from __future__ import annotations

import numpy as np

from .latent_identity import SELF_DIM, WORLD_DIM
from .self_state import OBS_DIM


class SelfPrediction:
    def __init__(self, seed: int = 93001):
        rng = np.random.default_rng(seed)
        self.Wp = rng.normal(0.0, 0.05, (SELF_DIM + WORLD_DIM, OBS_DIM))
        self.bp = np.zeros(OBS_DIM)
        self.W_self = rng.normal(0.0, 0.05, (SELF_DIM, 9))
        self.b_self = np.zeros(9)
        self.W_world = rng.normal(0.0, 0.05, (WORLD_DIM, 4))
        self.b_world = np.zeros(4)
        self.W_rec = rng.normal(0.0, 0.05, (SELF_DIM + WORLD_DIM, OBS_DIM))
        self.b_rec = np.zeros(OBS_DIM)

    def next_obs(self, z):
        return z @ self.Wp + self.bp

    def reconstruct(self, z):
        return z @ self.W_rec + self.b_rec

    def self_next(self, z_self):
        return z_self @ self.W_self + self.b_self

    def world_next(self, z_world):
        return z_world @ self.W_world + self.b_world

    def params(self):
        return [self.Wp, self.bp, self.W_self, self.b_self,
                self.W_world, self.b_world, self.W_rec, self.b_rec]
