"""Latent self/world factorization without label supervision."""
from __future__ import annotations

import numpy as np

SELF_DIM = 12
WORLD_DIM = 12
Z_DIM = SELF_DIM + WORLD_DIM


def split(z: np.ndarray):
    z = np.asarray(z, dtype=np.float64)
    return z[..., :SELF_DIM], z[..., SELF_DIM:Z_DIM]
