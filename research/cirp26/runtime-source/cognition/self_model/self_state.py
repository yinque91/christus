"""Self-state observation layout for SELF-03."""
from __future__ import annotations

import numpy as np

OBS_DIM = 13
# body_x, body_y, visual_x, visual_y, effort, frame_shift,
# action west/east/north/south/wait, impact_x, impact_y
ACTION_START = 6
IMPACT_X = 11
IMPACT_Y = 12


def normalize(obs: np.ndarray) -> np.ndarray:
    obs = np.asarray(obs, dtype=np.float64).copy()
    obs[..., 0:4] = np.clip(obs[..., 0:4] / 64.0, -2.0, 2.0)
    obs[..., 4] = np.clip(obs[..., 4], 0.0, 1.0)
    obs[..., 11:13] = np.clip(obs[..., 11:13] / 16.0, -2.0, 2.0)
    return obs


def one_hot_action(index: int) -> list[float]:
    out = [0.0] * 5
    out[int(index)] = 1.0
    return out
