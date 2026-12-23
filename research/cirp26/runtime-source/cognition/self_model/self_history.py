"""Autobiographical latent history used by A2/A3."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class SelfHistory:
    records: list[dict] = field(default_factory=list)
    max_items: int = 512

    def add(self, trajectory_id: int, step: int, z, obs, action: str):
        self.records.append({
            "trajectory_id": trajectory_id, "step": int(step),
            "z": np.asarray(z, float).tolist(),
            "body": [float(obs[0]), float(obs[1])],
            "visual": [float(obs[2]), float(obs[3])],
            "effort": float(obs[4]),
            "action": str(action),
        })
        self.records = self.records[-self.max_items:]

    def context(self, trajectory_id: int, step: int):
        prior = [r for r in self.records
                 if r["trajectory_id"] == trajectory_id and r["step"] < step]
        if not prior:
            return np.zeros(24)
        return np.mean([np.asarray(r["z"]) for r in prior[-8:]], axis=0)

    def retrieve(self, z, trajectory_id: int | None = None):
        if not self.records:
            return None
        z = np.asarray(z, float)
        best = None
        best_score = -2.0
        for r in self.records:
            if trajectory_id is not None and r["trajectory_id"] == trajectory_id:
                continue
            rz = np.asarray(r["z"], float)
            denom = np.linalg.norm(z) * np.linalg.norm(rz) + 1e-9
            score = float(np.dot(z, rz) / denom)
            if score > best_score:
                best_score, best = score, r
        return best

    def snapshot(self):
        return {"records": self.records[-self.max_items:]}

    def restore(self, payload):
        self.records = list(payload.get("records", []))
