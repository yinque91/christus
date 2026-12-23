"""Append-only experience log with explicit provenance and revisions.

A row is one experience. The same event_id is never inserted twice. A later
correction is written to `revisions`, never by overwriting the original row,
so "what was believed then" and "what is believed now" stay distinguishable.
"""
from __future__ import annotations

import json
import sqlite3
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterator


class Provenance:
    DIRECT_OBSERVATION = "direct_observation"
    MODEL_INFERENCE = "model_inference"
    USER_PROVIDED = "user_provided"
    HYPOTHESIS = "hypothesis"
    SELF_REPORT = "self_report"
    SIMULATED = "simulated"

    ALL = (DIRECT_OBSERVATION, MODEL_INFERENCE, USER_PROVIDED, HYPOTHESIS, SELF_REPORT, SIMULATED)


@dataclass
class ExperienceEvent:
    event_id: str
    ts: float
    source: str
    provenance: str
    observation: dict[str, Any] = field(default_factory=dict)
    prediction: dict[str, Any] = field(default_factory=dict)
    prediction_confidence: float | None = None
    outcome: dict[str, Any] = field(default_factory=dict)
    prediction_error: float | None = None
    affect_before: dict[str, float] = field(default_factory=dict)
    affect_after: dict[str, float] = field(default_factory=dict)
    memory_ids: list[str] = field(default_factory=list)
    action: str | None = None
    action_source: str | None = None
    result: dict[str, Any] = field(default_factory=dict)
    uncertainty: float | None = None
    step: int | None = None
    parent_event_id: str | None = None

    def validate(self) -> None:
        if not self.event_id:
            raise ValueError("event_id required")
        if self.provenance not in Provenance.ALL:
            raise ValueError(f"unknown provenance: {self.provenance}")
        if self.prediction_confidence is not None and not 0.0 <= float(self.prediction_confidence) <= 1.0:
            raise ValueError("prediction_confidence must be in [0, 1]")
        if self.uncertainty is not None and not 0.0 <= float(self.uncertainty) <= 1.0:
            raise ValueError("uncertainty must be in [0, 1]")

    @staticmethod
    def new_id() -> str:
        return uuid.uuid4().hex


class ExperienceLog:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(self.path), check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.executescript(
            """
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS events (
                event_id TEXT PRIMARY KEY,
                ts REAL NOT NULL,
                step INTEGER,
                source TEXT NOT NULL,
                provenance TEXT NOT NULL,
                observation_json TEXT NOT NULL,
                prediction_json TEXT NOT NULL,
                prediction_confidence REAL,
                outcome_json TEXT NOT NULL,
                prediction_error REAL,
                affect_before_json TEXT NOT NULL,
                affect_after_json TEXT NOT NULL,
                memory_ids_json TEXT NOT NULL,
                action TEXT,
                action_source TEXT,
                result_json TEXT NOT NULL,
                uncertainty REAL,
                parent_event_id TEXT,
                created_at REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_events_step ON events(step);
            CREATE TABLE IF NOT EXISTS revisions (
                revision_id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_id TEXT NOT NULL,
                ts REAL NOT NULL,
                field TEXT NOT NULL,
                old_json TEXT,
                new_json TEXT,
                evidence_json TEXT NOT NULL,
                source TEXT NOT NULL
            );
            """
        )

    def record(self, event: ExperienceEvent) -> bool:
        event.validate()
        payload = asdict(event)
        try:
            with self._db:
                self._db.execute(
                    """INSERT INTO events(
                        event_id, ts, step, source, provenance, observation_json,
                        prediction_json, prediction_confidence, outcome_json,
                        prediction_error, affect_before_json, affect_after_json,
                        memory_ids_json, action, action_source, result_json,
                        uncertainty, parent_event_id, created_at
                    ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        event.event_id, float(event.ts), event.step, event.source,
                        event.provenance, _j(event.observation), _j(event.prediction),
                        event.prediction_confidence, _j(event.outcome),
                        event.prediction_error, _j(event.affect_before),
                        _j(event.affect_after), _j(event.memory_ids), event.action,
                        event.action_source, _j(event.result), event.uncertainty,
                        event.parent_event_id, time.time(),
                    ),
                )
            return True
        except sqlite3.IntegrityError:
            return False

    def correct(self, event_id: str, field: str, new_value: Any, *,
                evidence: dict[str, Any] | None = None, source: str = "user") -> None:
        row = self._db.execute("SELECT * FROM events WHERE event_id=?", (event_id,)).fetchone()
        if row is None:
            raise KeyError(event_id)
        column = f"{field}_json"
        if column not in row.keys():
            raise ValueError(f"field not correctable through revisions: {field}")
        with self._db:
            self._db.execute(
                "INSERT INTO revisions(event_id, ts, field, old_json, new_json, evidence_json, source)"
                " VALUES(?,?,?,?,?,?,?)",
                (event_id, time.time(), field, row[column], _j(new_value),
                 _j(evidence or {}), source),
            )

    def revisions(self, event_id: str) -> list[dict[str, Any]]:
        rows = self._db.execute(
            "SELECT * FROM revisions WHERE event_id=? ORDER BY revision_id", (event_id,)
        ).fetchall()
        return [dict(r) for r in rows]

    def get(self, event_id: str) -> dict[str, Any] | None:
        row = self._db.execute("SELECT * FROM events WHERE event_id=?", (event_id,)).fetchone()
        if row is None:
            return None
        out = dict(row)
        for key in ("observation", "prediction", "outcome", "affect_before", "affect_after",
                    "memory_ids", "result"):
            out[key] = json.loads(out.pop(f"{key}_json"))
        out["revisions"] = self.revisions(event_id)
        return out

    def __iter__(self) -> Iterator[dict[str, Any]]:
        for row in self._db.execute("SELECT event_id FROM events ORDER BY ts, rowid"):
            yield self.get(row["event_id"])

    def count(self) -> int:
        return int(self._db.execute("SELECT COUNT(*) FROM events").fetchone()[0])

    def close(self) -> None:
        self._db.close()


def _j(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)
