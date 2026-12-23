"""Human interaction memory with user-confirmed identity and corrections.

Design rules:

* Identity is only set by an explicit user confirmation. There is no face
  recognition, no appearance-based identity inference, and no hidden profile
  merging.
* A correction is appended; the old preference/prediction is not overwritten.
* Every row records its source (user / model / system) and, for predictions,
  a confidence.
"""
from __future__ import annotations

import json
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Any


class PersonInteractionModel:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(self.path))
        self._db.row_factory = sqlite3.Row
        self._db.executescript(
            """
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS persons (
                person_id TEXT PRIMARY KEY,
                display_name TEXT,
                identity_confirmed INTEGER NOT NULL DEFAULT 0,
                confirmation_source TEXT,
                created_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS interactions (
                interaction_id INTEGER PRIMARY KEY AUTOINCREMENT,
                person_id TEXT NOT NULL,
                ts REAL NOT NULL,
                kind TEXT NOT NULL,
                text TEXT NOT NULL,
                source TEXT NOT NULL,
                session_id TEXT,
                event_id TEXT
            );
            CREATE TABLE IF NOT EXISTS preferences (
                preference_id INTEGER PRIMARY KEY AUTOINCREMENT,
                person_id TEXT NOT NULL,
                key TEXT NOT NULL,
                value TEXT NOT NULL,
                source TEXT NOT NULL,
                confidence REAL NOT NULL,
                updated_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS corrections (
                correction_id INTEGER PRIMARY KEY AUTOINCREMENT,
                person_id TEXT NOT NULL,
                ts REAL NOT NULL,
                target_kind TEXT NOT NULL,
                target_id TEXT,
                old_value_json TEXT,
                new_value_json TEXT NOT NULL,
                evidence_json TEXT NOT NULL,
                source TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS predictions (
                prediction_id INTEGER PRIMARY KEY AUTOINCREMENT,
                person_id TEXT NOT NULL,
                ts REAL NOT NULL,
                claim TEXT NOT NULL,
                confidence REAL NOT NULL,
                basis TEXT NOT NULL,
                outcome_json TEXT,
                correct INTEGER,
                resolved_at REAL
            );
            CREATE INDEX IF NOT EXISTS idx_interactions_person ON interactions(person_id, ts);
            """
        )

    # ------------------------------------------------------------- persons
    def create_person(self, display_name: str | None = None) -> str:
        person_id = "person_" + uuid.uuid4().hex[:12]
        with self._db:
            self._db.execute(
                "INSERT INTO persons(person_id, display_name, identity_confirmed, created_at)"
                " VALUES(?,?,?,?)",
                (person_id, display_name, 0, time.time()),
            )
        return person_id

    def confirm_identity(self, person_id: str, display_name: str, *,
                         confirmed_by_user: bool) -> None:
        """Only an explicit user confirmation can set identity."""
        if not confirmed_by_user:
            raise PermissionError("identity requires explicit user confirmation")
        if not display_name.strip():
            raise ValueError("display_name required")
        with self._db:
            cursor = self._db.execute(
                "UPDATE persons SET display_name=?, identity_confirmed=1,"
                " confirmation_source='user' WHERE person_id=?",
                (display_name.strip(), person_id),
            )
        if cursor.rowcount == 0:
            raise KeyError(person_id)

    def get_person(self, person_id: str) -> dict[str, Any] | None:
        row = self._db.execute("SELECT * FROM persons WHERE person_id=?", (person_id,)).fetchone()
        return dict(row) if row else None

    # --------------------------------------------------------- interactions
    def observe_interaction(self, person_id: str, *, kind: str, text: str,
                            source: str, session_id: str | None = None,
                            event_id: str | None = None) -> int:
        if source not in ("user", "model", "system"):
            raise ValueError("source must be user/model/system")
        with self._db:
            cursor = self._db.execute(
                "INSERT INTO interactions(person_id, ts, kind, text, source, session_id, event_id)"
                " VALUES(?,?,?,?,?,?,?)",
                (person_id, time.time(), kind, text, source, session_id, event_id),
            )
        return int(cursor.lastrowid)

    # ---------------------------------------------------------- preferences
    def add_preference(self, person_id: str, *, key: str, value: str,
                       source: str, confidence: float = 0.5) -> int:
        _check_confidence(confidence)
        with self._db:
            cursor = self._db.execute(
                "INSERT INTO preferences(person_id, key, value, source, confidence, updated_at)"
                " VALUES(?,?,?,?,?,?)",
                (person_id, key, value, source, float(confidence), time.time()),
            )
        return int(cursor.lastrowid)

    def correct(self, person_id: str, *, target_kind: str, target_id: str | None,
                old_value: Any, new_value: Any, evidence: dict[str, Any] | None = None,
                source: str = "user") -> int:
        with self._db:
            cursor = self._db.execute(
                "INSERT INTO corrections(person_id, ts, target_kind, target_id,"
                " old_value_json, new_value_json, evidence_json, source)"
                " VALUES(?,?,?,?,?,?,?,?)",
                (person_id, time.time(), target_kind, target_id,
                 _j(old_value), _j(new_value), _j(evidence or {}), source),
            )
        return int(cursor.lastrowid)

    # ---------------------------------------------------------- predictions
    def predict(self, person_id: str, *, claim: str, confidence: float,
                basis: str) -> int:
        _check_confidence(confidence)
        with self._db:
            cursor = self._db.execute(
                "INSERT INTO predictions(person_id, ts, claim, confidence, basis)"
                " VALUES(?,?,?,?,?)",
                (person_id, time.time(), claim, float(confidence), basis),
            )
        return int(cursor.lastrowid)

    def resolve_prediction(self, prediction_id: int, *, outcome: Any,
                           correct: bool | None) -> None:
        with self._db:
            cursor = self._db.execute(
                "UPDATE predictions SET outcome_json=?, correct=?, resolved_at=?"
                " WHERE prediction_id=?",
                (_j(outcome), None if correct is None else int(correct), time.time(),
                 prediction_id),
            )
        if cursor.rowcount == 0:
            raise KeyError(prediction_id)

    # -------------------------------------------------------------- profile
    def profile(self, person_id: str) -> dict[str, Any]:
        person = self.get_person(person_id)
        if person is None:
            raise KeyError(person_id)
        interactions = [dict(r) for r in self._db.execute(
            "SELECT * FROM interactions WHERE person_id=? ORDER BY interaction_id",
            (person_id,))]
        preferences = [dict(r) for r in self._db.execute(
            "SELECT * FROM preferences WHERE person_id=? ORDER BY preference_id",
            (person_id,))]
        corrections = [dict(r) for r in self._db.execute(
            "SELECT * FROM corrections WHERE person_id=? ORDER BY correction_id",
            (person_id,))]
        predictions = [dict(r) for r in self._db.execute(
            "SELECT * FROM predictions WHERE person_id=? ORDER BY prediction_id",
            (person_id,))]
        for row in corrections:
            row["old_value"] = json.loads(row.pop("old_value_json"))
            row["new_value"] = json.loads(row.pop("new_value_json"))
            row["evidence"] = json.loads(row.pop("evidence_json"))
        for row in predictions:
            row["outcome"] = json.loads(row["outcome_json"]) if row["outcome_json"] else None
            row.pop("outcome_json", None)
        return {
            "person": person,
            "interactions": interactions,
            "preferences": preferences,
            "corrections": corrections,
            "predictions": predictions,
        }

    def summary(self) -> dict[str, int]:
        def count(table: str) -> int:
            return int(self._db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
        return {
            "persons": count("persons"),
            "interactions": count("interactions"),
            "preferences": count("preferences"),
            "corrections": count("corrections"),
            "predictions": count("predictions"),
        }

    def close(self) -> None:
        self._db.close()


def _check_confidence(value: float) -> None:
    if not 0.0 <= float(value) <= 1.0:
        raise ValueError("confidence must be in [0, 1]")


def _j(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)
