"""Strict pending-question state machine.

States: open -> awaiting_confirmation -> answered
        open/awaiting -> cancelled

A user message is never written as an answer automatically. The caller must pass
a question_id; ambiguous text becomes a candidate answer and requires an explicit
confirm. Cancelled questions reject answers. Conflict answers create a disputed
record and keep the old one; duplicates return the existing memory.
"""
from __future__ import annotations

import json
import re
import sqlite3
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .memory import LongTermMemory

OPEN_STATES = {"open", "awaiting_confirmation"}


@dataclass
class PendingQuestion:
    pending_id: str
    event_id: str
    ts: float
    observation: str
    question: str
    knowledge_before: str
    affect_json: str
    state: str
    candidate_answer: str | None
    answer: str | None
    cancel_reason: str | None


def _normalize(text: str) -> str:
    return re.sub(r"\s+", "", str(text)).strip().lower()


class ActiveLearning:
    def __init__(self, memory: LongTermMemory, *, path: str | Path | None = None,
                 uncertainty_threshold: float = 0.4):
        self.memory = memory
        self.threshold = float(uncertainty_threshold)
        self.path = Path(path) if path else memory.path.with_name("active.db")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(self.path))
        self._db.row_factory = sqlite3.Row
        self._db.executescript(
            """
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS pending_questions (
                pending_id TEXT PRIMARY KEY,
                event_id TEXT,
                ts REAL NOT NULL,
                observation TEXT NOT NULL,
                question TEXT NOT NULL,
                normalized TEXT NOT NULL,
                knowledge_before TEXT,
                affect_json TEXT NOT NULL,
                state TEXT NOT NULL DEFAULT 'open',
                candidate_answer TEXT,
                answer TEXT,
                cancel_reason TEXT,
                confirmed_at REAL
            );
            CREATE UNIQUE INDEX IF NOT EXISTS ux_question_norm ON pending_questions(normalized);
            """
        )
        self._ensure_columns()

    def _ensure_columns(self) -> None:
        cols = {row[1] for row in self._db.execute("PRAGMA table_info(pending_questions)")}
        for name, ddl in (("state", "TEXT NOT NULL DEFAULT 'open'"),
                          ("candidate_answer", "TEXT"), ("answer", "TEXT"),
                          ("cancel_reason", "TEXT"), ("confirmed_at", "REAL")):
            if name not in cols:
                self._db.execute(f"ALTER TABLE pending_questions ADD COLUMN {name} {ddl}")
        self._db.commit()

    def observe(self, response: Any, observation: str, *,
                affect: dict[str, float] | None = None,
                event_id: str = "") -> PendingQuestion | None:
        if response is None:
            return None
        uncertainty = float(getattr(response, "uncertainty", 0.0) or 0.0)
        questions = list(getattr(response, "questions", []) or [])
        if uncertainty < self.threshold or not questions:
            return None
        question = str(questions[0]).strip()
        if not question:
            return None
        normalized = _normalize(question)
        existing = self._db.execute(
            "SELECT * FROM pending_questions WHERE normalized=?", (normalized,)).fetchone()
        if existing:
            return None
        pending_id = "pq_" + uuid.uuid4().hex[:12]
        with self._db:
            self._db.execute(
                "INSERT INTO pending_questions(pending_id, event_id, ts, observation,"
                " question, normalized, knowledge_before, affect_json, state)"
                " VALUES(?,?,?,?,?,?,?,?, 'open')",
                (pending_id, event_id, time.time(), observation, question, normalized,
                 observation, json.dumps(affect or {}, ensure_ascii=False)),
            )
        return self.get(pending_id)

    def get(self, pending_id: str) -> PendingQuestion | None:
        row = self._db.execute(
            "SELECT * FROM pending_questions WHERE pending_id=?", (pending_id,)).fetchone()
        return _row(row) if row else None

    def latest_pending(self) -> PendingQuestion | None:
        row = self._db.execute(
            "SELECT * FROM pending_questions WHERE state IN ('open','awaiting_confirmation')"
            " ORDER BY ts DESC LIMIT 1").fetchone()
        return _row(row) if row else None

    def list_pending(self) -> list[PendingQuestion]:
        rows = self._db.execute(
            "SELECT * FROM pending_questions WHERE state IN ('open','awaiting_confirmation')"
            " ORDER BY ts").fetchall()
        return [_row(r) for r in rows]

    def submit_answer(self, pending_id: str, text: str) -> PendingQuestion:
        pending = self.get(pending_id)
        if pending is None:
            raise KeyError(pending_id)
        if pending.state not in OPEN_STATES:
            raise ValueError(f"question is not open: {pending.state}")
        text = str(text).strip()
        if not text:
            raise ValueError("empty answer")
        with self._db:
            self._db.execute(
                "UPDATE pending_questions SET state='awaiting_confirmation',"
                " candidate_answer=? WHERE pending_id=?", (text, pending_id))
        return self.get(pending_id)  # type: ignore[return-value]

    def confirm_answer(self, pending_id: str, feedback: str | None = None) -> str:
        pending = self.get(pending_id)
        if pending is None:
            raise KeyError(pending_id)
        if pending.state != "awaiting_confirmation":
            raise ValueError(f"question is not awaiting confirmation: {pending.state}")
        text = (feedback if feedback is not None else pending.candidate_answer or "").strip()
        if not text:
            raise ValueError("no candidate answer")
        return self._write_answer(pending, text)

    def reject_candidate(self, pending_id: str) -> None:
        pending = self.get(pending_id)
        if pending is None:
            raise KeyError(pending_id)
        if pending.state != "awaiting_confirmation":
            raise ValueError(f"question is not awaiting confirmation: {pending.state}")
        with self._db:
            self._db.execute(
                "UPDATE pending_questions SET state='open', candidate_answer=NULL"
                " WHERE pending_id=?", (pending_id,))

    def cancel(self, pending_id: str, reason: str = "") -> None:
        pending = self.get(pending_id)
        if pending is None:
            raise KeyError(pending_id)
        if pending.state == "answered":
            raise ValueError("answered question cannot be cancelled")
        with self._db:
            self._db.execute(
                "UPDATE pending_questions SET state='cancelled', cancel_reason=?"
                " WHERE pending_id=?", (reason, pending_id))

    def answer(self, pending_id: str, feedback: str, *, source: str = "user",
               confidence: float = 0.8,
               affect_after: dict[str, float] | None = None,
               confirmed: bool = True) -> str:
        """Explicit API for tests/tools. Requires confirmed=True and an open question."""
        if not confirmed:
            raise ValueError("explicit confirmation required")
        pending = self.get(pending_id)
        if pending is None:
            raise KeyError(pending_id)
        if pending.state not in OPEN_STATES:
            raise ValueError(f"question is not open: {pending.state}")
        if pending.state == "open":
            pending = self.submit_answer(pending_id, feedback)
        return self._write_answer(pending, feedback, confidence=confidence,
                                  affect_after=affect_after)

    def _write_answer(self, pending: PendingQuestion, feedback: str, *,
                      confidence: float = 0.8,
                      affect_after: dict[str, float] | None = None) -> str:
        subject_key = _normalize(pending.question)
        existing = [m for m in self.memory.by_subject_key(subject_key)
                    if m["status"] in ("user_reported", "externally_verified",
                                       "directly_observed", "corrected")]
        memory_id: str
        if existing:
            same = next((m for m in existing if m["text"].strip() == feedback.strip()), None)
            if same:
                memory_id = same["memory_id"]
            else:
                old = existing[0]
                self.memory.mark_disputed(old["memory_id"], reason="conflicting user answer")
                memory_id = self.memory.add(
                    feedback, kind="semantic", source="user", status="disputed",
                    confidence=confidence, importance=0.8,
                    subject_key=subject_key, conflicts_with=old["memory_id"],
                )
        else:
            memory_id = self.memory.add(
                feedback, kind="semantic", source="user", status="user_reported",
                confidence=confidence, importance=0.8, subject_key=subject_key,
            )
        experience_id = self.memory.record_experience(
            event_id=pending.event_id,
            pending_id=pending.pending_id,
            observation=pending.observation,
            original_question=pending.question,
            user_feedback=feedback,
            knowledge_before=pending.knowledge_before or "",
            knowledge_after=feedback,
            knowledge_status=self.memory.get(memory_id)["status"] if self.memory.get(memory_id) else None,
            source="user",
            confidence=confidence,
            affect_before=json.loads(pending.affect_json or "{}"),
            affect_after=affect_after or {},
            memory_id=memory_id,
        )
        with self._db:
            self._db.execute(
                "UPDATE pending_questions SET state='answered', answer=?,"
                " confirmed_at=? WHERE pending_id=?",
                (feedback, time.time(), pending.pending_id))
        return experience_id

    def pending_count(self) -> int:
        return int(self._db.execute(
            "SELECT COUNT(*) FROM pending_questions WHERE state IN"
            " ('open','awaiting_confirmation')").fetchone()[0])

    @staticmethod
    def is_question(text: str) -> bool:
        low = str(text).strip().lower()
        return bool(re.search(r"[?？]|吗|什么|怎么|为什么|哪|谁|多少", low))

    def close(self) -> None:
        self._db.close()


def _row(row: sqlite3.Row) -> PendingQuestion:
    return PendingQuestion(
        pending_id=row["pending_id"], event_id=row["event_id"], ts=float(row["ts"]),
        observation=row["observation"], question=row["question"],
        knowledge_before=row["knowledge_before"], affect_json=row["affect_json"],
        state=row["state"], candidate_answer=row["candidate_answer"],
        answer=row["answer"], cancel_reason=row["cancel_reason"],
    )
