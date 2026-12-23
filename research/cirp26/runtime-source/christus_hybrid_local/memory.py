"""Long-term memory with explicit knowledge status, provenance and safe retrieval.

Statuses are not "confirmed fact" by default:
  user_reported, directly_observed, externally_verified,
  model_inferred, hypothesis, disputed, corrected.

Retrieval is additive:
  base = semantic + importance + recency + source_reliability
  final = base + bounded affect bonus (episodic only, never protected memories)

Affect can never subtract from semantic/safety/protected memories.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Any

KINDS = {"working", "episodic", "semantic", "procedural"}
SOURCES = {"user", "observation", "external", "model", "hypothesis", "document"}
STATUSES = {
    "user_reported", "directly_observed", "externally_verified",
    "model_inferred", "hypothesis", "disputed", "corrected",
    "document_reported",
}
_EVIDENCE_STATUSES = {"user_reported", "directly_observed",
                      "externally_verified", "corrected", "document_reported"}
RELIABILITY = {
    "user_reported": 0.45,
    "directly_observed": 0.80,
    "externally_verified": 1.00,
    "model_inferred": 0.20,
    "hypothesis": 0.10,
    "disputed": 0.05,
    "corrected": 0.60,
    "document_reported": 0.75,
}
_LEGACY = {
    "confirmed_user": "user_reported",
    "confirmed_observation": "directly_observed",
    "pending_verification": "model_inferred",
    "rejected_no_evidence": "hypothesis",
    "user_provided": "user_reported",
}


def _normalize_status(status: str) -> str:
    return _LEGACY.get(status, status)


def _hash(kind: str, text: str, source: str) -> str:
    return hashlib.sha256(f"{kind}|{text}|{source}".encode("utf-8")).hexdigest()


def _tokens(text: str) -> set[str]:
    low = text.lower()
    chars = set(re.findall(r"[\u4e00-\u9fff]", low))
    words = set(re.findall(r"[a-z0-9_]{2,}", low))
    bigrams = {low[i:i + 2] for i in range(len(low) - 1)
               if "\u4e00" <= low[i] <= "\u9fff" and "\u4e00" <= low[i + 1] <= "\u9fff"}
    return chars | words | bigrams


class LongTermMemory:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(self.path), check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self.attribute_normalizer = None
        self._db.executescript(
            """
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS memories (
                memory_id TEXT PRIMARY KEY,
                kind TEXT NOT NULL,
                text TEXT NOT NULL,
                source TEXT NOT NULL,
                provenance TEXT NOT NULL,
                status TEXT NOT NULL,
                confidence REAL NOT NULL,
                importance REAL NOT NULL,
                content_hash TEXT NOT NULL,
                evidence_ids_json TEXT NOT NULL,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                last_access REAL,
                revision INTEGER NOT NULL DEFAULT 0,
                affect_tag TEXT,
                affect_value REAL,
                protected INTEGER NOT NULL DEFAULT 0,
                subject_key TEXT,
                conflicts_with TEXT
            );
            CREATE UNIQUE INDEX IF NOT EXISTS ux_memory_hash ON memories(kind, content_hash);
            CREATE TABLE IF NOT EXISTS revisions (
                revision_id INTEGER PRIMARY KEY AUTOINCREMENT,
                memory_id TEXT NOT NULL,
                ts REAL NOT NULL,
                old_text TEXT NOT NULL,
                new_text TEXT NOT NULL,
                evidence_json TEXT NOT NULL,
                source TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS experiences (
                experience_id TEXT PRIMARY KEY,
                event_id TEXT,
                pending_id TEXT,
                ts REAL NOT NULL,
                observation TEXT,
                original_question TEXT,
                user_feedback TEXT,
                knowledge_before TEXT,
                knowledge_after TEXT,
                knowledge_status TEXT,
                source TEXT NOT NULL,
                confidence REAL NOT NULL,
                affect_before_json TEXT NOT NULL,
                affect_after_json TEXT NOT NULL,
                memory_id TEXT,
                future_retrieval_count INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS concepts (
                concept_id TEXT PRIMARY KEY,
                name TEXT NOT NULL UNIQUE,
                summary TEXT NOT NULL,
                status TEXT NOT NULL,
                uncertainty REAL NOT NULL,
                mastery REAL NOT NULL,
                provenance TEXT NOT NULL,
                kind TEXT NOT NULL DEFAULT 'abstract_concept',
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                metadata_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS concept_attributes (
                concept_id TEXT NOT NULL,
                attribute TEXT NOT NULL,
                status TEXT NOT NULL,
                confidence REAL NOT NULL,
                attribute_name TEXT DEFAULT '',
                description TEXT DEFAULT '',
                provenance TEXT DEFAULT 'qwen',
                uncertainty REAL DEFAULT 0.6,
                evidence TEXT DEFAULT '',
                source_span TEXT DEFAULT ''
            );
            CREATE TABLE IF NOT EXISTS concept_relations (
                from_concept TEXT NOT NULL,
                relation TEXT NOT NULL,
                to_concept TEXT NOT NULL,
                status TEXT NOT NULL,
                confidence REAL NOT NULL,
                source TEXT DEFAULT 'qwen',
                uncertainty REAL DEFAULT 0.7,
                evidence TEXT DEFAULT '',
                direction TEXT DEFAULT 'subject->object',
                conditions TEXT DEFAULT ''
            );
            CREATE TABLE IF NOT EXISTS concept_evidence (
                concept_id TEXT NOT NULL,
                memory_id TEXT NOT NULL,
                role TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS sensor_experiences (
                experience_id TEXT PRIMARY KEY,
                started_at REAL NOT NULL,
                ended_at REAL NOT NULL,
                modalities_json TEXT NOT NULL,
                visual_events_json TEXT NOT NULL,
                audio_events_json TEXT NOT NULL,
                visual_observation TEXT,
                audio_observation TEXT,
                language_json TEXT,
                association_json TEXT,
                uncertainty REAL,
                data_json TEXT,
                created_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS entity_state_history (
                state_id INTEGER PRIMARY KEY AUTOINCREMENT,
                entity_id TEXT NOT NULL,
                object_instance_id TEXT,
                observation_id TEXT,
                label TEXT,
                state_json TEXT NOT NULL,
                observed_at REAL,
                source TEXT,
                confidence REAL,
                created_at REAL NOT NULL,
                UNIQUE(object_instance_id, observation_id)
            );
            CREATE TABLE IF NOT EXISTS knowledge_gaps (
                gap_id TEXT PRIMARY KEY,
                concept TEXT NOT NULL,
                question TEXT NOT NULL,
                created_at REAL NOT NULL,
                resolved_at REAL,
                attempts INTEGER NOT NULL DEFAULT 0,
                last_attempt REAL
            );
            CREATE TABLE IF NOT EXISTS knowledge_documents (
                doc_id TEXT PRIMARY KEY,
                path TEXT NOT NULL UNIQUE,
                sha256 TEXT NOT NULL,
                mtime REAL NOT NULL,
                size INTEGER NOT NULL,
                version INTEGER NOT NULL,
                ingested_at REAL NOT NULL,
                status TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS learning_decisions (
                decision_id TEXT PRIMARY KEY,
                ts REAL NOT NULL,
                step INTEGER,
                state_json TEXT NOT NULL,
                need_json TEXT NOT NULL,
                affect_json TEXT NOT NULL,
                candidates_json TEXT NOT NULL,
                chosen_json TEXT NOT NULL,
                reason TEXT NOT NULL,
                qwen_used INTEGER NOT NULL,
                result_json TEXT NOT NULL,
                concept_ids_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS knowledge_revisions (
                revision_id TEXT PRIMARY KEY,
                concept_id TEXT NOT NULL,
                ts REAL NOT NULL,
                old_summary TEXT NOT NULL,
                new_summary TEXT NOT NULL,
                reason TEXT NOT NULL,
                source TEXT NOT NULL,
                old_metadata_json TEXT NOT NULL,
                new_metadata_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS knowledge_uses (
                use_id TEXT PRIMARY KEY,
                ts REAL NOT NULL,
                query TEXT NOT NULL,
                concept_id TEXT NOT NULL,
                context_json TEXT NOT NULL,
                stage TEXT DEFAULT 'injected',
                inference TEXT DEFAULT '',
                prompt_text TEXT DEFAULT '',
                prompt_tokens INTEGER DEFAULT 0,
                generation_tokens INTEGER DEFAULT 0,
                context_size INTEGER DEFAULT 0,
                generation_budget INTEGER DEFAULT 0,
                finish_reason TEXT DEFAULT '',
                truncated INTEGER DEFAULT 0,
                parsed_json TEXT DEFAULT '',
                subject_evaluation TEXT DEFAULT ''
            );
            CREATE TABLE IF NOT EXISTS inferences (
                inference_id TEXT PRIMARY KEY,
                created_at REAL NOT NULL,
                originating_task TEXT NOT NULL,
                source_concepts_json TEXT NOT NULL,
                source_attributes_json TEXT NOT NULL,
                target_question TEXT NOT NULL,
                content TEXT NOT NULL,
                reasoning_basis TEXT NOT NULL,
                applicability TEXT NOT NULL,
                alternatives TEXT NOT NULL,
                provenance TEXT NOT NULL,
                uncertainty REAL NOT NULL,
                evidence TEXT NOT NULL,
                status TEXT NOT NULL,
                source_visual_objects_json TEXT DEFAULT '[]',
                source_inferences_json TEXT DEFAULT '[]',
                subject_evaluation_json TEXT DEFAULT '',
                evaluated_at REAL,
                acceptance TEXT DEFAULT '',
                limitations TEXT DEFAULT '',
                next_question TEXT DEFAULT '',
                influenced_at REAL,
                influenced_by_goal TEXT DEFAULT '',
                influence_status TEXT DEFAULT '',
                review_attempts INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS visual_objects (
                object_instance_id TEXT PRIMARY KEY,
                observation_id TEXT NOT NULL,
                label TEXT NOT NULL,
                visible_attributes_json TEXT NOT NULL,
                source_image TEXT NOT NULL,
                provenance TEXT NOT NULL,
                uncertainty REAL NOT NULL,
                status TEXT NOT NULL,
                memory_id TEXT,
                created_at REAL NOT NULL,
                UNIQUE(observation_id, label)
            );
            CREATE TABLE IF NOT EXISTS visual_relations (
                relation_id TEXT PRIMARY KEY,
                observation_id TEXT NOT NULL,
                subject_label TEXT NOT NULL,
                predicate TEXT NOT NULL,
                object_label TEXT NOT NULL,
                relation_type TEXT NOT NULL,
                provenance TEXT NOT NULL,
                evidence TEXT NOT NULL,
                uncertainty REAL NOT NULL,
                applicability TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at REAL NOT NULL,
                UNIQUE(observation_id, subject_label, predicate, object_label)
            );
            CREATE TABLE IF NOT EXISTS visual_concept_links (
                link_id TEXT PRIMARY KEY,
                object_instance_id TEXT NOT NULL,
                concept_id TEXT NOT NULL,
                link_type TEXT NOT NULL,
                provenance TEXT NOT NULL,
                uncertainty REAL NOT NULL,
                status TEXT NOT NULL,
                created_at REAL NOT NULL,
                UNIQUE(object_instance_id, concept_id)
            );
            CREATE TABLE IF NOT EXISTS applications (
                application_id TEXT PRIMARY KEY,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                decision_id TEXT DEFAULT '',
                goal_id TEXT DEFAULT '',
                intent_id TEXT DEFAULT '',
                source_concept TEXT NOT NULL,
                source_inference TEXT DEFAULT '',
                source_evidence TEXT DEFAULT '',
                source_evidence_quality TEXT DEFAULT '',
                target_context TEXT DEFAULT '',
                target_memory_id TEXT DEFAULT '',
                application_reason TEXT DEFAULT '',
                preconditions TEXT DEFAULT '',
                expected_outcome TEXT DEFAULT '',
                expected_observation TEXT DEFAULT '',
                actual_action TEXT DEFAULT '',
                actual_observation TEXT DEFAULT '',
                result TEXT DEFAULT '',
                result_detail_json TEXT DEFAULT '',
                uncertainty REAL DEFAULT 0.6,
                status TEXT NOT NULL,
                verification_basis TEXT DEFAULT '',
                outcome_verified INTEGER NOT NULL DEFAULT 0,
                appraisal_json TEXT DEFAULT '',
                notes TEXT DEFAULT ''
            );
            CREATE INDEX IF NOT EXISTS ix_app_status ON applications(status);
            CREATE INDEX IF NOT EXISTS ix_app_concept ON applications(source_concept);
            CREATE TABLE IF NOT EXISTS visual_predictions (
                prediction_id TEXT PRIMARY KEY,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                decision_id TEXT DEFAULT '',
                goal_id TEXT DEFAULT '',
                target_concept TEXT DEFAULT '',
                observation_target TEXT DEFAULT '',
                sensor_source TEXT DEFAULT '',
                expected_attributes_json TEXT DEFAULT '[]',
                expected_relations_json TEXT DEFAULT '[]',
                expected_change TEXT DEFAULT '',
                prediction_rationale TEXT DEFAULT '',
                contrary_observation TEXT DEFAULT '',
                frozen INTEGER NOT NULL DEFAULT 1,
                status TEXT NOT NULL,
                observation_id TEXT DEFAULT '',
                image_hash TEXT DEFAULT '',
                model_version TEXT DEFAULT '',
                observed_attributes_json TEXT DEFAULT '[]',
                observed_relations_json TEXT DEFAULT '[]',
                observed_change TEXT DEFAULT '',
                comparison TEXT DEFAULT '',
                uncertainty REAL DEFAULT 0.6,
                verification_basis TEXT DEFAULT '',
                evidence_reference TEXT DEFAULT '',
                subject_evaluation_json TEXT DEFAULT ''
            );
            CREATE INDEX IF NOT EXISTS ix_vpred_status ON visual_predictions(status);
            CREATE TABLE IF NOT EXISTS visual_intents (
                intent_id TEXT PRIMARY KEY,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                decision_id TEXT DEFAULT '',
                goal_id TEXT DEFAULT '',
                target_concept TEXT DEFAULT '',
                observation_target TEXT DEFAULT '',
                reason TEXT DEFAULT '',
                expected_attributes_json TEXT DEFAULT '[]',
                expected_relations_json TEXT DEFAULT '[]',
                priority REAL DEFAULT 0.5,
                uncertainty REAL DEFAULT 0.6,
                status TEXT NOT NULL DEFAULT 'candidate',
                blocked_reason TEXT DEFAULT '',
                next_evaluation_condition TEXT DEFAULT '',
                last_evaluated_at REAL,
                attempts INTEGER NOT NULL DEFAULT 0,
                subject_decision TEXT DEFAULT '',
                evidence_reference TEXT DEFAULT ''
            );
            CREATE INDEX IF NOT EXISTS ix_vintent_status ON visual_intents(status);
            """
        )
        self._ensure_columns()

    def _ensure_columns(self) -> None:
        cols = {row[1] for row in self._db.execute("PRAGMA table_info(memories)")}
        for name, ddl in (
            ("affect_tag", "TEXT"), ("affect_value", "REAL"),
            ("protected", "INTEGER NOT NULL DEFAULT 0"),
            ("subject_key", "TEXT"), ("conflicts_with", "TEXT"),
        ):
            if name not in cols:
                self._db.execute(f"ALTER TABLE memories ADD COLUMN {name} {ddl}")
        exp_cols = {row[1] for row in self._db.execute("PRAGMA table_info(experiences)")}
        for name, ddl in (("pending_id", "TEXT"), ("knowledge_status", "TEXT")):
            if name not in exp_cols:
                self._db.execute(f"ALTER TABLE experiences ADD COLUMN {name} {ddl}")
        gap_cols = {row[1] for row in self._db.execute("PRAGMA table_info(knowledge_gaps)")}
        for name, ddl in (("attempts", "INTEGER NOT NULL DEFAULT 0"), ("last_attempt", "REAL"),
                          ("quarantined", "INTEGER NOT NULL DEFAULT 0"),
                          ("source", "TEXT DEFAULT ''"),
                          ("status", "TEXT DEFAULT 'open'"),
                          ("last_error", "TEXT DEFAULT ''"),
                          ("retry_after", "REAL"), ("research_json", "TEXT DEFAULT '{}'")):
            if name not in gap_cols:
                self._db.execute(f"ALTER TABLE knowledge_gaps ADD COLUMN {name} {ddl}")
        self._db.execute(
            """CREATE TABLE IF NOT EXISTS source_experiences(
                experience_id TEXT PRIMARY KEY,
                source_key TEXT,
                provider TEXT,
                query TEXT,
                status TEXT,
                http_code INTEGER,
                error TEXT DEFAULT '',
                attempted_at REAL,
                retry_after REAL)""")
        self._db.execute(
            """CREATE TABLE IF NOT EXISTS gap_status_history(
                history_id TEXT PRIMARY KEY,
                concept TEXT,
                from_status TEXT,
                to_status TEXT,
                reason TEXT DEFAULT '',
                changed_at REAL)""")
        rel_cols = {row[1] for row in self._db.execute("PRAGMA table_info(concept_relations)")}
        for name, ddl in (("source", "TEXT DEFAULT 'qwen'"),
                          ("uncertainty", "REAL DEFAULT 0.7"), ("evidence", "TEXT DEFAULT ''"),
                          ("direction", "TEXT DEFAULT 'subject->object'"),
                          ("conditions", "TEXT DEFAULT ''")):
            if name not in rel_cols:
                self._db.execute(f"ALTER TABLE concept_relations ADD COLUMN {name} {ddl}")
        attr_cols = {row[1] for row in self._db.execute("PRAGMA table_info(concept_attributes)")}
        for name, ddl in (("attribute_name", "TEXT DEFAULT ''"),
                          ("description", "TEXT DEFAULT ''"),
                          ("provenance", "TEXT DEFAULT 'qwen'"),
                          ("uncertainty", "REAL DEFAULT 0.6"),
                          ("evidence", "TEXT DEFAULT ''"),
                          ("source_span", "TEXT DEFAULT ''")):
            if name not in attr_cols:
                self._db.execute(f"ALTER TABLE concept_attributes ADD COLUMN {name} {ddl}")
        concept_cols = {row[1] for row in self._db.execute("PRAGMA table_info(concepts)")}
        if "kind" not in concept_cols:
            self._db.execute("ALTER TABLE concepts ADD COLUMN kind TEXT NOT NULL DEFAULT 'abstract_concept'")
        # exposure  = how much source material about the concept has been read
        # understanding = how much of that material was actually explained
        # mastery   = only updated when the concept was used successfully
        for name, ddl in (("exposure", "REAL NOT NULL DEFAULT 0"),
                          ("understanding", "REAL NOT NULL DEFAULT 0"),
                          ("mastery_basis", "TEXT DEFAULT ''"),
                          ("understanding_basis", "TEXT DEFAULT ''"),
                          ("grounding_coverage", "REAL NOT NULL DEFAULT 0"),
                          ("understanding_legacy", "REAL"),
                          ("applied_count", "INTEGER NOT NULL DEFAULT 0"),
                          ("last_applied_at", "REAL"),
                          ("qualified_name", "TEXT DEFAULT ''")):
            if name not in concept_cols:
                self._db.execute(f"ALTER TABLE concepts ADD COLUMN {name} {ddl}")
        self._db.execute(
            """CREATE TABLE IF NOT EXISTS claim_assessments(
                assessment_id TEXT PRIMARY KEY,
                inference_id TEXT,
                concept TEXT,
                claim TEXT,
                quote TEXT,
                quote_verified INTEGER DEFAULT 0,
                support_level TEXT DEFAULT 'unassessed',
                support_score REAL DEFAULT 0,
                reason TEXT DEFAULT '',
                target_memory_id TEXT DEFAULT '',
                created_at REAL)""")
        # Cross-observation entity identity and change events for real vision.
        visual_cols = {row[1] for row in self._db.execute("PRAGMA table_info(visual_objects)")}
        for name, ddl in (("entity_id", "TEXT DEFAULT ''"),
                          ("first_seen", "REAL"),
                          ("last_seen", "REAL"),
                          ("state_json", "TEXT DEFAULT ''"),
                          ("observation_count", "INTEGER NOT NULL DEFAULT 1"),
                          ("pid", "INTEGER"), ("process_started", "REAL"),
                          ("code_mtime", "REAL")):
            if name not in visual_cols:
                self._db.execute(f"ALTER TABLE visual_objects ADD COLUMN {name} {ddl}")
        self._db.execute(
            """CREATE TABLE IF NOT EXISTS visual_events(
                event_id TEXT PRIMARY KEY,
                entity_id TEXT,
                observation_id TEXT,
                event_type TEXT,
                before_json TEXT DEFAULT '',
                after_json TEXT DEFAULT '',
                evidence_image TEXT DEFAULT '',
                provenance TEXT DEFAULT 'model_inferred',
                created_at REAL)""")
        event_cols = {row[1] for row in self._db.execute("PRAGMA table_info(visual_events)")}
        for name, ddl in (("pid", "INTEGER"), ("process_started", "REAL"),
                          ("code_mtime", "REAL")):
            if name not in event_cols:
                self._db.execute(f"ALTER TABLE visual_events ADD COLUMN {name} {ddl}")
        use_cols = {row[1] for row in self._db.execute("PRAGMA table_info(knowledge_uses)")}
        for name, ddl in (("stage", "TEXT DEFAULT 'injected'"), ("inference", "TEXT DEFAULT ''"),
                          ("prompt_text", "TEXT DEFAULT ''"),
                          ("prompt_tokens", "INTEGER DEFAULT 0"),
                          ("generation_tokens", "INTEGER DEFAULT 0"),
                          ("context_size", "INTEGER DEFAULT 0"),
                          ("generation_budget", "INTEGER DEFAULT 0"),
                          ("finish_reason", "TEXT DEFAULT ''"),
                          ("truncated", "INTEGER DEFAULT 0"),
                          ("parsed_json", "TEXT DEFAULT ''"),
                          ("subject_evaluation", "TEXT DEFAULT ''"),
                          ("subject_evaluated", "INTEGER NOT NULL DEFAULT 0"),
                          ("evaluated_at", "REAL"),
                          ("decision_id", "TEXT DEFAULT ''")):
            if name not in use_cols:
                self._db.execute(f"ALTER TABLE knowledge_uses ADD COLUMN {name} {ddl}")
        inf_cols = {row[1] for row in self._db.execute("PRAGMA table_info(inferences)")}
        for name, ddl in (("source_visual_objects_json", "TEXT DEFAULT '[]'"),
                          ("source_inferences_json", "TEXT DEFAULT '[]'"),
                          ("subject_evaluation_json", "TEXT DEFAULT ''"),
                          ("evaluated_at", "REAL"),
                          ("acceptance", "TEXT DEFAULT ''"),
                          ("limitations", "TEXT DEFAULT ''"),
                          ("next_question", "TEXT DEFAULT ''")):
            if name not in inf_cols:
                self._db.execute(f"ALTER TABLE inferences ADD COLUMN {name} {ddl}")
        inf_cols = {row[1] for row in self._db.execute("PRAGMA table_info(inferences)")}
        for name, ddl in (("influenced_at", "REAL"), ("influenced_by_goal", "TEXT DEFAULT ''"),
                          ("influence_status", "TEXT DEFAULT ''"),
                          ("review_attempts", "INTEGER NOT NULL DEFAULT 0"),
                          ("support_basis", "TEXT DEFAULT ''")):
            if name not in inf_cols:
                self._db.execute(f"ALTER TABLE inferences ADD COLUMN {name} {ddl}")
        claim_cols = {row[1] for row in self._db.execute(
            "PRAGMA table_info(claim_assessments)")}
        if "support_basis" not in claim_cols:
            self._db.execute(
                "ALTER TABLE claim_assessments ADD COLUMN support_basis TEXT DEFAULT ''")
        self._db.commit()

    def add(self, text: str, *, kind: str = "episodic", source: str = "user",
            status: str | None = None, confidence: float = 0.6,
            importance: float = 0.5, evidence_ids: list[str] | None = None,
            affect_tag: str | None = None, affect_value: float | None = None,
            protected: bool | None = None, subject_key: str | None = None,
            conflicts_with: str | None = None) -> str:
        text = text.strip()
        if not text:
            raise ValueError("empty memory")
        if kind not in KINDS:
            raise ValueError(f"unknown kind: {kind}")
        if source not in SOURCES:
            raise ValueError(f"unknown source: {source}")
        if status is None:
            if source == "user":
                status = "user_reported"
            elif source == "observation":
                status = "directly_observed"
            elif source == "external":
                status = "externally_verified"
            elif source == "document":
                status = "document_reported"
            elif source == "model":
                status = "model_inferred" if confidence >= 0.7 else "hypothesis"
            else:
                status = "hypothesis"
        status = _normalize_status(status)
        if status not in STATUSES:
            raise ValueError(f"unknown status: {status}")
        if protected is None:
            protected = kind in ("semantic", "procedural") or importance >= 0.9
        content_hash = _hash(kind, text, source)
        existing = self._db.execute(
            "SELECT memory_id FROM memories WHERE kind=? AND content_hash=?",
            (kind, content_hash)).fetchone()
        if existing:
            return str(existing["memory_id"])
        memory_id = "mem_" + uuid.uuid4().hex[:12]
        now = time.time()
        with self._db:
            self._db.execute(
                """INSERT INTO memories(memory_id, kind, text, source, provenance, status,
                    confidence, importance, content_hash, evidence_ids_json, created_at,
                    updated_at, revision, affect_tag, affect_value, protected, subject_key,
                    conflicts_with) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,0,?,?,?,?,?)""",
                (memory_id, kind, text, source, source, status, float(confidence),
                 float(importance), content_hash,
                 json.dumps(evidence_ids or [], ensure_ascii=False), now, now,
                 affect_tag, None if affect_value is None else float(affect_value),
                 1 if protected else 0, subject_key, conflicts_with),
            )
        return memory_id

    def get(self, memory_id: str) -> dict[str, Any] | None:
        row = self._db.execute("SELECT * FROM memories WHERE memory_id=?", (memory_id,)).fetchone()
        if not row:
            return None
        out = dict(row)
        out["evidence_ids"] = json.loads(out.pop("evidence_ids_json"))
        out["revisions"] = self.history(memory_id)
        return out

    def history(self, memory_id: str) -> list[dict[str, Any]]:
        rows = self._db.execute(
            "SELECT * FROM revisions WHERE memory_id=? ORDER BY revision_id",
            (memory_id,)).fetchall()
        return [dict(r) for r in rows]

    def by_subject_key(self, subject_key: str) -> list[dict[str, Any]]:
        rows = self._db.execute(
            "SELECT * FROM memories WHERE subject_key=? ORDER BY created_at",
            (subject_key,)).fetchall()
        return [dict(r) for r in rows]

    def correct(self, memory_id: str, new_text: str, *, evidence: dict[str, Any] | None = None,
                source: str = "user") -> None:
        row = self._db.execute("SELECT text FROM memories WHERE memory_id=?", (memory_id,)).fetchone()
        if not row:
            raise KeyError(memory_id)
        now = time.time()
        with self._db:
            self._db.execute(
                "INSERT INTO revisions(memory_id, ts, old_text, new_text, evidence_json, source)"
                " VALUES(?,?,?,?,?,?)",
                (memory_id, now, row["text"], new_text,
                 json.dumps(evidence or {}, ensure_ascii=False), source),
            )
            self._db.execute(
                "UPDATE memories SET text=?, updated_at=?, revision=revision+1,"
                " status='corrected' WHERE memory_id=?",
                (new_text, now, memory_id),
            )

    def mark_disputed(self, memory_id: str, *, reason: str = "") -> None:
        with self._db:
            self._db.execute(
                "UPDATE memories SET status='disputed', updated_at=?, revision=revision+1"
                " WHERE memory_id=?", (time.time(), memory_id))
            self._db.execute(
                "INSERT INTO revisions(memory_id, ts, old_text, new_text, evidence_json, source)"
                " SELECT memory_id, ?, text, text, ?, 'system' FROM memories WHERE memory_id=?",
                (time.time(), json.dumps({"reason": reason}, ensure_ascii=False), memory_id))

    def retrieve(self, query: str, *, k: int = 5,
                 kinds: set[str] | None = None,
                 affect: dict[str, float] | None = None,
                 affect_gain: float = 0.12) -> list[dict[str, Any]]:
        q = _tokens(query)
        q_norm = re.sub(r"\s+", "", str(query or ""))
        rows = self._db.execute("SELECT * FROM memories").fetchall()
        reviewed = None
        now = time.time()
        scored: list[tuple[float, dict[str, Any]]] = []
        for row in rows:
            if kinds and row["kind"] not in kinds:
                continue
            text = row["text"]
            # The current user turn is stored as a memory before it is
            # retrieved; without a penalty it can outrank every informative
            # record as an "exact" character match. It is still returned so that
            # EvidenceBuilder can classify and drop it explicitly.
            is_echo = (row["source"] == "user"
                       and re.sub(r"\s+", "", str(text or "")) == q_norm)
            if row["source"] == "model" and row["kind"] == "semantic" and text.startswith("[concept] "):
                if reviewed is None:
                    reviewed = {c["name"]:c["summary"] for c in self.concepts() if "extraction_review" in c}
                if row["subject_key"] in reviewed and row["status"] == "model_inferred":
                    text = f"[concept] {row['subject_key']}: {reviewed[row['subject_key']]}"
            m = _tokens(text)
            overlap = len(q & m)
            semantic = overlap / max(1.0, math.sqrt(len(q) or 1))
            importance = 0.25 * float(row["importance"])
            recency = 0.05 * math.exp(-max(0.0, now - float(row["created_at"])) / 86400.0)
            status = _normalize_status(row["status"])
            reliability = 0.20 * RELIABILITY.get(status, 0.2)
            base = semantic + importance + recency + reliability
            protected = bool(row["protected"]) or row["kind"] in ("semantic", "procedural")
            tag = row["affect_tag"] if "affect_tag" in row.keys() else None
            affect_bonus = 0.0
            if (affect and tag and not protected and row["kind"] == "episodic"
                    and overlap > 0):
                affect_bonus = max(-0.06, min(0.06, float(affect_gain) *
                                              (float(affect.get(tag, 0.5)) - 0.5)))
            final = base + affect_bonus
            if is_echo:
                final -= 0.60
            if final <= 0:
                continue
            item = dict(row)
            item["text"] = text
            item["evidence_ids"] = json.loads(item.pop("evidence_ids_json"))
            item["status"] = status
            item["protected"] = protected
            item["score"] = round(final, 6)
            item["score_breakdown"] = {
                "semantic": round(semantic, 6),
                "importance": round(importance, 6),
                "recency": round(recency, 6),
                "source_reliability": round(reliability, 6),
                "base": round(base, 6),
                "affect_bonus": round(affect_bonus, 6),
                "final": round(final, 6),
                "protected": protected,
            }
            scored.append((final, item))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        out = [item for _, item in scored[:k]]
        with self._db:
            for item in out:
                self._db.execute("UPDATE memories SET last_access=? WHERE memory_id=?",
                                 (now, item["memory_id"]))
                self._db.execute(
                    "UPDATE experiences SET future_retrieval_count=future_retrieval_count+1"
                    " WHERE memory_id=?", (item["memory_id"],))
        return out

    def record_experience(self, *, event_id: str, observation: str, original_question: str,
                          user_feedback: str, knowledge_before: str, knowledge_after: str,
                          source: str, confidence: float, affect_before: dict,
                          affect_after: dict, memory_id: str | None,
                          pending_id: str | None = None,
                          knowledge_status: str | None = None) -> str:
        experience_id = "exp_" + uuid.uuid4().hex[:12]
        with self._db:
            self._db.execute(
                """INSERT INTO experiences(experience_id, event_id, pending_id, ts,
                    observation, original_question, user_feedback, knowledge_before,
                    knowledge_after, knowledge_status, source, confidence,
                    affect_before_json, affect_after_json, memory_id)
                    VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (experience_id, event_id, pending_id, time.time(), observation,
                 original_question, user_feedback, knowledge_before, knowledge_after,
                 knowledge_status, source, float(confidence),
                 json.dumps(affect_before, ensure_ascii=False),
                 json.dumps(affect_after, ensure_ascii=False), memory_id),
            )
        return experience_id

    def experiences(self) -> list[dict[str, Any]]:
        rows = self._db.execute("SELECT * FROM experiences ORDER BY ts").fetchall()
        out = []
        for row in rows:
            item = dict(row)
            item["affect_before"] = json.loads(item.pop("affect_before_json"))
            item["affect_after"] = json.loads(item.pop("affect_after_json"))
            out.append(item)
        return out

    def facts(self) -> list[dict[str, Any]]:
        rows = self._db.execute(
            "SELECT * FROM memories WHERE status IN ('user_reported','directly_observed',"
            "'externally_verified','corrected','document_reported') ORDER BY updated_at DESC").fetchall()
        return [dict(r) for r in rows]

    def conflicts(self) -> list[dict[str, Any]]:
        rows = self._db.execute(
            "SELECT * FROM memories WHERE status='disputed' ORDER BY updated_at DESC").fetchall()
        return [dict(r) for r in rows]

    def upsert_concept(self, name: str, summary: str, *,
                       status: str = "model_inferred", uncertainty: float = 0.6,
                       attributes: list[str] | None = None,
                       relations: list[dict[str, str]] | None = None,
                       evidence_ids: list[str] | None = None,
                       metadata: dict[str, Any] | None = None,
                       provenance: str = "qwen",
                       kind: str = "abstract_concept",
                       attribute_details: list[dict[str, Any]] | None = None,
                       relation_details: list[dict[str, Any]] | None = None,
                       exposure_delta: float = 0.0,
                       qualified_name: str = "") -> str:
        name = name.strip()[:120]
        if not name:
            raise ValueError("empty concept name")
        now = time.time()
        row = self._db.execute(
            "SELECT concept_id, mastery, summary, metadata_json, exposure FROM concepts"
            " WHERE name=?", (name,)).fetchone()
        if row:
            concept_id = str(row["concept_id"])
            mastery = float(row["mastery"])
            exposure = float(row["exposure"] or 0.0) + max(0.0, float(exposure_delta))
            if str(row["summary"]) != summary[:2000]:
                with self._db:
                    self._db.execute(
                        "INSERT INTO knowledge_revisions(revision_id,concept_id,ts,old_summary,"
                        "new_summary,reason,source,old_metadata_json,new_metadata_json)"
                        " VALUES(?,?,?,?,?,?,?,?,?)",
                        ("rev_" + uuid.uuid4().hex[:12], concept_id, time.time(),
                         str(row["summary"]), summary[:2000],
                         "new model attempt; prior version retained", provenance,
                         str(row["metadata_json"] or "{}"),
                         json.dumps(metadata or {}, ensure_ascii=False)))
        else:
            concept_id = "concept_" + uuid.uuid4().hex[:12]
            mastery = 0.15
            exposure = max(0.0, float(exposure_delta))
        with self._db:
            self._db.execute(
                """INSERT INTO concepts(concept_id,name,summary,status,uncertainty,mastery,
                    provenance,kind,created_at,updated_at,metadata_json,exposure,
                    qualified_name)
                    VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)
                    ON CONFLICT(name) DO UPDATE SET summary=excluded.summary,
                    status=excluded.status, uncertainty=excluded.uncertainty,
                    kind=excluded.kind, exposure=excluded.exposure,
                    qualified_name=CASE WHEN excluded.qualified_name<>'' THEN
                        excluded.qualified_name ELSE concepts.qualified_name END,
                    updated_at=excluded.updated_at, metadata_json=excluded.metadata_json""",
                (concept_id, name, summary[:2000], status, float(uncertainty),
                 mastery, provenance, kind, now, now,
                 json.dumps(metadata or {}, ensure_ascii=False), exposure,
                 qualified_name[:160]))
            for detail in attribute_details or []:
                text = str(detail.get("attribute") or detail.get("text") or "").strip()
                if not text:
                    continue
                self._db.execute(
                    "INSERT INTO concept_attributes(concept_id,attribute,status,confidence,"
                    "attribute_name,description,provenance,uncertainty,evidence,source_span)"
                    " VALUES(?,?,?,?,?,?,?,?,?,?)",
                    (concept_id, text[:500],
                     str(detail.get("status") or status),
                     1.0 - float(detail.get("uncertainty", uncertainty)),
                     str(detail.get("attribute_name") or "")[:200],
                     str(detail.get("description") or "")[:1000],
                     str(detail.get("provenance") or provenance)[:80],
                     float(detail.get("uncertainty", uncertainty)),
                     str(detail.get("evidence") or "")[:1000],
                     str(detail.get("source_span") or "")[:1000]))
            for attribute in attributes or []:
                if str(attribute).strip():
                    self._db.execute(
                        "INSERT INTO concept_attributes(concept_id,attribute,status,confidence,"
                        "provenance) VALUES(?,?,?,?,?)",
                        (concept_id, str(attribute)[:500], status,
                         1.0 - float(uncertainty), provenance))
            for rel in relation_details or []:
                self._db.execute(
                    "INSERT INTO concept_relations(from_concept,relation,to_concept,status,"
                    "confidence,source,uncertainty,evidence,conditions)"
                    " VALUES(?,?,?,?,?,?,?,?,?)",
                    (name, str(rel.get("relation") or "")[:200],
                     str(rel.get("to") or "")[:200],
                     str(rel.get("status") or status),
                     1.0 - float(rel.get("uncertainty", uncertainty)),
                     str(rel.get("source") or provenance)[:80],
                     float(rel.get("uncertainty", uncertainty)),
                     str(rel.get("evidence") or "")[:1000],
                     str(rel.get("conditions") or "")[:500]))
            for rel in relations or []:
                self._db.execute(
                    "INSERT INTO concept_relations(from_concept,relation,to_concept,status,"
                    "confidence,source,uncertainty,evidence) VALUES(?,?,?,?,?,?,?,?)",
                    (name, str(rel.get("relation", ""))[:200],
                     str(rel.get("to", ""))[:200], status, 1.0 - float(uncertainty),
                     str(rel.get("source", provenance))[:80], float(uncertainty),
                     str(rel.get("evidence", ""))[:500]))
            for memory_id in evidence_ids or []:
                self._db.execute(
                    "INSERT INTO concept_evidence(concept_id,memory_id,role) VALUES(?,?,?)",
                    (concept_id, memory_id, "support"))
        # A concept summary is also retrievable semantic memory.  Its source must
        # follow the concept provenance: an external document summary used to be
        # stored as source="model"/status="model_inferred", which silently
        # demoted every ingested source to a model guess.
        external = provenance in ("external_document", "document")
        user_stated = provenance == "user_statement"
        self.add(f"[concept] {name}: {summary[:800]}", kind="semantic",
                 source=("user" if user_stated else
                         "document" if external else "model"),
                 status=("user_reported" if user_stated else
                         "document_reported" if external else "model_inferred"),
                 confidence=max(0.1, 1.0 - float(uncertainty)),
                 importance=0.65, subject_key=name)
        return concept_id

    def update_concept_progress(self, name: str, *, delta: float,
                                uncertainty_delta: float = 0.0) -> dict[str, float]:
        """Advance mastery/uncertainty after a real structural gain.

        `mastery` was written once at 0.15 and never updated anywhere, so the
        "lowest-mastery concept" goal selected the same concept forever.
        """
        row = self._db.execute("SELECT concept_id, mastery, uncertainty FROM concepts"
                               " WHERE name=?", (name,)).fetchone()
        if not row:
            return {}
        mastery = max(0.0, min(1.0, float(row["mastery"]) + float(delta)))
        uncertainty = max(0.05, min(1.0, float(row["uncertainty"])
                                  + float(uncertainty_delta)))
        with self._db:
            self._db.execute("UPDATE concepts SET mastery=?, uncertainty=?, updated_at=?"
                             " WHERE concept_id=?",
                             (mastery, uncertainty, time.time(), row["concept_id"]))
        return {"mastery": round(mastery, 6), "uncertainty": round(uncertainty, 6)}

    def adjust_uncertainty(self, name: str, delta: float) -> dict[str, float]:
        """Change uncertainty without touching mastery (reading is not knowing)."""
        row = self._db.execute("SELECT concept_id, uncertainty FROM concepts WHERE name=?",
                               (name,)).fetchone()
        if not row:
            return {}
        value = max(0.05, min(1.0, float(row["uncertainty"]) + float(delta)))
        with self._db:
            self._db.execute("UPDATE concepts SET uncertainty=?, updated_at=?"
                             " WHERE concept_id=?", (value, time.time(), row["concept_id"]))
        return {"uncertainty": round(value, 6)}

    def set_grounding(self, name: str, value: float, basis: str = "") -> dict[str, float]:
        """How much of an explanation is traceable to source text.

        This is explicitly NOT understanding: a quotation match proves the
        sentence exists, not that the Subject can use the idea.
        """
        row = self._db.execute("SELECT concept_id FROM concepts WHERE name=?", (name,)).fetchone()
        if not row:
            return {}
        value = max(0.0, min(1.0, float(value)))
        with self._db:
            self._db.execute(
                "UPDATE concepts SET grounding_coverage=?, updated_at=? WHERE concept_id=?",
                (value, time.time(), row["concept_id"]))
        return {"grounding_coverage": round(value, 6)}

    def add_concept_attribute(self, name: str, text: str, *,
                              status: str = "document_reported",
                              provenance: str = "external_document",
                              evidence: str = "", source_span: str = "",
                              uncertainty: float = 0.3,
                              attribute_name: str = "",
                              description: str = "") -> str | None:
        """Attach one source-backed attribute without rewriting the summary.

        `upsert_concept` replaces the summary and records a revision, which is
        correct when a better definition arrives but wrong for merely adding a
        claim found by a research plan.  Duplicate claims are ignored.
        """
        text = str(text or "").strip()
        if not text:
            return None
        row = self._db.execute("SELECT concept_id FROM concepts WHERE name=?",
                               (name,)).fetchone()
        if row is None:
            return None
        concept_id = str(row["concept_id"])
        existing = self._db.execute(
            "SELECT attribute FROM concept_attributes WHERE concept_id=?",
            (concept_id,)).fetchall()
        if any(str(item["attribute"]).strip() == text for item in existing):
            return None
        with self._db:
            self._db.execute(
                "INSERT INTO concept_attributes(concept_id,attribute,status,confidence,"
                "attribute_name,description,provenance,uncertainty,evidence,source_span)"
                " VALUES(?,?,?,?,?,?,?,?,?,?)",
                (concept_id, text[:500], status,
                 1.0 - float(uncertainty), attribute_name[:200],
                 description[:1000], provenance[:80], float(uncertainty),
                 evidence[:1000], source_span[:1000]))
        return concept_id

    def update_concept_relation(self, name: str, relation: str, to: str,
                                *, status: str, source: str, evidence: str,
                                uncertainty: float) -> bool:
        """Add new observational evidence to an existing relation without confirming it."""
        row = self._db.execute(
            "SELECT rowid,status,source,uncertainty FROM concept_relations "
            "WHERE from_concept=? AND relation=? AND to_concept=? LIMIT 1",
            (name, relation, to)).fetchone()
        if row is None:
            return False
        with self._db:
            self._db.execute(
                "UPDATE concept_relations SET status=?, confidence=?, source=?,"
                " uncertainty=?, evidence=?, conditions=? WHERE rowid=?",
                (status, 1.0 - float(uncertainty), source[:80],
                 float(uncertainty), evidence[:1000],
                 f"prior_status={row['status']}; prior_source={row['source']}",
                 row["rowid"]))
        return True

    def add_concept_relation(self, name: str, relation: str, to: str, *,
                             status: str = "document_reported",
                             source: str = "external_document",
                             evidence: str = "", conditions: str = "",
                             uncertainty: float = 0.35) -> str | None:
        """Attach one explicitly stated relation; never confirms it."""
        relation = str(relation or "").strip()
        to = str(to or "").strip()
        if not relation or not to or relation == to:
            return None
        row = self._db.execute("SELECT concept_id FROM concepts WHERE name=?",
                               (name,)).fetchone()
        if row is None:
            return None
        concept_id = str(row["concept_id"])
        duplicate = self._db.execute(
            "SELECT 1 FROM concept_relations WHERE from_concept=? AND relation=?"
            " AND to_concept=? LIMIT 1", (name, relation[:200], to[:200])).fetchone()
        if duplicate:
            return None
        with self._db:
            self._db.execute(
                "INSERT INTO concept_relations(from_concept,relation,to_concept,status,"
                "confidence,source,uncertainty,evidence,conditions)"
                " VALUES(?,?,?,?,?,?,?,?,?)",
                (name, relation[:200], to[:200], status,
                 1.0 - float(uncertainty), source[:80], float(uncertainty),
                 evidence[:1000], conditions[:500]))
        return concept_id

    def award_understanding(self, name: str, delta: float, basis: str,
                            evidence: str = "") -> dict[str, float]:
        """Raise understanding only on direct observation or independent check."""
        if basis not in ("verified_observation", "independent_verification"):
            raise ValueError(
                "understanding requires direct observation or independent verification")
        row = self._db.execute("SELECT concept_id, understanding FROM concepts"
                               " WHERE name=?", (name,)).fetchone()
        if not row:
            return {}
        value = max(0.0, min(1.0, float(row["understanding"] or 0.0) + float(delta)))
        with self._db:
            self._db.execute(
                "UPDATE concepts SET understanding=?, understanding_basis=?,"
                " updated_at=? WHERE concept_id=?",
                (value, basis[:200], time.time(), row["concept_id"]))
        return {"understanding": round(value, 6)}

    def record_application(self, name: str, *, basis: str, evidence: str = "",
                           understanding_delta: float = 0.25) -> dict[str, float]:
        """A verified use of the concept in a new context.

        `basis` must be a direct observation or an independent verification.
        Text similarity between a claim and a quote is not a verification.
        """
        if basis not in ("verified_observation", "independent_verification"):
            raise ValueError(
                "application credit requires direct observation or independent verification")
        row = self._db.execute(
            "SELECT concept_id, applied_count, understanding FROM concepts WHERE name=?",
            (name,)).fetchone()
        if not row:
            return {}
        count = int(row["applied_count"] or 0) + 1
        understanding = min(1.0, float(row["understanding"] or 0.0)
                            + float(understanding_delta))
        with self._db:
            self._db.execute(
                "UPDATE concepts SET applied_count=?, last_applied_at=?, understanding=?,"
                " understanding_basis='applied_in_new_context', updated_at=?"
                " WHERE concept_id=?",
                (count, time.time(), understanding, time.time(), row["concept_id"]))
        return {"applied_count": count, "understanding": round(understanding, 6)}

    APPLICATION_FIELDS = (
        "decision_id", "goal_id", "intent_id", "source_concept", "source_inference",
        "source_evidence", "source_evidence_quality", "target_context",
        "target_memory_id", "application_reason", "preconditions",
        "expected_outcome", "expected_observation", "actual_action",
        "actual_observation", "result", "result_detail_json", "uncertainty",
        "status", "verification_basis", "outcome_verified", "appraisal_json",
        "notes")

    def create_application(self, *, source_concept: str,
                           status: str = "application_candidate",
                           **fields: Any) -> str:
        """Create one traceable application attempt.

        This is not a second knowledge store: it is the audit trail that links
        one stored concept/inference/evidence set to one target context, its
        expectation, and the actual observation.
        """
        application_id = "app_" + uuid.uuid4().hex[:12]
        values = {name: fields.get(name, "") for name in self.APPLICATION_FIELDS}
        values["source_concept"] = source_concept[:120]
        values["status"] = status
        values["outcome_verified"] = 1 if values.get("outcome_verified") else 0
        values["uncertainty"] = float(fields.get("uncertainty", 0.6) or 0.6)
        now = time.time()
        with self._db:
            self._db.execute(
                "INSERT INTO applications(application_id,created_at,updated_at,"
                + ",".join(self.APPLICATION_FIELDS)
                + ") VALUES(?,?,?,"
                + ",".join("?" for _ in self.APPLICATION_FIELDS) + ")",
                (application_id, now, now,
                 *[values[name] for name in self.APPLICATION_FIELDS]))
        return application_id

    def update_application(self, application_id: str, **fields: Any) -> dict[str, Any]:
        updates = {name: fields[name] for name in self.APPLICATION_FIELDS
                   if name in fields}
        if not updates:
            return self.application(application_id) or {}
        if "outcome_verified" in updates:
            updates["outcome_verified"] = 1 if updates["outcome_verified"] else 0
        updates["updated_at"] = time.time()
        assignments = ",".join(f"{name}=?" for name in updates)
        with self._db:
            self._db.execute(
                f"UPDATE applications SET {assignments} WHERE application_id=?",
                (*updates.values(), application_id))
        return self.application(application_id) or {}

    def application(self, application_id: str) -> dict[str, Any] | None:
        row = self._db.execute(
            "SELECT * FROM applications WHERE application_id=?",
            (application_id,)).fetchone()
        return self._application_row(row) if row else None

    def applications(self, limit: int = 50, *, status: str | None = None,
                     concept: str | None = None) -> list[dict[str, Any]]:
        clauses, params = [], []
        if status:
            clauses.append("status=?")
            params.append(status)
        if concept:
            clauses.append("source_concept=?")
            params.append(concept)
        sql = "SELECT * FROM applications"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY created_at DESC LIMIT ?"
        params.append(int(limit))
        return [self._application_row(row) for row in self._db.execute(sql, params)]

    @staticmethod
    def _application_row(row: sqlite3.Row) -> dict[str, Any]:
        item = dict(row)
        if item.get("result_detail_json"):
            try:
                item["result_detail"] = json.loads(item["result_detail_json"])
            except Exception:
                item["result_detail"] = {}
        else:
            item["result_detail"] = {}
        if item.get("appraisal_json"):
            try:
                item["appraisal"] = json.loads(item["appraisal_json"])
            except Exception:
                item["appraisal"] = {}
        else:
            item["appraisal"] = {}
        return item

    VISUAL_PREDICTION_FIELDS = (
        "decision_id", "goal_id", "target_concept", "observation_target",
        "sensor_source", "expected_attributes_json", "expected_relations_json",
        "expected_change", "prediction_rationale", "contrary_observation",
        "status", "observation_id", "image_hash", "model_version",
        "observed_attributes_json", "observed_relations_json", "observed_change",
        "comparison", "uncertainty", "verification_basis", "evidence_reference",
        "subject_evaluation_json")

    def create_visual_prediction(self, *, target_concept: str = "",
                                 status: str = "prediction_frozen",
                                 **fields: Any) -> str:
        prediction_id = "vpred_" + uuid.uuid4().hex[:12]
        values = {name: fields.get(name, "") for name in self.VISUAL_PREDICTION_FIELDS}
        values["target_concept"] = str(target_concept or "")[:120]
        values["status"] = status
        values["uncertainty"] = float(fields.get("uncertainty", 0.6) or 0.6)
        now = time.time()
        with self._db:
            self._db.execute(
                "INSERT INTO visual_predictions(prediction_id,created_at,updated_at,frozen,"
                + ",".join(self.VISUAL_PREDICTION_FIELDS)
                + ") VALUES(?,?,?,?,"
                + ",".join("?" for _ in self.VISUAL_PREDICTION_FIELDS) + ")",
                (prediction_id, now, now, 1,
                 *[values[name] for name in self.VISUAL_PREDICTION_FIELDS]))
        return prediction_id

    def update_visual_prediction(self, prediction_id: str, **fields: Any) -> dict[str, Any]:
        updates = {name: fields[name] for name in self.VISUAL_PREDICTION_FIELDS
                   if name in fields}
        if not updates:
            return self.visual_prediction(prediction_id) or {}
        updates["updated_at"] = time.time()
        assignments = ",".join(f"{name}=?" for name in updates)
        with self._db:
            self._db.execute(
                f"UPDATE visual_predictions SET {assignments} WHERE prediction_id=?",
                (*updates.values(), prediction_id))
        return self.visual_prediction(prediction_id) or {}

    def visual_prediction(self, prediction_id: str) -> dict[str, Any] | None:
        row = self._db.execute(
            "SELECT * FROM visual_predictions WHERE prediction_id=?",
            (prediction_id,)).fetchone()
        return self._visual_prediction_row(row) if row else None

    def visual_predictions(self, limit: int = 50, *,
                           status: str | None = None) -> list[dict[str, Any]]:
        sql = "SELECT * FROM visual_predictions"
        params: list[Any] = []
        if status:
            sql += " WHERE status=?"
            params.append(status)
        sql += " ORDER BY created_at DESC LIMIT ?"
        params.append(int(limit))
        return [self._visual_prediction_row(row)
                for row in self._db.execute(sql, params)]

    @staticmethod
    def _visual_prediction_row(row: sqlite3.Row) -> dict[str, Any]:
        item = dict(row)
        for key in ("expected_attributes_json", "expected_relations_json",
                    "observed_attributes_json", "observed_relations_json"):
            try:
                item[key.replace("_json", "")] = json.loads(item.get(key) or "[]")
            except Exception:
                item[key.replace("_json", "")] = []
        if item.get("subject_evaluation_json"):
            try:
                item["subject_evaluation"] = json.loads(item["subject_evaluation_json"])
            except Exception:
                item["subject_evaluation"] = {}
        else:
            item["subject_evaluation"] = {}
        return item

    VISUAL_INTENT_FIELDS = (
        "decision_id", "goal_id", "target_concept", "observation_target",
        "reason", "expected_attributes_json", "expected_relations_json",
        "priority", "uncertainty", "status", "blocked_reason",
        "next_evaluation_condition", "last_evaluated_at", "attempts",
        "subject_decision", "evidence_reference")

    def create_visual_intent(self, *, target_concept: str = "",
                             status: str = "candidate", **fields: Any) -> str:
        intent_id = "vint_" + uuid.uuid4().hex[:12]
        values = {name: fields.get(name, "") for name in self.VISUAL_INTENT_FIELDS}
        values["target_concept"] = str(target_concept or "")[:120]
        values["status"] = status
        values["priority"] = float(fields.get("priority", 0.5) or 0.5)
        values["uncertainty"] = float(fields.get("uncertainty", 0.6) or 0.6)
        values["attempts"] = int(fields.get("attempts", 0) or 0)
        now = time.time()
        with self._db:
            self._db.execute(
                "INSERT INTO visual_intents(intent_id,created_at,updated_at,"
                + ",".join(self.VISUAL_INTENT_FIELDS)
                + ") VALUES(?,?,?,"
                + ",".join("?" for _ in self.VISUAL_INTENT_FIELDS) + ")",
                (intent_id, now, now,
                 *[values[name] for name in self.VISUAL_INTENT_FIELDS]))
        return intent_id

    def update_visual_intent(self, intent_id: str, **fields: Any) -> dict[str, Any]:
        updates = {name: fields[name] for name in self.VISUAL_INTENT_FIELDS
                   if name in fields}
        if not updates:
            return self.visual_intent(intent_id) or {}
        updates["updated_at"] = time.time()
        assignments = ",".join(f"{name}=?" for name in updates)
        with self._db:
            self._db.execute(
                f"UPDATE visual_intents SET {assignments} WHERE intent_id=?",
                (*updates.values(), intent_id))
        return self.visual_intent(intent_id) or {}

    def visual_intent(self, intent_id: str) -> dict[str, Any] | None:
        row = self._db.execute(
            "SELECT * FROM visual_intents WHERE intent_id=?",
            (intent_id,)).fetchone()
        return self._visual_intent_row(row) if row else None

    def visual_intents(self, limit: int = 50, *,
                       status: str | None = None) -> list[dict[str, Any]]:
        sql = "SELECT * FROM visual_intents"
        params: list[Any] = []
        if status:
            sql += " WHERE status=?"
            params.append(status)
        sql += " ORDER BY priority DESC, created_at DESC LIMIT ?"
        params.append(int(limit))
        return [self._visual_intent_row(row)
                for row in self._db.execute(sql, params)]

    def upsert_visual_intent(self, *, target_concept: str, reason: str,
                             expected_attributes: list[str],
                             expected_relations: list[str] | None = None,
                             priority: float = 0.5, uncertainty: float = 0.6,
                             status: str = "candidate",
                             blocked_reason: str = "",
                             next_evaluation_condition: str = "") -> str:
        """Create or refresh one intention without creating duplicates."""
        attrs = [str(x)[:160] for x in expected_attributes if str(x).strip()]
        encoded = json.dumps(attrs, ensure_ascii=False)
        row = self._db.execute(
            "SELECT intent_id FROM visual_intents WHERE target_concept=?"
            " AND expected_attributes_json=? AND status NOT IN"
            " ('abandoned','completed') ORDER BY created_at DESC LIMIT 1",
            (target_concept[:120], encoded)).fetchone()
        if row:
            self.update_visual_intent(
                str(row["intent_id"]), updated_at=time.time(),
                reason=reason[:1000],
                expected_relations_json=json.dumps(expected_relations or [],
                                                   ensure_ascii=False),
                priority=float(priority), uncertainty=float(uncertainty),
                status=status, blocked_reason=blocked_reason[:400],
                next_evaluation_condition=next_evaluation_condition[:400])
            return str(row["intent_id"])
        return self.create_visual_intent(
            target_concept=target_concept, status=status,
            observation_target=target_concept,
            reason=reason[:1000],
            expected_attributes_json=encoded,
            expected_relations_json=json.dumps(expected_relations or [],
                                               ensure_ascii=False),
            priority=float(priority), uncertainty=float(uncertainty),
            blocked_reason=blocked_reason[:400],
            next_evaluation_condition=next_evaluation_condition[:400])

    @staticmethod
    def _visual_intent_row(row: sqlite3.Row) -> dict[str, Any]:
        item = dict(row)
        for key in ("expected_attributes_json", "expected_relations_json"):
            try:
                item[key.replace("_json", "")] = json.loads(item.get(key) or "[]")
            except Exception:
                item[key.replace("_json", "")] = []
        return item

    def add_concept_boundary(self, name: str, condition: str, *,
                             source: str = "", evidence: str = "") -> dict[str, Any]:
        """Record a scope limit discovered by an application result.

        This does not rewrite the summary or raise mastery.  It only makes the
        concept's applicability conditions explicit and retrievable.
        """
        condition = str(condition or "").strip()
        if not condition:
            return {}
        row = self._db.execute(
            "SELECT concept_id, metadata_json FROM concepts WHERE name=?",
            (name,)).fetchone()
        if not row:
            return {}
        try:
            metadata = json.loads(row["metadata_json"] or "{}")
        except Exception:
            metadata = {}
        boundaries = list(metadata.get("boundary_conditions") or [])
        if not any(str(item.get("condition") or "") == condition[:400]
                   for item in boundaries if isinstance(item, dict)):
            boundaries.append({"condition": condition[:400], "source": source[:120],
                               "evidence": evidence[:400], "at": time.time()})
        metadata["boundary_conditions"] = boundaries[-12:]
        with self._db:
            self._db.execute(
                "UPDATE concepts SET metadata_json=?, updated_at=? WHERE concept_id=?",
                (json.dumps(metadata, ensure_ascii=False), time.time(),
                 row["concept_id"]))
        return {"boundary_conditions": metadata["boundary_conditions"]}

    def audit_legacy_applications(self) -> dict[str, int]:
        """Correct old lenient `applied` credits without deleting history.

        Before the strict gate, a surface n-gram transfer filled
        `concepts.applied_count` and `knowledge_uses.stage='applied'`.  Those
        rows are not verified applications.  The old values are preserved in
        metadata; the live counter is reset so only
        `complete_application_outcome(..., independent ...)` can award credit.
        """
        verified = {str(row[0]) for row in self._db.execute(
            "SELECT DISTINCT source_concept FROM applications WHERE outcome_verified=1")}
        corrected = 0
        for row in self._db.execute(
                "SELECT concept_id,name,applied_count,last_applied_at,understanding,"
                " understanding_basis,metadata_json FROM concepts WHERE applied_count>0"
        ).fetchall():
            if str(row["name"]) in verified:
                continue
            try:
                metadata = json.loads(row["metadata_json"] or "{}")
            except Exception:
                metadata = {}
            metadata["legacy_application_credit"] = {
                "old_applied_count": int(row["applied_count"] or 0),
                "old_last_applied_at": row["last_applied_at"],
                "old_understanding": float(row["understanding"] or 0.0),
                "reason": ("surface transfer before the strict application gate; "
                           "not an independently verified application"),
                "audited_at": time.time(),
            }
            basis = str(row["understanding_basis"] or "")
            if basis == "applied_in_new_context":
                basis = "legacy_unverified_application"
            with self._db:
                self._db.execute(
                    "UPDATE concepts SET applied_count=0, last_applied_at=NULL,"
                    " understanding_basis=?, metadata_json=?, updated_at=?"
                    " WHERE concept_id=?",
                    (basis, json.dumps(metadata, ensure_ascii=False), time.time(),
                     row["concept_id"]))
            corrected += 1
        with self._db:
            cur = self._db.execute(
                "UPDATE knowledge_uses SET stage='legacy_surface_transfer'"
                " WHERE stage='applied'")
        return {"concepts": corrected, "uses": int(cur.rowcount or 0)}

    def backfill_application_boundaries(self) -> int:
        """Derive scope limits from already recorded failed applications.

        The application row is the evidence; this only makes the consequence
        retrievable on the concept.  No new success is invented and no credit is
        awarded.
        """
        count = 0
        for app in self.applications(limit=100):
            if str(app.get("status")) != "application_failed":
                continue
            concept = str(app.get("source_concept") or "")
            if not concept:
                continue
            observation = str(app.get("actual_observation") or app.get("result") or "")
            condition = ("application failed: " + observation[:260]).strip()
            before = self.concept(concept) or {}
            boundaries = ((before.get("metadata") or {}).get("boundary_conditions") or [])
            if any(str(item.get("condition") or "") == condition
                   for item in boundaries if isinstance(item, dict)):
                continue
            self.add_concept_boundary(
                concept, condition, source="application_outcome",
                evidence=str(app.get("target_memory_id") or ""))
            question = ("应用结果与预期不符，需要补充条件："
                        + observation[:300])
            existing = self._db.execute(
                "SELECT 1 FROM knowledge_gaps WHERE concept=? AND question=?"
                " LIMIT 1", (concept, question[:400])).fetchone()
            if not existing:
                self.add_knowledge_gap(concept, question[:400],
                                       source="application_outcome")
            count += 1
        return count

    def backfill_support_basis(self) -> dict[str, int]:
        """Label historical support strength without deleting any record.

        The 2026-11-28 transfer inferences were marked `partially_supported`
        from character n-gram overlap.  That is lexical evidence, not
        entailment.  Content and source quotes are preserved; the label is
        corrected to theory_only and the previous acceptance is kept in
        `limitations`.
        """
        counts = {"transfer": 0, "deepen": 0, "document": 0, "model": 0}
        with self._db:
            cur = self._db.execute(
                "UPDATE inferences SET status='model_inferred',"
                " acceptance='theory_only', support_basis='lexical_overlap',"
                " limitations=CASE WHEN limitations LIKE '%surface character%'"
                "   THEN limitations ELSE 'surface character n-gram overlap only;"
                " not entailment; previous acceptance=' || acceptance"
                "   || '; audited 2026-11-28' END"
                " WHERE originating_task LIKE 'transfer:%' AND support_basis=''")
            counts["transfer"] = int(cur.rowcount or 0)
            self._db.execute(
                "UPDATE claim_assessments SET support_basis='lexical_overlap'"
                " WHERE support_basis='' AND inference_id IN"
                " (SELECT inference_id FROM inferences"
                "  WHERE originating_task LIKE 'transfer:%')")
            cur = self._db.execute(
                "UPDATE inferences SET support_basis='source_quote_verified+claim_supported'"
                " WHERE originating_task LIKE 'deepen:%' AND support_basis=''")
            counts["deepen"] = int(cur.rowcount or 0)
            cur = self._db.execute(
                "UPDATE inferences SET support_basis='source_quote_verified+claim_supported'"
                " WHERE originating_task LIKE 'research_plan:%' AND support_basis=''")
            counts["document"] = int(cur.rowcount or 0)
            cur = self._db.execute(
                "UPDATE inferences SET support_basis='model_inferred'"
                " WHERE support_basis='' AND (originating_task LIKE 'relation_hypothesis:%'"
                " OR originating_task LIKE 'internal_turn:%'"
                " OR originating_task LIKE 'apply:%'"
                " OR originating_task LIKE 'visual_%')")
            counts["model"] = int(cur.rowcount or 0)
            self._db.execute(
                "UPDATE claim_assessments SET support_basis='character_ngram_recall'"
                " WHERE support_basis=''")
        return counts

    def record_claim_assessment(self, *, inference_id: str, concept: str, claim: str,
                                quote: str, quote_verified: bool, support_level: str,
                                support_score: float, reason: str = "",
                                target_memory_id: str = "",
                                support_basis: str = "") -> str:
        assessment_id = "asm_" + uuid.uuid4().hex[:12]
        with self._db:
            self._db.execute(
                "INSERT INTO claim_assessments(assessment_id,inference_id,concept,claim,"
                "quote,quote_verified,support_level,support_score,reason,target_memory_id,"
                "support_basis,created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                (assessment_id, inference_id, concept[:120], claim[:800], quote[:800],
                 1 if quote_verified else 0, support_level, float(support_score),
                 reason[:400], target_memory_id, support_basis[:120], time.time()))
        return assessment_id

    def claim_assessments(self, inference_id: str | None = None,
                          limit: int = 50) -> list[dict[str, Any]]:
        if inference_id:
            rows = self._db.execute(
                "SELECT * FROM claim_assessments WHERE inference_id=?"
                " ORDER BY created_at DESC LIMIT ?", (inference_id, int(limit))).fetchall()
        else:
            rows = self._db.execute(
                "SELECT * FROM claim_assessments ORDER BY created_at DESC LIMIT ?",
                (int(limit),)).fetchall()
        return [dict(r) for r in rows]

    def best_restatement_recall(self, name: str) -> dict[str, Any]:
        """Best sentence in an uncited passage that restates a stored claim."""
        # Imported lazily: session imports memory at module load, so a top-level
        # import here would be circular.
        from .session import _content_ngrams, _simplify
        concept = self.concept(name)
        if not concept:
            return {}
        claims = [a["attribute"] for a in (concept.get("attribute_details") or [])
                  if a.get("source_span")][:6]
        if not claims:
            return {}
        own = set(self.concept_evidence_ids(name))
        best = {"recall": 0.0, "section": "", "memory_id": ""}
        claim_grams = [_content_ngrams(_simplify(str(claim)), 2) for claim in claims]
        for passage in self.document_passages():
            if passage["memory_id"] in own:
                continue
            for sentence in re.split(r"[。；;\n]", passage["passage"]):
                if len(sentence.strip()) < 8:
                    continue
                grams = _content_ngrams(_simplify(sentence), 2)
                for claim_set in claim_grams:
                    recall = (len(claim_set & grams) / max(1, len(claim_set)))
                    if recall > best["recall"]:
                        best = {"recall": round(recall, 4),
                                "section": passage["section"],
                                "memory_id": passage["memory_id"]}
        return best

    def document_passages(self, limit: int = 400) -> list[dict[str, Any]]:
        """All readable ingested chunks (for cross-passage transfer fallback)."""
        rows = self._db.execute(
            "SELECT memory_id, text, subject_key FROM memories"
            " WHERE source='document' AND subject_key LIKE 'doc:%'"
            " ORDER BY created_at LIMIT ?", (int(limit),)).fetchall()
        out = []
        for row in rows:
            text = str(row["text"] or "")
            body = re.sub(r"^\[source_file=.*?\]\s*", "", text, flags=re.S).strip()
            body = re.sub(r"<!--.*?-->", "", body, flags=re.S).strip()
            if len(body) < 40:
                continue
            key = str(row["subject_key"] or "")
            out.append({"memory_id": row["memory_id"],
                        "section": key.split("::", 1)[1] if "::" in key else "",
                        "passage": body})
        return out

    def concept_evidence_ids(self, name: str) -> list[str]:
        row = self._db.execute("SELECT concept_id FROM concepts WHERE name=?",
                               (name,)).fetchone()
        if not row:
            return []
        rows = self._db.execute(
            "SELECT memory_id FROM concept_evidence WHERE concept_id=?",
            (row["concept_id"],)).fetchall()
        return [str(r["memory_id"]) for r in rows]

    def add_exposure(self, name: str, amount: float = 1.0) -> dict[str, float]:
        """Reading material increases exposure, never mastery."""
        row = self._db.execute("SELECT concept_id, exposure FROM concepts WHERE name=?",
                               (name,)).fetchone()
        if not row:
            return {}
        exposure = float(row["exposure"] or 0.0) + max(0.0, float(amount))
        with self._db:
            self._db.execute("UPDATE concepts SET exposure=?, updated_at=? WHERE concept_id=?",
                             (exposure, time.time(), row["concept_id"]))
        return {"exposure": round(exposure, 6)}

    def set_understanding(self, name: str, value: float,
                          basis: str = "") -> dict[str, float]:
        """How much of the read material was explained. Never touches mastery.

        `basis` is written to `understanding_basis`; `mastery_basis` is reserved
        for actual mastery awards, otherwise a verification ratio would look like
        a mastery justification.
        """
        row = self._db.execute("SELECT concept_id FROM concepts WHERE name=?", (name,)).fetchone()
        if not row:
            return {}
        value = max(0.0, min(1.0, float(value)))
        with self._db:
            if basis:
                self._db.execute(
                    "UPDATE concepts SET understanding=?, understanding_basis=?,"
                    " updated_at=? WHERE concept_id=?",
                    (value, basis[:200], time.time(), row["concept_id"]))
            else:
                self._db.execute(
                    "UPDATE concepts SET understanding=?, updated_at=? WHERE concept_id=?",
                    (value, time.time(), row["concept_id"]))
        return {"understanding": round(value, 6)}

    def award_mastery(self, name: str, delta: float, basis: str) -> dict[str, float]:
        """Mastery only moves when the concept was actually used.

        `basis` is mandatory so every increment has a recorded reason; reading a
        document is not a reason.
        """
        row = self._db.execute("SELECT concept_id, mastery FROM concepts WHERE name=?",
                               (name,)).fetchone()
        if not row:
            return {}
        if basis in ("read_document", "ingestion_progress", ""):
            raise ValueError("reading/ingestion cannot award mastery")
        mastery = max(0.0, min(1.0, float(row["mastery"]) + float(delta)))
        with self._db:
            self._db.execute(
                "UPDATE concepts SET mastery=?, mastery_basis=?, updated_at=?"
                " WHERE concept_id=?",
                (mastery, basis[:200], time.time(), row["concept_id"]))
        return {"mastery": round(mastery, 6), "basis": basis}

    def document_passages_for(self, name: str, limit: int = 3,
                              section: str = "") -> list[dict[str, Any]]:
        """Source passages that mention a concept, with their provenance header."""
        rows = self._db.execute(
            "SELECT memory_id, text, subject_key FROM memories"
            " WHERE source='document' AND subject_key LIKE 'doc:%'"
            " AND (text LIKE ? OR subject_key LIKE ?"
            " OR (?<>'' AND subject_key LIKE ?))"
            " ORDER BY created_at LIMIT ?",
            (f"%{name}%", f"%::{name}%", section, f"%::{section}%",
             int(limit))).fetchall()
        out = []
        for row in rows:
            text = str(row["text"] or "")
            header = re.search(r"\[source_file=(.*?)\]", text, re.S)
            body = re.sub(r"^\[source_file=.*?\]\s*", "", text, flags=re.S).strip()
            body = re.sub(r"<!--.*?-->", "", body, flags=re.S).strip()
            if len(body) < 40:
                # Front matter / captions are not readable source for the model.
                continue
            key = str(row["subject_key"] or "")
            out.append({"memory_id": row["memory_id"],
                        "section": key.split("::", 1)[1] if "::" in key else "",
                        "passage": body, "header": header.group(1) if header else ""})
            if len(out) >= int(limit):
                break
        return out

    def concepts(self) -> list[dict[str, Any]]:
        from .knowledge_review import review_general
        rows = self._db.execute(
            "SELECT * FROM concepts ORDER BY updated_at DESC").fetchall()
        out = []
        for row in rows:
            item = dict(row)
            item["metadata"] = json.loads(item.pop("metadata_json") or "{}")
            item["attribute_details"] = [dict(r) for r in self._db.execute(
                "SELECT attribute,attribute_name,description,status,confidence,provenance,"
                "uncertainty,evidence,source_span FROM concept_attributes"
                " WHERE concept_id=? AND status NOT IN ('pending_review','superseded')",
                (item["concept_id"],)).fetchall()]
            item["attributes"] = [r["attribute"] for r in item["attribute_details"]]
            item["relations"] = [dict(r) for r in self._db.execute(
                "SELECT from_concept,relation,to_concept,status,confidence,"
                "source,uncertainty,evidence,direction,conditions"
                " FROM concept_relations WHERE from_concept=? AND NOT (source='gap_comparison' AND status='disputed')",
                (item["name"],)).fetchall()]
            out.append(review_general(item))
        return out

    def concept(self, name: str) -> dict[str, Any] | None:
        item = next((c for c in self.concepts() if c["name"] == name), None)
        return item

    def quarantine_concepts(self, name_contains: str, reason: str) -> int:
        """Mark bad historical concepts disputed; never delete the original."""
        rows = self._db.execute(
            "SELECT concept_id, metadata_json FROM concepts WHERE name LIKE ?",
            (f"%{name_contains}%",)).fetchall()
        count = 0
        with self._db:
            for row in rows:
                meta = json.loads(row["metadata_json"] or "{}")
                meta["quarantined"] = True
                meta["quarantine_reason"] = reason
                meta["quarantined_at"] = time.time()
                self._db.execute(
                    "UPDATE concepts SET status='disputed', updated_at=?, metadata_json=?"
                    " WHERE concept_id=?",
                    (time.time(), json.dumps(meta, ensure_ascii=False), row["concept_id"]))
                self._db.execute(
                    "UPDATE knowledge_gaps SET attempts=2, last_attempt=?"
                    " WHERE concept LIKE ? AND resolved_at IS NULL",
                    (time.time(), f"%{name_contains}%"))
                count += 1
        return count

    def set_concept_kind(self, name: str, kind: str) -> int:
        with self._db:
            cur = self._db.execute("UPDATE concepts SET kind=? WHERE name=?", (kind, name))
        return int(cur.rowcount or 0)

    def set_concept_provenance(self, name: str, provenance: str,
                               metadata_extra: dict[str, Any] | None = None) -> int:
        row = self._db.execute("SELECT metadata_json FROM concepts WHERE name=?", (name,)).fetchone()
        if not row:
            return 0
        meta = json.loads(row["metadata_json"] or "{}")
        meta.update(metadata_extra or {})
        with self._db:
            cur = self._db.execute(
                "UPDATE concepts SET provenance=?, metadata_json=?, updated_at=? WHERE name=?",
                (provenance, json.dumps(meta, ensure_ascii=False), time.time(), name))
        return int(cur.rowcount or 0)

    def concept_search(self, query: str, limit: int = 3) -> list[dict[str, Any]]:
        query = (query or "").strip().lower()
        if not query:
            return []
        terms = re.findall(r"[\u4e00-\u9fff]{2,}|[a-z0-9_]{2,}", query)
        aliases = self.visual_aliases()
        scored = []
        for concept in self.concepts():
            if concept.get("status") in ("disputed", "corrected"):
                continue
            text = " ".join([concept.get("name", ""), concept.get("summary", "")]
                            + concept.get("attributes", [])).lower()
            score = sum(1 for term in terms if term in text)
            if concept.get("name", "").lower() in query:
                score += 3
            alias_labels = [str(a.get("label") or "")
                            for a in aliases.get(str(concept.get("concept_id")), [])]
            if any(label and (label.lower() in query or query in label.lower())
                   for label in alias_labels):
                # A visual label is a first-class retrieval key.
                score += 5
            if score:
                concept = {**concept, "aliases": alias_labels}
                scored.append((score, concept))
        scored.sort(key=lambda pair: -pair[0])
        return [c for _, c in scored[:limit]]

    def document_context(self, query: str, limit: int = 2,
                         concept_name: str = "") -> list[dict[str, Any]]:
        """Document chunks relevant to a query, with a traceable score breakdown.

        Generic retrieval ranks the user's own question and recent hypotheses
        above source text, so factual questions could reach the model without a
        single passage. This path looks only at ingested chunks and scores them
        with lexical cosine + section/concept match + definitional intent, and
        penalises history sections for definition questions.
        """
        tokens = _tokens(query)
        if not tokens:
            return []
        intent = "definition" if re.search(
            r"是什么|指什么|定义|含义|什么意思|什么叫|什么是", str(query)) else "general"
        history_sections = ("历史", "起源", "发展", "早期", "沿革", "词源")
        rows = self._db.execute(
            "SELECT memory_id, text, subject_key, confidence, importance, created_at"
            " FROM memories WHERE source='document' AND subject_key LIKE 'doc:%'"
            " ORDER BY created_at").fetchall()
        scored = []
        for position, row in enumerate(rows):
            text = str(row["text"] or "")
            passage_tokens = _tokens(text)
            overlap = len(tokens & passage_tokens)
            if overlap < 2:
                continue
            lexical = overlap / math.sqrt(max(1, len(tokens)) * max(1, len(passage_tokens)))
            key = str(row["subject_key"] or "")
            section = key.split("::", 1)[1] if "::" in key else ""
            breakdown = {"lexical": round(lexical, 4)}
            score = lexical
            if section and (section in str(query)
                            or any(t in section for t in tokens if len(t) >= 2)):
                score += 0.10
                breakdown["section_match"] = 0.10
            label = concept_name or str(query)
            if label and label in text:
                score += 0.05
                breakdown["concept_mention"] = 0.05
            if intent == "definition":
                if any(marker in text for marker in ("是", "指", "称为", "定义", "即")):
                    score += 0.05
                    breakdown["definition_marker"] = 0.05
                if any(word in section for word in history_sections):
                    score -= 0.08
                    breakdown["history_penalty"] = -0.08
            if position < 3:
                score += 0.02
                breakdown["early_position"] = 0.02
            if score < 0.08:
                continue
            scored.append((score, dict(row), section, breakdown))
        scored.sort(key=lambda item: -item[0])
        out = []
        for score, item, section, breakdown in scored[:max(1, int(limit))]:
            text = str(item.pop("text") or "")
            header = re.search(r"\[source_file=(.*?)\]", text, re.S)
            body = re.sub(r"^\[source_file=.*?\]\s*", "", text, flags=re.S).strip()
            body = re.sub(r"<!--.*?-->", "", body, flags=re.S).strip()
            item["section"] = section
            item["passage"] = body
            item["header"] = header.group(1) if header else ""
            item["score"] = round(score, 6)
            item["score_breakdown"] = breakdown
            item["intent"] = intent
            item["text"] = body
            item["kind"] = "semantic"
            item["status"] = "document_reported"
            item["source"] = "document"
            out.append(item)
        return out

    def visual_aliases(self) -> dict[str, list[dict[str, Any]]]:
        """Concept id -> visual entities linked to it (label is a retrieval alias)."""
        rows = self._db.execute(
            "SELECT l.link_id, l.link_type, l.provenance, l.uncertainty, l.status,"
            " l.concept_id, o.entity_id, o.object_instance_id, o.label,"
            " o.visible_attributes_json, o.observation_id, o.source_image"
            " FROM visual_concept_links l"
            " JOIN visual_objects o ON o.object_instance_id=l.object_instance_id"
            " WHERE o.entity_id<>'' ORDER BY l.created_at DESC").fetchall()
        out: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            out.setdefault(str(row["concept_id"]), []).append({
                "link_id": row["link_id"], "link_type": row["link_type"],
                "provenance": row["provenance"], "uncertainty": row["uncertainty"],
                "link_status": row["status"], "entity_id": row["entity_id"],
                "object_instance_id": row["object_instance_id"],
                "label": row["label"], "observation_id": row["observation_id"],
                "image": row["source_image"],
                "attributes": json.loads(row["visible_attributes_json"] or "[]"),
            })
        return out

    def _source_info(self, document_name: str) -> dict[str, Any]:
        name = str(document_name or "")
        row = self._db.execute(
            "SELECT path, sha256 FROM knowledge_documents WHERE path LIKE ?"
            " ORDER BY ingested_at DESC LIMIT 1", ("%" + name,)).fetchone()
        if row is None:
            return {}
        meta_path = Path(str(row["path"]) + ".meta.json")
        info: dict[str, Any] = {"document": name, "path": row["path"],
                                "sha256": row["sha256"]}
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            for key in ("url", "license", "title", "provider", "retrieved_at",
                        "authors", "institutions"):
                if meta.get(key):
                    info[key] = meta[key]
        except Exception:
            pass
        return info

    def knowledge_context(self, query: str, limit: int = 3) -> list[dict[str, Any]]:
        """Concept context that also follows visual links and source provenance.

        The visual label is a retrieval alias; a candidate link is reported as a
        candidate, never promoted to a fact.
        """
        aliases = self.visual_aliases()
        out = []
        for concept in self.concept_search(query, limit):
            visual = aliases.get(str(concept.get("concept_id")), [])
            concept_name = str(concept.get("name") or "")
            sources = []
            try:
                evidence_ids = self.concept_evidence_ids(concept_name)
            except Exception:
                evidence_ids = []
            for memory_id in evidence_ids[:2]:
                row = self._db.execute(
                    "SELECT subject_key FROM memories WHERE memory_id=?",
                    (memory_id,)).fetchone()
                key = str((row or {})["subject_key"] or "")
                if key.startswith("doc:"):
                    name = key.split("::", 1)[0][4:]
                    info = self._source_info(name)
                    if info:
                        sources.append(info)
            inferences = []
            for row in self._db.execute(
                    "SELECT inference_id, originating_task, content, status,"
                    " acceptance, support_basis, limitations, uncertainty, evidence,"
                    " source_visual_objects_json"
                    " FROM inferences WHERE source_concepts_json LIKE ?"
                    " ORDER BY created_at DESC LIMIT 2",
                    ("%" + concept_name + "%",)).fetchall():
                inferences.append({
                    "inference_id": row["inference_id"],
                    "task": row["originating_task"],
                    "content": str(row["content"])[:400],
                    "status": row["status"], "uncertainty": row["uncertainty"],
                    "acceptance": row["acceptance"] or "unverified",
                    "support_basis": row["support_basis"] or "",
                    "limitations": str(row["limitations"] or "")[:300],
                    "support": row["acceptance"] or "unverified",
                })
            gap = None
            for alias in [a["label"] for a in visual] or [concept_name]:
                gap = self.gap_for(str(alias), include_resolved=True)
                if gap:
                    break
            link = visual[0] if visual else {}
            out.append({
                "concept_id": concept.get("concept_id"),
                "name": concept_name,
                "summary": concept.get("summary"),
                "attributes": concept.get("attributes", []),
                "relations": concept.get("relations", []),
                "provenance": concept.get("provenance"),
                "status": concept.get("status"),
                "uncertainty": concept.get("uncertainty"),
                "understanding": concept.get("understanding"),
                "applied_count": concept.get("applied_count"),
                "aliases": [a["label"] for a in visual],
                "visual": visual,
                "link": {"type": link.get("link_type"), "status": link.get("link_status"),
                         "uncertainty": link.get("uncertainty"),
                         "link_id": link.get("link_id")},
                "sources": sources,
                "inferences": inferences,
                "gap": ({"concept": gap.get("concept"), "status": gap.get("status")}
                        if gap else None),
            })
        return out

    def record_knowledge_use(self, query: str, contexts: list[dict[str, Any]],
                             *, stage: str = "injected", inference: str = "",
                             prompt_text: str = "", prompt_tokens: int = 0,
                             generation_tokens: int = 0, context_size: int = 0,
                             generation_budget: int = 0, finish_reason: str = "",
                             truncated: bool = False, parsed: Any = None,
                             subject_evaluation: str = "") -> None:
        with self._db:
            for context in contexts:
                self._db.execute(
                    "INSERT INTO knowledge_uses(use_id,ts,query,concept_id,context_json,"
                    "stage,inference,prompt_text,prompt_tokens,generation_tokens,"
                    "context_size,generation_budget,finish_reason,truncated,parsed_json,"
                    "subject_evaluation) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    ("use_" + uuid.uuid4().hex[:12], time.time(), query,
                     str(context.get("concept_id")), json.dumps(context, ensure_ascii=False),
                     stage, inference[:4000], prompt_text[:12000], int(prompt_tokens),
                     int(generation_tokens), int(context_size), int(generation_budget),
                     finish_reason, 1 if truncated else 0,
                     json.dumps(parsed, ensure_ascii=False) if parsed is not None else "",
                     subject_evaluation))

    def concept_use_count(self, concept_id: str, window_s: float = 3600.0) -> int:
        row = self._db.execute(
            "SELECT COUNT(*) FROM knowledge_uses WHERE concept_id=? AND ts>?",
            (concept_id, time.time() - float(window_s))).fetchone()
        return int(row[0] if row else 0)

    def unevaluated_knowledge_uses(self, since_ts: float = 0.0) -> list[dict[str, Any]]:
        return [dict(r) for r in self._db.execute(
            "SELECT * FROM knowledge_uses WHERE subject_evaluated=0 AND ts>=?"
            " ORDER BY ts", (float(since_ts),)).fetchall()]

    def mark_knowledge_use_evaluated(self, use_id: str, payload: dict[str, Any],
                                     decision_id: str = "") -> int:
        with self._db:
            cur = self._db.execute(
                "UPDATE knowledge_uses SET subject_evaluated=1, evaluated_at=?,"
                " subject_evaluation=?, decision_id=? WHERE use_id=? AND subject_evaluated=0",
                (time.time(), json.dumps(payload, ensure_ascii=False)[:4000],
                 decision_id[:80], use_id))
        return int(cur.rowcount or 0)

    def record_knowledge_revision(self, *, concept: str, old: str, new: str,
                                  reason: str, evidence: str = "") -> str:
        row = self._db.execute("SELECT concept_id FROM concepts WHERE name=?",
                               (concept,)).fetchone()
        concept_id = str(row["concept_id"]) if row else concept
        revision_id = "rev_" + uuid.uuid4().hex[:8]
        with self._db:
            self._db.execute(
                "INSERT INTO knowledge_revisions(revision_id,concept_id,ts,old_summary,"
                "new_summary,reason,source,old_metadata_json,new_metadata_json)"
                " VALUES(?,?,?,?,?,?,?,?,?)",
                (revision_id, concept_id, time.time(), str(old)[:4000], str(new)[:4000],
                 reason[:400], evidence[:200] or "subject_evaluation",
                 json.dumps({"evidence": evidence}, ensure_ascii=False),
                 json.dumps({"evidence": evidence}, ensure_ascii=False)))
        return revision_id

    def knowledge_revisions_for(self, concept: str, limit: int = 10) -> list[dict[str, Any]]:
        return [dict(r) for r in self._db.execute(
            "SELECT r.* FROM knowledge_revisions r JOIN concepts c"
            " ON c.concept_id=r.concept_id WHERE c.name=? ORDER BY r.ts DESC LIMIT ?",
            (concept, int(limit))).fetchall()]

    def knowledge_revisions(self, limit: int = 20) -> list[dict[str, Any]]:
        rows = self._db.execute(
            "SELECT * FROM knowledge_revisions ORDER BY ts DESC LIMIT ?", (int(limit),)).fetchall()
        return [dict(r) for r in rows]

    def mark_inference_incomplete(self, inference_id: str,
                                  reason: str = "") -> bool:
        with self._db:
            cur = self._db.execute(
                "UPDATE inferences SET status='incomplete',"
                " limitations=COALESCE(NULLIF(limitations,''),?)"
                " WHERE inference_id=?",
                (str(reason or "no evidence in the internal turn")[:500],
                 inference_id))
        return bool(cur.rowcount)

    def mark_incomplete_inferences(self, min_chars: int = 120) -> int:
        with self._db:
            cur = self._db.execute(
                "UPDATE inferences SET status='incomplete'"
                " WHERE status='model_inferred' AND length(content) < ?",
                (int(min_chars),))
        return int(cur.rowcount or 0)

    def record_inference(self, *, originating_task: str, source_concepts: list[str],
                         source_attributes: list[str], target_question: str,
                         content: str, reasoning_basis: str, applicability: str,
                         alternatives: str, provenance: str = "model_inferred",
                         uncertainty: float = 0.6, evidence: str = "",
                         status: str = "model_inferred",
                         source_visual_objects: list[str] | None = None,
                         source_inferences: list[str] | None = None,
                         support_basis: str = "") -> str:
        inference_id = "inf_" + uuid.uuid4().hex[:12]
        with self._db:
            self._db.execute(
                "INSERT INTO inferences(inference_id,created_at,originating_task,"
                "source_concepts_json,source_attributes_json,target_question,content,"
                "reasoning_basis,applicability,alternatives,provenance,uncertainty,"
                "evidence,status,source_visual_objects_json,source_inferences_json,"
                "support_basis)"
                " VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (inference_id, time.time(), originating_task,
                 json.dumps(source_concepts, ensure_ascii=False),
                 json.dumps(source_attributes, ensure_ascii=False), target_question,
                 content, reasoning_basis, applicability, alternatives, provenance,
                 float(uncertainty), evidence, status,
                 json.dumps(source_visual_objects or [], ensure_ascii=False),
                 json.dumps(source_inferences or [], ensure_ascii=False),
                 support_basis[:120]))
        return inference_id

    def inferences(self, limit: int = 50) -> list[dict[str, Any]]:
        rows = self._db.execute(
            "SELECT * FROM inferences ORDER BY created_at DESC LIMIT ?", (int(limit),)).fetchall()
        out = []
        for row in rows:
            item = dict(row)
            item["source_concepts"] = json.loads(item.pop("source_concepts_json") or "[]")
            item["source_attributes"] = json.loads(item.pop("source_attributes_json") or "[]")
            item["source_visual_objects"] = json.loads(
                item.pop("source_visual_objects_json") or "[]")
            item["source_inferences"] = json.loads(
                item.pop("source_inferences_json") or "[]")
            if item.get("subject_evaluation_json"):
                item["subject_evaluation"] = json.loads(item["subject_evaluation_json"])
            else:
                item["subject_evaluation"] = None
            out.append(item)
        return out

    def evaluate_inference(self, inference_id: str) -> dict[str, Any]:
        """Deterministic evidence gate, without another model call."""
        row = self._db.execute("SELECT * FROM inferences WHERE inference_id=?",
                               (inference_id,)).fetchone()
        if not row:
            return {"ok": False, "error": "not found"}
        content = str(row["content"] or "")
        status = str(row["status"] or "")
        source_concepts = json.loads(row["source_concepts_json"] or "[]")
        source_visuals = json.loads(row["source_visual_objects_json"] or "[]")
        has_direct = False
        for name in source_concepts:
            concept = self.concept(name)
            if concept and (concept.get("provenance") in
                            ("direct_observation", "document_reported",
                             "external_document")
                            or concept.get("status") == "document_reported"):
                has_direct = True
        evidence_text = str(row["evidence"] or "")
        # A short research question with an explicit uncertainty/next step and a
        # traceable use record is complete enough to keep as an open question;
        # it is not a fabricated fact.
        complete_short = (60 <= len(content) < 120
                          and ("knowledge_uses:" in evidence_text
                               or "?" in content or "？" in content)
                          and any(marker in content for marker in
                                  ("需要", "不确定", "如何", "是否", "确认")))
        if status == "incomplete" or (len(content) < 120
                                      and not complete_short
                                      and "mem_" not in evidence_text):
            decision = "unresolved"
            acceptance = "rejected_incomplete"
            limitations = "output incomplete; cannot be used as a conclusion"
        elif not has_direct:
            decision = "provisionally_accepted"
            acceptance = "theory_only"
            limitations = ("no direct observation or document evidence; "
                           "model-generated theory inference only")
        else:
            decision = "provisionally_accepted"
            acceptance = "partially_supported"
            limitations = "some source evidence exists, but no independent confirmation"
        evaluation = {
            "decision": decision,
            "acceptance": acceptance,
            "evidence_level": "direct" if has_direct else "model_inferred_only",
            "source_concepts": source_concepts,
            "source_visual_objects": source_visuals,
            "limitations": limitations,
            "uncertainty": float(row["uncertainty"] or 0.6),
        }
        with self._db:
            self._db.execute(
                "UPDATE inferences SET status=?, acceptance=?, limitations=?, "
                "subject_evaluation_json=?, evaluated_at=? WHERE inference_id=?",
                (decision, acceptance, limitations,
                 json.dumps(evaluation, ensure_ascii=False), time.time(), inference_id))
        return {"ok": True, "inference_id": inference_id, **evaluation}

    def mark_inference_theory_only(self, inference_id: str, reason: str = "") -> int:
        """Cap a model hypothesis at theory_only.

        A document-backed *source concept* does not make a model-generated
        relation or application directly supported.  Without this cap the
        evidence gate treated `provenance=model_inferred` content as
        `partially_supported` merely because one source concept came from a
        document.
        """
        with self._db:
            cur = self._db.execute(
                "UPDATE inferences SET status='model_inferred', acceptance='theory_only',"
                " limitations=? WHERE inference_id=?",
                (str(reason or "model hypothesis; no direct source support")[:400],
                 inference_id))
        return int(cur.rowcount or 0)

    def subject_appraise_inference(self, inference_id: str, *,
                                   need: dict[str, Any] | None = None,
                                   affect: dict[str, Any] | None = None) -> dict[str, Any]:
        """Subject-level appraisal using memory, source, conflicts and needs.

        This is a review procedure, not external verification and not a second
        model call.  It records the difference between evidence gate and the
        Subject's own appraisal.
        """
        row = self._db.execute("SELECT * FROM inferences WHERE inference_id=?",
                               (inference_id,)).fetchone()
        if not row:
            return {"ok": False, "error": "not found"}
        content = str(row["content"] or "")
        status = str(row["status"] or "")
        concepts = json.loads(row["source_concepts_json"] or "[]")
        visuals = json.loads(row["source_visual_objects_json"] or "[]")
        attributes = json.loads(row["source_attributes_json"] or "[]")
        evidence_gate = self.evaluate_inference(inference_id)
        direct = evidence_gate.get("evidence_level") == "direct"
        conflict_count = len(self.conflicts())
        supported = [c for c in concepts if c and c in content]
        unknowns = []
        if not visuals:
            unknowns.append("没有可追溯的视觉对象来源")
        if not direct:
            unknowns.append("没有独立观察或文档证据")
        if conflict_count:
            unknowns.append("存在需要比较的冲突记忆")
        review_steps = [
            "检索 source concepts 与其属性",
            "检查直接观察/文档证据",
            "检查内容是否确实引用来源概念",
            "检查冲突记忆",
            "检查替代解释与适用条件",
            "结合当前需求/情绪评估继续研究的价值",
        ]
        evidence_text = str(row["evidence"] or "")
        complete_short = (60 <= len(content) < 120
                          and ("knowledge_uses:" in evidence_text
                               or "?" in content or "？" in content)
                          and any(marker in content for marker in
                                  ("需要", "不确定", "如何", "是否", "确认")))
        if status == "incomplete" or (len(content) < 120
                                      and not complete_short
                                      and "mem_" not in evidence_text):
            decision = "unresolved"
            acceptance = "rejected_incomplete"
        elif conflict_count and not direct:
            decision = "unresolved"
            acceptance = "conflict_pending"
        elif not direct:
            decision = "provisionally_accepted"
            acceptance = "theory_only"
        else:
            decision = "provisionally_accepted"
            acceptance = "partially_supported"
        epistemic = float((need or {}).get("epistemic", 0.0))
        curiosity = float((affect or {}).get("curiosity", 0.0))
        fatigue = float((affect or {}).get("fatigue", 0.0))
        value = max(0.0, min(1.0, 0.35 + 0.35 * epistemic + 0.2 * curiosity - 0.2 * fatigue))
        evaluation = {
            "decision": decision,
            "acceptance": acceptance,
            "evidence_level": evidence_gate.get("evidence_level"),
            "source_concepts": concepts,
            "source_visual_objects": visuals,
            "source_attributes": attributes,
            "referenced_sources": supported,
            "conflicts": conflict_count,
            "unknowns": unknowns,
            "review_steps": review_steps,
            "need_snapshot": need or {},
            "affect_snapshot": affect or {},
            "goal_relevance": round(value, 4),
            "limitations": "; ".join(unknowns) or "no independent evidence",
            "next_question": ("需要什么独立证据才能检验这条推论？" if not direct
                              else "这条推论在哪些新情境中仍适用？"),
            "uncertainty": float(row["uncertainty"] or 0.6),
            "evidence_gate": evidence_gate,
            "note": "Subject appraisal is not external verification",
        }
        with self._db:
            self._db.execute(
                "UPDATE inferences SET status=?, acceptance=?, limitations=?, "
                "subject_evaluation_json=?, evaluated_at=?, next_question=? "
                "WHERE inference_id=?",
                (decision, acceptance, evaluation["limitations"],
                 json.dumps(evaluation, ensure_ascii=False), time.time(),
                 evaluation["next_question"], inference_id))
        return {"ok": True, "inference_id": inference_id, **evaluation}

    def inference_by_id(self, uid):
        row=self._db.execute("SELECT * FROM inferences WHERE inference_id=?",(uid,)).fetchone()
        if not row:return None
        item=dict(row)
        item["source_concepts"]=json.loads(item.get("source_concepts_json") or "[]")
        return item

    def inference_search(self, query: str, limit: int = 3) -> list[dict[str, Any]]:
        query = (query or "").lower()
        terms = re.findall(r"[\u4e00-\u9fff]{2,}|[a-z0-9_]{2,}", query)
        scored = []
        for inference in self.inferences(100):
            text = (inference.get("target_question", "") + " " +
                    inference.get("content", "") + " " +
                    " ".join(inference.get("source_concepts", []))).lower()
            score = sum(1 for term in terms if term in text)
            if score:
                scored.append((score, inference))
        scored.sort(key=lambda pair: -pair[0])
        return [x for _, x in scored[:limit]]

    def mark_inference_influenced(self, inference_id: str, goal_id: str) -> int:
        with self._db:
            cur = self._db.execute(
                "UPDATE inferences SET influenced_at=?, influenced_by_goal=?,"
                " influence_status='influenced' WHERE inference_id=?",
                (time.time(), goal_id, inference_id))
        return int(cur.rowcount or 0)

    def mark_review_attempt(self, inference_id: str, status: str = "no_effect") -> int:
        with self._db:
            cur = self._db.execute(
                "UPDATE inferences SET review_attempts=review_attempts+1,"
                " influence_status=? WHERE inference_id=?",
                (status, inference_id))
        return int(cur.rowcount or 0)

    def ingest_visual_understanding(self, understanding: dict[str, Any]) -> dict[str, int]:
        """Persist observation-specific objects/relations; never auto-create concepts."""
        if not understanding:
            return {"objects": 0, "relations": 0, "links": 0}
        observation_id = str(understanding.get("observation_id") or "")
        image = str(understanding.get("image") or "")
        parsed = understanding.get("parsed") or {}
        memory_id = understanding.get("memory_id")
        objects = parsed.get("objects") or []
        relations = parsed.get("spatial_relations") or []
        object_count = 0
        relation_count = 0
        link_count = 0
        now = time.time()
        with self._db:
            for obj in objects:
                if not isinstance(obj, dict):
                    continue
                label = str(obj.get("label") or "").strip()[:80]
                if not label:
                    continue
                existing = self._db.execute(
                    "SELECT object_instance_id FROM visual_objects"
                    " WHERE observation_id=? AND label=?", (observation_id, label)).fetchone()
                object_id = (str(existing["object_instance_id"]) if existing
                             else "vobj_" + uuid.uuid4().hex[:12])
                if existing is None:
                    self._db.execute(
                        "INSERT OR IGNORE INTO visual_objects(object_instance_id,observation_id,label,"
                        "visible_attributes_json,source_image,provenance,uncertainty,status,memory_id,"
                        "created_at) VALUES(?,?,?,?,?,?,?,?,?,?)",
                        (object_id, observation_id, label,
                         json.dumps(obj.get("visible_attributes") or [], ensure_ascii=False),
                         image, "model_inferred", 0.6, "candidate", memory_id, now))
                    if self._db.execute("SELECT changes()").fetchone()[0]:
                        object_count += 1
                concept = self._db.execute(
                    "SELECT concept_id FROM concepts WHERE name=? AND status NOT IN"
                    " ('disputed','corrected') LIMIT 1", (label,)).fetchone()
                if concept:
                    link_id = "vlink_" + uuid.uuid4().hex[:12]
                    self._db.execute(
                        "INSERT OR IGNORE INTO visual_concept_links(link_id,object_instance_id,"
                        "concept_id,link_type,provenance,uncertainty,status,created_at)"
                        " VALUES(?,?,?,?,?,?,?,?)",
                        (link_id, object_id, concept["concept_id"], "observed_instance",
                         "model_inferred", 0.6, "candidate", now))
                    link_count += 1
            for rel in relations:
                if not isinstance(rel, dict):
                    continue
                subject = str(rel.get("subject") or "").strip()[:80]
                predicate = str(rel.get("relation") or "").strip()[:80]
                obj = str(rel.get("object") or "").strip()[:80]
                if not subject or not predicate or not obj:
                    continue
                relation_id = "vrel_" + uuid.uuid4().hex[:12]
                self._db.execute(
                    "INSERT OR IGNORE INTO visual_relations(relation_id,observation_id,"
                    "subject_label,predicate,object_label,relation_type,provenance,evidence,"
                    "uncertainty,applicability,status,created_at)"
                    " VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                    (relation_id, observation_id, subject, predicate, obj, "spatial",
                     "model_inferred", str(understanding.get("response_file") or ""),
                     0.6, "single image; no bounding box", "candidate", now))
                if self._db.execute("SELECT changes()").fetchone()[0]:
                    relation_count += 1
        return {"objects": object_count, "relations": relation_count, "links": link_count}

    def record_visual_observation(self, understanding: dict[str, Any]) -> dict[str, Any]:
        """Persist one real observation as entities + change events.

        Matching is deliberately conservative: an object is only treated as the
        same entity when the label matches and the visible attributes do not
        strongly conflict. Otherwise it becomes a new entity, because pretending
        two observations are one object is worse than recording two.
        """
        parsed = (understanding or {}).get("parsed") or {}
        observation_id = str(understanding.get("observation_id") or "")
        image = str(understanding.get("image") or "")
        memory_id = understanding.get("memory_id")
        scene = str(parsed.get("scene") or "")[:200]
        now = float(understanding.get("capture_time") or time.time())
        process = understanding.get("process") or {}
        pid = process.get("pid")
        proc_start = process.get("started_at")
        code_mtime = process.get("code_mtime")
        created, matched, changes, possible = [], [], [], []
        frame_signature = self.appearance_signature(image)
        with self._db:
            for obj in (parsed.get("objects") or [])[:20]:
                if not isinstance(obj, dict):
                    continue
                label = str(obj.get("label") or "").strip()[:80]
                if not label:
                    continue
                attributes = [str(a)[:120] for a in (obj.get("visible_attributes") or [])
                              if str(a).strip()]
                bbox = self.clean_bbox(obj.get("bounding_box"))
                object_signature = (self.appearance_signature(image, bbox)
                                    if bbox else frame_signature)
                crop_reference = (self.save_object_crop(
                    image, bbox, observation_id, label) if bbox else "")
                anchors = sorted({str(rel.get("relation")) + ":" + str(rel.get("object"))
                                  for rel in parsed.get("spatial_relations") or []
                                  if isinstance(rel, dict) and rel.get("subject") == label
                                  and rel.get("object") and rel.get("relation")})
                if self._db.execute("SELECT 1 FROM visual_objects WHERE observation_id=? AND label=?",
                                    (observation_id, label)).fetchone():
                    continue
                previous = self._db.execute(
                    "SELECT * FROM visual_objects WHERE label=? AND entity_id<>'' AND observation_id<>? AND last_seen<=?"
                    " ORDER BY last_seen DESC, rowid DESC LIMIT 1", (label, observation_id, now)).fetchone()
                entity_id = ""
                jaccard = 0.0
                previous_entity = ""
                if previous is not None:
                    old_attr = set(json.loads(previous["visible_attributes_json"] or "[]"))
                    new_attr = set(attributes)
                    union = old_attr | new_attr
                    jaccard = (len(old_attr & new_attr) / len(union)) if union else 0.0
                    recent = now - float(previous["last_seen"] or 0) < 600
                    # Only strong attribute agreement is treated as identity.
                    # Weak agreement produces a possible_same_as candidate and a
                    # new entity: a shared label is not proof of the same object.
                    same_scene = scene and json.loads(previous["state_json"] or "{}").get("scene") == scene
                    if (recent and same_scene and jaccard >= 0.5 and len(old_attr & new_attr) >= 2
                            and label not in {"人", "人物", "person", "human"}):
                        entity_id = str(previous["entity_id"])
                    elif recent and jaccard >= 0.2 and label not in {"人", "人物", "person", "human"}:
                        previous_entity = str(previous["entity_id"])
                linked = bool(entity_id)
                if not entity_id:
                    entity_id = "ent_" + uuid.uuid4().hex[:12]
                first_seen = float(previous["first_seen"]) if linked else now
                count = int(previous["observation_count"] or 1) + 1 if linked else 1
                self._db.execute(
                    "INSERT INTO visual_objects(object_instance_id,observation_id,label,"
                    "visible_attributes_json,source_image,provenance,uncertainty,status,memory_id,"
                    "created_at,entity_id,first_seen,last_seen,state_json,observation_count,"
                    "pid,process_started,code_mtime)"
                    " VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    ("vobj_" + uuid.uuid4().hex[:12], observation_id, label,
                     json.dumps(attributes, ensure_ascii=False), image,
                     "model_inferred", float(obj.get("uncertainty") or 0.4),
                     "candidate", memory_id, now, entity_id, first_seen, now,
                     json.dumps({"scene": scene, "attributes": attributes,
                                 "relative_positions": anchors,
                                 "association": "candidate" if linked or previous_entity else "unconfirmed",
                                  "attribute_jaccard": jaccard, "prior_observation": previous["observation_id"] if previous else None,
                                  "association_confidence": min(0.75, jaccard) if linked or previous_entity else None,
                                  "bbox": bbox,
                                  "bbox_status": ("range_validated_model_proposal" if bbox
                                                  else "object_region_unknown"),
                                  "object_crop_reference": crop_reference,
                                  "appearance_signature": object_signature},
                                 ensure_ascii=False), count, pid, proc_start, code_mtime))
                if previous is None or entity_id != str(previous["entity_id"]):
                    created.append(entity_id)
                    if previous_entity:
                        # Weak similarity: record a candidate, never a merge.
                        possible.append(entity_id)
                        event_type = "possible_same_as"
                        before = json.dumps([previous_entity])
                        after = json.dumps([entity_id])
                        provenance = "model_inferred"
                    else:
                        event_type = "first_sighting"
                        before = ""
                        after = json.dumps(attributes, ensure_ascii=False)
                        provenance = "model_inferred"
                    self._db.execute(
                        "INSERT INTO visual_events(event_id,entity_id,observation_id,event_type,"
                        "before_json,after_json,evidence_image,provenance,created_at,"
                        "pid,process_started,code_mtime)"
                        " VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                        ("vev_" + uuid.uuid4().hex[:12], entity_id, observation_id,
                         event_type, before, after, image, provenance, now,
                         pid, proc_start, code_mtime))
                else:
                    matched.append(entity_id)
                    old_attr = set(json.loads(previous["visible_attributes_json"] or "[]"))
                    new_attr = set(attributes)
                    old_positions = json.loads(previous["state_json"] or "{}").get("relative_positions", [])
                    if anchors and old_positions and old_positions != anchors:
                        self._db.execute(
                            "INSERT INTO visual_events(event_id,entity_id,observation_id,event_type,"
                            "before_json,after_json,evidence_image,provenance,created_at) VALUES(?,?,?,?,?,?,?,?,?)",
                            ("vev_" + uuid.uuid4().hex[:12], entity_id, observation_id, "relative_position_description_difference",
                             json.dumps(old_positions, ensure_ascii=False), json.dumps(anchors, ensure_ascii=False),
                             image, "model_inferred", now))
                    if old_attr != new_attr:
                        changes.append(entity_id)
                        # A difference in the model's description is not proof of
                        # a physical state change; label it accordingly.
                        self._db.execute(
                            "INSERT INTO visual_events(event_id,entity_id,observation_id,"
                            "event_type,before_json,after_json,evidence_image,provenance,"
                            "created_at,pid,process_started,code_mtime)"
                            " VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                            ("vev_" + uuid.uuid4().hex[:12], entity_id, observation_id,
                             "attribute_difference",
                             json.dumps(sorted(old_attr), ensure_ascii=False),
                             json.dumps(sorted(new_attr), ensure_ascii=False),
                             image, "model_inferred", now, pid, proc_start, code_mtime))
            for rel in (parsed.get("spatial_relations") or [])[:20]:
                if not isinstance(rel, dict):
                    continue
                subject = str(rel.get("subject") or "").strip()[:80]
                predicate = str(rel.get("relation") or "").strip()[:80]
                obj = str(rel.get("object") or "").strip()[:80]
                if subject and predicate and obj:
                    self._db.execute(
                        "INSERT OR IGNORE INTO visual_relations(relation_id,observation_id,subject_label,"
                        "predicate,object_label,relation_type,provenance,evidence,uncertainty,"
                        "applicability,status,created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                        ("vrel_" + uuid.uuid4().hex[:12], observation_id, subject,
                         predicate, obj, "spatial", "model_inferred",
                         str(understanding.get("response_file") or ""), 0.5,
                         "single image; no bounding box", "candidate", now))
        # Presence diff against the previous observation: appearance,
        # disappearance and re-appearance are only recorded when both
        # observations actually contain entity rows.
        appeared, disappeared = [], []
        previous_obs = (created or matched) and self._db.execute(
            "SELECT observation_id FROM visual_objects WHERE observation_id<>?"
            " GROUP BY observation_id ORDER BY MAX(created_at) DESC LIMIT 1",
            (observation_id,)).fetchone()
        if previous_obs:
            current_ids = {row["entity_id"] for row in self._db.execute(
                "SELECT DISTINCT entity_id FROM visual_objects WHERE observation_id=?"
                " AND entity_id<>''", (observation_id,))}
            previous_ids = {row["entity_id"] for row in self._db.execute(
                "SELECT DISTINCT entity_id FROM visual_objects WHERE observation_id=?"
                " AND entity_id<>''", (previous_obs["observation_id"],))}
            for entity_id in current_ids - previous_ids:
                row = self._db.execute(
                    "SELECT observation_count FROM visual_objects WHERE entity_id=?"
                    " ORDER BY last_seen DESC, rowid DESC LIMIT 1", (entity_id,)).fetchone()
                event_type = "reappeared" if row and int(row["observation_count"] or 1) > 1 \
                    else "appeared"
                self._db.execute(
                    "INSERT INTO visual_events(event_id,entity_id,observation_id,event_type,"
                    "before_json,after_json,evidence_image,provenance,created_at,pid,"
                    "process_started,code_mtime) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                    ("vev_" + uuid.uuid4().hex[:12], entity_id, observation_id,
                     event_type, "", "", image, "model_inferred", now,
                     pid, proc_start, code_mtime))
                appeared.append(entity_id)
            for entity_id in previous_ids - current_ids if current_ids else ():
                self._db.execute(
                    "INSERT INTO visual_events(event_id,entity_id,observation_id,event_type,"
                    "before_json,after_json,evidence_image,provenance,created_at,pid,"
                    "process_started,code_mtime) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                    ("vev_" + uuid.uuid4().hex[:12], entity_id, observation_id,
                     "not_visible_in_description", json.dumps([entity_id]), "", image,
                     "model_inferred", now, pid, proc_start, code_mtime))
                disappeared.append(entity_id)
        return {"created": created, "matched": matched, "changes": changes,
                "possible_same_as": possible, "appeared": appeared,
                "temporarily_unseen": disappeared, "disappeared": [], "scene": scene,
                "observation_id": observation_id}

    def visual_entities(self) -> list[dict[str, Any]]:
        rows = self._db.execute(
            "SELECT * FROM visual_objects WHERE entity_id<>'' ORDER BY last_seen DESC, rowid DESC").fetchall()
        entities: dict[str, dict[str, Any]] = {}
        for row in rows:
            entity = entities.get(row["entity_id"])
            if entity is None:
                entity = {
                    "entity_id": row["entity_id"], "label": row["label"],
                    "first_seen": row["first_seen"], "last_seen": row["last_seen"],
                    "observation_count": row["observation_count"],
                    "state": json.loads(row["state_json"] or "{}"),
                    "latest_image": row["source_image"],
                    "latest_observation": row["observation_id"],
                    "object_instance_id": row["object_instance_id"],
                }
                entities[row["entity_id"]] = entity
        return list(entities.values())

    def visual_events(self, limit: int = 50) -> list[dict[str, Any]]:
        rows = self._db.execute(
            "SELECT * FROM visual_events ORDER BY created_at DESC LIMIT ?",
            (int(limit),)).fetchall()
        out = []
        for row in rows:
            item = dict(row)
            item["before"] = json.loads(item.pop("before_json") or "[]")
            item["after"] = json.loads(item.pop("after_json") or "[]")
            out.append(item)
        return out

    def link_visual_entity(self, entity_id: str, concept_name: str, *,
                           link_type: str = "observed_instance",
                           uncertainty: float = 0.5,
                           provenance: str = "model_inferred",
                           status: str = "candidate") -> str | None:
        concept = self._db.execute(
            "SELECT concept_id FROM concepts WHERE name=? AND status NOT IN"
            " ('disputed','corrected')", (concept_name,)).fetchone()
        row = self._db.execute(
            "SELECT object_instance_id FROM visual_objects WHERE entity_id=?"
            " ORDER BY last_seen DESC, rowid DESC LIMIT 1", (entity_id,)).fetchone()
        if concept is None or row is None:
            return None
        existing = self._db.execute(
            "SELECT link_id FROM visual_concept_links WHERE object_instance_id=?"
            " AND concept_id=?", (row["object_instance_id"],
                                  concept["concept_id"])).fetchone()
        if existing is not None:
            # The same object may be re-described by a later user statement;
            # update provenance/status rather than creating a duplicate link.
            with self._db:
                self._db.execute(
                    "UPDATE visual_concept_links SET link_type=?,provenance=?,"
                    "uncertainty=?,status=? WHERE link_id=?",
                    (link_type, provenance[:80], float(uncertainty), status,
                     existing["link_id"]))
            return str(existing["link_id"])
        link_id = "vlink_" + uuid.uuid4().hex[:12]
        with self._db:
            self._db.execute(
                "INSERT INTO visual_concept_links(link_id,object_instance_id,concept_id,"
                "link_type,provenance,uncertainty,status,created_at)"
                " VALUES(?,?,?,?,?,?,?,?)",
                (link_id, row["object_instance_id"], concept["concept_id"], link_type,
                 provenance[:80], float(uncertainty), status, time.time()))
        return link_id

    @staticmethod
    def clean_bbox(value: Any) -> dict[str, float] | None:
        """Accept only normalized boxes that can be mapped to the image."""
        if isinstance(value, dict):
            try:
                x1 = float(value.get("x1"))
                y1 = float(value.get("y1"))
                x2 = float(value.get("x2"))
                y2 = float(value.get("y2"))
            except (TypeError, ValueError):
                return None
        elif isinstance(value, (list, tuple)) and len(value) == 4:
            try:
                x1, y1, x2, y2 = (float(x) for x in value)
            except (TypeError, ValueError):
                return None
        else:
            return None
        if not all(math.isfinite(x) for x in (x1, y1, x2, y2)):
            return None
        if x1 < 0 or y1 < 0 or x2 > 1 or y2 > 1 or x2 <= x1 or y2 <= y1:
            return None
        area = (x2 - x1) * (y2 - y1)
        if area < 0.002 or area > 0.95:
            return None
        return {"x1": round(x1, 6), "y1": round(y1, 6),
                "x2": round(x2, 6), "y2": round(y2, 6)}

    def save_object_crop(self, image_path: str | Path,
                         bbox: dict[str, float],
                         observation_id: str, label: str) -> str:
        """Save a validated bbox crop; return empty when it cannot be made."""
        try:
            import cv2
            import numpy as np
            path = Path(str(image_path))
            raw = np.fromfile(str(path), dtype=np.uint8)
            image = cv2.imdecode(raw, cv2.IMREAD_COLOR) if raw.size else None
            if image is None:
                return ""
            h, w = image.shape[:2]
            x1 = max(0, min(w - 1, int(round(bbox["x1"] * w))))
            y1 = max(0, min(h - 1, int(round(bbox["y1"] * h))))
            x2 = max(x1 + 1, min(w, int(round(bbox["x2"] * w))))
            y2 = max(y1 + 1, min(h, int(round(bbox["y2"] * h))))
            crop = image[y1:y2, x1:x2]
            if crop.size == 0:
                return ""
            out_dir = path.parent / "crops"
            out_dir.mkdir(parents=True, exist_ok=True)
            safe = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff_-]+", "_", label)[:40]
            out = out_dir / f"{observation_id}_{safe}.jpg"
            ok, encoded = cv2.imencode(".jpg", crop)
            if not ok:
                return ""
            out.write_bytes(encoded.tobytes())
            return str(out)
        except Exception:
            return ""

    def appearance_signature(self, image_path: str | Path,
                             bbox: dict[str, float] | None = None) -> dict[str, Any]:
        """Frame or validated object-region appearance evidence."""
        path = Path(str(image_path or ""))
        if not path.is_file():
            return {"status": "unknown", "reason": "image missing",
                    "scope": "frame", "object_region_available": False}
        try:
            import cv2
            import numpy as np
            raw = np.fromfile(str(path), dtype=np.uint8)
            image = cv2.imdecode(raw, cv2.IMREAD_COLOR) if raw.size else None
            if image is None:
                raise ValueError("image unreadable")
            scope = "frame"
            if bbox:
                h, w = image.shape[:2]
                x1 = max(0, min(w - 1, int(round(bbox["x1"] * w))))
                y1 = max(0, min(h - 1, int(round(bbox["y1"] * h))))
                x2 = max(x1 + 1, min(w, int(round(bbox["x2"] * w))))
                y2 = max(y1 + 1, min(h, int(round(bbox["y2"] * h))))
                crop = image[y1:y2, x1:x2]
                if crop.size == 0:
                    raise ValueError("empty object crop")
                image = crop
                scope = "object"
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
            dct = cv2.dct(np.float32(small))
            low = dct[:8, :8]
            med = float(np.median(low))
            bits = (low > med).flatten()
            value = 0
            for bit in bits:
                value = (value << 1) | int(bool(bit))
            phash = f"{value:016x}"
            hist = cv2.calcHist([image], [0, 1, 2], None, [4, 4, 4],
                                [0, 256, 0, 256, 0, 256])
            hist = hist.flatten()
            total = float(hist.sum()) or 1.0
            hist = [round(float(x) / total, 6) for x in hist]
            return {
                "status": "signature",
                "scope": scope,
                "object_region_available": bool(bbox),
                "bbox": bbox,
                "region": "object_crop" if bbox else "full_frame",
                "phash": phash,
                "color_histogram_4x4x4": hist,
                "brightness": round(float(gray.mean()), 3),
                "sharpness": round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 3),
                "width": int(image.shape[1]), "height": int(image.shape[0]),
                "limitation": ("bbox is model-proposed and was range-validated, "
                               "not independently verified" if bbox else
                               "no bounding box from the VL result; this is not an object crop"),
            }
        except Exception as exc:
            return {"status": "unknown", "reason": f"{type(exc).__name__}: {exc}",
                    "scope": "frame", "object_region_available": False}

    def compare_appearance(self, first: dict, second: dict) -> dict[str, Any]:
        try:
            import numpy as np
            if first.get("status") != "signature" or second.get("status") != "signature":
                return {"status": "unknown", "score": None,
                        "reason": "appearance signature unavailable"}
            a = int(str(first.get("phash") or "0"), 16)
            b = int(str(second.get("phash") or "0"), 16)
            hamming = (a ^ b).bit_count()
            phash_similarity = 1.0 - hamming / 64.0
            h1 = np.asarray(first.get("color_histogram_4x4x4") or [], dtype=float)
            h2 = np.asarray(second.get("color_histogram_4x4x4") or [], dtype=float)
            hist_similarity = (float(np.minimum(h1, h2).sum())
                               if h1.size == h2.size and h1.size else None)
            score = (0.5 * phash_similarity + 0.5 * float(hist_similarity)
                     if hist_similarity is not None else phash_similarity)
            return {"status": "compared", "score": round(float(score), 4),
                    "phash_similarity": round(float(phash_similarity), 4),
                    "color_histogram_intersection": (round(float(hist_similarity), 4)
                                                     if hist_similarity is not None else None),
                    "hamming_distance": hamming,
                    "scope": ("object" if first.get("scope") == "object"
                              and second.get("scope") == "object" else "frame"),
                    "object_region_available": bool(
                        first.get("object_region_available")
                        and second.get("object_region_available")),
                    "limitation": ("object crops came from model-proposed, "
                                   "range-validated boxes; not independently verified"
                                   if first.get("scope") == "object"
                                   and second.get("scope") == "object" else
                                   "frame-level similarity is not object identity")}
        except Exception as exc:
            return {"status": "unknown", "reason": f"{type(exc).__name__}: {exc}"}

    def visual_identity_assessment(self, source_observation: str,
                                   target_observation: str,
                                   label: str) -> dict[str, Any]:
        """Compare two observations; record candidate identity, not a merge."""
        source = self._db.execute(
            "SELECT * FROM visual_objects WHERE observation_id=? AND label=?"
            " ORDER BY rowid LIMIT 1", (source_observation, label)).fetchone()
        target = self._db.execute(
            "SELECT * FROM visual_objects WHERE observation_id=? AND label=?"
            " ORDER BY rowid LIMIT 1", (target_observation, label)).fetchone()
        if source is None or target is None:
            return {"status": "unknown", "reason": "label not present in both observations"}
        sa = set(json.loads(source["visible_attributes_json"] or "[]"))
        ta = set(json.loads(target["visible_attributes_json"] or "[]"))
        if callable(getattr(self, "attribute_normalizer", None)):
            try:
                sa = set(self.attribute_normalizer(sorted(sa)))
                ta = set(self.attribute_normalizer(sorted(ta)))
            except Exception:
                pass
        union = sa | ta
        jaccard = (len(sa & ta) / len(union)) if union else 0.0
        ss = json.loads(source["state_json"] or "{}")
        ts = json.loads(target["state_json"] or "{}")
        sp = set(ss.get("relative_positions") or [])
        tp = set(ts.get("relative_positions") or [])
        pos_union = sp | tp
        pos_jaccard = (len(sp & tp) / len(pos_union)) if pos_union else None
        first_sig = ss.get("appearance_signature") or {}
        second_sig = ts.get("appearance_signature") or {}
        if ss.get("bbox") and first_sig.get("scope") != "object":
            first_sig = self.appearance_signature(source["source_image"], ss["bbox"])
        if ts.get("bbox") and second_sig.get("scope") != "object":
            second_sig = self.appearance_signature(target["source_image"], ts["bbox"])
        appearance = self.compare_appearance(first_sig, second_sig)
        same_observation = source_observation == target_observation
        same_entity = bool(source["entity_id"] and
                           source["entity_id"] == target["entity_id"])
        different_same_frame = (same_observation
                                and source["object_instance_id"] != target["object_instance_id"]
                                and (sp and tp and not (sp & tp)))
        if different_same_frame:
            status = "different_instances"
            confidence = 0.75
            reason = ("two same-label instances are present in one observation "
                      "with no shared position anchor")
        elif source["object_instance_id"] == target["object_instance_id"]:
            status = "same_instance"
            confidence = 1.0
            reason = "same object_instance_id"
        elif (same_entity and (jaccard >= 0.2
                               or float(appearance.get("score") or 0.0) >= 0.8
                               or (pos_jaccard is not None and pos_jaccard >= 0.5))):
            status = "possible_same_instance"
            confidence = min(0.7, 0.25 + 0.25 * jaccard
                             + 0.35 * float(appearance.get("score") or 0.0))
            reason = ("provisional entity cluster plus attributes/appearance; "
                      "cluster is not canonical identity")
        elif jaccard >= 0.5 and (pos_jaccard is None or pos_jaccard >= 0.5):
            status = "possible_same_instance"
            confidence = min(0.65, 0.25 + 0.4 * jaccard
                             + 0.35 * float(appearance.get("score") or 0.0))
            reason = "shared attributes/position; candidate only"
        else:
            status = "unknown"
            confidence = 0.0
            reason = "insufficient identity evidence"
        result = {
            "status": status, "label": label,
            "source_observation": source_observation,
            "target_observation": target_observation,
            "source_instance": source["object_instance_id"],
            "target_instance": target["object_instance_id"],
            "source_instance_id": source["object_instance_id"],
            "target_instance_id": target["object_instance_id"],
            "track_id": None,
            "track_id_status": "not_established; no continuous tracker",
            "source_entity": source["entity_id"],
            "target_entity": target["entity_id"],
            "entity_semantics": "provisional_entity_cluster",
            "canonical_entity_id": None,
            "provisional_entity_id": source["entity_id"],
            "identity_hypothesis_id": "hyp_" + uuid.uuid4().hex[:12],
            "bbox_source": ss.get("bbox"),
            "bbox_target": ts.get("bbox"),
            "bbox_status": [ss.get("bbox_status") or "unknown",
                            ts.get("bbox_status") or "unknown"],
            "shared_attributes": sorted(sa & ta),
            "different_attributes": {"source_only": sorted(sa - ta),
                                     "target_only": sorted(ta - sa)},
            "attribute_jaccard": round(float(jaccard), 4),
            "spatial_consistency": (round(float(pos_jaccard), 4)
                                    if pos_jaccard is not None else None),
            "temporal_consistency": {
                "source_time": source["created_at"],
                "target_time": target["created_at"],
                "delta_seconds": round(abs(float(source["created_at"])
                                           - float(target["created_at"])), 3)},
            "appearance": appearance,
            "appearance_similarity": appearance.get("score"),
            "confidence": round(float(confidence), 4),
            "evidence_references": [source["object_instance_id"],
                                    target["object_instance_id"]],
            "reasoning": reason,
            "independence": {
                "observation_independent": source_observation != target_observation,
                "sensor_independent": False,
                "model_independent": False,
                "verification_independent": False,
                "note": "same camera and same Qwen3-VL unless independently verified",
            },
        }
        with self._db:
            self._db.execute(
                "INSERT INTO visual_events(event_id,entity_id,observation_id,event_type,"
                "before_json,after_json,evidence_image,provenance,created_at)"
                " VALUES(?,?,?,?,?,?,?,?,?)",
                ("vev_" + uuid.uuid4().hex[:12], source["entity_id"],
                 target_observation, "identity_" + status,
                 json.dumps({"observation": source_observation,
                             "instance": source["object_instance_id"]}, ensure_ascii=False),
                 json.dumps(result, ensure_ascii=False),
                 target["source_image"], "model_inferred", time.time()))
        return result

    def record_object_track(self, track: dict[str, Any]) -> str:
        """Persist a short track as an event; never merge it into an entity."""
        track_id = str(track.get("track_id") or "")
        if not track_id:
            return ""
        event_id = "vev_" + uuid.uuid4().hex[:12]
        with self._db:
            self._db.execute(
                "INSERT INTO visual_events(event_id,entity_id,observation_id,event_type,"
                "before_json,after_json,evidence_image,provenance,created_at)"
                " VALUES(?,?,?,?,?,?,?,?,?)",
                (event_id, str(track.get("entity_hint") or ""),
                 str(track.get("session_id") or ""), "object_track",
                 json.dumps({"track_id": track_id}, ensure_ascii=False),
                 json.dumps(track, ensure_ascii=False),
                 str(track.get("image") or ""), "direct_tracking", time.time()))
        return event_id

    def visual_tracks(self, limit: int = 20) -> list[dict[str, Any]]:
        rows = self._db.execute(
            "SELECT * FROM visual_events WHERE event_type='object_track'"
            " ORDER BY created_at DESC LIMIT ?", (int(limit),)).fetchall()
        out = []
        for row in rows:
            try:
                item = json.loads(row["after_json"] or "{}")
            except Exception:
                item = {}
            item["event_id"] = row["event_id"]
            item["created_at"] = row["created_at"]
            out.append(item)
        return out

    def visual_identity_links(self, limit: int = 20) -> list[dict[str, Any]]:
        rows = self._db.execute(
            "SELECT * FROM visual_events WHERE event_type LIKE 'identity_%'"
            " ORDER BY created_at DESC LIMIT ?", (int(limit),)).fetchall()
        out = []
        for row in rows:
            try:
                item = json.loads(row["after_json"] or "{}")
            except Exception:
                item = {}
            item["event_id"] = row["event_id"]
            item["event_type"] = row["event_type"]
            item["created_at"] = row["created_at"]
            out.append(item)
        return out

    def record_entity_state(self, state: dict[str, Any]) -> int:
        with self._db:
            cur = self._db.execute(
                "INSERT OR IGNORE INTO entity_state_history(entity_id,"
                "object_instance_id,observation_id,label,state_json,observed_at,"
                "source,confidence,created_at) VALUES(?,?,?,?,?,?,?,?,?)",
                (str(state.get("entity_id") or ""),
                 str(state.get("object_instance_id") or ""),
                 str(state.get("observation_id") or ""),
                 str(state.get("label") or ""),
                 json.dumps(state.get("state") or {}, ensure_ascii=False),
                 float(state.get("observed_at") or 0.0),
                 str(state.get("source") or "visual_object"),
                 float(state.get("confidence") or 0.0), time.time()))
            return int(cur.lastrowid or 0)

    def entity_states(self, entity_id: str | None = None,
                      limit: int = 500) -> list[dict[str, Any]]:
        if entity_id:
            rows = self._db.execute(
                "SELECT * FROM entity_state_history WHERE entity_id=?"
                " ORDER BY observed_at, state_id LIMIT ?",
                (entity_id, limit)).fetchall()
        else:
            rows = self._db.execute(
                "SELECT * FROM entity_state_history ORDER BY observed_at,"
                " state_id LIMIT ?", (limit,)).fetchall()
        out = []
        for row in rows:
            item = dict(row)
            item["state"] = json.loads(item.pop("state_json") or "{}")
            out.append(item)
        return out

    def add_sensor_experience(self, bundle: dict[str, Any]) -> str:
        experience_id = str(bundle.get("experience_id") or
                            "exp_" + uuid.uuid4().hex[:10])
        rows = self._db.execute(
            "SELECT 1 FROM sensor_experiences WHERE experience_id=?",
            (experience_id,)).fetchone()
        if rows:
            return experience_id
        time_range = bundle.get("time_range") or [0.0, 0.0]
        with self._db:
            self._db.execute(
                "INSERT INTO sensor_experiences(experience_id,started_at,ended_at,"
                "modalities_json,visual_events_json,audio_events_json,"
                "visual_observation,audio_observation,language_json,"
                "association_json,uncertainty,data_json,created_at)"
                " VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (experience_id, float(time_range[0]), float(time_range[1]),
                 json.dumps(bundle.get("modalities") or [], ensure_ascii=False),
                 json.dumps(bundle.get("visual_events") or [], ensure_ascii=False),
                 json.dumps(bundle.get("audio_events") or [], ensure_ascii=False),
                 bundle.get("visual_observation"), bundle.get("audio_observation"),
                 json.dumps(bundle.get("language"), ensure_ascii=False),
                 json.dumps({"association": bundle.get("association"),
                             "hypotheses": bundle.get("hypotheses") or [],
                             "note": bundle.get("note")}, ensure_ascii=False),
                 float(bundle.get("uncertainty") or 0.5),
                 json.dumps(bundle, ensure_ascii=False), time.time()))
        return experience_id

    def sensor_experiences(self, limit: int = 50) -> list[dict[str, Any]]:
        rows = self._db.execute(
            "SELECT * FROM sensor_experiences ORDER BY started_at DESC LIMIT ?",
            (int(limit),)).fetchall()
        out = []
        for row in rows:
            item = dict(row)
            for key in ("modalities_json", "visual_events_json",
                        "audio_events_json", "language_json",
                        "association_json", "data_json"):
                try:
                    item[key.replace("_json", "")] = json.loads(item.pop(key) or "null")
                except Exception:
                    item[key.replace("_json", "")] = None
            out.append(item)
        return out

    def audio_transcript_for(self, observation_id: str) -> dict[str, Any] | None:
        row = self._db.execute(
            "SELECT text,confidence,status,created_at FROM memories"
            " WHERE subject_key='audio_transcript' AND text LIKE ?"
            " ORDER BY created_at DESC LIMIT 1",
            (f"%{observation_id}]%",)).fetchone()
        if row is None:
            return None
        text = str(row["text"] or "")
        if "]" in text:
            text = text.split("]", 1)[1].strip()
        confidence = float(row["confidence"] or 0.0)
        return {"text": text[:500], "confidence": confidence,
                "status": row["status"],
                "reliable": (confidence >= 0.5
                             and row["status"] not in ("corrected", "disputed"))}

    def visual_objects(self, observation_id: str | None = None) -> list[dict[str, Any]]:
        if observation_id:
            rows = self._db.execute(
                "SELECT * FROM visual_objects WHERE observation_id=? ORDER BY rowid",
                (observation_id,)).fetchall()
        else:
            rows = self._db.execute("SELECT * FROM visual_objects ORDER BY created_at").fetchall()
        out = []
        for row in rows:
            item = dict(row)
            item["visible_attributes"] = json.loads(item.pop("visible_attributes_json") or "[]")
            out.append(item)
        return out

    def visual_relations(self, observation_id: str | None = None) -> list[dict[str, Any]]:
        if observation_id:
            rows = self._db.execute(
                "SELECT * FROM visual_relations WHERE observation_id=? ORDER BY rowid",
                (observation_id,)).fetchall()
        else:
            rows = self._db.execute("SELECT * FROM visual_relations ORDER BY created_at").fetchall()
        return [dict(r) for r in rows]

    def visual_concept_links(self) -> list[dict[str, Any]]:
        return [dict(r) for r in self._db.execute(
            "SELECT * FROM visual_concept_links ORDER BY created_at").fetchall()]

    def visual_context(self, query: str, limit: int = 3) -> dict[str, Any]:
        q = (query or "").lower()
        terms = re.findall(r"[\u4e00-\u9fff]{2,}|[a-z0-9_]{2,}", q)
        objects = []
        for obj in self.visual_objects():
            text = (obj.get("label", "") + " " +
                    " ".join(obj.get("visible_attributes") or [])).lower()
            if any(term in text for term in terms) or obj.get("label", "").lower() in q:
                objects.append(obj)
        relations = []
        labels = {o["label"] for o in objects}
        for rel in self.visual_relations():
            if rel.get("subject_label") in labels or rel.get("object_label") in labels:
                relations.append(rel)
        return {"objects": objects[:limit], "relations": relations[:limit]}


    def quarantine_orphan_visual_links(self) -> int:
        with self._db:
            cur = self._db.execute(
                "UPDATE visual_concept_links SET status='orphan_link'"
                " WHERE object_instance_id NOT IN (SELECT object_instance_id FROM visual_objects)")
        return int(cur.rowcount or 0)

    def link_visual_concept(self, object_instance_id: str, concept_id: str,
                            *, link_type: str = "observed_instance") -> str:
        link_id = "vlink_" + uuid.uuid4().hex[:12]
        with self._db:
            self._db.execute(
                "INSERT OR IGNORE INTO visual_concept_links(link_id,object_instance_id,"
                "concept_id,link_type,provenance,uncertainty,status,created_at)"
                " VALUES(?,?,?,?,?,?,?,?)",
                (link_id, object_instance_id, concept_id, link_type,
                 "model_inferred", 0.6, "candidate", time.time()))
        return link_id

    def backfill_inference_from_use(self) -> list[str]:
        """Convert every referenced application into a structured inference once."""
        rows = self._db.execute(
            "SELECT * FROM knowledge_uses WHERE stage='referenced' ORDER BY ts").fetchall()
        made = []
        for row in rows:
            if not row["inference"]:
                continue
            exists = self._db.execute(
                "SELECT inference_id FROM inferences WHERE content=? LIMIT 1",
                (row["inference"],)).fetchone()
            if exists:
                continue
            context = json.loads(row["context_json"] or "{}")
            concept = self._db.execute(
                "SELECT concepts.name AS cname, concept_attributes.attribute AS cattr,"
                " concept_attributes.provenance AS cprov FROM concepts JOIN concept_attributes"
                " ON concepts.concept_id=concept_attributes.concept_id"
                " WHERE concepts.concept_id=? AND concept_attributes.status='model_inferred'",
                (row["concept_id"],)).fetchall()
            attrs = [r["cattr"] for r in concept][:6]
            name = context.get("name") or row["concept_id"]
            inference_id = self.record_inference(
                originating_task=f"apply:{name}",
                source_concepts=[name], source_attributes=attrs,
                target_question=row["query"], content=row["inference"],
                reasoning_basis="theory transfer using stored concept attributes",
                applicability="theory transfer; model inference; not external verification",
                alternatives="other interpretations may exist; no independent evidence",
                provenance="model_inferred", uncertainty=0.6,
                evidence="knowledge_uses.stage=referenced", status="model_inferred")
            made.append(inference_id)
        return made


    def migrate_knowledge_quality(self) -> dict[str, int]:
        """Quarantine obvious extraction artifacts without deleting originals."""
        with self._db:
            rel = self._db.execute(
                "UPDATE concept_relations SET status='pending_review'"
                " WHERE status='model_inferred' AND ("
                "relation='和' OR to_concept IN ('情境下','使用者的意图或目的','关系','对某事','性')"
                " OR to_concept LIKE '%共享的语言规则%')")
            attr = self._db.execute(
                "UPDATE concept_attributes SET status='pending_review'"
                " WHERE status='model_inferred' AND ("
                "attribute LIKE '%**%' OR attribute LIKE '%*   %' OR attribute LIKE '%* %'"
                " OR attribute GLOB '[0-9].*')")
        return {"relations": int(rel.rowcount or 0),
                "attributes": int(attr.rowcount or 0)}

    def reparse_concept(self, name: str, raw_text: str | None = None) -> dict[str, int]:
        """Reparse a stored general answer without calling Qwen again."""
        from .knowledge_extract import parse_answer
        row = self._db.execute("SELECT * FROM concepts WHERE name=?", (name,)).fetchone()
        if not row:
            return {"concept": 0, "attributes": 0, "relations": 0}
        meta = json.loads(row["metadata_json"] or "{}")
        if int(meta.get("parser_version") or 0) >= 2:
            return {"concept": 1, "attributes": 0, "relations": 0}
        parsed = parse_answer(raw_text or row["summary"])
        concept_id = str(row["concept_id"])
        added_attrs = 0
        added_rels = 0
        with self._db:
            self._db.execute(
                "UPDATE concept_attributes SET status='pending_review'"
                " WHERE concept_id=? AND status='model_inferred'", (concept_id,))
            for item in parsed["attributes"]:
                self._db.execute(
                    "INSERT INTO concept_attributes(concept_id,attribute,status,confidence,"
                    "attribute_name,description,provenance,uncertainty,evidence,source_span)"
                    " VALUES(?,?,?,?,?,?,?,?,?,?)",
                    (concept_id,
                     f"{item['attribute_name']}：{item['description']}"[:500],
                     "model_inferred", 0.4, item["attribute_name"], item["description"],
                     "model_prior", 0.6, item["source_span"], item["source_span"]))
                added_attrs += 1
            for item in parsed["relations"]:
                self._db.execute(
                    "INSERT INTO concept_relations(from_concept,relation,to_concept,status,"
                    "confidence,source,uncertainty,evidence,direction,conditions)"
                    " VALUES(?,?,?,?,?,?,?,?,?,?)",
                    (name, item["relation_type"][:200], item["object"][:200],
                     "model_inferred", 0.4, "model_prior", 0.6,
                     item["source_span"], item["direction"],
                     item["description"][:500]))
                added_rels += 1
            meta.update({"parser_version": 2, "definition": parsed["definition"][:1000],
                         "reparsed_at": time.time(),
                         "extraction": {k: len(parsed[k]) for k in
                                        ("attributes", "relations", "conditions",
                                         "examples", "counterexamples", "unresolved")}})
            self._db.execute(
                "UPDATE concepts SET metadata_json=?, updated_at=? WHERE concept_id=?",
                (json.dumps(meta, ensure_ascii=False), time.time(), concept_id))
        return {"concept": 1, "attributes": added_attrs, "relations": added_rels}

    def record_decision(self, *, step: int, state: dict[str, Any],
                        need: dict[str, Any], affect: dict[str, Any],
                        candidates: list[dict[str, Any]], chosen: dict[str, Any],
                        reason: str, qwen_used: bool, result: dict[str, Any],
                        concept_ids: list[str]) -> str:
        decision_id = "dec_" + uuid.uuid4().hex[:12]
        with self._db:
            self._db.execute(
                "INSERT INTO learning_decisions(decision_id,ts,step,state_json,need_json,"
                "affect_json,candidates_json,chosen_json,reason,qwen_used,result_json,"
                "concept_ids_json) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                (decision_id, time.time(), step,
                 json.dumps(state, ensure_ascii=False), json.dumps(need, ensure_ascii=False),
                 json.dumps(affect, ensure_ascii=False),
                 json.dumps(candidates, ensure_ascii=False), json.dumps(chosen, ensure_ascii=False),
                 reason, 1 if qwen_used else 0, json.dumps(result, ensure_ascii=False),
                 json.dumps(concept_ids, ensure_ascii=False)))
        return decision_id

    def decisions(self, limit: int = 20) -> list[dict[str, Any]]:
        rows = self._db.execute(
            "SELECT * FROM learning_decisions ORDER BY ts DESC LIMIT ?", (int(limit),)).fetchall()
        out = []
        for row in rows:
            item = dict(row)
            for key in ("state_json", "need_json", "affect_json", "candidates_json",
                        "chosen_json", "result_json", "concept_ids_json"):
                item[key[:-5]] = json.loads(item.pop(key) or "null")
            out.append(item)
        return out

    def researchable_gaps(self):
        gaps = self.knowledge_gaps()
        for row in self._db.execute("SELECT * FROM knowledge_gaps WHERE status='verified' AND quarantined=0 "
                                    "AND resolved_at IS NOT NULL AND source LIKE 'vision:%'"):
            gap = dict(row)
            spec = self.observation_gap(gap)
            if spec and spec["evidence_signature"] != spec["last_signature"]:
                gaps.append(gap)
        return gaps

    def observation_gap(self, gap):
        """Resolve an observation question to its source rows without reopening images."""
        label = gap["concept"]
        research = json.loads(gap.get("research_json") or "{}")
        source = str(gap.get("source") or "").removeprefix("vision:")
        first = self._db.execute(
            "SELECT * FROM visual_objects WHERE memory_id=? AND label=? LIMIT 1",
            (source, label)).fetchone()
        if first is None:
            return None
        state = json.loads(first["state_json"] or "{}")
        previous = state.get("prior_observation")
        prior = self._db.execute("SELECT entity_id FROM visual_objects WHERE observation_id=? AND label=?",
                                 (previous, label)).fetchone()
        entities = [first["entity_id"], prior["entity_id"] if prior else ""]
        rows = self._db.execute(
            "SELECT o.*,m.status AS memory_status,m.revision AS memory_revision FROM visual_objects o "
            "JOIN memories m ON m.memory_id=o.memory_id WHERE o.label=? AND "
            "(o.observation_id IN (?,?) OR (o.entity_id<>'' AND o.entity_id IN (?,?) AND o.created_at>=?)) "
            "ORDER BY o.created_at,o.object_instance_id",
            (label, first["observation_id"], previous, *entities, first["created_at"])).fetchall()
        evidence = []
        seen_images, seen_obs, seen_memories = set(), set(), set()
        for row in rows:
            obs = row["observation_id"]
            image = str(row["source_image"] or "").replace(chr(92), "/").casefold()
            if obs in seen_obs or row["memory_id"] in seen_memories or (image and image in seen_images):
                continue
            seen_obs.add(obs)
            seen_memories.add(row["memory_id"])
            seen_images.add(image)
            data = json.loads(row["state_json"] or "{}")
            evidence.append({
                "evidence_id": row["object_instance_id"], "source": row["memory_id"],
                "timestamp": row["created_at"], "related_entity": row["entity_id"],
                "observation_reference": obs, "image": image, "evidence_type": "model_interpretation",
                "confidence": 1.0 - float(row["uncertainty"]), "memory_status": row["memory_status"],
                "revision": row["memory_revision"], "attributes": json.loads(row["visible_attributes_json"] or "[]"),
                "relative_positions": data.get("relative_positions", []),
                "sensor_type": "camera",
                "model_source": "qwen3-vl",
                "acquisition_time": row["created_at"],
                "raw_source_reference": row["source_image"],
                "dependency_group": ("image:" + image + "|model:qwen3-vl")
                                    if image else ("memory:" + row["memory_id"]),
                "supporting_hypothesis": [], "contradicting_hypothesis": []})
        identity = "同一物体" in gap["question"]
        if identity:
            hypotheses = ["same_object", "different_similar_objects"]
        elif "属性差异" in gap["question"]:
            hypotheses = ["physical_difference", "viewpoint_or_description_difference"]
        else:
            hypotheses = ["answer_supported_by_observation", "insufficient_observable_detail"]
        valid = [e for e in evidence if e["memory_status"] not in ("corrected", "disputed")]
        for item in evidence:
            if item["memory_status"] in ("disputed", "corrected"):
                item["source_history"] = [
                    {"evidence_id": rev["revision_id"], "source": rev["source"],
                     "timestamp": rev["ts"], "evidence": json.loads(rev["evidence_json"] or "{}")}
                    for rev in self.history(item["source"])]
        independent = []
        if identity and prior and all(entities) and entities[0] != entities[1]:
            # Only use an adjudication bound to this pair, backed by a separate,
            # externally verified memory. Label-level facts cannot settle identity.
            for fact in self._db.execute(
                "SELECT r.relation,m.* FROM concept_relations r JOIN memories m ON m.memory_id=r.evidence "
                "WHERE r.status='verified' AND m.status='externally_verified' AND m.source<>'model' "
                "AND r.relation IN ('same_as','distinct_from') AND ((r.from_concept=? AND r.to_concept=?) "
                "OR (r.from_concept=? AND r.to_concept=?))", (*entities, *reversed(entities))):
                parents = set(json.loads(fact["evidence_ids_json"] or "[]"))
                if not parents or parents.intersection({e["source"] for e in evidence}):
                    continue
                # Require independent, direct leaf records, not another model or
                # a chain of summaries that could lead back to the same capture.
                roots = [self._db.execute("SELECT * FROM memories WHERE memory_id=?", (ref,)).fetchone()
                         for ref in parents]
                if any(not root or root["status"] not in ("directly_observed", "externally_verified")
                       or root["source"] == "model" or json.loads(root["evidence_ids_json"] or "[]")
                       or root["subject_key"] in ("视觉观察", "audio_transcript", "audio_observation")
                       for root in roots):
                    continue
                verdict = hypotheses[0 if fact["relation"] == "same_as" else 1]
                independent.append({"evidence_id": fact["memory_id"], "source": fact["source"],
                    "timestamp": fact["updated_at"], "related_entity": entities,
                    "observation_reference": [previous, first["observation_id"]],
                    "confidence": fact["confidence"], "evidence_type": "externally_verified_relation",
                    "supporting_hypothesis": [verdict], "contradicting_hypothesis": [h for h in hypotheses if h != verdict],
                    "source_references": sorted(parents), "revision": fact["revision"]})
        acquired = list(research.get("acquired_evidence") or [])
        known_evidence = {str(e.get("evidence_id")) for e in evidence}
        for item in acquired:
            if str(item.get("evidence_id")) in known_evidence:
                continue
            evidence.append(dict(item))
        actions = []
        for field in ("attributes", "relative_positions"):
            usable = sum(bool(e[field]) for e in valid)
            if usable >= 2:
                actions.append({"method": "compare_" + field, "field": field,
                                "coverage": usable / len(evidence), "cost": 0.05})
        if independent or any(e["memory_status"] in ("corrected","disputed") for e in evidence):
            actions.append({"method": "review_source_revision", "coverage": 1.0, "cost": 0.05})
        actions.append({"method": "await_natural_evidence", "coverage": 0.0, "cost": 0.0})
        actions.append({
            "method": "acquire_new_visual_observation",
            "coverage": 0.0, "cost": 0.45,
            "target_entity": first["entity_id"],
            "target_label": label,
            "reason": "one authorized, target-directed new frame; not a re-analysis",
        })
        signature = "|".join(f"{e['evidence_id']}:{e['revision']}:{e['memory_status']}" for e in evidence)
        signature += "".join("|%s:%s:%s" % (e["evidence_id"], e["revision"], e["supporting_hypothesis"][0]) for e in independent)
        signature += "|acq:" + ",".join(str(e.get("evidence_id")) for e in acquired)
        return {"independent_evidence": independent, "target_entity": first["entity_id"], "prior_entity": entities[1],
                "unknown_attribute": None if identity else gap["question"],
                "unknown_relation": "same_as" if identity else None,
                "existing_evidence": evidence, "competing_hypotheses": hypotheses,
                "confidence": None, "uncertainty": "unresolved", "status": gap["status"],
                "possible_research_actions": actions, "evidence_signature": signature,
                "previous_assessment": research.get("assessment"), "last_signature": research.get("signature")}

    def add_gap_acquired_evidence(self, gap_id: str,
                                  evidence: list[dict[str, Any]]) -> int:
        """Attach one newly acquired observation to a gap, without asserting identity."""
        row = self._db.execute(
            "SELECT research_json FROM knowledge_gaps WHERE gap_id=?",
            (gap_id,)).fetchone()
        if row is None:
            return 0
        try:
            research = json.loads(row["research_json"] or "{}")
        except Exception:
            research = {}
        acquired = list(research.get("acquired_evidence") or [])
        known = {str(e.get("evidence_id")) for e in acquired}
        added = 0
        for item in evidence:
            if str(item.get("evidence_id")) in known:
                continue
            item = dict(item)
            item["link_basis"] = "target-directed acquisition; not identity proof"
            acquired.append(item)
            known.add(str(item.get("evidence_id")))
            added += 1
        research["acquired_evidence"] = acquired[-20:]
        with self._db:
            self._db.execute(
                "UPDATE knowledge_gaps SET research_json=? WHERE gap_id=?",
                (json.dumps(research, ensure_ascii=False), gap_id))
        return added

    def persist_gap_structure(self, gap_id: str,
                              spec: dict[str, Any]) -> dict[str, Any]:
        """Persist the structured unknown without overwriting an assessment."""
        row = self._db.execute(
            "SELECT research_json,question,status FROM knowledge_gaps WHERE gap_id=?",
            (gap_id,)).fetchone()
        if row is None:
            return {}
        try:
            research = json.loads(row["research_json"] or "{}")
        except Exception:
            research = {}
        if research.get("target_entity"):
            return research
        research.update({
            "research_question": row["question"],
            "target_entity": spec.get("target_entity"),
            "unknown_attribute": spec.get("unknown_attribute"),
            "unknown_relation": spec.get("unknown_relation"),
            "existing_evidence": spec.get("existing_evidence") or [],
            "competing_hypotheses": spec.get("competing_hypotheses") or [],
            "confidence": spec.get("confidence"),
            "uncertainty": spec.get("uncertainty") or "unresolved",
            "possible_research_actions": spec.get("possible_research_actions") or [],
            "expected_information_gain": spec.get("expected_information_gain"),
            "status": row["status"],
            "structured_at": time.time(),
        })
        with self._db:
            self._db.execute(
                "UPDATE knowledge_gaps SET research_json=? WHERE gap_id=?",
                (json.dumps(research, ensure_ascii=False), gap_id))
        return research

    def evaluate_observation_gap(self, gap_id, plan, run_id):
        row = self._db.execute("SELECT * FROM knowledge_gaps WHERE gap_id=?", (gap_id,)).fetchone()
        result = {"plan_id": plan["plan_id"], "plan_version": plan["version"], "run_id": run_id,
                  "goal_id": "gap:" + gap_id, "question_resolved": False, "qwen_used": False,
                  "status": "plan_deferred", "resolution": "unresolved", "states": {}, "steps": []}
        if not row or (row["resolved_at"] is not None and row["status"] != "verified"):
            return result
        gap = dict(row)
        spec = self.observation_gap(gap)
        if not spec or spec["last_signature"] == spec["evidence_signature"]:
            return result
        evidence = spec["existing_evidence"]
        valid = [e for e in evidence if e["memory_status"] not in ("corrected", "disputed")]
        comparisons = {}
        for step in plan["methods"]:
            method = step["method"]
            field = {"compare_attributes": "attributes", "compare_relative_positions": "relative_positions"}.get(method)
            if field and len(valid) >= 2:
                values = [set(e[field]) for e in valid if e[field]]
                if len(values) >= 2:
                    common = sorted(set.intersection(*values))
                    comparisons[field] = {"shared": common, "different_descriptions": len(set.union(*values)) > len(common)}
                    for e in valid:
                        if common and e[field]:
                            if spec["unknown_relation"]:
                                e["supporting_hypothesis"] = ["same_object"]
                                e["qualification"] = "compatible with another similar object; weak, model-derived"
            result["steps"].append({"method": method, "evidence": [e["evidence_id"] for e in evidence],
                                    "status": "deferred" if method == "await_natural_evidence" else "completed"})
        assessment = {"comparisons": comparisons, "hypotheses": spec["competing_hypotheses"],
                      "source_revisions": [e["source"] for e in evidence if e not in valid],
                      "scope": "descriptions of specified observations only", "identity_verified": False}
        independent = spec["independent_evidence"]
        verdicts = {e["supporting_hypothesis"][0] for e in independent}
        resolved = len(verdicts) == 1
        status = "verified" if resolved else "disputed" if verdicts else "unresolved"
        assessment.update(identity_verified=resolved, verdict=next(iter(verdicts)) if resolved else None)
        old = spec["previous_assessment"]
        try:
            gap_research = json.loads(gap.get("research_json") or "{}")
        except Exception:
            gap_research = {}
        meta = {"assessment": assessment, "signature": spec["evidence_signature"], "plan_id": plan["plan_id"],
                "run_id": run_id, "evidence": evidence + independent, "question": gap["question"],
                "target_entity": spec["target_entity"], "unknown_attribute": spec["unknown_attribute"],
                "unknown_relation": spec["unknown_relation"], "uncertainty": status,
                "confidence": min((e["confidence"] for e in independent), default=None) if resolved else None,
                "possible_research_actions": spec["possible_research_actions"],
                "expected_information_gain": plan.get("expected_information_gain"), "status": status,
                "acquired_evidence": gap_research.get("acquired_evidence") or []}
        relation = "descriptions_share_attribute"
        # Revise only our own scoped claims. A missing feature in a later
        # description changes the intersection, not the physical object's identity.
        common = set(comparisons.get("attributes", {}).get("shared", []))
        old_common = set((old or {}).get("comparisons", {}).get("attributes", {}).get("shared", []))
        assessed_methods = {step["method"] for step in plan["methods"]}
        if old and "compare_attributes" not in assessed_methods and not assessment["source_revisions"]:
            common = old_common
            if "attributes" in old.get("comparisons", {}):
                comparisons["attributes"] = old["comparisons"]["attributes"]
        revision_id = None
        with self._db:
            cur = self._db.execute("UPDATE knowledge_gaps SET research_json=?,status=?,resolved_at=?,last_attempt=? "
                                   "WHERE gap_id=? AND quarantined=0 AND COALESCE(research_json,'{}')=?",
                                   (json.dumps(meta, ensure_ascii=False), status, time.time() if resolved else None, time.time(), gap_id, gap.get("research_json") or "{}"))
            if not cur.rowcount:
                return result
            self._record_gap_transition(gap["concept"], gap["status"], status, run_id)
            if old and old != assessment:
                revision_id = "rev_" + uuid.uuid4().hex[:12]
                concept = self._db.execute("SELECT concept_id FROM concepts WHERE name=?", (gap["concept"],)).fetchone()
                self._db.execute("INSERT INTO knowledge_revisions VALUES(?,?,?,?,?,?,?,?,?)",
                    (revision_id, concept[0] if concept else gap["concept"], time.time(),
                     json.dumps(old, ensure_ascii=False), json.dumps(assessment, ensure_ascii=False),
                     "re-evaluated scoped descriptions against changed source set", gap_id,
                     gap["research_json"], json.dumps(meta, ensure_ascii=False)))
            for attr in old_common - common:
                self._db.execute("UPDATE concept_relations SET status='disputed' WHERE from_concept=? AND relation=? "
                                 "AND to_concept=? AND conditions=? AND source='gap_comparison'",
                                 (gap["concept"], relation, attr, gap_id))
            for attr in common:
                existing = self._db.execute("SELECT rowid FROM concept_relations WHERE from_concept=? AND relation=? "
                                            "AND to_concept=? AND source='gap_comparison' AND conditions=?",
                                            (gap["concept"], relation, attr, gap_id)).fetchone()
                refs = json.dumps([e["source"] for e in valid], ensure_ascii=False)
                if existing:
                    self._db.execute("UPDATE concept_relations SET status='uncertain',evidence=? WHERE rowid=?",
                                     (refs, existing[0]))
                elif self._db.execute("SELECT 1 FROM concepts WHERE name=?", (gap["concept"],)).fetchone():
                    self._db.execute("INSERT INTO concept_relations(from_concept,relation,to_concept,status,confidence,"
                                     "source,uncertainty,evidence,conditions) VALUES(?,?,?,'uncertain',?,'gap_comparison',?,?,?)",
                                     (gap["concept"], relation, attr, min(e["confidence"] for e in valid),
                                      1-max(0,min(e["confidence"] for e in valid)),refs,gap_id))
        result.update(status="plan_evidence_found", states={"evidence_found": bool(valid or independent), "evidence_supported": resolved},
                      conflict=status == "disputed",
                      assessment=assessment, existing_evidence=evidence + independent, knowledge_revision=revision_id,
                      prior_assessment=old, question_resolved=resolved, resolution=status, identity_blocked=bool(spec["unknown_relation"] and not resolved))
        return result

    def add_knowledge_gap(self, concept: str, question: str,
                          source: str = "") -> str:
        existing = self._db.execute(
            "SELECT gap_id FROM knowledge_gaps WHERE concept=? AND resolved_at IS NULL"
            " ORDER BY created_at DESC LIMIT 1", (concept,)).fetchone()
        if existing:
            bound = self._db.execute("SELECT source FROM knowledge_gaps WHERE gap_id=?", (existing["gap_id"],)).fetchone()
            if str(bound[0]).startswith("vision:"):
                return str(existing["gap_id"])
            with self._db:
                self._db.execute(
                    "UPDATE knowledge_gaps SET attempts=attempts+1, last_attempt=?,"
                    " question=?, source=? WHERE gap_id=?",
                    (time.time(), question, source, existing["gap_id"]))
            return str(existing["gap_id"])
        gap_id = "gap_" + uuid.uuid4().hex[:12]
        with self._db:
            self._db.execute(
                "INSERT INTO knowledge_gaps(gap_id,concept,question,created_at,attempts,"
                "last_attempt,source) VALUES(?,?,?,?,1,?,?)",
                (gap_id, concept, question, time.time(), time.time(), source))
        return gap_id

    def quarantine_gaps_with_refusal(self, markers: tuple[str, ...] = (
            "根据现有记录", "我无法确认", "不会在没有证据", "无法确认这一点")) -> int:
        """Isolate legacy gaps whose 'question' is a model refusal.

        Rows are kept for audit (quarantined=1) but excluded from learning
        targets, because asking the model to solve its own refusal cannot
        produce knowledge.
        """
        rows = self._db.execute(
            "SELECT gap_id, question FROM knowledge_gaps WHERE quarantined=0").fetchall()
        hit = 0
        with self._db:
            for row in rows:
                text = str(row["question"] or "")
                if any(marker in text for marker in markers):
                    self._db.execute(
                        "UPDATE knowledge_gaps SET quarantined=1,"
                        " source=CASE WHEN source='' THEN 'legacy_model_refusal' ELSE source END"
                        " WHERE gap_id=?", (row["gap_id"],))
                    hit += 1
        return hit

    def resolve_knowledge_gaps(self, concept: str) -> int:
        with self._db:
            cur = self._db.execute(
                "UPDATE knowledge_gaps SET resolved_at=? WHERE concept=? AND resolved_at IS NULL AND COALESCE(source,'') NOT LIKE 'vision:%'",
                (time.time(), concept))
        return int(cur.rowcount or 0)

    def knowledge_gaps(self, unresolved_only: bool = True,
                       include_quarantined: bool = False) -> list[dict[str, Any]]:
        sql = "SELECT * FROM knowledge_gaps"
        clauses = []
        if unresolved_only:
            clauses.append("resolved_at IS NULL")
        if not include_quarantined:
            clauses.append("quarantined=0")
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY created_at DESC"
        return [dict(r) for r in self._db.execute(sql).fetchall()]

    def quarantine_engine_failure_concepts(self) -> int:
        """Mark concepts whose summary is an engine-failure message as disputed.

        History is preserved; the concept is excluded from retrieval rather than
        silently rewritten.
        """
        rows = self._db.execute(
            "SELECT concept_id, name, summary FROM concepts WHERE summary LIKE '%本地认知引擎%'"
            " OR summary LIKE '%EngineError%' OR summary LIKE '%没有给出可用结果%'").fetchall()
        count = 0
        for row in rows:
            with self._db:
                self._db.execute(
                    "UPDATE concepts SET status='disputed', updated_at=?, metadata_json=?"
                    " WHERE concept_id=?",
                    (time.time(),
                     json.dumps({"quarantined": True,
                                 "quarantine_reason": "summary was an engine-failure message",
                                 "quarantined_at": time.time()}, ensure_ascii=False),
                     row["concept_id"]))
            count += 1
        return count

    def cap_model_hypothesis_inferences(self) -> int:
        """Model relation/application answers are theory_only, not supported.

        The evidence gate looked at the provenance of the *source concepts*, so
        a hypothesis about two document-backed concepts could be recorded as
        `partially_supported` even though the relation itself was never
        observed.  Content is preserved; only the epistemic label is capped.
        """
        with self._db:
            cur = self._db.execute(
                "UPDATE inferences SET status='model_inferred',"
                " acceptance='theory_only', limitations=?"
                " WHERE provenance='model_inferred'"
                " AND acceptance='partially_supported'"
                " AND (originating_task LIKE 'relation_hypothesis:%'"
                "      OR originating_task LIKE 'internal_turn:%'"
                "      OR originating_task LIKE 'apply:%')",
                ("model hypothesis; source concepts do not directly support the claim",))
        return int(cur.rowcount or 0)

    def record_source_experience(self, *, source_key: str, provider: str,
                                 query: str, status: str, http_code: int | None = None,
                                 error: str = "", retry_after: float = 0.0) -> str:
        experience_id = "src_" + uuid.uuid4().hex[:12]
        with self._db:
            self._db.execute(
                "INSERT INTO source_experiences(experience_id,source_key,provider,query,"
                "status,http_code,error,attempted_at,retry_after) VALUES(?,?,?,?,?,?,?,?,?)",
                (experience_id, source_key[:200], provider[:80], query[:200],
                 status, http_code, error[:500], time.time(), float(retry_after)))
        return experience_id

    def source_state(self, source_key: str) -> dict[str, Any]:
        row = self._db.execute(
            "SELECT * FROM source_experiences WHERE source_key=?"
            " ORDER BY attempted_at DESC LIMIT 1", (source_key,)).fetchone()
        if row is None:
            return {"available": True, "last": None}
        return {"available": float(row["retry_after"] or 0) <= time.time(),
                "last": dict(row)}

    def source_experiences(self, limit: int = 50) -> list[dict[str, Any]]:
        return [dict(r) for r in self._db.execute(
            "SELECT * FROM source_experiences ORDER BY attempted_at DESC LIMIT ?",
            (int(limit),)).fetchall()]

    def consecutive_failures(self, source_key: str, limit: int = 10) -> int:
        rows = self._db.execute(
            "SELECT status FROM source_experiences WHERE source_key=?"
            " ORDER BY attempted_at DESC LIMIT ?", (source_key, int(limit))).fetchall()
        count = 0
        for row in rows:
            if str(row["status"]) == "ok":
                break
            count += 1
        return count

    def research_failures(self, query: str) -> list[dict[str, Any]]:
        return [dict(r) for r in self._db.execute(
            "SELECT * FROM source_experiences WHERE (query=? OR query LIKE ?)"
            " AND status<>'ok' ORDER BY attempted_at DESC",
            (query, query + "%")).fetchall()]

    def gap_for(self, concept: str, *, include_resolved: bool = False) -> dict[str, Any] | None:
        clause = "" if include_resolved else " AND resolved_at IS NULL"
        row = self._db.execute(
            "SELECT * FROM knowledge_gaps WHERE concept=? AND quarantined=0" + clause
            + " ORDER BY created_at DESC LIMIT 1", (concept,)).fetchone()
        return dict(row) if row else None

    def _record_gap_transition(self, concept: str, from_status: str, to_status: str,
                               reason: str) -> None:
        self._db.execute(
            "INSERT INTO gap_status_history(history_id,concept,from_status,to_status,"
            "reason,changed_at) VALUES(?,?,?,?,?,?)",
            ("gsh_" + uuid.uuid4().hex[:12], concept, from_status, to_status,
             reason[:300], time.time()))

    def gap_status_history(self, concept: str, limit: int = 20) -> list[dict[str, Any]]:
        return [dict(r) for r in self._db.execute(
            "SELECT * FROM gap_status_history WHERE concept=? ORDER BY changed_at DESC LIMIT ?",
            (concept, int(limit))).fetchall()]

    def set_gap_status(self, concept: str, status: str, *, last_error: str = "",
                       retry_after: float = 0.0) -> int:
        row = self._db.execute(
            "SELECT status FROM knowledge_gaps WHERE concept=? AND resolved_at IS NULL AND COALESCE(source,'') NOT LIKE 'vision:%'"
            " AND quarantined=0 ORDER BY created_at DESC LIMIT 1", (concept,)).fetchone()
        with self._db:
            cur = self._db.execute(
                "UPDATE knowledge_gaps SET status=?, last_error=?, retry_after=?,"
                " last_attempt=? WHERE concept=? AND resolved_at IS NULL AND COALESCE(source,'') NOT LIKE 'vision:%'"
                " AND quarantined=0",
                (status[:60], last_error[:400], float(retry_after), time.time(), concept))
            if cur.rowcount and row is not None and str(row["status"]) != status:
                self._record_gap_transition(
                    concept, str(row["status"]), status,
                    last_error or "status updated")
        return int(cur.rowcount or 0)

    def resolve_gap(self, concept: str, *, evidence: str = "") -> int:
        row = self._db.execute(
            "SELECT status FROM knowledge_gaps WHERE concept=? AND resolved_at IS NULL AND COALESCE(source,'') NOT LIKE 'vision:%'"
            " ORDER BY created_at DESC LIMIT 1", (concept,)).fetchone()
        with self._db:
            cur = self._db.execute(
                "UPDATE knowledge_gaps SET resolved_at=?, status='resolved',"
                " last_error=? WHERE concept=? AND resolved_at IS NULL AND COALESCE(source,'') NOT LIKE 'vision:%'",
                (time.time(), evidence[:400], concept))
            if cur.rowcount and row is not None:
                self._record_gap_transition(concept, str(row["status"]), "resolved",
                                            evidence or "resolved")
        return int(cur.rowcount or 0)

    def reconcile_visual_gaps(self) -> int:
        """Correct visual gap states from stored evidence, without upgrading it.

        A candidate visual-concept link is `candidate_linked`, never `resolved`.
        An older `resolved` row that only had a candidate link is corrected and
        the transition is kept in `gap_status_history`.
        """
        corrected = 0
        rows = self._db.execute(
            "SELECT DISTINCT g.concept FROM knowledge_gaps g"
            " WHERE g.source LIKE 'visual%' AND (g.resolved_at IS NULL OR g.status='resolved')"
        ).fetchall()
        for row in rows:
            label = str(row["concept"])
            link = self._db.execute(
                "SELECT l.link_id, l.link_type, l.status, l.uncertainty, l.concept_id,"
                " c.understanding, c.applied_count FROM visual_concept_links l"
                " JOIN visual_objects o ON o.object_instance_id=l.object_instance_id"
                " JOIN concepts c ON c.concept_id=l.concept_id"
                " WHERE o.label=? AND l.link_type='observed_instance_source_backed'"
                " ORDER BY l.created_at DESC LIMIT 1", (label,)).fetchone()
            if link is None:
                continue
            understood = float(link["understanding"] or 0.0) > 0.0
            applied = int(link["applied_count"] or 0) > 0
            if applied and understood:
                target = "applied"
            elif understood:
                target = "understood"
            else:
                target = "candidate_linked"
            current = self._db.execute(
                "SELECT status, resolved_at FROM knowledge_gaps WHERE concept=?"
                " AND quarantined=0 AND source LIKE 'visual%' ORDER BY created_at DESC LIMIT 1", (label,)).fetchone()
            if current is None:
                continue
            if str(current["status"]) == target and not current["resolved_at"]:
                continue
            with self._db:
                self._db.execute(
                    "UPDATE knowledge_gaps SET status=?, resolved_at=NULL, last_error=?"
                    " WHERE concept=? AND quarantined=0 AND source LIKE 'visual%'",
                    (target, f"reconciled from link {link['link_id']} (candidate);"
                             " source-backed link is not independent verification",
                     label))
                self._record_gap_transition(
                    label, str(current["status"]), target,
                    "candidate link is not resolution; status corrected")
            corrected += 1
        return corrected

    def document_state(self, path: str) -> dict[str, Any] | None:
        row = self._db.execute(
            "SELECT * FROM knowledge_documents WHERE path=?", (path,)).fetchone()
        return dict(row) if row else None

    def documents(self) -> list[dict[str, Any]]:
        rows = self._db.execute(
            "SELECT * FROM knowledge_documents ORDER BY ingested_at DESC").fetchall()
        return [dict(r) for r in rows]

    def document_sections(self, document_name: str) -> list[dict[str, Any]]:
        """Stored chunks of one ingested document, in ingestion order."""
        rows = self._db.execute(
            "SELECT * FROM memories WHERE source='document' AND subject_key LIKE ?"
            " ORDER BY created_at", (f"doc:{document_name}::%",)).fetchall()
        out = []
        for row in rows:
            item = dict(row)
            item["evidence_ids"] = json.loads(item.pop("evidence_ids_json") or "[]")
            key = str(item.get("subject_key") or "")
            item["section"] = key.split("::", 1)[1] if "::" in key else ""
            out.append(item)
        return out

    def record_document(self, path: str, sha256: str, mtime: float,
                        size: int, *, status: str = "ingested") -> int:
        existing = self.document_state(path)
        version = int(existing["version"]) + 1 if existing else 1
        now = time.time()
        with self._db:
            self._db.execute(
                """INSERT INTO knowledge_documents(doc_id,path,sha256,mtime,size,version,
                    ingested_at,status) VALUES(?,?,?,?,?,?,?,?)
                    ON CONFLICT(path) DO UPDATE SET sha256=excluded.sha256,
                    mtime=excluded.mtime,size=excluded.size,version=excluded.version,
                    ingested_at=excluded.ingested_at,status=excluded.status""",
                ("doc_" + uuid.uuid4().hex[:12], path, sha256, float(mtime),
                 int(size), version, now, status))
        return version

    def count(self) -> int:
        return int(self._db.execute("SELECT COUNT(*) FROM memories").fetchone()[0])

    def close(self) -> None:
        self._db.close()

