"""Autonomous learning loop over the existing Subject.

No second subject, no fixed curriculum. Goals are generated from conflicts,
prediction errors, need deficits, unfinished goals and stored social experiences.
The loop only provides execution opportunities; it does not script topics.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class LearningGoal:
    goal_id: str
    kind: str
    topic: str
    text: str
    value: float
    information_gain: float
    cost: float
    use_llm: bool
    reason: str
    signals: dict[str, Any] = field(default_factory=dict)

    @property
    def score(self) -> float:
        return self.value * self.information_gain - self.cost

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["score"] = round(self.score, 6)
        data["score_breakdown"] = {
            "value_after_need_affect": round(float(self.value), 6),
            "information_gain": round(float(self.information_gain), 6),
            "base_value_times_info": round(
                float(self.value) * float(self.information_gain), 6),
            "cost": round(float(self.cost), 6),
            "affect_total": self.signals.get("affect_total", 0.0),
            "final": round(self.score, 6),
        }
        return data


# A goal is re-openable.  The old policy put every tried goal_id into a
# permanent exclusion list, so after one pass over the candidate set the loop
# could only return WAIT forever.  Retry is now governed by a cooldown plus a
# premise fingerprint: if the underlying state changed (mastery, uncertainty,
# gap question, document progress), the goal reopens immediately; otherwise it
# waits for the cooldown and is retired only after repeated no-progress tries.
DEFAULT_COOLDOWN_S = 900.0
MAX_NO_PROGRESS_ATTEMPTS = 4
SCORE_FLOOR = 0.15

# Tie-break only (equal score): using grounded knowledge in a new context comes
# before acquiring more grounding, which comes before more reading. Without this
# the alphabetical goal_id decided every tie and transfer never ran.
KIND_TIEBREAK = {"transfer": 0, "deepen": 1, "document": 2, "acquire": 3}

# Affect is goal-specific.  The previous boost was one constant added to every
# candidate value, i.e. a monotone shift that cannot change the ranking at all.
AFFECT_GAIN = {
    "concept": {"curiosity": 0.10, "fatigue": -0.06},
    "relations": {"curiosity": 0.08, "fatigue": -0.05},
    "apply": {"curiosity": 0.06, "frustration": 0.04, "fatigue": -0.08},
    "knowledge_gap": {"curiosity": 0.08, "frustration": 0.06},
    "conflict": {"frustration": 0.10, "risk_sensitivity": -0.04},
    "prediction_error": {"frustration": 0.10, "curiosity": 0.04},
    "coherence": {"fatigue": -0.04},
    "active_goal": {"fatigue": -0.02},
    "social": {"social_motivation": 0.12},
    "document": {"curiosity": 0.08, "risk_sensitivity": -0.05},
    "acquire": {"curiosity": 0.10, "risk_sensitivity": -0.10},
    "observe": {"curiosity": 0.10, "risk_sensitivity": -0.08},
    "inference_review": {"frustration": 0.06},
    "deepen": {"curiosity": 0.10, "fatigue": -0.10},
    "transfer": {"curiosity": 0.08, "frustration": 0.04, "fatigue": -0.08},
    "inspect_visual": {"curiosity": 0.10, "risk_sensitivity": -0.08},
    "visual_link": {"curiosity": 0.06, "social_motivation": 0.02},
    "research_visual": {"curiosity": 0.10, "frustration": 0.04},
    "listen_audio": {"curiosity": 0.08, "social_motivation": 0.03},
    "perceive_continuous": {"curiosity": 0.10, "social_motivation": 0.04},
    "relation_hypothesis": {"curiosity": 0.06, "frustration": 0.03},
    "rest": {},
}


def _affect_contributions(kind: str, affect: Any) -> dict[str, float]:
    table = AFFECT_GAIN.get(kind, {})
    out: dict[str, float] = {}
    for name, weight in table.items():
        value = float(getattr(affect, name, 0.0))
        out[name] = round(float(weight) * value, 6)
    return out


def apply_affect(goals: list["LearningGoal"], affect: Any) -> None:
    """Modulate goal values and costs with goal-specific affect contributions.

    A single additive term added to every candidate cannot reorder them, which
    is why the old formula made affect behaviourally inert.  Each kind now has
    its own weights, and fatigue additionally raises the effective cost of goals
    that spend a model call, so fatigue can change *which kind* of work is done.
    """
    fatigue = float(getattr(affect, "fatigue", 0.0))
    for goal in goals:
        goal.signals["base_value"] = goal.value
        goal.signals["base_cost"] = goal.cost
        contrib = _affect_contributions(goal.kind, affect)
        total = max(-0.20, min(0.20, sum(contrib.values())))
        goal.value = max(0.0, min(1.0, goal.value + total))
        if goal.use_llm:
            goal.cost = round(goal.cost * (1.0 + 0.8 * fatigue), 6)
        goal.signals["affect_contrib"] = contrib
        goal.signals["affect_total"] = round(total, 6)


def merge_pending_intents(pending: list[dict], goals: list[Any]) -> list[dict]:
    """Merge new proposal goals into existing Subject intents without wiping them."""
    merged = list(pending or [])
    for goal in goals:
        if any(str(p.get("question")) == goal.text or str(p.get("topic")) == goal.topic
               for p in merged):
            continue
        merged.append({
            "intent_id": "intent_" + uuid.uuid4().hex[:10],
            "topic": goal.topic, "question": goal.text,
            "source": "qwen_proposal", "created_at": time.time(),
            "status": "pending", "reason": "Qwen proposed a general question",
        })
    return merged[-20:]


THEME_HINTS = {
    "visual_world": ("视觉", "观察", "对象", "图像", "看到", "物理", "世界", "现实",
                     "桌", "椅子", "床", "房间"),
    "language": ("语言", "语法", "语义", "文字", "句法"),
    "causal": ("因果", "原因", "导致", "机制", "为什么"),
    "emotion_need": ("情绪", "需求", "动机", "好奇", "挫折", "疲劳"),
    "social": ("社会", "他人", "交流", "互动", "群体"),
    "self": ("自我", "自己", "主体", "意识", "理解自己"),
    "active_learning": ("学习", "研究", "探索", "知识", "认知"),
}


def long_term_links(text: str, directions: list[str]) -> tuple[list[dict], float]:
    """Map an intent to long-term directions with the *basis* recorded."""
    links: list[dict] = []
    low = str(text or "")
    for direction in directions or []:
        theme = "general"
        for name, hints in THEME_HINTS.items():
            if any(hint in str(direction) for hint in hints):
                theme = name
                break
        hints = THEME_HINTS.get(theme, ())
        overlap = [hint for hint in hints if hint in low]
        exact = str(direction) in low
        if not (overlap or exact):
            continue
        confidence = 0.80 if exact else round(min(0.85, 0.45 + 0.1 * len(overlap)), 2)
        links.append({"direction": direction, "theme": theme,
                      "basis": "exact direction phrase" if exact else "shared theme terms",
                      "overlap": overlap[:4], "confidence": confidence})
    return links, (max((l["confidence"] for l in links), default=0.40))


def failure_profile(memory: Any, alias: str) -> dict[str, int]:
    """Classify past failures so 429 does not punish a knowledge goal like irrelevance."""
    profile: dict[str, int] = {}
    try:
        experiences = memory.source_experiences(200)
    except Exception:
        return profile
    for exp in experiences:
        query = str(exp.get("query") or "")
        if alias and alias not in query and query not in alias:
            continue
        status = str(exp.get("status") or "")
        code = exp.get("http_code")
        if code == 429:
            category = "rate_limited"
        elif status == "irrelevant":
            category = "irrelevant"
        elif status == "too_short":
            category = "insufficient"
        elif code in (500, 502, 503):
            category = "source_unavailable"
        elif status == "error":
            category = "network_error"
        else:
            continue
        profile[category] = profile.get(category, 0) + 1
    return profile


def evidence_routes(intent: dict, unified: Any, memory: Any) -> dict:
    """Which evidence routes can actually answer this intent, and which cannot."""
    now = time.time()
    authorized = (float(unified.self_state.get("vision_authorized_until") or 0.0) > now
                  or bool(unified.self_state.get("vision_standing_consent")))
    routes = [{
        "route": "new_visual_observation",
        "available": 0.75 if authorized else 0.30,
        "requires": "camera authorization + a new independent observation",
        "supports": "identity of the specific observed object",
    }, {
        "route": "existing_visual_memory",
        "available": 0.55,
        "requires": "existing observation only",
        "supports": "what was seen before, not identity confirmation",
    }, {
        "route": "external_source",
        "available": 0.55,
        "requires": "public source availability",
        "supports": "general definition, not this instance's identity",
    }]
    alias = str(intent.get("alias") or intent.get("topic") or "")
    try:
        existing = memory.concept(alias) or (memory.concept_search(alias, 1) or [None])[0]
    except Exception:
        existing = None
    routes.append({
        "route": "existing_document",
        "available": 0.65 if existing else 0.25,
        "requires": "an ingested source about the concept",
        "supports": "definition and attributes already stored",
    })
    best = max(routes, key=lambda r: r["available"])
    return {"routes": routes, "availability": best["available"],
            "best_route": best["route"],
            "blocked_conditions": [r for r in routes if r["available"] < 0.5]}


def _read_decision_index(log_path: str | Path | None) -> tuple[set[str], dict[str, dict]]:
    dispatched: set[str] = set()
    outcomes: dict[str, dict] = {}
    if not log_path:
        return dispatched, outcomes
    try:
        with open(log_path, encoding="utf-8", errors="replace") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                decision_id = str(row.get("decision_id") or "")
                if not decision_id:
                    continue
                if row.get("phase") == "dispatch":
                    dispatched.add(decision_id)
                elif row.get("phase") == "outcome":
                    outcomes[decision_id] = row
    except Exception:
        pass
    return dispatched, outcomes


def research_strategy(routes: dict, profile: dict, intent: dict) -> dict:
    """Choose an ordered research method set from real routes and failures."""
    methods: list[dict] = []
    by_route = {r["route"]: r for r in routes.get("routes", [])}
    if by_route.get("existing_document", {}).get("available", 0) >= 0.5:
        methods.append({"method": "retrieve_existing_source",
                        "reason": "an ingested document can answer the definition"})
    if by_route.get("existing_visual_memory", {}).get("available", 0) >= 0.5:
        methods.append({"method": "review_visual_memory",
                        "reason": "prior observation exists; identity still unconfirmed"})
    if by_route.get("external_source", {}).get("available", 0) >= 0.5:
        methods.append({"method": "search_external_source",
                        "reason": "public source can add evidence"})
    if profile.get("rate_limited") or profile.get("network_error"):
        methods.append({"method": "switch_provider_or_wait",
                        "reason": "previous attempts hit rate limits or network errors"})
    if profile.get("irrelevant"):
        methods.append({"method": "rephrase_query",
                        "reason": "previous results were not about the question"})
    if profile.get("insufficient"):
        methods.append({"method": "seek_fuller_source_or_narrow",
                        "reason": "previous source was too short"})
    if by_route.get("new_visual_observation", {}).get("available", 0) < 0.5:
        methods.append({"method": "defer_identity_confirmation",
                        "reason": "needs camera authorization and a new observation"})
    methods.append({"method": "compare_evidence",
                    "reason": "keep source, visual and inference evidence separate"})
    return {"methods": methods, "calibration": "uncalibrated",
            "blocked": [r["route"] for r in routes.get("blocked_conditions", [])]}


# Kinds whose intent is a research question.  They all go through the same
# executor; the method list below preserves each kind's cognitive job.
RESEARCH_KINDS = frozenset({
    "general", "concept", "relations", "relation_hypothesis", "apply",
    "knowledge_gap", "conflict", "prediction_error", "coherence", "social",
    "active_goal", "deepen", "transfer", "document", "acquire",
    "research_visual", "inference_review",
})


def _method(name: str, reason: str, source: str = "") -> dict:
    return {"method": name, "reason": reason, "input_source": source}


def _plan_key(kind: str, topic: str, intent_id: str = "") -> str:
    if intent_id:
        return "plan_" + str(intent_id)[:48] + "_" + kind
    digest = hashlib.sha1((kind + "|" + topic).encode("utf-8")).hexdigest()[:12]
    return "plan_" + kind + "_" + digest


def _merge_methods(existing: list[dict], fresh: list[dict]) -> list[dict]:
    out, seen = [], set()
    for item in list(existing) + list(fresh):
        name = str((item or {}).get("method") or "")
        if not name or name in seen:
            continue
        seen.add(name)
        out.append(item)
    return out


def merge_research_plan(existing: dict | None, fresh_methods: list[dict], *,
                        kind: str, topic: str, question: str,
                        intent_id: str = "", goal_id: str = "") -> dict:
    """Reuse the Subject's plan, keeping failure adaptations and history.

    The old `candidates()` overwrote `research_plan` on every 15 s evaluation,
    which silently erased any failure-driven rewrite.  Merging preserves the
    adaptation and the plan version while allowing the fresh route analysis to
    add methods.
    """
    if (existing and isinstance(existing, dict)
            and existing.get("kind") == kind and existing.get("topic") == topic
            and existing.get("methods")):
        plan = dict(existing)
        adapted = []
        removed = set()
        ignored_adapters = set()
        for event in plan.get("history") or []:
            name = str(event.get("adapt_to") or "")
            if name:
                adapted.append(_method(name, "kept from an earlier failure adaptation"))
            if name == "continue_without_model":
                failed = str(event.get("method") or "")
                if failed:
                    removed.add(failed)
            if (kind in ("document", "acquire")
                    and str(event.get("method") or "") == "extract_claims"):
                # A section without a definitional claim used to be treated as
                # a source failure.  It is not; drop that stale adaptation.
                ignored_adapters.add(name)
        if ignored_adapters:
            adapted = [m for m in adapted
                       if str(m.get("method") or "") not in ignored_adapters]
            plan["methods"] = [m for m in (plan.get("methods") or [])
                               if str(m.get("method") or "") not in ignored_adapters]
        if removed:
            plan["methods"] = [m for m in (plan.get("methods") or [])
                               if str(m.get("method") or "") not in removed]
            fresh_methods = [m for m in fresh_methods
                             if str(m.get("method") or "") not in removed]
        plan["methods"] = _merge_methods(
            adapted + list(plan.get("methods") or []), fresh_methods)
        plan["question"] = question
        plan["goal_id"] = goal_id or plan.get("goal_id") or ""
        plan.setdefault("plan_id", _plan_key(kind, topic, intent_id))
        plan.setdefault("version", 1)
        plan.setdefault("history", [])
        plan.setdefault("applied_failures", [])
        plan["updated_at"] = time.time()
        return plan
    return {"plan_id": _plan_key(kind, topic, intent_id), "version": 1,
            "kind": kind, "topic": topic, "question": question,
            "goal_id": goal_id, "created_at": time.time(),
            "methods": list(fresh_methods), "history": [],
            "applied_failures": [], "status": "planned",
            "calibration": "uncalibrated"}


def relation_premise_signature(concept: dict | None) -> str:
    if not concept:
        return ""
    return (f"{len(concept.get('attributes') or [])}:"
            f"{len(concept.get('relations') or [])}:"
            f"{float(concept.get('uncertainty') or 0.0):.3f}")


def goal_premise_signature(goal: "LearningGoal") -> str:
    return (f"{goal.goal_id}|{goal.topic}|{goal.text[:220]}|"
            f"{json.dumps(goal.signals, ensure_ascii=False, sort_keys=True)[:500]}")


def research_plan_for(goal: "LearningGoal", *, existing: dict | None = None,
                      routes: dict | None = None, profile: dict | None = None,
                      intent: dict | None = None) -> dict:
    """Build the method list appropriate to the goal's actual intention."""
    kind, topic, question = goal.kind, goal.topic, goal.text
    fresh: list[dict] = []
    if kind == "general":
        if routes:
            strategy = research_strategy(routes, profile or {}, intent or {})
            fresh = list(strategy.get("methods") or [])
        else:
            fresh = [_method("retrieve_existing_source",
                             "existing sources may answer the definition"),
                     _method("compare_evidence", "separate source from inference")]
    elif kind == "relations":
        fresh = [_method("consult_stored_knowledge",
                         "find a real partner from stored attributes"),
                 _method("relate_concepts",
                         "use the dedicated relation-hypothesis capability"),
                 _method("compare_evidence", "hypothesis stays unconfirmed")]
    elif kind == "relation_hypothesis":
        fresh = [_method("relate_concepts", "pair is already specified"),
                 _method("compare_evidence", "hypothesis stays unconfirmed")]
    elif kind == "knowledge_gap" and goal.signals.get("grounded"):
        routes = sorted(goal.signals["routes"], key=lambda r: r["coverage"] - r["cost"], reverse=True)
        if goal.signals.get("resource_deficit", 0) > 0.5:
            routes = routes[:1] + [r for r in routes[1:] if r["method"] in ("review_source_revision","await_natural_evidence")]
        fresh = [_method(r["method"], "coverage=%s cost=%s" % (r["coverage"], r["cost"]), "stored observations")
                 for r in routes]
        plan = merge_research_plan(None, fresh, kind=kind, topic=topic, question=question,
                                   intent_id=goal.signals["gap_id"], goal_id=goal.goal_id)
        plan["version"] = int((existing or {}).get("version", 0)) + 1
        plan["expected_information_gain"] = goal.information_gain
        plan["evidence_signature"] = goal.signals.get("evidence_signature", "")
        return plan
    elif kind == "knowledge_gap" and goal.signals.get("passage_ids"):
        fresh = [_method("retrieve_existing_source", "local document passages found", "document"),
                 _method("consult_stored_knowledge", "compare prior concepts and inferences", "memory"),
                 _method("compare_evidence", "separate document report from instance verification")]
        existing = None
    elif kind in ("concept", "knowledge_gap", "social"):
        fresh = [_method("consult_stored_knowledge", "read what is already stored")]
        if kind == "knowledge_gap" and routes:
            for route in routes:
                method = str(route.get("method") or "")
                if method in ("compare_attributes", "compare_relative_positions",
                              "review_source_revision", "await_natural_evidence",
                              "acquire_new_visual_observation"):
                    field = route.get("field") or ""
                    field_text = (field if isinstance(field, str)
                                  else ", ".join(map(str, field)))
                    fresh.append({
                        "method": method,
                        "reason": "gap-specific evidence route",
                        "input_source": field_text})
        if goal.use_llm:
            fresh.append(_method("reason_with_model",
                                 "model may propose an explanation, not a fact"))
        fresh.append(_method("compare_evidence", "keep model output separate"))
    elif kind in ("conflict", "prediction_error"):
        fresh = [_method("consult_stored_knowledge", "read the conflicting records"),
                 _method("compare_conflicting_records", "name the disagreement"),
                 _method("reason_with_model", "analyse possible causes"),
                 _method("compare_evidence", "do not pick a side without evidence")]
    elif kind == "coherence":
        fresh = [_method("consult_stored_knowledge", "read stored claims"),
                 _method("compare_conflicting_records", "find contradictions"),
                 _method("compare_evidence", "list what needs confirmation")]
    elif kind == "active_goal":
        fresh = [_method("consult_stored_knowledge", "read current goal state")]
    elif kind == "deepen":
        fresh = [_method("deepen_with_model",
                         "quote-checked interpretation over source passages"),
                 _method("compare_evidence", "interpretation is not a document fact")]
    elif kind == "transfer":
        fresh = [_method("consult_stored_knowledge", "load the source concept"),
                 _method("transfer_with_model", "map it into the new context"),
                 _method("compare_evidence", "separate support from conflict")]
    elif kind == "apply":
        fresh = [_method("consult_stored_knowledge", "load concept context"),
                 _method("apply_with_model", "apply theory, not verify fact"),
                 _method("compare_evidence", "state uncertainty and scope")]
    elif kind == "document":
        fresh = [_method("study_document", "read one unstudied section"),
                 _method("extract_claims", "turn source text into an inference"),
                 _method("compare_evidence", "source claim is not confirmation")]
    elif kind == "acquire":
        fresh = [_method("acquire_source", "obtain a traceable local source"),
                 _method("extract_claims", "extract a claim and its quote"),
                 _method("compare_evidence", "source remains document-reported")]
    elif kind == "research_visual":
        fresh = [_method("research_visual_context",
                         "reuse the existing visual research capability"),
                 _method("compare_evidence", "identity remains blocked without a new observation")]
    elif kind == "inference_review":
        fresh = [_method("consult_stored_knowledge", "re-read the inference"),
                 _method("review_inference", "test whether it still applies"),
                 _method("compare_evidence", "record what changed")]
    else:
        fresh = [_method("reason_with_model", "generic research fallback")]
    return merge_research_plan(existing, fresh, kind=kind, topic=topic,
                               question=question,
                               intent_id=str((intent or {}).get("intent_id") or ""),
                               goal_id=goal.goal_id)


def relation_hypotheses(concepts: list[dict], limit: int = 2) -> list[dict]:
    """Find concept pairs with shared attributes but no stored relation.

    These are *hypotheses* from existing attributes, not confirmed relations.
    """
    def bigrams(text: str) -> set[str]:
        clean = re.sub(r"\s+", "", str(text))
        return {clean[i:i + 2] for i in range(max(0, len(clean) - 1))}

    candidates = []
    pool = [c for c in concepts if c.get("attributes")][:40]
    for index, first in enumerate(pool):
        for second in pool[index + 1:]:
            first_name = str(first.get("name") or "")
            second_name = str(second.get("name") or "")
            # Same/alias-like names are not evidence of a relation between two concepts.
            if (not first_name or not second_name
                    or first_name == second_name
                    or first_name in second_name or second_name in first_name):
                continue
            names = {first_name, second_name}
            related = False
            for relation in (first.get("relations") or []):
                other = {str(relation.get("from_concept")),
                         str(relation.get("to_concept"))}
                if names <= other:
                    related = True
                    break
            if related:
                continue
            a = bigrams(" ".join(first.get("attributes") or [])[:800])
            b = bigrams(" ".join(second.get("attributes") or [])[:800])
            if not a or not b:
                continue
            shared = a & b
            if len(shared) < 4:
                continue
            similarity = len(shared) / max(1, min(len(a), len(b)))
            if similarity < 0.18:
                continue
            candidates.append({
                "first": first, "second": second,
                "similarity": round(similarity, 4),
                "shared": sorted(shared)[:6],
            })
    candidates.sort(key=lambda item: -item["similarity"])
    return candidates[:max(0, int(limit))]


def ensure_intent_fields(pending: list[dict] | None,
                         log_path: str | Path | None = None) -> list[dict]:
    """Recover intent state from the actual dispatch/outcome log.

    The old rule reset every interrupted intent to `pending`, which could replay
    a dispatch whose outcome was merely not saved. Now:
    - outcome found       -> completed / failed with the recorded result;
    - dispatch, no outcome-> outcome_unknown (never auto-replayed);
    - no dispatch record  -> pending (safe to evaluate again).
    """
    dispatched, outcomes = _read_decision_index(log_path)
    out = []
    for item in (pending or []):
        item = dict(item)
        item.setdefault("intent_id", "intent_" + uuid.uuid4().hex[:10])
        item.setdefault("status", "pending")
        item.setdefault("created_at", time.time())
        status = str(item.get("status"))
        if status in ("selected", "dispatched", "executing"):
            decision_id = str(item.get("dispatch_id") or item.get("decision_id") or "")
            outcome = outcomes.get(decision_id) if decision_id else None
            if outcome:
                ok = bool(outcome.get("status"))
                item["status"] = "completed" if ok else "failed"
                item["completed_at"] = time.time()
                item["result_status"] = str(outcome.get("status") or "")
                item["outcome_summary"] = str(
                    (outcome.get("action") or {}).get("reply")
                    or outcome.get("status") or "")[:300]
            elif decision_id and decision_id in dispatched:
                item["status"] = "outcome_unknown"
                item["recovery_reason"] = (
                    "dispatch record exists but no outcome; do not replay blindly")
            else:
                item["status"] = "pending"
                item["recovery_reason"] = "no dispatch record; safe to evaluate again"
            item["recovered_at"] = time.time()
        out.append(item)
    return out[-20:]


class GoalGenerator:
    """State-driven learning goals; no fixed order and no Qwen decision."""

    def __init__(self, memory: Any, unified: Any, core: Any = None,
                 session: Any = None):
        self.memory = memory
        self.unified = unified
        self.core = core
        self.session = session

    def candidates(self) -> list[LearningGoal]:
        goals: list[LearningGoal] = []
        if self.unified is None:
            return goals
        core = self.core
        gaps = self.memory.knowledge_gaps()
        world = getattr(self.unified, "world_state", {})
        deficits = self.unified.need_state.deficits()
        for pending in self.unified.self_state.get("pending_learning_questions", []):
            status = str(pending.get("status") or "pending")
            if status in ("completed", "abandoned", "outcome_unknown"):
                continue
            if status == "deferred":
                evaluation = pending.get("evaluation") or {}
                completed_now = len(self.unified.self_state.get("completed_questions") or [])
                if (completed_now != int(evaluation.get("completed_count") or -1)
                        or time.time() - float(evaluation.get("at") or 0.0) > 3600):
                    pending["status"] = "pending"
                    pending["reactivated_at"] = time.time()
                    pending["reactivation_reason"] = (
                        "new experience or review period; re-evaluate once")
                else:
                    continue
                evaluation = pending.get("evaluation") or {}
            topic, question = pending.get("topic"), pending.get("question")
            if not (topic and question):
                continue
            now = time.time()
            evaluation = pending.get("evaluation") or {}
            last_considered = float(pending.get("last_considered_at") or 0.0)
            alias = str(pending.get("alias") or topic)
            # Re-evaluate only on a real trigger, or after a limited review period;
            # age itself never raises value.
            gap = None
            try:
                gap = self.memory.gap_for(alias, include_resolved=True)
            except Exception:
                gap = None
            gap_status = str((gap or {}).get("status") or "")
            epistemic = float(deficits.get("epistemic", 0.0))
            completed_count = len(self.unified.self_state.get("completed_questions") or [])
            trigger = (not last_considered
                       or (gap_status and gap_status != str(evaluation.get("gap_status") or ""))
                       or abs(epistemic - float(evaluation.get("epistemic") or epistemic)) > 0.05
                       or completed_count != int(evaluation.get("completed_count") or -1)
                       or (now - last_considered) > 1800)
            if (last_considered and not trigger
                    and (now - last_considered) > 5):
                continue
            uncertainty = float(pending.get("uncertainty") or 0.55)
            routes = evidence_routes(pending, self.unified, self.memory)
            availability = float(routes["availability"])
            directions = list(self.unified.self_state.get("long_term_directions") or [])
            links, long_term = long_term_links(str(question) + " " + str(topic), directions)
            try:
                failures = len(self.memory.research_failures(alias))
            except Exception:
                failures = 0
            profile = failure_profile(self.memory, alias)
            failure_penalty = min(0.20,
                                  0.01 * profile.get("rate_limited", 0)
                                  + 0.03 * profile.get("irrelevant", 0)
                                  + 0.02 * profile.get("insufficient", 0)
                                  + 0.02 * profile.get("source_unavailable", 0)
                                  + 0.01 * profile.get("network_error", 0))
            relevance = 0.5 + 0.5 * epistemic
            strategy = research_strategy(routes, profile, pending)
            strategy = merge_research_plan(
                pending.get("research_plan"), strategy["methods"],
                kind="general", topic=str(topic), question=str(question),
                intent_id=str(pending.get("intent_id") or ""),
                goal_id="general:" + str(topic))
            strategy["blocked"] = [r["route"] for r in
                                   routes.get("blocked_conditions", [])]
            strategy["calibration"] = "uncalibrated"
            pending["research_plan"] = strategy
            # Keep the intent-to-plan link explicit even before dispatch, so a
            # reader does not have to dig into research_plan to find the id.
            pending["plan_id"] = strategy.get("plan_id")
            pending["plan_version"] = strategy.get("version")
            value = (0.45 * relevance + 0.25 * uncertainty
                     + 0.20 * availability + 0.10 * long_term - failure_penalty)
            value = max(0.0, min(1.0, value))
            information = 0.55 + 0.25 * uncertainty
            cost = 0.22
            components = {
                "relevance": round(relevance, 4),
                "uncertainty": round(uncertainty, 4),
                "evidence_availability": round(availability, 4),
                "availability_route": routes["best_route"],
                "long_term_relevance": round(long_term, 4),
                "failure_penalty": round(failure_penalty, 4),
                "epistemic": round(epistemic, 4),
                "failures": failures,
                "failure_profile": profile,
                "research_methods": [m["method"] for m in strategy["methods"]],
            }
            pending["evidence_routes"] = routes
            pending["long_term_links"] = links
            pending["failure_profile"] = profile
            pending["evaluation"] = {
                "at": now, "value": round(value, 4),
                "information_gain": round(information, 4), "cost": cost,
                "components": components, "gap_status": gap_status,
                "epistemic": round(epistemic, 4),
                "completed_count": completed_count,
                "calibration": {
                    "status": "uncalibrated",
                    "reason": ("general weights are hand-set; no per-kind outcome "
                               "calibration data in the historical log"),
                },
            }
            pending["last_considered_at"] = now
            pending["status"] = "considered"
            goals.append(LearningGoal(
                "general:" + topic, "general", topic, question,
                value, information, cost, True,
                "pending intent evaluated from its own context",
                {"intent_id": pending.get("intent_id"),
                 "source": pending.get("source"),
                 "components": components,
                 "evidence_routes": routes,
                 "long_term_links": links,
                 "research_plan": strategy,
                 "gap_status": gap_status,
                 "calibration": "uncalibrated"}))
        concepts = [c for c in self.memory.concepts()
                    if c.get("status") not in ("disputed", "corrected")]
        last_learning = (self.unified.self_state.get("last_learning") or {})
        if concepts:
            concept = min(concepts, key=lambda c: float(c.get("mastery", 0.0)))
            if (last_learning.get("topic") == concept["name"]
                    and last_learning.get("status") in ("unresolved", "unresolved_no_qwen")):
                concept = None
            if concept is not None:
                topic = str(concept["name"])
                goals.append(LearningGoal(
                    "concept:" + topic, "concept", topic,
                    f"已有概念“{topic}”（mastery={float(concept.get('mastery', 0)):.2f}, "
                    f"uncertainty={float(concept.get('uncertainty', 0)):.2f}）。"
                    "请解释它的属性、与其他概念的关系，并指出尚未理解的部分；"
                    "不要声称这是已验证的个人记忆。",
                    0.8, 0.8, 0.25, True,
                    "low-mastery concept", {"concept_id": concept["concept_id"]}))
        for concept in concepts:
            reliable_relations = [r for r in (concept.get("relations") or [])
                                  if r.get("status") not in
                                  ("pending_review", "invalid_relation", "quarantined")]
            if concept.get("attributes") and not reliable_relations:
                goal_id = "relations:" + str(concept["concept_id"])
                lifecycle = (self.unified.self_state.get(
                    "research_plan_lifecycle") or {}).get(goal_id) or {}
                signature = relation_premise_signature(concept)
                if (lifecycle.get("status") == "deferred_no_new_evidence"
                        and float(lifecycle.get("next_retry_after") or 0) > time.time()
                        and str(lifecycle.get("premise") or "") == signature):
                    # The same plan already ran and produced only an unaccepted
                    # hypothesis.  Do not pay for the same proposal again until
                    # the concept changes or the retry window passes.
                    continue
                topic = str(concept["name"])
                goals.append(LearningGoal(
                    goal_id, "relations", topic,
                    f"概念“{topic}”已有属性但没有任何关系记录。"
                    "请只根据已有属性和一般知识，指出它与其他概念可能存在的"
                    "包含/相似/功能/条件/因果/时间/语义关系；"
                    "每个关系都标明是推断、条件和不确定性，不要编造证据。",
                    0.9, 0.8, 0.25, True,
                    "concept has attributes but no relations",
                    {"concept_id": concept["concept_id"]}))
            if concept.get("attributes"):
                topic = str(concept["name"])
                goals.append(LearningGoal(
                    "apply:" + str(concept["concept_id"]), "apply", topic,
                    f"使用已有概念“{topic}”及其属性和关系，分析一个新的问题；"
                    "必须说明这是理论迁移而非事实验证，说明适用范围、"
                    "证据强度和不确定性，不得把 model_prior 当作现实观察。",
                    0.78, 0.7, 0.18, True,
                    "existing concept has structure and can be applied",
                    {"concept_id": concept["concept_id"],
                     "application_type": "theory_transfer"}))
        if core and not core.capability("cross_modal_source_assessor") \
                and self.unified.self_state.get("experience_problems"):
            exp_need = core.experience_need()
            if exp_need:
                goals.append(LearningGoal(
                    "develop:" + str(exp_need["need_id"]),
                    "develop_capability",
                    str(exp_need["capability"]),
                    "真实视觉/听觉经历只能形成时间邻近关系。请决定是否研究并创造"
                    "一种新的跨模态来源评估能力；不能把同时间出现当作因果或身份。",
                    max(0.82, float(exp_need.get("development_value") or 0.93)),
                    0.80, 0.35, False,
                    "real experience capability gap; no assessor exists",
                    {"need": exp_need, "experience_driven": True}))
        if core and core.capability("cross_modal_source_assessor") \
                and self.unified.self_state.get("experience_problems"):
            open_need = core.open_design_need()
            if open_need and not core.capability(
                    str(open_need.get("capability") or "")):
                goals.append(LearningGoal(
                    "develop:" + str(open_need["need_id"]),
                    "develop_capability", "open_design",
                    "真实经历在已有跨模态评估后仍然未解决。请自行发明一种新的"
                    "认知能力，并自己定义它的名称、机制和接口；不能只重命名已有能力。",
                    max(0.82, float(open_need.get("development_value") or 0.93)),
                    0.80, 0.40, False,
                    "open-ended need with no predefined capability name",
                    {"need": open_need, "open_design": True}))
        need = self.unified.self_state.get("capability_need") or {}
        core = self.core
        already = bool(core and core.capability(
            str(need.get("capability") or "")))
        if need and not already and need.get("status") in ("identified", "proposed", "improvement"):
            goals.append(LearningGoal(
                "develop:" + str(need.get("need_id") or "capability"),
                "develop_capability", str(need.get("capability") or ""),
                f"现有能力无法充分处理：{need.get('reason')}。"
                "请决定是否研究、编写、验证并激活一个小型能力插件；"
                "只有测试通过后才可激活，不能把未验证代码接入主体。",
                max(0.82, float(need.get("development_value") or 0.82)),
                0.80, 0.35, False,
                "real unresolved capability need from identity comparisons",
                {"need": need}))
        for problem in (self.unified.self_state.get(
                "experience_problems") or [])[:12]:
            if problem.get("status") not in ("open", "unresolved_insufficient_evidence"):
                continue
            goals.append(LearningGoal(
                "experience:" + str(problem.get("problem_id")),
                "experience_problem", "experience",
                str(problem.get("question") or "经历中的未知"),
                0.68, 0.70, 0.10, False,
                "open problem derived from a real multimodal experience",
                {"problem": problem}))
        for pair, hypothesis in reversed(world.get("identity_hypotheses", {}).items()):
            refs = hypothesis["memory_refs"]
            versions = []
            for ref in refs:
                row = self.memory._db.execute("SELECT status,revision FROM memories WHERE memory_id=?", (ref,)).fetchone()
                versions.append(dict(row) if row else None)
            history = hypothesis.get("history") or []
            if history and history[-1]["source_versions"] == versions:
                continue
            score = float(hypothesis.get("score") or 0.5)
            identity_uncertainty = max(0.2, 1.0 - abs(score - 0.5) * 2.0)
            goals.append(LearningGoal("world_review:" + pair, "world_review", hypothesis["label"],
                f"核对两次{hypothesis['label']}观察的来源和相对位置，保留身份未知。",
                max(float(deficits.get("epistemic", 0)), identity_uncertainty),
                0.90, 0.05, False,
                "unreviewed world hypothesis or revised source",
                {"pair": pair, "memory_refs": refs,
                 "identity_uncertainty": identity_uncertainty}))
            break
        formed = (self.session.form_questions(limit=4)
                  if self.session is not None and hasattr(self.session, "form_questions")
                  else [])
        for question in formed:
            if question.get("status") in ("merged", "resolved", "abandoned"):
                continue
            goals.append(LearningGoal(
                "question:" + str(question.get("question_id")),
                "question", "autonomous_question",
                str(question.get("original_question")),
                float(question.get("priority") or 0.8), 0.85, 0.10, False,
                "open or tentative question from real experience",
                {"question": question}))
        for gap in self.memory.researchable_gaps():
            topic = str(gap.get("concept") or "knowledge gap")[:80]
            grounded = str(gap.get("source") or "").startswith("vision:")
            spec = self.memory.observation_gap(gap) if grounded else None
            if spec:
                spec = {**spec, "expected_information_gain": 0.75 * max(
                    (a.get("coverage", 0.0) for a in
                     (spec.get("possible_research_actions") or [])
                     if a.get("method") != "await_natural_evidence"),
                    default=0.0)}
                self.memory.persist_gap_structure(gap["gap_id"], spec)
            if not grounded and int(gap.get("attempts") or 0) >= 2:
                continue
            signals = {"gap_id": gap["gap_id"]}
            gain, cost, use_llm = 0.75, 0.25, True
            reason = "unresolved knowledge gap"
            if not grounded:
                passages = self.memory.document_passages_for(topic, limit=2)
                signals["passage_ids"] = [doc["memory_id"] for doc in passages]
                if passages:
                    use_llm = False
                    reason = "review available local passages before model reasoning"
            if grounded:
                routes = spec["possible_research_actions"] if spec else []
                available = [a for a in routes if a["method"] != "await_natural_evidence"]
                coverage = max((a["coverage"] for a in available), default=0.0)
                gain = 0.75 * coverage
                # Retain the existing gap cost prior. Only a real model call incurs the fatigue surcharge.
                cost = 0.25
                use_llm = False
                reason = "local observation comparison; information estimate discounted by source coverage"
                signals.update(grounded=True, routes=routes, resource_deficit=deficits.get("resource", 0), evidence_signature=(spec or {}).get("evidence_signature"),
                               target_entity=(spec or {}).get("target_entity"), expected_information_gain=gain,
                               waiting=not available or (spec and spec["last_signature"] == spec["evidence_signature"]))
            goals.append(LearningGoal("gap:" + gap["gap_id"], "knowledge_gap", topic,
                                      str(gap["question"]), 0.85, gain, cost, use_llm, reason, signals))
        # No concrete concept/gap: do not invent a topic from a greeting or a
        # social acknowledgement. The AutonomousLoop will ask Qwen for
        # candidate questions, then the Subject scores/selects them.
        conflicts = self.memory.conflicts()
        if conflicts:
            c = conflicts[0]
            topic = str(c.get("subject_key") or c.get("text", ""))[:80]
            goals.append(LearningGoal(
                "conflict:" + topic, "conflict", topic,
                f"关于“{topic}”的记录存在冲突。请分析冲突，指出缺少什么证据，不要直接选边。",
                1.0, 0.85, 0.25, True,
                "disputed memory exists", {"conflicts": len(conflicts)}))
        for item in reversed(self.unified.appraisal_history[-5:]):
            appraisal = item.get("appraisal") or {}
            if abs(float(appraisal.get("surprise", 0.0))) >= 0.4 or not (item.get("outcome") or {}).get("success", True):
                topic = str(item.get("observation") or "最近预测误差")[:80]
                goals.append(LearningGoal(
                    "prediction:" + topic, "prediction_error", topic,
                    f"回顾这次经历：“{topic}”。预期和实际结果不一致，请分析可能原因和需要补充的观察。",
                    0.9, 0.75, 0.30, True,
                    "prediction error in appraisal history",
                    {"surprise": appraisal.get("surprise")}))
                break
        if deficits.get("epistemic", 0.0) >= 0.30 and not concepts and not gaps:
            # No concrete memory/concept: do not invent a generic topic.
            pass
        if deficits.get("coherence", 0.0) >= 0.30:
            goals.append(LearningGoal(
                "coherence:internal", "coherence", "internal",
                "检查已有知识之间是否存在矛盾；列出需要进一步确认的命题。",
                0.75, 0.55, 0.15, False,
                "coherence deficit", {"deficit": deficits.get("coherence")}))
        for goal in self.unified.active_goals[:3]:
            goals.append(LearningGoal(
                "active:" + str(goal), "active_goal", str(goal),
                f"检查未完成目标“{goal}”，判断下一步是继续、等待还是需要新信息。",
                0.8, 0.5, 0.15, False,
                "active goal", {}))
        experiences = self.memory.experiences()
        if experiences:
            last = experiences[-1]
            if last.get("original_question") and not last.get("knowledge_after"):
                topic = str(last["original_question"])[:80]
                goals.append(LearningGoal(
                    "social:" + topic, "social", topic,
                    f"回顾尚未解决的社会问题：“{topic}”。不要虚构人类反馈；只整理已有信息。",
                    0.70, 0.60, 0.20, True,
                    "unresolved social experience", {}))
        social_models = self.unified.self_state.get("social_models") or {}
        for person, model in social_models.items():
            if not isinstance(model,dict) or not model.get("person_id") or not model.get("unknown"):
                continue
            goals.append(LearningGoal("social:"+str(model["person_id"]), "social",person,
                        str(model["unknown"])[:250],deficits.get("social",0),.55,.15,True,
                        "unresolved social model",{"person_id":model["person_id"],"basis":model.get("basis")}))
        audio_cap = self.unified.self_state.get("audio_capability") or {}
        if audio_cap.get("available") and audio_cap.get("standing_consent"):
            audio_value = max(
                0.45, min(0.80, 0.45 + 0.35 * float(
                    deficits.get("social", 0.0))))
            goals.append(LearningGoal(
                "listen:environment", "listen_audio", "environment",
                "当前有麦克风 standing consent。请决定是否听取一个短段，"
                "记录真实声学特征；若有本地语音模型才形成转录，"
                "没有模型时保留 acoustic_only，不编造语言或声音事件。",
                audio_value, 0.55, 0.15, False,
                "standing microphone consent; one short segment at a time",
                {"max_seconds": 3, "reason": "subject-selected listening",
                 "asr": audio_cap.get("asr")}))
        perm = self.unified.self_state.get("multisensory_permission") or {}
        if (perm.get("microphone_active") or perm.get("camera_active")) \
                and float(self.unified.affect_state.fatigue) >= 0.65:
            goals.append(LearningGoal(
                "perceive:stop", "stop_perception", "environment",
                "连续感知已运行且疲劳较高。请决定是否停止传感器，保留已获得的证据。",
                0.75, 0.20, 0.02, False,
                "sensor fatigue/stop condition",
                {"fatigue": round(float(self.unified.affect_state.fatigue), 4)}))
        keyframe = self.unified.self_state.get("pending_visual_keyframe") or {}
        if keyframe and perm.get("camera_active"):
            motion = float(keyframe.get("motion") or 0.0)
            goals.append(LearningGoal(
                "analyze:keyframe", "analyze_keyframe", "visual_stream",
                "连续视觉流发现画面变化。请决定是否把这一候选关键帧交给 "
                "Qwen3-VL 理解；结果只是模型推断，不是独立事实。",
                min(0.85, 0.55 + 0.03 * min(10.0, motion)),
                0.80, 0.20, False,
                "motion-triggered keyframe candidate",
                {"candidate": keyframe,
                 "value_basis": "frame motion and current camera stream"}))
        if ((perm.get("microphone_permission") or perm.get("camera_permission"))
                and not (perm.get("microphone_active") or perm.get("camera_active"))):
            sensory_value = max(
                0.50, min(0.85, 0.50 + 0.30 * float(
                    deficits.get("social", 0.0))
                    + 0.20 * float(deficits.get("epistemic", 0.0))))
            goals.append(LearningGoal(
                "perceive:continuous", "perceive_continuous", "environment",
                "长期授权已有效。请决定是否开启连续视觉/听觉流，"
                "以便发现环境变化、语言和事件；不需要每次重新授权。",
                sensory_value, 0.75, 0.20, False,
                "long-term permission active and sensors idle",
                {"camera": bool(perm.get("camera_permission")),
                 "microphone": bool(perm.get("microphone_permission")),
                 "value_basis": "social/epistemic deficit"}))
        # User-provided long-term directions are external goals, not intrinsic
        # desires. The Subject may select, postpone or reject them.
        for direction in self.unified.self_state.get("long_term_directions") or []:
            goals.append(LearningGoal(
                "direction:" + str(direction), "general", str(direction),
                f"这是用户提供的发展方向“{direction}”。当前还没有具体问题。"
                "请把它具体化为一个一般知识问题，并说明定义、核心属性和关系；"
                "不要声称这是主体自己产生的欲望，也不要冒充具体观察。",
                0.72, 0.60, 0.15, True,
                "user_reported long-term direction", {"source": "user_reported"}))
        # Cross-concept transfer opportunity: only from concepts with structure.
        structured = [c for c in concepts if c.get("attributes")]
        if len(structured) >= 2:
            a, b = structured[0]["name"], structured[1]["name"]
            goals.append(LearningGoal(
                f"transfer:{structured[0]['concept_id']}+{structured[1]['concept_id']}",
                "apply", f"{a}|{b}",
                f"把已有概念“{a}”和“{b}”放在同一个新问题中分析："
                "说明两者各自提供什么、共同条件、不同条件、迁移依据和不确定性；"
                "不要因为同时出现就断言因果关系，也不要冒充事实验证。",
                0.8, 0.72, 0.20, True,
                "two structured concepts offer a cross-concept transfer opportunity",
                {"application_type": "theory_transfer",
                 "source_concepts": [a, b]}))
        # An explicit, time-limited camera authorization may create an observe
        # candidate. The Subject still decides whether to select it.
        if ((float(self.unified.self_state.get("vision_authorized_until") or 0) > time.time()
                or bool(self.unified.self_state.get("vision_standing_consent")))
                and not bool((self.unified.self_state.get(
                    "multisensory_permission") or {}).get("camera_active"))):
            raw = world.get("raw_camera") or {}
            residual = abs(float(raw.get("last_error", 0.0))) / 255.0
            goals.append(LearningGoal(
                "observe:visual", "observe", "visual",
                "当前有用户授权的摄像头会话。请决定是否进行一次原始视觉观察；"
                "若当前没有明确认知需要，可以拒绝或等待。",
                min(1.0, 0.70 + residual), 0.65, 0.20, False,
                "time-limited user-authorized camera session",
                {"authorization": "explicit"}))
            # Semantic inspection uses the local VL model, which is expensive and
            # temporarily replaces the text engine. The Subject decides whether
            # this observation is worth it.
            last_semantic = self.unified.self_state.get("last_vision_understanding") or {}
            # A manual endpoint call is not the Subject's own observation, so it
            # does not satisfy the "I already looked" condition.
            # A subject-sourced semantic observation suppresses another generic
            # camera observation for 24h.  A long-term camera permission lifts
            # that generic cooldown; the Subject can still choose a new frame.
            long_term_camera = bool((self.unified.self_state.get(
                "multisensory_permission") or {}).get("camera_permission"))
            own_recent = (last_semantic.get("source") == "subject"
                          and time.time() - float(last_semantic.get("time") or 0) < 24 * 3600
                          and not long_term_camera)
            fresh = not own_recent
            value, info_gain, cost = ((1.00, 1.00, 0.25) if fresh
                                      else (0.60, 0.60, 0.35))
            pending_forecasts = world.get("entity_predictions", {})
            focus = next(((label, f) for label, f in sorted(pending_forecasts.items(),
                          key=lambda entry: entry[1]["issued_at"]) if f["status"] == "pending" and label not in ("人","人物","person","human")), None)
            focus_signals = {}
            if focus:
                label, forecast = focus
                focus_signals = {"target_concept": label, "expected_relations": forecast["expected"],
                                 "world_basis": forecast["basis"], "prediction_rationale": "pending spatial expectation from observed history"}
            goals.append(LearningGoal(
                "inspect:visual", "inspect_visual", "visual",
                "当前有摄像头授权。请决定是否让本地视觉模型理解这一帧："
                "识别对象、可见属性、空间关系与变化；单帧结果不是持续观察。",
                value, info_gain, cost, False,
                ("new real-world observation modality" if fresh
                 else "recent semantic observation exists"),
                {**focus_signals, "last_semantic_time": last_semantic.get("time"),
                 "fresh": fresh}))
            # A target-specific hypothesis: a concept that has text attributes
            # but no visual link.  The Subject may choose this observation, or
            # any other goal.  The expectation is frozen before capture.
        # A target-specific observation intention exists independently of camera
        # authorization.  Authorization only changes whether it can be executed;
        # it does not create, delete, or auto-run the intention.
        from .session import structure_visual_attribute

        def _visual_attributes(concept: dict) -> list[str]:
            out = []
            for attr in (concept.get("attributes") or []):
                text = str(attr).strip()
                if not text:
                    continue
                structured = structure_visual_attribute(text)
                # Only appearance attributes are used as observation targets.
                # Position words are too easily triggered by ordinary prose
                # (e.g. "in the middle of a sentence").
                if structured["type"] in ("color", "material", "shape"):
                    out.append(str(structured["value"])[:80])
                if len(out) >= 2:
                    break
            return out

        candidates = []
        candidate_attributes = {}
        # Existing intentions whose attributes are not visually observable are
        # deferred, not deleted.  This keeps the history but prevents an
        # abstract question from being mistaken for a camera target.
        try:
            for old_intent in self.memory.visual_intents(limit=20):
                if str(old_intent.get("status")) not in (
                        "blocked", "pending_review", "candidate"):
                    continue
                attrs = list(old_intent.get("expected_attributes") or [])
                if not attrs or not any(
                        structure_visual_attribute(str(a))["type"] in (
                            "color", "material", "shape")
                        for a in attrs):
                    self.memory.update_visual_intent(
                        str(old_intent["intent_id"]), status="deferred",
                        blocked_reason="no_observable_attribute",
                        subject_decision="deferred_as_not_visually_observable")
        except Exception:
            pass
        for concept in concepts:
            name = str(concept.get("name") or "")
            if (not concept.get("attributes")
                    or str(concept.get("status")) in ("disputed", "corrected")
                    or not (2 <= len(name) <= 80)
                    or "桌" in name):
                continue
            visual_attrs = _visual_attributes(concept)
            if not visual_attrs:
                continue
            candidates.append(concept)
            candidate_attributes[str(concept.get("concept_id"))] = visual_attrs
        if candidates:
            target = min(
                candidates,
                key=lambda c: (float(c.get("grounding_coverage") or 0.0),
                               -float(c.get("uncertainty") or 0.0),
                               float(c.get("created_at") or 0.0)))
            target_name = str(target.get("name") or "")
            expected = candidate_attributes.get(str(target.get("concept_id")), [])
            if expected:
                authorized = (float(self.unified.self_state.get(
                    "vision_authorized_until") or 0.0) > time.time()
                    or bool(self.unified.self_state.get("vision_standing_consent")))
                priority = max(
                    0.45, min(1.0, 0.72
                              + 0.10 * float(self.unified.affect_state.curiosity)
                              - 0.10 * float(self.unified.affect_state.fatigue)
                              + 0.10 * (1.0 - float(
                                  target.get("grounding_coverage") or 0.0))))
                intent_id = self.memory.upsert_visual_intent(
                    target_concept=target_name,
                    reason=("concept has document-reported attributes but no "
                            "visual evidence"),
                    expected_attributes=expected,
                    expected_relations=[],
                    priority=priority,
                    uncertainty=float(target.get("uncertainty") or 0.6),
                    status=("pending_review" if authorized else "blocked"),
                    blocked_reason=("" if authorized else "camera_not_authorized"),
                    next_evaluation_condition=(
                        "camera authorization granted or concept attributes changed"
                        if not authorized else
                        "Subject decides whether the observation is still worth it"))
                self.unified.self_state["visual_observation_candidate"] = {
                    "intent_id": intent_id,
                    "target_concept": target_name,
                    "concept_id": target["concept_id"],
                    "expected_attributes": expected,
                    "status": ("pending_review" if authorized else "blocked"),
                    "blocked_reason": ("" if authorized
                                       else "camera_not_authorized"),
                    "time": time.time()}
                if authorized:
                    # The intention is persisted before the goal exists; the
                    # Subject still has to select it.
                    goals.append(LearningGoal(
                        "visual_hypothesis:" + str(target["concept_id"]),
                        "inspect_visual", target_name,
                        f"概念“{target_name}”目前只有文字属性，没有视觉依据。"
                        "请决定是否观察一次，检验这些属性是否在可见环境中成立；"
                        "单帧观察不是身份确认，也不等于掌握。",
                        priority, 0.80, 0.30, False,
                        "concept has text attributes but no visual evidence",
                        {"target_concept": target_name,
                         "concept_id": target["concept_id"],
                         "intent_id": intent_id,
                         "expected_attributes": expected,
                         "expected_relations": [],
                         "expected_change": "",
                         "prediction_rationale":
                             "attributes are document-reported; visual evidence is missing",
                         "contrary_observation":
                             "if the expected attribute is absent or opposite, prediction is not supported",
                         "requires_authorization": True}))
        # Link new visual entities to existing language concepts.
        linked = {l.get("object_instance_id")
                  for l in self.memory.visual_concept_links()}
        unlinked = [e for e in self.memory.visual_entities()
                    if e.get("object_instance_id") not in linked]
        if unlinked:
            recent = set((self.unified.self_state.get("last_visual_entities") or {})
                         .get("created") or [])
            # Prefer an object that still has an open visual_unknown gap over an
            # arbitrary unlinked entity from an older observation.
            def _priority(item):
                gap = self.memory.gap_for(str(item["label"]))
                status = (gap or {}).get("status")
                open_gap = gap is not None and status not in (
                    "source_unavailable", "source_irrelevant", "resolved", "abandoned")
                return (1 if open_gap else 0,
                        1 if item["entity_id"] in recent else 0,
                        float(item.get("last_seen") or 0.0))
            entity = max(unlinked, key=_priority)
            fresh = entity["entity_id"] in recent
            # A just-observed object with no language concept is a concrete
            # cognitive gap, so it outranks more text work once.
            value, info_gain, cost = ((1.00, 0.90, 0.25) if fresh
                                      else (0.70, 0.60, 0.30))
            known = self.memory.concept(str(entity["label"]))
            if known is None:
                known = (self.memory.concept_search(str(entity["label"]), limit=1)
                         or [None])[0]
            if known is None:
                # Research value depends on the gap lifecycle, past failures,
                # which providers already failed, and current affect.
                gap = self.memory.gap_for(str(entity["label"]))
                failures = self.memory.research_failures(str(entity["label"]))
                fail_ratio = min(1.0, len(failures) / 6.0)
                providers = {"wikipedia-zh", "wikipedia-en", "wikibooks-zh",
                             "wikibooks-en", "openalex"}
                tried = {str(f.get("provider") or "") for f in failures}
                untried = providers - tried
                blocked_until = max([float(f.get("retry_after") or 0.0)
                                     for f in failures] + [0.0])
                stalled = (gap is not None
                           and gap.get("status") in ("source_unavailable", "blocked")
                           and blocked_until > time.time()
                           and not untried)
                if stalled:
                    # No new source and a recent failure: keep the gap open, but
                    # do not keep spending steps on the same providers.
                    value, info_gain, cost = 0.10, 0.30, 0.30
                else:
                    curiosity = float(self.unified.affect_state.curiosity)
                    fatigue = float(self.unified.affect_state.fatigue)
                    value = (1.00 - 0.30 * fail_ratio + 0.10 * curiosity
                             - 0.10 * fatigue + (0.05 if untried else 0.0))
                    value = max(0.0, min(1.0, value))
                    info_gain, cost = 0.95, 0.25
                goals.append(LearningGoal(
                    "research_visual:" + str(entity["entity_id"]),
                    "research_visual", str(entity["entity_id"]),
                    f"视觉中观察到“{entity['label']}”，"
                    "但长期记忆没有对应概念。"
                    "请决定是否查找可追溯的外部资料、"
                    "学习该概念并重新评价这个对象。",
                    value, info_gain, cost, False,
                    ("visual object has no language concept"
                     + (f"; failures={len(failures)}; untried={len(untried)}"
                        if failures else "")),
                    {"entity_id": entity["entity_id"],
                     "label": entity["label"], "fresh": fresh,
                     "failures": len(failures), "untried": sorted(untried),
                     "gap_status": (gap or {}).get("status"),
                     "stalled": stalled}))

            else:
                goals.append(LearningGoal(
                    "visual_link:" + str(entity["entity_id"]), "visual_link",
                    str(entity["entity_id"]),
                    f"视觉中观察到“{entity['label']}”。请判断它是否与已有语言概念"
                    "是同一类对象，并说明哪些可见属性被已有认识支持、哪些是新的。",
                    value, info_gain, cost, True,
                    ("newly observed entity without language concept" if fresh
                     else "unlinked visual entity with possible language concept"),
                    {"entity_id": entity["entity_id"], "label": entity["label"],
                     "fresh": fresh}))

        # One observation-specific concept candidate; Subject decides whether
        # it is worth turning into a reusable concept. Never create six at once.
        for visual in self.memory.visual_objects():
            label = str(visual.get("label") or "")
            if not label or self.memory.concept(label):
                continue
            goals.append(LearningGoal(
                "visual_concept:" + str(visual["object_instance_id"]), "general", label,
                f"视觉观察中出现对象候选“{label}”，可见属性："
                f"{', '.join(visual.get('visible_attributes') or [])}。"
                "请用一般知识解释它可能是什么、常见属性与用途；"
                "视觉候选不是已验证事实，不要声称亲眼确认了全部属性。",
                0.62, 0.62, 0.20, True,
                "unlinked visual object candidate",
                {"visual_object_id": visual["object_instance_id"],
                 "observation_id": visual["observation_id"]}))
            break
        # Evaluated inferences can generate a future review goal; the Subject
        # still decides whether it is worth selecting.
        for inference in self.memory.inferences(20):
            evaluation = inference.get("subject_evaluation") or {}
            if (evaluation.get("decision") == "provisionally_accepted"
                    and evaluation.get("next_question")
                    and not inference.get("influenced_at")):
                goals.append(LearningGoal(
                    "revisit:" + inference["inference_id"], "inference_review",
                    inference["inference_id"], evaluation["next_question"],
                    0.58, 0.55, 0.15, False,
                    "evaluated inference has an open evidence question",
                    {"inference_id": inference["inference_id"],
                     "goal_relevance": evaluation.get("goal_relevance", 0.5)}))
                break
        # Active relation discovery: pairs of concepts whose stored attributes
        # overlap but which have no relation yet. Hypotheses only, never confirmed.
        for pair in relation_hypotheses(concepts, limit=2):
            first, second = pair["first"], pair["second"]
            goal_id = f"hypothesis:{first['name']}|{second['name']}"
            if any(g.goal_id == goal_id for g in goals):
                continue
            value = min(0.95, 0.45 + 0.5 * float(pair["similarity"]))
            goals.append(LearningGoal(
                goal_id, "relation_hypothesis", f"{first['name']}|{second['name']}",
                f"“{first['name']}”与“{second['name']}”的已有属性有明显重合"
                f"（相似度 {pair['similarity']:.2f}），但记忆里没有关系记录。"
                "请判断它们可能是什么关系，引用双方属性作为依据，标明这是待验证假设；"
                "不得直接写入已确认关系。",
                value, 0.65, 0.30, True,
                "shared attribute evidence without a stored relation",
                {"first_concept": first["name"], "second_concept": second["name"],
                 "concept_ids": [first["concept_id"], second["concept_id"]],
                 "similarity": pair["similarity"], "shared_terms": pair["shared"],
                 "hypothesis_status": "semantic_similarity_candidate",
                 "uncertainty": 0.7}))
        # Application pressure: material has been read/grounded but never used in
        # a new context. Understanding is no longer inferred from quote coverage,
        # so the backlog is counted by applied_count.
        unexplained = [c for c in concepts
                       if float(c.get("exposure") or 0.0) > 0.0
                       and int(c.get("applied_count") or 0) == 0
                       and c.get("provenance") == "external_document"]
        exposure_since = int(self.unified.self_state.get(
            "exposure_since_understanding") or 0)
        pressure = min(1.0, 0.6 * min(1.0, len(unexplained) / 6.0)
                       + 0.4 * min(1.0, exposure_since / 8.0))
        self.unified.self_state["understanding_pressure"] = round(pressure, 4)
        self.unified.self_state["application_pressure"] = round(pressure, 4)
        # Transfer: a grounded concept that was never used in another context.
        transferable = [c for c in concepts
                        if float(c.get("grounding_coverage") or 0.0) >= 0.15
                        and int(c.get("applied_count") or 0) == 0
                        and c.get("attributes")
                        and c.get("provenance") == "external_document"]
        if transferable:
            scored = []
            for concept in transferable:
                feasibility = self.memory.best_restatement_recall(concept["name"])
                if feasibility.get("recall", 0.0) >= 0.30:
                    scored.append((feasibility["recall"], feasibility, concept))
            scored.sort(key=lambda item: -item[0])
            for recall, feasibility, target in scored[:3]:
                goals.append(LearningGoal(
                    "transfer:" + str(target["concept_id"]), "transfer",
                    str(target["name"]),
                    f"用旧资料形成的“{target['name']}”去理解一段新原文："
                    "指出旧认识在新语境中哪些成立、哪些冲突、哪些缺少上下文；"
                    "不许因为名称相同就宣称成立。",
                    0.96 + 0.10 * pressure, 0.90, 0.30, True,
                    "grounded concept with a restatement in another passage",
                    {"concept_id": target["concept_id"],
                     "target_memory_id": feasibility.get("memory_id"),
                     "restatement_recall": recall,
                     "grounding": float(target.get("grounding_coverage") or 0.0)}))
        # Deepen the concept that has the most unprocessed exposure, preferring
        # concepts that actually carry attributes to explain.
        unprocessed = [c for c in unexplained
                       if float(c.get("grounding_coverage") or 0.0) < 0.15]
        if unprocessed:
            pool = [c for c in unprocessed if c.get("attributes")] or unprocessed
            target = max(pool, key=lambda c: (float(c.get("exposure") or 0.0)
                                              - float(c.get("understanding") or 0.0)))
            goals.append(LearningGoal(
                "deepen:" + str(target["concept_id"]), "deepen",
                str(target["name"]),
                f"资料《{(target.get('metadata') or {}).get('section') or ''}》"
                f"已经读过，但还没有真正解释过“{target['name']}”。"
                "请只根据原文说明它的实际含义、成立条件、适用范围、隐含前提与"
                "尚未解决的问题；每条依据都要给出原文片段。",
                0.85 + 0.35 * pressure, 0.90, 0.30, True,
                "exposure without understanding",
                {"concept_id": target["concept_id"],
                 "exposure": float(target.get("exposure") or 0.0),
                 "understanding": float(target.get("understanding") or 0.0),
                 "pressure": round(pressure, 4)}))
        # Real external input: ingested documents with unstudied sections.
        # Reading is deprioritised while the understanding backlog grows.
        progress = self.unified.self_state.get("document_progress") or {}
        pending_documents = 0
        for document in self.memory.documents():
            if str(document.get("status") or "ingested") != "ingested":
                # A source rejected by the relevance check must not become a
                # study target again.
                continue
            name = str(document["path"]).split("\\")[-1]
            sections = self.memory.document_sections(name)
            if not sections:
                continue
            studied = set(progress.get(name) or [])
            # Progress is stored by memory_id; comparing only section names made
            # a fully-read document look unread and produced empty
            # "already_studied" steps.
            remaining = [s for s in sections
                         if s["memory_id"] not in studied
                         and s["section"] not in studied]
            if not remaining:
                continue
            pending_documents += 1
            yield_info = dict((self.unified.self_state.get("source_yield") or {}).get(
                name) or {})
            if (yield_info.get("sha256") and document.get("sha256")
                    and yield_info["sha256"] != document["sha256"]):
                yield_info = {}
            streak = int(yield_info.get("no_claim_streak") or 0)
            last_claim_at = float(yield_info.get("last_claim_at") or 0.0)
            yield_penalty = min(0.45, 0.05 * streak)
            if streak >= 12 and (not last_claim_at
                                 or time.time() - last_claim_at > 1800):
                yield_penalty = max(yield_penalty, 0.40)
                source_status = "source_exhausted_pending_new_evidence"
            elif streak >= 6:
                source_status = "low_yield"
            else:
                source_status = "productive_or_unmeasured"
            document_value = max(0.0, 0.95 - 0.30 * pressure - yield_penalty)
            reason = "ingested document still has unstudied sections"
            if source_status == "low_yield":
                reason += f"; source has no relevant claim in {streak} recent sections"
            elif source_status == "source_exhausted_pending_new_evidence":
                reason += (f"; source exhausted for this question ({streak} sections "
                           "without a relevant claim); re-evaluate on new evidence")
            goals.append(LearningGoal(
                "document:" + name, "document", name,
                f"读取资料《{name}》的下一节（剩余 {len(remaining)} 节），"
                "提炼该节的定义、属性与关系，并注明来源文件、sha256 与许可；"
                "资料陈述不等于已验证事实。",
                document_value, 0.80, 0.15, False,
                reason,
                {"document": name, "remaining": len(remaining),
                 "sections": len(sections),
                 "sha256": document.get("sha256"),
                 "source_yield": {
                     "sections_read": int(yield_info.get("sections_read") or 0),
                     "claim_events": int(yield_info.get("claim_events") or 0),
                     "claim_bearing_sections": int(
                         yield_info.get("claim_bearing_sections") or 0),
                     "claim_sections_legacy": int(
                         yield_info.get("claim_sections_legacy") or 0),
                     "no_claim_streak": streak,
                     "last_claim_at": last_claim_at,
                     "yield_penalty": round(yield_penalty, 4),
                     "status": source_status}}))
            if pending_documents >= 2:
                break
        # No readable source left but open questions remain: look for a new
        # public source instead of repeating the same internal re-description.
        if not pending_documents and (gaps or concepts):
            query = ""
            if gaps:
                query = str(gaps[0].get("concept") or gaps[0].get("question") or "")[:80]
            elif concepts:
                query = str(min(concepts, key=lambda c: float(c.get("mastery", 0.0)))
                            .get("name") or "")[:80]
            if query and self.unified.self_state.get("fetch_enabled", True):
                goals.append(LearningGoal(
                    "acquire:" + query, "acquire", query,
                    f"当前没有未读资料可支撑“{query}”。请在允许的外部公开来源中"
                    "寻找一份可追溯、可本地保存的资料并登记来源与许可；"
                    "若网络不可用，保留该需求为未解决并说明原因。",
                    1.00, 0.85, 0.30, False,
                    "no unstudied document; open question needs an external source",
                    {"query": query}))
        # Fatigue is the one affect dimension with a direct behavioural
        # consequence: above threshold the Subject can choose to recover instead
        # of spending another model call.  This is a reasoned WAIT/REST, not an
        # empty candidate set.
        fatigue = float(self.unified.affect_state.fatigue)
        if fatigue >= 0.55:
            goals.append(LearningGoal(
                "rest:recover", "rest", "recover",
                f"疲劳已累积到 {fatigue:.2f}，继续调用模型会降低判断质量。"
                "选择一段不调用模型、不写入新知识的恢复期，随后重新评估目标。",
                0.90, 0.85, 0.05, False,
                "fatigue above rest threshold", {"fatigue": round(fatigue, 4)}))
        # Affect modulates each kind differently. A uniform additive term cannot
        # reorder candidates, so the old boost could never change the decision.
        if goals:
            apply_affect(goals, self.unified.affect_state)
        # A goal whose last plan produced no accepted knowledge must not be
        # paid for again solely because the 15-second tick fired.  The gate is
        # temporary and premise-specific: new evidence changes the signature.
        lifecycle = self.unified.self_state.get("research_plan_lifecycle") or {}
        if lifecycle:
            filtered = []
            for goal in goals:
                entry = lifecycle.get(goal.goal_id) or {}
                premise = str(entry.get("premise") or "")
                matches = (not premise) or premise == goal_premise_signature(goal)
                if not matches and goal.kind == "relations":
                    concept = self.memory.concept(str(goal.topic or ""))
                    matches = premise == relation_premise_signature(concept)
                if (not goal.signals.get("grounded") and str(entry.get("status")) in (
                        "deferred_no_new_evidence", "deferred_after_failure")
                        and float(entry.get("next_retry_after") or 0) > time.time()
                        and matches):
                    continue
                filtered.append(goal)
            goals = filtered
        # Deduplicate and rank; no fixed execution order.
        unique: dict[str, LearningGoal] = {}
        for g in goals:
            unique.setdefault(g.goal_id, g)
        return sorted(unique.values(),
                      key=lambda g: (-g.score, KIND_TIEBREAK.get(g.kind, 9), g.goal_id))


class AutonomousLoop:
    def __init__(self, runtime: Any, session: Any, log: Any, *, state_path: str | Path,
                 max_steps: int = 0, interval_s: float = 10.0,
                 max_qwen_calls: int = 3, pause_file: str | Path | None = None,
                 user_file: str | Path | None = None, qwen_window_s: float = 3600.0,
                 user_present_fn=None, retry_cooldown_s: float = DEFAULT_COOLDOWN_S,
                 max_attempts: int = MAX_NO_PROGRESS_ATTEMPTS):
        self.runtime = runtime
        self.session = session
        self.log = log
        self.state_path = Path(state_path)
        self.max_steps = int(max_steps)
        self.interval_s = float(interval_s)
        self.max_qwen_calls = int(max_qwen_calls)
        self.qwen_window_s = float(qwen_window_s)
        self.window_start = time.monotonic()
        self.qwen_calls_window = 0
        self.pause_file = Path(pause_file) if pause_file else None
        self.user_file = Path(user_file) if user_file else None
        self.user_present_fn = user_present_fn
        self.retry_cooldown_s = max(0.0, float(retry_cooldown_s))
        self.max_attempts = max(1, int(max_attempts))
        self.history: list[dict[str, Any]] = []
        self.qwen_calls = 0
        self.iteration = 0
        self.used_goals: set[str] = set()
        self._proposal_attempted = False
        self._last_proposal_at = 0.0
        self._last_ranking: list[dict[str, Any]] = []
        self._started = time.time()
        if session.unified is None:
            try:
                state = runtime.public_state()
                from .unified_state import UnifiedSubjectState
                session.unified = UnifiedSubjectState(
                    subject_id=str(state.get("subject_id") or "unknown"),
                    step=int(state.get("step") or 0),
                    legacy_affect={k: float(v) for k, v in (state.get("affect") or {}).items()},
                    affect_source="appraisal")
            except Exception:
                pass

    def paused(self) -> bool:
        return bool(self.pause_file and self.pause_file.exists())

    def user_present(self) -> bool:
        if self.user_present_fn is not None:
            try:
                return bool(self.user_present_fn())
            except Exception:
                return True
        return bool(self.user_file and self.user_file.exists())

    def _generator(self) -> GoalGenerator:
        return GoalGenerator(self.session.memory, self.session.unified,
                             core=getattr(self.session, "self_development", None),
                             session=self.session)

    def _reset_window(self) -> None:
        if time.monotonic() - self.window_start >= self.qwen_window_s:
            self.window_start = time.monotonic()
            self.qwen_calls_window = 0

    def _attempts(self) -> dict[str, Any]:
        """Per-goal attempt records, migrated from the old permanent list."""
        if self.session.unified is None:
            return {}
        state = self.session.unified.self_state
        attempts = state.get("learning_attempts")
        if not isinstance(attempts, dict):
            attempts = {}
            for goal_id in state.get("attempted_learning_goals") or []:
                attempts[str(goal_id)] = {
                    "count": 1, "last_at": 0.0, "last_status": "migrated",
                    "premise": "", "opened_at": 0.0}
            state["learning_attempts"] = attempts
            state["learning_attempts_migrated_from"] = "attempted_learning_goals"
        return attempts

    def _premise(self, goal: LearningGoal, concepts: dict[str, Any],
                 gaps: dict[str, Any]) -> str:
        """Fingerprint of the state a goal was generated from.

        A changed premise means the reason to try the goal is new, so the
        cooldown does not apply.
        """
        signals = goal.signals or {}
        try:
            if goal.kind in ("concept", "relations", "apply"):
                concept = concepts.get(str(signals.get("concept_id") or "")) or {}
                return "c:%.3f|%.3f|%d|%d" % (
                    float(concept.get("mastery") or 0.0),
                    float(concept.get("uncertainty") or 0.0),
                    len(concept.get("attributes") or []),
                    len(concept.get("relations") or []))
            if goal.kind == "knowledge_gap":
                if goal.signals.get("grounded"):
                    return str(goal.signals.get("evidence_signature") or "")
                gap = gaps.get(str(signals.get("gap_id") or "")) or {}
                return "g:%s|%d" % (str(gap.get("question") or "")[:80],
                                    int(gap.get("attempts") or 0))
            if goal.kind == "document":
                name = str(signals.get("document") or "")
                studied = len((self.session.unified.self_state.get(
                    "document_progress") or {}).get(name) or [])
                return "d:%s|%d|%s" % (name, studied,
                                       str(signals.get("sha256") or "")[:12])
            if goal.kind == "deepen":
                concept = concepts.get(str(signals.get("concept_id") or "")) or {}
                return "u:%.3f|%.3f|%.3f" % (
                    float(concept.get("exposure") or 0.0),
                    float(concept.get("understanding") or 0.0),
                    float(concept.get("mastery") or 0.0))
            if goal.kind == "transfer":
                concept = concepts.get(str(signals.get("concept_id") or "")) or {}
                return "t:%.3f|%d|%d" % (
                    float(concept.get("grounding_coverage") or 0.0),
                    int(concept.get("applied_count") or 0),
                    len(concept.get("attributes") or []))
            if goal.kind == "inspect_visual":
                last = self.session.unified.self_state.get("last_vision_understanding") or {}
                return "v:%s|%.0f|%s" % (
                    str(last.get("observation_id") or ""),
                    float(last.get("time") or 0.0),
                    bool(self.session.unified.self_state.get(
                        "vision_standing_consent")))
            if goal.kind == "visual_link":
                entity_id = str(signals.get("entity_id") or "")
                entity = next((e for e in self.session.memory.visual_entities()
                               if e.get("entity_id") == entity_id), {})
                return "l:%s|%.0f|%d" % (entity_id,
                                         float(entity.get("last_seen") or 0.0),
                                         len(self.session.memory.visual_concept_links()))
            if goal.kind == "research_visual":
                entity_id = str(signals.get("entity_id") or "")
                entity = next((e for e in self.session.memory.visual_entities()
                               if e.get("entity_id") == entity_id), {})
                return "r:%s|%.0f|%d" % (
                    entity_id, float(entity.get("last_seen") or 0.0),
                    len(self.session.memory.documents()))
            if goal.kind == "acquire":
                return "a:%s" % str(signals.get("query") or "")[:80]
            if goal.kind == "relation_hypothesis":
                return "h:%s|%d|%d" % (
                    goal.topic,
                    len(str(signals.get("shared_terms") or [])),
                    int(float(signals.get("similarity") or 0) * 1000))
            if goal.kind == "rest":
                return "r:%.2f" % float(self.session.unified.affect_state.fatigue)
            if goal.kind == "analyze_keyframe":
                candidate = signals.get("candidate") or {}
                return "kf:%s|%.3f" % (
                    str(candidate.get("candidate_id") or ""),
                    float(candidate.get("motion") or 0.0))
            if goal.kind == "perceive_continuous":
                perm = self.session.unified.self_state.get(
                    "multisensory_permission") or {}
                return "pc:%s%s" % (
                    "m" if perm.get("microphone_permission") else "-",
                    "c" if perm.get("camera_permission") else "-")
            if goal.kind == "stop_perception":
                return "sp:%.2f" % float(self.session.unified.affect_state.fatigue)
        except Exception:
            return ""
        return ""

    def _note_attempt(self, goal: LearningGoal, status: str,
                      premise: str, *, counts: bool = True) -> None:
        if self.session.unified is None:
            return
        attempts = self._attempts()
        record = attempts.get(goal.goal_id) or {}
        previous = str(record.get("premise") or "")
        count = int(record.get("count") or 0)
        if previous and previous != premise:
            count = 0  # the premise changed: this is a fresh attempt
        attempts[goal.goal_id] = {
            "count": count + 1 if counts else count,
            "last_at": time.time(),
            "last_status": status,
            "premise": premise,
            "opened_at": float(record.get("opened_at") or time.time()),
        }
        self.session.unified.self_state["learning_attempts"] = attempts

    def _cooldown_for(self, kind: str) -> float:
        """Retry cooldown, shortened by frustration (persistence under failure).

        Frustration is not a cosmetic score: a frustrated Subject retries a
        blocked goal sooner, down to half the nominal cooldown.
        """
        frustration = 0.0
        if self.session.unified is not None:
            frustration = float(self.session.unified.affect_state.frustration)
        base = self.retry_cooldown_s * (1.0 - 0.5 * max(0.0, min(1.0, frustration)))
        lowered = kind in ("conflict", "prediction_error", "inference_review",
                           "knowledge_gap")
        if lowered:
            base *= 0.75
        return max(60.0, base)

    def _future_value(self, goal: "LearningGoal") -> float:
        """A small, evidence-derived option value for future cognition.

        This is not a constant development bonus.  It is computed only for a
        capability goal and only from the need's observed reuse, failure
        pressure, impact scope and age.  Non-development goals receive a tiny
        option value for information that may open later questions.
        """
        if goal.kind == "question":
            question = goal.signals.get("question") or {}
            questions = (getattr(self.session, "unified", None).self_state.get(
                "autonomous_questions", []) if getattr(self.session, "unified", None) else [])
            open_count = sum(1 for q in questions if q.get("status") == "open")
            hypotheses = len(question.get("competing_hypotheses") or [])
            evidence = len(question.get("evidence_needed") or [])
            reuse = min(1.0, open_count / 3.0)
            hyp_factor = min(1.0, hypotheses / 2.0)
            evidence_factor = min(1.0, evidence / 2.0)
            age = min(1.0, max(0.0, (time.time() - float(
                question.get("created_at") or time.time())) / 3600.0))
            available = 1.0 if (question.get("source_observation")
                                or question.get("source_experience")) else 0.0
            error_classes = (getattr(self.session, "unified", None).self_state.get(
                "prediction_error_classes", []) if getattr(self.session, "unified", None) else [])
            error_factor = min(1.0, len(error_classes) / 11.0)
            raw = (0.28 * reuse + 0.24 * hyp_factor
                   + 0.18 * evidence_factor + 0.10 * age
                   + 0.20 * available + 0.08 * error_factor)
            return max(0.0, min(1.0, raw) * 0.775 - 0.05 * float(goal.cost))
        if goal.kind == "world_review":
            world = (getattr(self.session, "unified", None).world_state
                     if getattr(self.session, "unified", None) else {}) or {}
            hypotheses = world.get("identity_hypotheses") or {}
            unresolved = [h for h in hypotheses.values()
                          if str(h.get("status")) == "unresolved"]
            reuse = min(1.0, len(unresolved) / 12.0)
            scope = min(1.0, len(world.get("object_observations") or {}) / 30.0)
            raw = 0.28 * reuse + 0.24 * reuse + 0.18 * scope + 0.10
            return max(0.0, raw * 0.775 - 0.05 * float(goal.cost))
        if goal.kind != "develop_capability":
            return 0.02 if goal.kind in ("knowledge_gap", "inspect_visual",
                                         "analyze_keyframe") else 0.0
        need = goal.signals.get("need") or {}
        reuse = min(1.0, float(need.get("reuse_count") or 0) / 5.0)
        failure = min(1.0, float(len(need.get("evidence") or [])) / 5.0)
        if need.get("problem_origin") == "real multimodal experiences":
            failure = min(1.0, float(need.get("reuse_count") or 0) / 7.0)
        if need.get("design_origin") == "subject_open_need":
            failure = min(1.0, float(need.get("reuse_count") or 0) / 6.0)
        scope = min(1.0, float(len(need.get("impact_scope") or [])) / 4.0)
        age = min(1.0, max(0.0, (time.time()
                                - float(need.get("created_at") or time.time()))
                            / 3600.0))
        uncertainty = float(need.get("uncertainty") or 0.45)
        raw = (0.28 * reuse + 0.24 * failure + 0.18 * scope
               + 0.10 * age)
        # The option is discounted by uncertainty and by its actual cost.
        return round(max(0.0, raw * (1.0 - 0.5 * uncertainty)
                         - 0.05 * float(goal.cost)), 4)

    def _future_self_prediction(self, goal: "LearningGoal") -> dict:
        if goal.kind != "develop_capability":
            return {}
        need = goal.signals.get("need") or {}
        return {
            "predicted_capability": need.get("capability"),
            "expected_reuse": need.get("reuse_count"),
            "expected_impact_scope": need.get("impact_scope") or [],
            "predicted_effect": "reduce repeated failures in linked cognitive tasks",
            "uncertainty": need.get("uncertainty") or 0.45,
            "created_at": time.time(),
            "status": "prediction_not_yet_actual",
        }

    def choose(self) -> tuple[LearningGoal | None, str]:
        self._reset_window()
        if self.user_present():
            return None, "user_active"
        goals = self._generator().candidates()
        state = self.session.unified
        if state is not None and getattr(self.session, "state_root", None):
            from .prospection import bank
            b = bank(state)
            from .long02 import open_questions
            for kind,relation in open_questions(state):
                goals.append(LearningGoal("reconcile:"+kind+":"+relation["last"],"reconcile",kind,
                    "",0,relation["error"],0,False,"inconsistent observed changes"))
            for source,d in b.get("senses",{}).items():
                for key,outcome in d.get("settled01",{}).items():
                    past = state.self_state.get("self_model",{}).get("calibration",{}).get(source+"."+key,{})
                    from .forecast01 import calibration_due
                    if not calibration_due(d,key,past,getattr(self.session,"observation_clock02",time.time()) if source=="vision" else time.time()):
                        continue
                    goals.append(LearningGoal(f"calibrate:{source}:{key}:{d['time']}","calibrate",source,
                        key,0,outcome["error"],0,False,"observed prediction residual",{"feature":key}))
            if getattr(self.session.language,"engine",None) and self.qwen_calls_window < self.max_qwen_calls:
                goals.append(LearningGoal("form_question","form_question","","",0,0,0,True,"seek alternatives"))
            goals.append(LearningGoal("hold", "hold", "", "", 0, 0, 0, False, "observe passage of time"))
            for item in state.self_state.get("social_open_loops", []):
                if item.get("status") in ("open", "held"):
                    goals.append(LearningGoal("social_loop:"+item["loop_id"],"social_loop",
                        item.get("topic",""),item.get("why",""),0,b.get("reciprocity",.5),0,
                        False,"unresolved interaction"))
            for mode in ("association","share"):
                if mode=="share" and not b.get("share"):
                    continue
                goals.append(LearningGoal(mode,mode,"","",0,b.get("reciprocity",.5),0,False,"expression"))
        concepts = {str(c["concept_id"]): c for c in self.session.memory.concepts()}
        gaps = {str(g["gap_id"]): g for g in self.session.memory.knowledge_gaps()}
        attempts = self._attempts()
        now = time.time()
        selected = None
        self._paired = None
        ranked = []
        eligible: list[LearningGoal] = []
        premises: dict[str, str] = {}
        blocking: dict[str, int] = {}
        next_expiry = None
        for goal in goals:
            exclusion = None
            future = self._future_value(goal)
            goal.signals["future_value"] = future
            goal.signals["selection_score"] = round(goal.score + future, 6)
            goal.signals["future_self"] = self._future_self_prediction(goal)
            record = attempts.get(goal.goal_id) or {}
            premise = self._premise(goal, concepts, gaps)
            changed = bool(record.get("premise")) and record["premise"] != premise
            expired = (now - float(record.get("last_at") or 0.0)) >= self.retry_cooldown_s
            if getattr(self,"available_kinds",None) is not None and goal.kind not in self.available_kinds:
                exclusion = "actuator_not_attached"
            elif goal.use_llm and getattr(self.session,"state_root",None) and not getattr(self.session.language,"engine",None):
                exclusion = "language_engine_unavailable"
            elif goal.use_llm and self.qwen_calls_window >= self.max_qwen_calls:
                exclusion = "model_budget"
            elif goal.signals.get("deferred_until"):
                exclusion = "research_lifecycle_cooldown"
            elif goal.signals.get("waiting"):
                exclusion = "waiting_for_distinct_evidence"
            elif record and not changed and not expired:
                cooldown = self._cooldown_for(goal.kind)
                if (now - float(record.get("last_at") or 0.0)) < cooldown:
                    exclusion = "cooldown"
                    remaining = cooldown - (now - float(record["last_at"]))
                    next_expiry = remaining if next_expiry is None else min(next_expiry, remaining)
            elif (record and not changed
                  and int(record.get("count") or 0) >= self.max_attempts
                  and not (goal.kind == "perceive_continuous"
                           and record.get("last_status") in ("streams_started", "streams_already_active"))):
                exclusion = "no_progress_after_retries"
            elif goal.use_llm and self.qwen_calls_window >= self.max_qwen_calls:
                exclusion = "model_budget"
            row = dict(**goal.to_dict(), exclusion=exclusion,
                       attempts=int(record.get("count") or 0) + 1,
                       premise_changed=changed,
                       future_value=future,
                       selection_score=round(goal.score + future, 6))
            ranked.append(row)
            if exclusion:
                blocking[exclusion] = blocking.get(exclusion, 0) + 1
            else:
                eligible.append(goal)
                premises[goal.goal_id] = premise
        if eligible:
            from .prospection import imagine, log
            from .closure import appraise_sensory
            appraise_sensory(self.session,getattr(self.session,"observation_clock02",now))
            selected, self._plan = imagine(state, eligible, now=now)
            untrained, _ = imagine(state, eligible, history=False, now=now)
            neutral, _ = imagine(state, eligible, affect=False, now=now)
            self._baseline = untrained
            if getattr(self,"paired",False):
                from .closure import controls
                self._paired = controls(state,eligible,self._plan,now)
            if getattr(self,"study02",None):
                self.study02(state,eligible,self._plan,self._decision_id)
            self._eligible = eligible
            log(self.session, "forecast", decision=getattr(self,"_decision_id",""),
                without_history=untrained.goal_id, without_affect=neutral.goal_id, **self._plan)
            self._selected_premise = premises.get(selected.goal_id, "")
            if selected.signals.get("future_self"):
                self.session.unified.self_state["future_self_model"] = (
                    selected.signals["future_self"])
        self._last_ranking = ranked
        self._trace("ranking", candidates=ranked,
                    selected=selected.goal_id if selected else None,
                    blocking=blocking, selection_rule="ordered need projections and local uncertainty",
                    needs=self.session.unified.need_state.deficits() if self.session.unified else {},
                    affect=self.session.unified.affect_state.to_dict() if self.session.unified else {})
        if selected is not None:
            return selected, "selected_by_subject_state"
        if not goals:
            return None, "no_candidate_from_state"
        dominant = max(blocking, key=blocking.get) if blocking else "unknown"
        return None, f"all_candidates_blocked:{dominant}"

    def wait_explanation(self) -> dict[str, Any]:
        """Why the Subject is waiting and what could wake it."""
        ranked = self._last_ranking or []
        blocking: dict[str, int] = {}
        waits: list[float] = []
        now = time.time()
        now_mono = time.monotonic()
        attempts = self._attempts()
        budget_remaining = max(0.0, self.qwen_window_s - (now_mono - self.window_start))
        for row in ranked:
            exclusion = row.get("exclusion")
            if exclusion:
                blocking[exclusion] = blocking.get(exclusion, 0) + 1
            if exclusion == "cooldown":
                record = attempts.get(row.get("goal_id")) or {}
                waits.append(self._cooldown_for(str(row.get("kind") or ""))
                             - (now - float(record.get("last_at") or 0.0)))
            elif exclusion == "model_budget":
                waits.append(budget_remaining)
        # Wake only when every active constraint has expired.
        next_wake = max(waits) if waits else None
        return {"blocking": blocking,
                "next_wake_in": round(float(next_wake), 1) if next_wake is not None else None,
                "candidates": len(ranked),
                "best_excluded": ([r["goal_id"] for r in ranked
                                   if r.get("exclusion")][:3])}

    def _trace(self, phase, **fields):
        row={"time":time.time(), "decision_id":getattr(self,"_decision_id",None), "phase":phase, **fields}
        with (self.state_path.parent/"learning_decisions.jsonl").open("a",encoding="utf8") as f:
            f.write(json.dumps(row,ensure_ascii=False)+"\n")

    def _propose_questions(self) -> list[LearningGoal]:
        """Qwen proposes candidates; Subject scores/selects them, not Qwen."""
        if (self.qwen_calls_window >= self.max_qwen_calls
                or time.time() - self._last_proposal_at < 1800.0):
            return []
        language = self.session.language
        engine = getattr(language, "engine", None)
        if engine is None or getattr(language, "name", "") != "local-cognitive-engine":
            return []
        self._proposal_attempted = True
        self._last_proposal_at = time.time()
        state = self.session.unified
        concepts = self.session.memory.concepts()[:5]
        gaps = self.session.memory.knowledge_gaps()[:5]
        context = {
            "needs": state.need_state.deficits() if state else {},
            "affect": state.affect_state.to_dict() if state else {},
            "concepts": [{"name": c.get("name"), "summary": c.get("summary", "")[:120]}
                         for c in concepts],
            "unresolved": [{"concept": g.get("concept"),
                            "question": g.get("question", "")[:160]} for g in gaps],
        }
        system = ("你是认知资源，不是主体。从主体已有认识中选择一个更基础的"
                  "一般概念（不要追问具体用户、意图或当前事件），提出关于它的"
                  "定义、属性、关系、适用条件的一般知识问题。只输出两行：\n"
                  "主题：<不超过20字>\n问题：<一个一般知识问题>\n"
                  "不要选择最终学习目标；主体会自行决定。")
        try:
            text = engine.complete(
                [{"role": "system", "content": system},
                 {"role": "user", "content": json.dumps(context, ensure_ascii=False)}],
                json_mode=False, max_tokens=192, timeout=120, temperature=0.6)
            self.qwen_calls += 1
            self.qwen_calls_window += 1
            topic_match = re.search(r"主题[：:]\s*(.+)", text)
            question_match = re.search(r"问题[：:]\s*(.+)", text)
            topic = (topic_match.group(1).strip() if topic_match else "").strip()[:80]
            question = (question_match.group(1).strip() if question_match else "").strip()
            if not topic or not question:
                lines = [line.strip() for line in text.splitlines() if line.strip()]
                if lines:
                    topic = topic or lines[0][:80]
                    question = question or (lines[1] if len(lines) > 1 else lines[0])
            goals = []
            if topic and question:
                goals.append(LearningGoal(
                    f"general:{topic}", "general", topic,
                    question, 0.78, 0.70, 0.15, True,
                    "Qwen proposed a general-knowledge candidate; Subject selects",
                    {"raw": text[:500]}))
            if state is not None:
                # Merge proposals instead of overwriting the Subject's own
                # pending intents (this used to wipe knowledge-use intents when
                # a later Qwen proposal returned nothing).
                pending = list(state.self_state.get("pending_learning_questions") or [])
                state.self_state["pending_learning_questions"] = merge_pending_intents(
                    pending, goals)
                state.save(self.state_path) if hasattr(state, "save") else None
            return goals
        except Exception as exc:
            self._proposal_attempted = False
            try:
                (self.state_path.parent / "proposal_failures.log").open(
                    "a", encoding="utf-8").write(f"{time.time()} {type(exc).__name__}: {exc}\n")
            except Exception:
                pass
            return []

    def _has_knowledge_target(self) -> bool:
        # Concepts alone are not enough: general-knowledge exploration gets a
        # chance before repeating an already-attempted concept.
        gaps = [g for g in self.session.memory.knowledge_gaps()
                if int(g.get("attempts") or 0) < 2]
        return bool(gaps)

    def _intent_for(self, goal: "LearningGoal") -> dict | None:
        if self.session.unified is None:
            return None
        for intent in self.session.unified.self_state.get(
                "pending_learning_questions", []):
            if (str(intent.get("question")) == goal.text
                    or str(intent.get("topic")) == goal.topic):
                return intent
        return None

    def _set_intent(self, goal: "LearningGoal", status: str, **extra: Any) -> None:
        intent = self._intent_for(goal)
        if intent is None:
            return
        intent["status"] = status
        intent["updated_at"] = time.time()
        intent.update(extra)
        if self.session.unified is not None:
            self.session.unified.save(self.state_path)

    def _plan_for(self, goal: "LearningGoal") -> tuple[dict, dict | None]:
        """Return (plan, intent).  General goals keep the plan on the intent."""
        state = self.session.unified
        intent = self._intent_for(goal) if goal.kind == "general" else None
        existing = (intent or {}).get("research_plan") if intent else None
        if intent is None and state is not None:
            store = state.self_state.get("research_plans") or {}
            existing = store.get(goal.goal_id)
        plan = research_plan_for(
            goal, existing=existing,
            routes=(goal.signals.get("evidence_routes")
                    or goal.signals.get("routes")),
            profile=((intent or {}).get("failure_profile") or {}),
            intent=intent)
        if state is not None:
            if goal.kind == "general" and intent is not None:
                intent["research_plan"] = plan
            else:
                store = dict(state.self_state.get("research_plans") or {})
                store[goal.goal_id] = plan
                state.self_state["research_plans"] = dict(list(store.items())[-40:])
        return plan, intent

    def _persist_plan_run(self, goal: "LearningGoal", intent: dict | None,
                          plan: dict, steps: list[dict]) -> None:
        plan["last_steps"] = steps[-30:]
        plan["last_run"] = {"at": time.time(), "plan_id": plan.get("plan_id"),
                            "version": plan.get("version"),
                            "status": steps[-1].get("status") if steps else "empty"}
        if intent is not None:
            intent["plan_steps"] = steps
            intent["plan_id"] = plan.get("plan_id")
            intent["plan_version"] = plan.get("version")
            intent["updated_at"] = time.time()
        if self.session.unified is not None:
            self.session.unified.save(self.state_path)

    def _acquire_gap_visual(self, goal: "LearningGoal") -> dict[str, Any]:
        """Take one new authorized frame for a selected gap, never a replay."""
        state = self.session.unified
        if state is None:
            return {"status": "unavailable"}
        gap_id = str(goal.signals.get("gap_id") or "")
        history = state.self_state.setdefault("research_acquisitions", {})
        last = history.get(gap_id) or {}
        if time.time() - float(last.get("time") or 0.0) < 180.0:
            return {"status": "recently_attempted",
                    "last": last.get("status"), "time": last.get("time")}
        sensor = getattr(self.session, "vision", None)
        if sensor is None:
            return {"status": "no_camera"}
        try:
            result = self.session.visual_observe(
                analyze=True, decision_id=self._decision_id,
                goal_id=goal.goal_id, target_concept=str(goal.topic))
        except Exception as exc:
            result = {"source": "vision", "status": "acquisition_error",
                      "error": f"{type(exc).__name__}: {exc}"}
        history[gap_id] = {
            "time": time.time(), "status": result.get("status"),
            "observation_id": (result.get("observation") or {}).get(
                "observation_id"),
            "image": (result.get("observation") or {}).get("path"),
            "parsed": result.get("parsed"),
            "error": result.get("error"),
        }
        if result.get("observation"):
            history[gap_id]["linked"] = self.session.link_gap_acquisition(
                gap_id, result)
        state.self_state["research_acquisitions"] = history
        return result

    def _execute_research_goal(self, goal: "LearningGoal") -> dict[str, Any]:
        plan, intent = self._plan_for(goal)
        previous = ((intent or {}).get("plan_steps")
                    or plan.get("last_steps") or [])
        context = {
            "plan": plan, "goal_id": goal.goal_id, "kind": goal.kind,
            "topic": str((intent or {}).get("alias") or goal.topic),
            "question": goal.text, "intent": intent,
            "previous_steps": previous,
            "run_id": self._decision_id,
            "target_memory_id": goal.signals.get("target_memory_id"),
            "application_type": goal.signals.get("application_type"),
            "entity_id": goal.signals.get("entity_id"),
            "inference_id": goal.signals.get("inference_id"),
            "document_sha256": goal.signals.get("sha256"),
            "first": str(goal.topic).split("|", 1)[0] if "|" in goal.topic else "",
            "second": (str(goal.topic).split("|", 1)[1]
                       if "|" in goal.topic else ""),
            "persist": lambda steps, current_plan: self._persist_plan_run(
                goal, intent, current_plan, steps),
        }
        with self.session.lock:
            if goal.signals.get("grounded"):
                acquisition = None
                if any(step.get("method") == "acquire_new_visual_observation"
                       for step in plan.get("methods") or []):
                    acquisition = self._acquire_gap_visual(goal)
                result = self.session.memory.evaluate_observation_gap(goal.signals["gap_id"], plan, self._decision_id)
                result["acquisition"] = acquisition
                self._persist_plan_run(goal, intent, plan, result["steps"])
            else:
                result = self.session.run_research_plan(context)
            evaluation = self.session.appraise_research_result(
                result, goal_id=goal.goal_id, kind=goal.kind,
                topic=goal.topic, question=goal.text)
        result["evaluation"] = evaluation
        self._apply_plan_outcome(goal, intent, plan, result)
        return result

    def _apply_plan_outcome(self, goal: "LearningGoal", intent: dict | None,
                            plan: dict, result: dict[str, Any]) -> None:
        """Record execution and resolution separately; never equate them."""
        state = self.session.unified
        if state is None:
            return
        now = time.time()
        resolved = bool(result.get("question_resolved"))
        if intent is not None:
            intent["execution_status"] = result.get("status")
            intent["resolution_status"] = result.get("resolution")
            intent["plan_id"] = result.get("plan_id")
            intent["plan_version"] = result.get("plan_version")
            intent["plan_steps"] = result.get("steps") or []
            intent["identity_blocked"] = result.get("identity_blocked")
            intent["last_result"] = {
                "at": now, "status": result.get("status"),
                "resolution": result.get("resolution"),
                "states": result.get("states"),
                "evaluation": {
                    "question_resolved": resolved,
                    "recommendation": (result.get("evaluation") or {}).get("recommendation"),
                    "new_unknowns": (result.get("evaluation") or {}).get("new_unknowns"),
                }}
            if resolved:
                intent["status"] = "completed"
                intent["completed_at"] = now
                intent["updated_at"] = now
                completed = list(state.self_state.get("completed_questions") or [])
                state.self_state["completed_questions"] = (
                    completed + [goal.text])[-50:]
            else:
                # The same question stays open; the adapted plan is what the
                # next evaluation will read.  No automatic new plan is created.
                intent["status"] = "pending"
                intent["updated_at"] = now
                intent["unresolved_at"] = now
                if result.get("identity_blocked"):
                    intent["blocked_reason"] = (
                        "identity confirmation needs a new independent observation")
        outcomes = list(state.self_state.get("research_outcomes") or [])
        outcomes.append({
            "at": now, "goal_id": goal.goal_id, "kind": goal.kind,
            "topic": goal.topic, "plan_id": result.get("plan_id"),
            "plan_version": result.get("plan_version"),
            "run_id": result.get("run_id"),
            "execution_status": result.get("status"),
            "resolution": result.get("resolution"),
            "question_resolved": resolved,
            "states": result.get("states"),
            "recommendation": (result.get("evaluation") or {}).get("recommendation"),
            "conflict": result.get("conflict"),
        })
        state.self_state["research_outcomes"] = outcomes[-30:]
        lifecycle = dict(state.self_state.get("research_plan_lifecycle") or {})
        outcome_status = str(result.get("status") or "")
        if (not resolved and outcome_status in (
                "plan_proposed", "plan_failed", "plan_blocked",
                "plan_evidence_found")):
            prior = dict(lifecycle.get(goal.goal_id) or {})
            proposed_only = outcome_status == "plan_proposed"
            lifecycle[goal.goal_id] = {
                "status": ("deferred_no_new_evidence" if proposed_only
                           else "deferred_after_failure"),
                "plan_id": result.get("plan_id"),
                "plan_version": result.get("plan_version"),
                "run_count": int(prior.get("run_count") or 0) + 1,
                "last_inference_id": (result.get("states") or {}).get(
                    "inference_proposed"),
                "premise": goal_premise_signature(goal),
                "last_run_at": now,
                "next_retry_after": now + (6 * 3600 if proposed_only else 1800),
                "reason": (f"{outcome_status} without accepted knowledge; "
                           "retry only after premise change or window"),
            }
        else:
            lifecycle.pop(goal.goal_id, None)
        state.self_state["research_plan_lifecycle"] = dict(
            list(lifecycle.items())[-60:])
        state.save(self.state_path)

    def step(self) -> dict[str, Any]:
        self.iteration += 1
        self._decision_id = uuid.uuid4().hex
        if hasattr(self,"cirp10"):
            return self.cirp10.step(self)
        if getattr(self,"inquiry09",False):
            from .inquiry09 import cycle
            return cycle(self)
        if getattr(self,"continuous08",False):
            from .continuity import cycle
            return cycle(self)
        if getattr(self,"public_reader",None) is not None:
            from world01 import public_step
            return public_step(self)
        if getattr(self,"habitat_sd",None) is not None:
            from .practice03 import discovery_step
            if self.user_present():return dict(status="deferred_user_active")
            return discovery_step(self,*self.habitat_sd)
        if getattr(self,"table03",None) is not None:
            from .practice03 import execute
            if self.user_present():
                return dict(status="deferred_user_active")
            return execute(self,*self.table03)
        goal, reason = self.choose()
        pre_candidates = list(self._last_ranking)
        if goal is None and reason != "user_active":
            if self._propose_questions():
                goal, reason = self.choose()
        if goal is None:
            explanation = self.wait_explanation()
            # A WAIT is only legitimate when the blocking condition is named and
            # a wake-up condition exists; it is not an empty-candidate exit.
            record = {"step": self.iteration, "action": "WAIT",
                      "reason": reason, "wait": explanation,
                      "wait_s": explanation.get("next_wake_in"),
                      "time": time.time()}
            try:
                if self.session.unified is not None:
                    state = self.session.unified
                    self.session.memory.record_decision(
                        step=state.step,
                        state={"step":state.step, "subject_id":state.subject_id, "decision":self._decision_id, "self_state":{"last":state.self_state.get("prospection_v1",{}).get("last")}},
                        need=state.need_state.to_dict(),
                        affect=state.affect_state.to_dict(),
                        candidates=pre_candidates, chosen={}, reason=reason,
                        qwen_used=False, result=record, concept_ids=[])
                    state.self_state["last_wait"] = {
                        "reason": reason, "time": time.time(),
                        "blocking": explanation.get("blocking"),
                        "next_wake_in": explanation.get("next_wake_in")}
            except Exception as exc:
                self._trace("decision_record_error", error=f"{type(exc).__name__}: {exc}")
            self.history.append(record)
            self.history = self.history[-(self.max_steps or 128):]
            self._trace("outcome", **record)
            return record
        if goal.kind == "general":
            self._set_intent(goal, "selected", decision_id=self._decision_id,
                             selected_at=time.time())
        self._trace("dispatch", goal_id=goal.goal_id, kind=goal.kind,
                    path=("research_plan:" + goal.kind)
                    if goal.kind in RESEARCH_KINDS else goal.kind)
        if goal.kind == "general":
            self._set_intent(goal, "dispatched", dispatch_id=self._decision_id,
                             dispatched_at=time.time())
        started = time.monotonic()
        from .proposal import ActionArbitrator
        # Autonomous operations have dedicated handlers; the arbiter authorizes
        # the shared category only. Device grants remain checked in the handler.
        category = ("dialogue" if goal.kind in {"association","share","social_loop"}
                    else "observe" if goal.kind in {"observe","inspect_visual","listen_audio",
                    "perceive_continuous","analyze_keyframe"} else "memory_read")
        arbiter = getattr(self.session,"arbitrator",None) or ActionArbitrator()
        gate = arbiter.evaluate([category])[0]
        self._trace("arbitration", goal_id=goal.goal_id, category=category, allowed=gate.allowed)
        if not gate.allowed:
            result = {"status":"action_blocked","reason":gate.reason}
            qwen_used = False
        elif goal.kind == "reconcile":
            from .long02 import reconcile
            result=reconcile(self.session.unified,goal)
            qwen_used=False
        elif goal.kind == "calibrate":
            from .forecast01 import calibrate
            result=calibrate(self.session,goal)
            qwen_used=False
        elif goal.kind == "form_question":
            before = self.qwen_calls
            generated = self._propose_questions()
            result = {"status":"questions_proposed" if generated else "no_proposal", "count":len(generated)}
            qwen_used = False  # already charged by _propose_questions
        elif goal.kind == "hold":
            result = {"status":"waiting", "action":{"kind":"WAIT"}}
            qwen_used = False
        elif goal.kind in ("association","share","social_loop"):
            from .prospection import bank
            self.session._communication_selected = True
            self.session._loop_target = goal.goal_id
            try:
                if goal.kind == "social_loop":
                    result = self.session.think_from_social_loop()
                elif goal.kind == "association":
                    result = self.session.think_associatively()
                else:
                    message = self.session.maybe_proactive(bank(self.session.unified).pop("share"))
                    result = {"message":message,"status":"shared" if message else "withheld"}
                result = result or {"status":"no_expression"}
                qwen_used = bool((result.get("message") or {}).get("llm_request_id"))
            finally:
                self.session._communication_selected = False
        elif goal.kind in RESEARCH_KINDS:
            # Every research kind uses the same executor, which in turn calls
            # the dedicated capability for that kind.
            result = self._execute_research_goal(goal)
            qwen_used = bool(result.get("qwen_used"))
            if (qwen_used and result.get("concept_id")
                    and goal.signals.get("visual_object_id")):
                self.session.memory.link_visual_concept(
                    goal.signals["visual_object_id"], result["concept_id"])
        elif goal.kind == "rest":
            with self.session.lock:
                result = self.session.rest()
            qwen_used = False
        elif goal.kind == "observe":
            with self.session.lock:
                result = self.session.observe()
            qwen_used = False
        elif goal.kind == "world_review":
            with self.session.lock:
                result = self.session.review_world_hypothesis(goal.signals["pair"])
            qwen_used = False
        elif goal.kind == "question":
            with self.session.lock:
                result = self.session.investigate_question(
                    str((goal.signals.get("question") or {}).get("question_id")))
            qwen_used = False
        elif goal.kind == "experience_problem":
            with self.session.lock:
                result = self.session.investigate_experience(
                    str((goal.signals.get("problem") or {}).get("problem_id")))
            qwen_used = False
        elif goal.kind == "develop_capability":
            with self.session.lock:
                need = goal.signals.get("need") or {}
                if need.get("design_origin") == "subject_open_need":
                    result = self.session.self_development.run_open_design(need)
                elif need.get("capability") == "cross_modal_source_assessor":
                    result = self.session.self_development.run_experience_cycle(need)
                else:
                    result = self.session.self_development.run_cycle(need)
            qwen_used = True
        elif goal.kind == "analyze_keyframe":
            with self.session.lock:
                result = self.session.visual_analyze_keyframe()
            qwen_used = False
        elif goal.kind == "stop_perception":
            result = self.session.stop_continuous_streams()
            qwen_used = False
        elif goal.kind == "perceive_continuous":
            result = self.session.start_continuous_streams(
                seconds=0,
                camera=bool(goal.signals.get("camera")),
                microphone=bool(goal.signals.get("microphone")),
                reason="Subject selected continuous perception")
            qwen_used = False
        elif goal.kind == "listen_audio":
            audio = getattr(self.session, "audio", None)
            if audio is None or not getattr(audio, "standing_consent", False):
                result = {"status": "audio_blocked",
                          "reason": "microphone standing consent is off"}
            else:
                if not audio.status().get("session_active"):
                    audio.start_session(seconds=5,
                                        reason="subject-selected listening")
                with self.session.lock:
                    result = self.session.audio_observe(
                        seconds=float(goal.signals.get("max_seconds") or 3),
                        reason=str(goal.reason))
            qwen_used = False
        elif goal.kind == "inspect_visual":
            visual_intent_id = str(goal.signals.get("intent_id") or "")
            if visual_intent_id:
                self.session.memory.update_visual_intent(
                    visual_intent_id, status="selected",
                    decision_id=self._decision_id, goal_id=goal.goal_id,
                    subject_decision="selected_for_observation")
            with self.session.lock:
                result = self.session.visual_observe(
                    analyze=True, decision_id=self._decision_id,
                    goal_id=goal.goal_id,
                    target_concept=str(goal.signals.get("target_concept") or ""),
                    expected_attributes=list(
                        goal.signals.get("expected_attributes") or []),
                    expected_relations=list(
                        goal.signals.get("expected_relations") or []),
                    expected_change=str(goal.signals.get("expected_change") or ""),
                    prediction_rationale=str(
                        goal.signals.get("prediction_rationale") or ""),
                    contrary_observation=str(
                        goal.signals.get("contrary_observation") or ""))
            qwen_used = False
            if visual_intent_id:
                visual_status = str(result.get("status") or "")
                if visual_status == "semantic_observation":
                    intent_status = "completed"
                elif visual_status in ("observation_unavailable", "capture_failed"):
                    intent_status = "blocked"
                else:
                    intent_status = "deferred"
                self.session.memory.update_visual_intent(
                    visual_intent_id, status=intent_status,
                    attempts=1,
                    blocked_reason=(str(result.get("reason") or "")
                                    if intent_status == "blocked" else ""),
                    evidence_reference=str(
                        result.get("prediction_id") or ""))
        elif goal.kind == "visual_link":
            with self.session.lock:
                result = self.session.visual_link(str(goal.signals.get("entity_id")
                                                      or goal.topic))
            qwen_used = False
        else:
            with self.session.lock:
                result = self.session.internal_turn(goal.text, use_llm=goal.use_llm,
                                                    topic=goal.topic, question=goal.text)
            qwen_used = (goal.use_llm and
                         str((self.session.last_executive or {}).get("language_mode")) == "llm")
        if qwen_used:
            self.qwen_calls += 1
            self.qwen_calls_window += 1
        self.used_goals.add(goal.goal_id)
        if self.session.unified is not None:
            state = self.session.unified
            status = str(result.get("status") or result.get("source") or "unknown")
            concepts = {str(c["concept_id"]): c for c in self.session.memory.concepts()}
            gaps = {str(g["gap_id"]): g for g in self.session.memory.knowledge_gaps()}
            premise = (getattr(self, "_selected_premise", "")
                       or self._premise(goal, concepts, gaps))
            infra_error = status in ("qwen_error", "no_qwen", "no_source_passages",
                                     "deferred_by_executive", "unknown_concept",
                                     "empty_document", "no_new_context",
                                     "no_grounded_claims", "transfer_no_support",
                                     "transfer_conflict", "transferred_partial",
                                     "transfer_mapped", "no_source",
                                     "source_without_concept")
            self._note_attempt(goal, status, premise, counts=not infra_error)
            if status.endswith(("_failed","_blocked","_unavailable")):
                state.self_state.setdefault("capability_failures",{})[goal.kind] = dict(
                    time=time.time(),status=status,error=str(result.get("error",""))[:300])
            from .prospection import finish, bank
            state.need_state.update(resource_cost=min(1,(time.monotonic()-started)/max(1,self.interval_s)),
                                    dt=0, relax=0)
            settled = finish(self.session,self._plan,status,started,self._decision_id)
            if self._paired:
                from .prospection import log
                log(self.session,"controlled",decision=self._decision_id,paired=self._paired,
                    settled=settled, category=category, allowed=gate.allowed)
            if goal.kind != self._baseline.kind:
                bank(state)["contrast"] = dict(id=self._decision_id, chosen=goal.kind,
                                               baseline=self._baseline.kind)
            state.step = self.runtime.adapter.subject.clock.step if hasattr(self.runtime,"adapter") else state.step
            if (goal.kind not in RESEARCH_KINDS and goal.kind not in ("hold","share","association","social_loop","form_question","calibrate")
                    and not infra_error and not any(t in status for t in ("failed","blocked","unavailable","error","deferred"))):
                # Non-plan capabilities keep the old bookkeeping.  Plan
                # execution already separated execution from resolution in
                # `_apply_plan_outcome`.
                pending = list(state.self_state.get("pending_learning_questions") or [])
                for intent in pending:
                    if (str(intent.get("question")) == goal.text
                            or str(intent.get("topic")) == goal.topic):
                        intent["status"] = "completed"
                        intent["completed_at"] = time.time()
                        intent["updated_at"] = time.time()
                        intent["result_status"] = status
                        intent["outcome_summary"] = str(result.get("reply")
                                                        or result.get("status") or "")[:300]
                        intent["decision_id"] = self._decision_id
                state.self_state["pending_learning_questions"] = pending
                state.self_state["completed_questions"] = (
                    list(state.self_state.get("completed_questions") or []) + [goal.text])[-50:]
                state.save(self.state_path)
        record = {
            "step": self.iteration, "action": result.get("action", {}).get("kind"),
            "goal": goal.to_dict(), "reason": reason,
            "reply": result.get("reply"), "event_id": result.get("event_id"),
            "source": result.get("source"), "qwen_calls": self.qwen_calls,
            "qwen_used": qwen_used,
            "error": result.get("error"),
            "status": result.get("status"),
            "result": result,
            "time": time.time(),
        }
        try:
            concept_ids = ([result["concept_id"]] if result.get("concept_id") else [])
            if self.session.unified is not None:
                state = self.session.unified
                self.session.memory.record_decision(
                    step=state.step, state={"step":state.step, "subject_id":state.subject_id, "decision":self._decision_id, "self_state":{"last":state.self_state.get("prospection_v1",{}).get("last")}},
                    need=state.need_state.to_dict(), affect=state.affect_state.to_dict(),
                    candidates=pre_candidates + [goal.to_dict()],
                    chosen=goal.to_dict(), reason=reason, qwen_used=qwen_used,
                    result=result, concept_ids=concept_ids)
        except Exception as exc:
            self._trace("decision_record_error", error=f"{type(exc).__name__}: {exc}")
        self.history.append(record)
        self.history = self.history[-(self.max_steps or 128):]
        if self.session.unified is not None:
            if goal.kind not in ("hold","share","association","social_loop") and (result.get("statement") or result.get("reply") or result.get("belief")):
                bank(state)["share"] = {"goal":goal.to_dict(),"result":result,"status":status}
            state.save(self.state_path)
        self._trace("outcome", **record, concept_id=result.get("concept_id"))
        return record

    def run(self) -> list[dict[str, Any]]:
        while True:
            if self.paused():
                self.history.append({"step": self.iteration,
                                     "action": "PAUSED", "reason": "pause_file"})
                break
            if self.max_steps and self.iteration >= self.max_steps:
                break
            record = self.step()
            if self.interval_s <= 0:
                continue
            # While every candidate is cooling down, sleep until the earliest
            # retry instead of spinning on the same blocked set.
            wait = self.interval_s
            if record.get("wait_s"):
                wait = min(self.interval_s, max(1.0, float(record["wait_s"])))
            time.sleep(wait)
        if self.session.unified is not None:
            self.session.unified.save(self.state_path)
        return self.history

