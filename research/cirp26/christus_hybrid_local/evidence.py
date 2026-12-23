"""Evidence packet for grounded answers.

The bundle is compact and token-budgeted. It excludes question-like user turns,
separates user_reported from verified knowledge, and surfaces conflicts instead
of silently choosing a value.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable

from .memory import LongTermMemory, _normalize_status

EVIDENCE_STATUSES = {
    "user_reported", "directly_observed", "externally_verified",
    "corrected", "disputed", "document_reported",
}
QUESTION_RE = re.compile(r"[?？]\s*$|什么|怎么|为什么|哪|谁|多少|是否|吗\s*$")
PERSONAL_RE = re.compile(r"我的|我|刚才|记住|这个|项目|编号|口令|名字|颜色|谁|哪一")


def is_personal_query(text: str) -> bool:
    raw = str(text).strip()
    return bool(PERSONAL_RE.search(raw))



def subject_key(text: str) -> str:
    low = re.sub(r"\s+", "", str(text)).strip().lower()
    low = re.sub(r"^(请记住|记住|注意|请告诉我|告诉我|请问)[:：]?", "", low)
    # Prefer the phrase immediately before a declarative "是/为/叫/等于".
    m = re.search(r"([\u4e00-\u9fffA-Za-z0-9_\-]{1,30})(?:是(?!否)|为|叫|等于)", low)
    if m:
        low = m.group(1)
    low = re.sub(r"的(编号|名字|名称|值|内容|信息|颜色)$", "", low)
    low = re.sub(r"(是什么|是多少|是啥|叫什么|吗|呢|请告诉我)", "", low)
    low = re.sub(r"[?？。.!！]+$", "", low)
    return low[:80]


def extract_value(claim: str) -> str | None:
    # Use a declarative copula, not a colon that may separate "请记住：".
    matches = re.findall(r"(?:是(?!否)|为|叫|等于)\s*([^\s。；;!?！？]+)", claim.strip())
    if not matches:
        return None
    value = matches[-1].strip()
    if value in {"什么", "谁", "哪", "多少", "怎么", "为什么", "啥"}:
        return None
    return value[:80] or None


def is_question_like(text: str) -> bool:
    """A pure question is not a fact. A mixed statement+question is kept."""
    raw = str(text).strip()
    if not QUESTION_RE.search(raw):
        return False
    m = re.search(r"(?:是(?!否)|为|叫|等于)\s*([^\s。；;!?！？]+)", raw)
    if m and m.group(1) not in {"什么", "谁", "哪", "多少", "怎么", "为什么", "啥"}:
        return False
    return True


@dataclass
class EvidenceItem:
    evidence_id: str
    memory_id: str
    subject_key: str
    claim: str
    value: str | None
    status: str
    source: str
    confidence: float
    protected: bool
    conflicts_with: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "evidence_id": self.evidence_id,
            "memory_id": self.memory_id,
            "subject_key": self.subject_key,
            "claim": self.claim,
            "value": self.value,
            "status": self.status,
            "source": self.source,
            "confidence": round(float(self.confidence), 3),
            "protected": self.protected,
            "conflicts_with": list(self.conflicts_with),
            "meta": dict(self.meta),
        }

    def prompt_line(self) -> str:
        conflict = f" conflict={','.join(self.conflicts_with)}" if self.conflicts_with else ""
        return (f"[{self.evidence_id}] status={self.status} source={self.source} "
                f"subject={self.subject_key} value={self.value or '-'}{conflict}\n"
                f"  claim: {self.claim}")


@dataclass
class ConflictGroup:
    subject_key: str
    evidence_ids: list[str]
    values: list[str]


@dataclass
class EvidenceBundle:
    query: str
    subject_key: str
    personal: bool = False
    query_type: str = "open_knowledge"
    items: list[EvidenceItem] = field(default_factory=list)
    conflicts: list[ConflictGroup] = field(default_factory=list)
    dropped_memory_ids: list[str] = field(default_factory=list)
    prompt_text: str = ""
    prompt_tokens: int = 0
    token_source: str = "unknown"

    def as_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "subject_key": self.subject_key,
            "personal": self.personal,
            "query_type": self.query_type,
            "items": [i.as_dict() for i in self.items],
            "conflicts": [{"subject_key": c.subject_key, "evidence_ids": c.evidence_ids,
                           "values": c.values} for c in self.conflicts],
            "dropped_memory_ids": self.dropped_memory_ids,
            "prompt_text": self.prompt_text,
            "prompt_tokens": self.prompt_tokens,
            "token_source": self.token_source,
        }


class EvidenceBuilder:
    def __init__(self, memory: LongTermMemory, *, token_counter: Callable[[str], int] | None = None,
                 max_items: int = 6, max_prompt_tokens: int = 640):
        self.memory = memory
        self.token_counter = token_counter
        self.max_items = int(max_items)
        self.max_prompt_tokens = int(max_prompt_tokens)

    def build(self, query: str) -> EvidenceBundle:
        key = subject_key(query).lower()
        bundle = EvidenceBundle(query=query, subject_key=key,
                                personal=is_personal_query(query),
                                query_type="personal_fact" if is_personal_query(query)
                                else "open_knowledge")
        raw = self.memory.retrieve(query, k=max(12, self.max_items * 2), affect=None)
        items: list[EvidenceItem] = []
        for m in raw:
            status = _normalize_status(str(m.get("status")))
            text = str(m.get("text", "")).strip()
            if not text:
                continue
            if is_question_like(text) and (m.get("kind") == "episodic" or m.get("source")=="user"):
                bundle.dropped_memory_ids.append(str(m["memory_id"]))
                continue
            if status not in EVIDENCE_STATUSES:
                bundle.dropped_memory_ids.append(str(m["memory_id"]))
                continue
            memory_key = str(m.get("subject_key") or subject_key(text)).lower()
            if key and memory_key and not (key in memory_key or memory_key in key):
                # Keep semantically retrieved evidence, but lower priority below.
                pass
            if status == "document_reported" and text.startswith("[source_file="):
                # The provenance header is long; keeping it in the claim hides
                # the actual sentence from the prompt budget.
                text = re.sub(r"^\[source_file=.*?\]\s*", "", text, flags=re.S)
                text = re.sub(r"<!--.*?-->", "", text, flags=re.S).strip()
            claim = text if len(text) <= 220 else text[:217] + "..."
            items.append(EvidenceItem(
                evidence_id="", memory_id=str(m["memory_id"]),
                subject_key=memory_key, claim=claim, value=extract_value(claim),
                status=status, source=str(m.get("source") or "unknown"),
                confidence=float(m.get("confidence") or 0.0),
                protected=bool(m.get("protected")),
            ))

        # Exact-subject and protected first; keep a small number of items.
        exact = [i for i in items if key and (key == i.subject_key or key in i.subject_key
                                              or i.subject_key in key)]
        if exact:
            items = exact
            if any(i.status == "document_reported" for i in items):
                bundle.query_type = "document_grounded"
        else:
            # No subject-name match, but an ingested document may still answer
            # the question. Dropping every item here made document knowledge
            # invisible for ordinary factual questions.
            documents = self.memory.document_context(
                query, limit=self.max_items, concept_name=bundle.subject_key or "")
            if documents:
                items = [EvidenceItem(
                    evidence_id="", memory_id=str(d["memory_id"]),
                    subject_key=str(d.get("section") or key or "document"),
                    claim=str(d.get("passage") or "")[:220], value=None,
                    status="document_reported", source="document",
                    confidence=float(d.get("confidence") or 0.7),
                    protected=True,
                    meta={"score": d.get("score"), "section": d.get("section"),
                          "score_breakdown": d.get("score_breakdown"),
                          "intent": d.get("intent")})
                         for d in documents if str(d.get("passage") or "").strip()]
                bundle.query_type = "document_grounded"
            else:
                # No subject match and no source passage: do not inject
                # unrelated memories just because they share a character.
                bundle.dropped_memory_ids.extend(i.memory_id for i in items)
                items = []
        # Concepts are a separate store from memory rows; without this step a
        # visual object's concept (and its source) never reaches the prompt, even
        # when the user names the object. Visual labels act as retrieval aliases.
        try:
            concepts = self.memory.knowledge_context(query, limit=2)
        except Exception:
            concepts = []
        for ctx in concepts:
            aliases = [str(a) for a in (ctx.get("aliases") or []) if a]
            alias_hit = any(a in query or query in a for a in aliases)
            if items and not alias_hit:
                # Found by concept search but not injected: record the retrieval
                # stage honestly instead of pretending it reached the prompt.
                try:
                    self.memory.record_knowledge_use(query, [ctx], stage="retrieved")
                except Exception:
                    pass
                continue
            parts = [f"概念：{ctx.get('name')}（{ctx.get('status')}）"]
            if ctx.get("summary"):
                parts.append(f"定义：{ctx['summary']}")
            if ctx.get("attributes"):
                parts.append("属性：" + "；".join(ctx["attributes"][:4]))
            for visual in (ctx.get("visual") or [])[:1]:
                parts.append(
                    f"视觉关联：{visual.get('label')}（候选关联，link_status="
                    f"{visual.get('link_status')}，uncertainty={visual.get('uncertainty')}）；"
                    f"可见属性：{'、'.join(visual.get('attributes') or [])}"
                    f"；observation={visual.get('observation_id')}")
            for source in (ctx.get("sources") or [])[:1]:
                parts.append(f"来源：{source.get('url')}（{source.get('license')}；"
                             f"document={source.get('document')}；sha256={str(source.get('sha256'))[:12]}）")
            for inference in (ctx.get("inferences") or [])[:1]:
                parts.append(f"相关推论（{inference.get('support')}，不是已验证事实）："
                             f"{str(inference.get('content'))[:160]}")
            parts.append("注意：视觉标签与概念的链接是候选，不是已确认事实。")
            claim = "\n".join(parts)
            items.append(EvidenceItem(
                evidence_id="", memory_id="",
                subject_key=(aliases[0] if aliases else str(ctx.get("name"))),
                claim=claim[:900], value=None,
                status=("document_reported"
                        if str(ctx.get("status")) == "document_reported" else "model_inferred"),
                source="concept+visual", confidence=0.9, protected=True,
                meta={"concept_id": ctx.get("concept_id"),
                      "concept_name": ctx.get("name"),
                      "summary": ctx.get("summary"),
                      "attributes": ctx.get("attributes"),
                      "aliases": aliases,
                      "link": ctx.get("link"),
                      "sources": ctx.get("sources"),
                      "gap": ctx.get("gap")}))
            bundle.query_type = "document_grounded"

        items.sort(key=lambda i: (0 if (key and key in i.subject_key) else 1,
                                  0 if i.protected else 1,
                                  -i.confidence))
        provider = getattr(self.memory,"transition_evidence",None)
        trace = provider(query) if callable(provider) else None
        if trace:
            items.insert(0,EvidenceItem(evidence_id="",memory_id=trace["reference"],
                subject_key="自主行动结果",claim=trace["claim"],value=None,
                status="directly_observed",source="decision_log",confidence=1.,
                protected=False,meta=trace))
            bundle.query_type = "decision_log"
        items = items[: self.max_items]
        for n, item in enumerate(items, 1):
            item.evidence_id = f"E{n}"

        # Conflict groups: same subject key, distinct extracted values.
        groups: dict[str, list[EvidenceItem]] = {}
        for item in items:
            if item.value is not None:
                groups.setdefault(item.subject_key, []).append(item)
        for subject, group in groups.items():
            values = sorted({i.value for i in group if i.value})
            if len(values) > 1:
                ids = [i.evidence_id for i in group]
                bundle.conflicts.append(ConflictGroup(subject, ids, values))
                for item in group:
                    item.conflicts_with = [x for x in ids if x != item.evidence_id]

        # Token-budgeted prompt: protected evidence is never dropped.
        kept: list[EvidenceItem] = []
        for item in items:
            candidate = kept + [item]
            text = self._render(candidate, bundle.conflicts)
            count, source = self._count(text)
            if count <= self.max_prompt_tokens or item.protected or not kept:
                kept = candidate
                bundle.prompt_tokens = count
                bundle.token_source = source
            else:
                bundle.dropped_memory_ids.append(item.memory_id)
        bundle.items = kept
        bundle.prompt_text = self._render(kept, bundle.conflicts)
        if self.token_counter is not None:
            bundle.prompt_tokens, bundle.token_source = self._count(bundle.prompt_text)
        return bundle


    def _count(self, text: str) -> tuple[int, str]:
        if self.token_counter is None:
            return max(1, len(text) // 3), "fallback_chars_div_3"
        try:
            return int(self.token_counter(text)), "llama.cpp/tokenize"
        except Exception:
            return max(1, len(text) // 3), "fallback_chars_div_3"

    def _render(self, items: list[EvidenceItem], conflicts: list[ConflictGroup]) -> str:
        lines = ["[EVIDENCE] 只允许依据以下证据回答；没有证据就明确说不知道。"]
        lines.extend(item.prompt_line() for item in items)
        if conflicts:
            lines.append("[CONFLICTS]")
            for c in conflicts:
                lines.append(f"subject={c.subject_key} values={c.values} ids={c.evidence_ids}")
        return "\n".join(lines)


def record_concept_use(memory, query: str, bundle: EvidenceBundle, reply: str) -> None:
    """Record `injected` / `referenced` for concept evidence actually in the prompt.

    `applied` is deliberately not inferred here: using a concept name in an answer
    is not independent verification.
    """
    for item in (bundle.items if bundle is not None else []):
        if item.source != "concept+visual":
            continue
        meta = item.meta or {}
        names = [str(meta.get("concept_name") or "")] + [
            str(alias) for alias in (meta.get("aliases") or [])]
        cited = any(name and name in reply for name in names)
        if not cited:
            attrs = str(item.claim or "").split("属性：")[-1].split("；")[:4]
            cited = any(len(attr) >= 6 and attr[:24] in reply for attr in attrs)
        stage = "injected"
        if cited:
            stage = "mentioned"
        # `evidence_used`: a concrete span of the answer is supported verbatim by
        # the evidence claim (deterministic overlap, not model self-report).
        claim = str(item.claim or "")
        reply_text = re.sub(r"^根据记录（[^）]*）：", "", str(reply or "")).strip()
        spans = [part.strip() for part in re.split(r"[。\n；;]", reply_text)
                 if len(part.strip()) >= 10]
        for span in spans:
            needle = span[:24]
            if needle and needle in claim:
                stage = "evidence_used"
                break
        try:
            memory.record_knowledge_use(query, [meta], stage=stage,
                                        inference=str(reply or "")[:500])
        except Exception:
            continue
