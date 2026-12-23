"""Token counting and Subject-side grounding validation."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any
from urllib.request import Request, urlopen

from .evidence import EvidenceBundle, EvidenceItem


class TokenCounterError(RuntimeError):
    pass


class LlamaTokenCounter:
    """Use llama.cpp /tokenize so prompt budgets match the actual runtime."""

    def __init__(self, engine: Any):
        self.engine = engine
        self._cache: dict[str, int] = {}
        self.last_source = "unknown"

    def count(self, text: str) -> int:
        if text in self._cache:
            return self._cache[text]
        request = Request(
            self.engine.url + "/tokenize",
            json.dumps({"content": text}, ensure_ascii=False).encode("utf-8"),
            {"Content-Type": "application/json; charset=utf-8"},
        )
        try:
            with urlopen(request, timeout=10) as response:
                payload = json.load(response)
            tokens = payload.get("tokens")
            if not isinstance(tokens, list):
                raise TokenCounterError("tokenize response has no token list")
            self.last_source = "llama.cpp/tokenize"
            self._cache[text] = len(tokens)
            return len(tokens)
        except Exception as error:
            raise TokenCounterError(f"tokenize failed: {error}") from error

    def __call__(self, text: str) -> int:
        return self.count(text)


SALIENT_PATTERNS = [
    re.compile(r"\b[A-Z]{2,}[-_]?\d+\b"),        # BLUE-7, ID-42
    re.compile(r"\b[A-Za-z]{1,5}[-_]\d+\b"),     # B-2, A-1
    re.compile(r"\b\d{3,}\b"),                    # 123456
    re.compile(r"[\"“]([^\"”]{2,40})[\"”]"),       # quoted strings
]


def salient_tokens(text: str) -> list[str]:
    found: list[str] = []
    for pattern in SALIENT_PATTERNS:
        for match in pattern.findall(text or ""):
            value = match if isinstance(match, str) else str(match)
            if value and value not in found:
                found.append(value)
    return found


def content_tokens(text: str) -> set[str]:
    low = str(text).lower()
    chars = set(re.findall(r"[\u4e00-\u9fff]", low))
    words = set(re.findall(r"[a-z0-9_]{2,}", low))
    return chars | words


@dataclass
class GroundingResult:
    ok: bool
    grounding: str
    reason: str
    unsupported_tokens: list[str] = field(default_factory=list)
    used_evidence_ids: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok, "grounding": self.grounding, "reason": self.reason,
            "unsupported_tokens": self.unsupported_tokens,
            "used_evidence_ids": self.used_evidence_ids,
        }


class GroundingValidator:
    def __init__(self, *, allow_unknown: bool = True):
        self.allow_unknown = allow_unknown

    def validate(self, response: Any, bundle: EvidenceBundle) -> GroundingResult:
        reply = str(getattr(response, "reply", "") or "")
        grounding = str(getattr(response, "grounding", "unknown") or "unknown")
        used = [str(x) for x in (getattr(response, "used_evidence_ids", []) or [])]
        valid_ids = {item.evidence_id for item in bundle.items}
        if grounding not in {"answered_from_evidence", "unknown", "conflict", "open_knowledge"}:
            return GroundingResult(False, grounding, "invalid grounding enum", used_evidence_ids=used)
        if grounding == "open_knowledge":
            if bundle.items or bundle.conflicts:
                return GroundingResult(False, grounding,
                                       "open knowledge cannot be used when evidence exists",
                                       used_evidence_ids=used)
            if bundle.personal:
                return GroundingResult(False, grounding,
                                       "personal query requires evidence, not open knowledge",
                                       used_evidence_ids=used)
            return GroundingResult(True, grounding, "open knowledge, no personal evidence",
                                   used_evidence_ids=used)
        if grounding == "unknown":
            if not self.allow_unknown and not bundle.items:
                return GroundingResult(False, grounding, "unknown not allowed", used_evidence_ids=used)
            evidence_text = " ".join(
                f"{item.claim} {item.value or ''}" for item in bundle.items).lower()
            unsupported = [token for token in salient_tokens(reply)
                           if token.lower() not in evidence_text]
            if unsupported:
                return GroundingResult(False, grounding,
                                       f"unknown answer contains unsupported tokens: {unsupported}",
                                       unsupported_tokens=unsupported,
                                       used_evidence_ids=used)
            return GroundingResult(True, grounding, "explicit unknown", used_evidence_ids=used)
        if grounding == "conflict":
            if not bundle.conflicts:
                return GroundingResult(False, grounding, "conflict claimed without conflict group",
                                       used_evidence_ids=used)
            if not re.search(r"冲突|矛盾|无法确认|不知道", reply):
                return GroundingResult(False, grounding, "conflict answer does not state uncertainty",
                                       used_evidence_ids=used)
            return GroundingResult(True, grounding, "conflict acknowledged", used_evidence_ids=used)
        # answered_from_evidence
        if not bundle.items:
            return GroundingResult(False, grounding, "no evidence available",
                                   used_evidence_ids=used)
        if not used:
            return GroundingResult(False, grounding, "no used_evidence_ids",
                                   used_evidence_ids=used)
        unknown_ids = [x for x in used if x not in valid_ids]
        if unknown_ids:
            return GroundingResult(False, grounding, f"unknown evidence ids: {unknown_ids}",
                                   used_evidence_ids=used)
        if bundle.conflicts:
            return GroundingResult(False, grounding,
                                   "evidence conflict requires conflict/unknown grounding",
                                   used_evidence_ids=used)
        used_items = [item for item in bundle.items if item.evidence_id in used]
        evidence_text = " ".join(
            f"{item.claim} {item.value or ''}" for item in used_items).lower()
        unsupported = [token for token in salient_tokens(reply)
                       if token.lower() not in evidence_text]
        if unsupported:
            return GroundingResult(False, grounding,
                                   f"unsupported salient tokens: {unsupported}",
                                   unsupported_tokens=unsupported,
                                   used_evidence_ids=used)
        # A cited evidence ID alone is not enough: the reply must share a claim
        # value or at least two content tokens with the cited evidence.
        values = [item.value for item in used_items if item.value]
        value_supported = any(v.lower() in reply.lower() for v in values)
        overlap = content_tokens(reply) & content_tokens(evidence_text)
        if not value_supported and len(overlap) < 2:
            return GroundingResult(False, grounding,
                                   "answer is not supported by the cited evidence",
                                   used_evidence_ids=used)
        if re.search(r"不知道|无法确认|没有相关", reply) and "不知道" in reply:
            return GroundingResult(False, grounding,
                                   "answered_from_evidence contains unknown phrasing",
                                   used_evidence_ids=used)
        return GroundingResult(True, grounding, "grounded", used_evidence_ids=used)


def evidence_prompt(bundle: EvidenceBundle) -> str:
    return bundle.prompt_text or "[EVIDENCE] 无可用证据；请明确说不知道。"
