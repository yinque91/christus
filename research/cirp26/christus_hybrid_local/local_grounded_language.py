"""Deterministic local language route used when ExecutiveController says LOCAL_ONLY.

It never starts the LLM. It uses the same EvidenceBuilder and refuses to invent.
"""
from __future__ import annotations

from typing import Any

from .evidence import EvidenceBuilder, record_concept_use


class LocalGroundedLanguage:
    name = "local-grounded-language"

    def __init__(self, memory, *, pending_provider=None):
        self.memory = memory
        self.pending_provider = pending_provider
        self.last_evidence = None

    def respond(self, text: str, *, history: list[dict], state: dict,
                knowledge: dict | None = None, profile: dict | None = None):
        bundle = EvidenceBuilder(self.memory).build(text)
        self.last_evidence = bundle
        if bundle.conflicts:
            values = "；".join(f"{c.subject_key}: {', '.join(c.values)}"
                               for c in bundle.conflicts)
            return f"根据现有记录存在冲突，我无法确认：{values}", []
        if bundle.items:
            item = bundle.items[0]
            normalized = "".join(str(text).split()).rstrip("?？")
            claim = "".join(str(item.claim or "").split()).rstrip("?？")
            if ("?" in str(text) or "？" in str(text)) and (
                    not claim or claim == normalized or normalized in claim):
                return ("这是一个需要推理的问题，不能通过复述记录来回答。"
                        "当前本地证据路由没有进行推理。"), []
            qualifier = {"user_reported": "用户报告", "directly_observed": "直接观察",
                         "externally_verified": "外部验证", "corrected": "已修正",
                         "disputed": "有争议"}.get(item.status, item.status)
            if item.status=="document_reported" and not bundle.personal:
                # Require some multi-character overlap before quoting a retrieved document.
                terms = {normalized[i:i+3] for i in range(len(normalized)-2)}
                if terms and not any(term in claim for term in terms):
                    return "我还没有找到能直接回应这句话的记录。", []
            if item.value:
                reply = f"根据记录（{qualifier}），{item.subject_key}是 {item.value}。"
            else:
                reply = f"根据记录（{qualifier}）：{item.claim}"
            record_concept_use(self.memory, text, bundle, reply)
            return reply, [item.evidence_id]
        pending = self.pending_provider() if self.pending_provider else None
        if pending:
            return f"我还在等你的确认：{pending.question}", []
        return "根据现有记录，我无法确认这一点。", []
