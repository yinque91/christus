"""LLM-backed language interface with evidence-grounded validation.

The Subject still owns the turn. This adapter builds a compact EvidenceBundle,
budgets the prompt with llama.cpp tokens, validates the answer against evidence,
and retries with the same evidence before falling back to an honest unknown.
"""
from __future__ import annotations

import hashlib
import json
import time
import uuid
from pathlib import Path
from typing import Any

from .engine import EngineError, LocalCognitiveEngine
from .evidence import EvidenceBuilder, EvidenceBundle
from .grounding import GroundingResult, GroundingValidator, LlamaTokenCounter, evidence_prompt
from .proposal import CognitiveProposal
from .schemas import (
    CognitiveRequest, CognitiveResponse, CognitiveValidationError,
)

SYSTEM = """你是 CHRISTUS 的本地认知引擎，不是主体本身。
只返回一个 JSON 对象，不要 markdown、不要代码围栏。
字段：reply（给用户的中文回答）、interpretation（当前理解）、
uncertainty（0..1）、questions、hypotheses、candidate_actions、
memory_candidates、grounding（answered_from_evidence/unknown/conflict/open_knowledge）、
used_evidence_ids（字符串数组）。
规则：事实性回答只能使用 EVIDENCE 中的内容；EVIDENCE 没有就说不知道；
如果问题是开放知识且 EVIDENCE 为空，可以使用模型已有知识，但必须
grounding=open_knowledge，且不得声称这是个人记忆或已验证事实；
不得把 user_reported 说成 externally_verified；有 CONFLICTS 时必须说冲突/无法确认；
不得提出文件、程序或外部网络操作。"""

UNKNOWN_REPLY = "根据现有记录，我无法确认这一点。我不会在没有证据时编造答案。"


class LocalCognitiveLanguage:
    name = "local-cognitive-engine"

    def __init__(self, engine: LocalCognitiveEngine, *, max_tokens: int = 512,
                 timeout: float = 240.0, token_counter: Any = None):
        self.engine = engine
        # The structured response carries reply + interpretation + arrays.  A
        # 256-token budget was routinely exhausted mid-JSON on the 9B model,
        # which produced "model did not return a JSON object" and then a silent
        # fallback (see the 2026-11-28 EngineError investigation).
        self.max_tokens = max(384, int(max_tokens))
        self.timeout = float(timeout)
        self.token_counter = token_counter
        self.last_response: CognitiveResponse | None = None
        self.last_proposal: CognitiveProposal | None = None
        self.last_error: str | None = None
        self.last_context: dict | None = None
        self.last_evidence: EvidenceBundle | None = None
        self.last_validation: GroundingResult | None = None
        self.last_retry = False
        self.last_prompt_tokens = 0
        self.last_token_source = "unknown"
        self.context_builder = None
        self.context_mode = "A2"
        self.evidence_builder: EvidenceBuilder | None = None
        self.subject_event_context = ""
        # Optional provider that returns the Subject's own structured object-
        # world evidence (occlusion predictions, outcomes, errors).  It is a
        # retrieval hook, not a model: it cannot invent a memory.
        self.world_evidence_provider = None

    def _ensure_evidence_builder(self) -> None:
        if self.evidence_builder is not None or self.context_builder is None:
            return
        if self.context_mode == "A0":
            return
        counter = self.token_counter
        if counter is None:
            counter = LlamaTokenCounter(self.engine)
        self.token_counter = counter
        self.evidence_builder = EvidenceBuilder(
            self.context_builder.memory, token_counter=counter, max_prompt_tokens=300)

    def _count(self, text: str) -> tuple[int, str]:
        if self.token_counter is None:
            return max(1, len(text) // 3), "fallback_chars_div_3"
        try:
            return int(self.token_counter(text)), "llama.cpp/tokenize"
        except Exception:
            return max(1, len(text) // 3), "fallback_chars_div_3"

    def _is_open_question(self, text: str, bundle: EvidenceBundle | None) -> bool:
        if "?" not in str(text) and "？" not in str(text):
            return False
        if bundle is None:
            return True
        if bundle.items and (bundle.personal or bundle.query_type != "open_knowledge"):
            return False
        return True

    def _open_reasoning(self, text: str, history_rows: list[dict],
                        state: dict, bundle: EvidenceBundle | None = None) -> str:
        """Reason about an open question instead of restating records."""
        memory_lines = []
        try:
            memories = self.context_builder.memory.retrieve(text, k=6)
        except Exception:
            memories = []
        if not memories:
            try:
                memories = self.context_builder.memory.by_subject_key("主体回答")[-4:]
            except Exception:
                memories = []
        recall = any(marker in str(text) for marker in
                     ("刚才", "之前", "记得", "上次", "旧观点", "你曾说"))
        for item in memories:
            value = str(item.get("text") or "").strip().replace("\n", " ")
            if value:
                memory_lines.append(
                    f"- [{item.get('status')}] {value[:420]}")
        memory_block = "\n".join(memory_lines)
        system = (
            "你是 CHRISTUS 的本地认知引擎。当前任务是开放问题推理，不是检索复述。"
            "直接回答用户的问题，不要以“根据记录/根据证据”开头，不要重复问题原句。"
            "请给出：1) 你对问题的理解；2) 两到三种可能的解释；3) 你更倾向哪一种及理由；"
            "4) 仍不确定的地方；5) 一个自然的后续问题。"
            "可以运用一般知识，但不得把一般知识说成个人经历或已验证事实；"
            "不得编造具体观察、实验数据或引用。用中文，300字以内。")
        system += "\n当前运行时实测状态（仅支持工程事实，不证明主观体验）：" + json.dumps({key: state.get(key) for key in ("subject_id", "step", "turns", "language_source", "memory")}, ensure_ascii=False)
        if memory_block:
            system += (
                "\n下面是主体自己的旧记忆，可以主动使用、联系或修正；"
                "不要把 model_inferred 当作客观事实：\n" + memory_block)
            if recall:
                system += (
                    "\n用户正在要求你回忆旧思想。请先明确提到你记录中的旧观点，"
                    "再说明现在是否仍同意；不得声称完全没有记忆。")
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": text},
        ]
        self.last_error = None
        try:
            reply = self.engine.complete(
                messages, json_mode=False, max_tokens=520,
                temperature=0.65, timeout=self.timeout)
            reply = str(reply or "").strip()
            normalized = "".join(text.split()).rstrip("?？")
            if not reply or "".join(reply.split()).rstrip("?？") == normalized:
                self.last_error = "open_reasoning_echo"
                return self._fallback("open_reasoning_echo", None)
            self.last_response = CognitiveResponse(
                interpretation="开放问题推理",
                reply=reply, uncertainty=0.55, grounding="open_knowledge")
            self.last_validation = GroundingResult(True, "open_knowledge",
                                                   "open reasoning route")
            self.last_proposal = CognitiveProposal.from_response(
                self.last_response,
                permissions=["dialogue", "ask", "memory_read"],
                memory_source="model")
            return reply
        except Exception as error:
            self.last_error = f"{type(error).__name__}: {error}"
            return self._fallback("open_reasoning_failed", None)

    def _audit_llm(self, request_id: str, status: str, messages: list[dict],
                   response: str = "", error: str = "") -> None:
        path = Path(__file__).resolve().parents[1] / "christus_platform" / "logs" / "llm_requests.jsonl"
        if "pytest" in __import__("sys").modules:
            path = path.with_name("test_llm_requests.jsonl")
        path.parent.mkdir(parents=True, exist_ok=True)
        prompt = json.dumps(messages, ensure_ascii=False)
        record = {
            "request_id": request_id,
            "time": time.time(),
            "engine": getattr(self.engine, "name", type(self.engine).__name__),
            "model": str(getattr(self.engine, "model", "")),
            "status": status,
            "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "response_sha256": hashlib.sha256(response.encode("utf-8")).hexdigest() if response else "",
            "prompt_chars": len(prompt),
            "response_chars": len(response),
            "error": error[:500],
        }
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def respond(self, text: str, *, history: list[dict], state: dict,
                knowledge: dict | None = None, profile: dict | None = None):
        self.last_error = None
        self.last_proposal = None
        self.last_response = None
        self.last_validation = None
        self.last_retry = False
        self._ensure_evidence_builder()
        history_rows = [{"role": str(m.get("role")), "text": str(m.get("text"))}
                        for m in (history or [])[-4:]]
        bundle = self.evidence_builder.build(text) if self.evidence_builder else None
        self.last_evidence = bundle
        world_evidence = ""
        if self.world_evidence_provider is not None and not (bundle and bundle.query_type=="decision_log"):
            try:
                world_evidence = str(self.world_evidence_provider(text) or "")
            except Exception:
                world_evidence = ""
        if self._is_open_question(text, bundle) and not world_evidence:
            return self._open_reasoning(text, history_rows, state, bundle), []
        if (bundle is not None and bundle.personal and not bundle.items
                and not world_evidence):
            self.last_error = "personal query without evidence"
            return self._fallback("personal_no_evidence", bundle), []
        context = self._context(text, history_rows, state, bundle)
        if world_evidence:
            # The object world is a first-class evidence source.  It replaces
            # generic memory grounding for this turn, but its provenance labels
            # stay attached to every field.
            context["object_world_evidence"] = world_evidence
            bundle = None
            self.last_evidence = None
        system_content = SYSTEM + "\n当前运行时实测状态：" + json.dumps({key: state.get(key) for key in ("subject_id", "step", "turns", "language_source", "memory")}, ensure_ascii=False)
        if self.subject_event_context and any(w in text for w in ("上次","刚才","主动","之前")):
            system_content += (
                "\n[SUBJECT_EVENT] 这是主体自己刚刚主动做过的真实事件。"
                "当用户问“上次说了什么/为什么/还有什么没解决”时，必须先引用它：\n"
                + self.subject_event_context)
        if world_evidence:
            system_content += (
                "\n[OBJECT_WORLD] 下面是主体自己保存的非语言对象记忆（含唯一ID）。"
                "回答必须引用 event_id/prediction_id；observed_* 是感知到的事实，"
                "predicted_* 和 model_update 是主体事前的猜测或学习修正，二者不能混同。"
                "若证据不足或事件不匹配，就明确说没有找到，不要用一般常识补造经历。\n"
                + world_evidence)
        messages = [
            {"role": "system", "content": system_content},
            {"role": "user", "content": json.dumps(context, ensure_ascii=False)},
        ]
        prompt_limit = max(256, int(getattr(self.engine, "context", 1024)) - self.max_tokens - 64)
        prompt_tokens, source = self._count(
            json.dumps(messages, ensure_ascii=False))
        self.last_prompt_tokens = prompt_tokens
        self.last_token_source = source
        if prompt_tokens > prompt_limit:
            # Drop history, then state; never drop evidence.
            context = self._context(text, [], {"step": state.get("step")}, bundle)
            messages[1]["content"] = json.dumps(context, ensure_ascii=False)
            prompt_tokens, source = self._count(
                json.dumps(messages, ensure_ascii=False))
            self.last_prompt_tokens = prompt_tokens
            self.last_token_source = source
        if prompt_tokens > prompt_limit:
            self.last_error = f"prompt budget exceeded: {prompt_tokens}>{prompt_limit}"
            return self._fallback("prompt_budget", bundle), []
        self.last_context = context
        request_id = "llmreq_" + uuid.uuid4().hex[:12]
        self.last_request_id = request_id
        try:
            try:
                data = self.engine.complete_json(
                    messages, max_tokens=self.max_tokens, timeout=self.timeout,
                    temperature=0.4,
                )
                response = CognitiveResponse.from_dict(data)
                self._audit_llm(request_id, "ok", messages, response.reply)
            except (EngineError, CognitiveValidationError) as first:
                self.last_error = str(first)
                self._audit_llm(request_id, "error", messages, error=str(first))
                response = self._retry_with_evidence(text, bundle)
            if bundle is not None:
                validation = GroundingValidator().validate(response, bundle)
                self.last_validation = validation
                if not validation.ok:
                    self.last_error = validation.reason
                    response = self._retry_with_evidence(text, bundle)
                    validation = GroundingValidator().validate(response, bundle)
                    self.last_validation = validation
            if bundle is not None and self.last_validation is not None and not self.last_validation.ok:
                return self._fallback("grounding", bundle), []
            self.last_response = response
            self.last_proposal = CognitiveProposal.from_response(
                response, permissions=["dialogue", "ask", "observe", "memory_read"],
                memory_source="model",
            )
            if bundle is not None:
                from .evidence import record_concept_use
                record_concept_use(self.context_builder.memory, text, bundle,
                                   response.reply)
            if bundle and bundle.query_type=="decision_log":
                return response.reply,[v.memory_id for v in bundle.items if v.evidence_id in response.used_evidence_ids]
            return response.reply, []
        except (EngineError, CognitiveValidationError, TimeoutError) as error:
            self.last_error = str(error)
            print(f"[hybrid] engine error: {error}", flush=True)
            return (f"本地认知引擎这次没有给出可用结果（{type(error).__name__}）。"
                    "主体状态已保留；我不会伪造一个回答。"), []
        except Exception as error:
            self.last_error = f"{type(error).__name__}: {error}"
            print(f"[hybrid] unexpected: {self.last_error}", flush=True)
            return ("本地认知引擎出现未预期错误；主体状态已保留，"
                    "我不会把失败伪装成回答。"), []

    def _context(self, text: str, history_rows: list[dict], state: dict,
                 bundle: EvidenceBundle | None) -> dict:
        if bundle is not None:
            task = "只依据 EVIDENCE 回答；没有证据就明确说不知道。"
            if bundle.query_type=="decision_log":
                task = "逐一说明行动记录中的实际分支、对照分支、证据编号和局限，不把未执行的分支当成真实经历。"
            if bundle.query_type == "open_knowledge" and not bundle.items and not bundle.conflicts:
                task = ("这是开放知识问题，EVIDENCE 为空；可以使用模型已有知识，"
                        "但 grounding=open_knowledge，不得声称个人记忆或已验证事实。")
            return {
                "observation": text,
                "task": task,
                "history": history_rows,
                "evidence": evidence_prompt(bundle),
                "query_type": bundle.query_type,
                "personal": bundle.personal,
                "subject_event": self.subject_event_context if bundle.query_type!="decision_log" else None,
                "conflicts": [{"subject_key": c.subject_key, "values": c.values,
                               "evidence_ids": c.evidence_ids} for c in bundle.conflicts],
                "state": {
                    "step": state.get("step"),
                    "action": state.get("action"),
                    "affect": {k: round(float(v), 3)
                               for k, v in (state.get("affect") or {}).items()},
                },
            }
        memory = state.get("memory") or {}
        return {
            "observation": text,
            "task": "回应这个人；信息不足时明确说出并最多问一个关键问题。",
            "history": history_rows,
            "affect": {k: round(float(v), 3)
                       for k, v in (state.get("affect") or {}).items()},
            "subject_event": self.subject_event_context or None,
            "state": {"step": state.get("step"), "action": state.get("action"),
                      "memory_rules": memory.get("semantic_rules"),
                      "working_items": memory.get("working_items")},
            "known_facts": _knowledge_lines(None),
        }

    def _retry_with_evidence(self, text: str, bundle: EvidenceBundle | None) -> CognitiveResponse:
        self.last_retry = True
        evidence = evidence_prompt(bundle) if bundle is not None else "[EVIDENCE] 无可用证据。"
        # A truncated first answer must be retried with *more* room, not less.
        # The old retry used 192 tokens, so a length-truncated JSON failed again
        # by construction.
        strict = [
            {"role": "system", "content":
             "只输出一个 JSON 对象，不要解释。字段："
             "{\"reply\":\"简洁中文回答，不超过120字\",\"interpretation\":\"一句话理解\","
             "\"uncertainty\":0.0,\"questions\":[],\"grounding\":\"answered_from_evidence|unknown|conflict|open_knowledge\","
             "\"used_evidence_ids\":[]}。个人事实只能来自 EVIDENCE；没有证据就回答不知道；"
             "开放知识可用 open_knowledge，但不得说成个人记忆。"},
            {"role": "user", "content": f"{evidence}\n\n问题：{text}"},
        ]
        data = self.engine.complete_json(strict, max_tokens=max(384, self.max_tokens),
                                         timeout=self.timeout, temperature=0.2)
        return CognitiveResponse.from_dict(data)

    def _fallback(self, reason: str, bundle: EvidenceBundle | None) -> str:
        self.last_error = f"grounding_fallback:{reason}"
        self.last_context = self.last_context or {}
        self.last_validation = GroundingResult(False, "unknown", reason)
        self.last_response = CognitiveResponse(
            interpretation="证据不足或校验失败", reply=UNKNOWN_REPLY,
            uncertainty=0.9, grounding="unknown")
        self.last_proposal = CognitiveProposal.from_response(
            self.last_response, permissions=["dialogue", "ask", "observe", "memory_read"],
            memory_source="model")
        return UNKNOWN_REPLY


def _knowledge_lines(knowledge: dict | None) -> list[str]:
    if not knowledge or not knowledge.get("ok"):
        return []
    lines: list[str] = []
    for item in (knowledge.get("items") or [])[:3]:
        title = str(item.get("title", "")).strip()
        summary = str(item.get("summary", "")).strip().replace("\n", " ")
        if title:
            lines.append(f"{title}：{summary[:240]}")
    return lines


