"""One continuous loop: Subject turn + LLM proposal + arbitration + memory + log.

The runtime still owns the Subject step and the reply storage. This wrapper adds
the post-turn internal action, stages memory with provenance, and writes one
causal event. It never executes an external/shell action.
"""
from __future__ import annotations

import json
import hashlib
import os
import re
import time
import threading
import uuid
from pathlib import Path
from typing import Any

from christus_affect_world.events import ExperienceEvent, ExperienceLog, Provenance

from .actions import InternalActionExecutor
from .appraisal import Expectation, Outcome, appraise
from .context import ContextBuilder
from .executive import ExecutiveController, ResourceBudget, TurnFeatures
from .evidence import EvidenceBuilder
from .goals import GoalSelector
from .goals import GoalDecision
from .local_grounded_language import LocalGroundedLanguage
from .memory import LongTermMemory
from .needs import NeedState
from .proposal import ActionArbitrator
from .unified_state import UnifiedSubjectState

_REFUSAL = ("无法确认", "无法回答", "无法解释", "不知道", "证据不足",
            "没有提供", "缺少", "无法判断", "无法确定")

# Texts that mean "the local model produced no usable answer".  They are never
# knowledge: the 2026-11-28 EngineError wrote one of these strings into eight
# concept summaries because only refusal words were checked.
_MODEL_FAILURE_MARKERS = (
    "本地认知引擎", "EngineError", "没有给出可用结果", "未预期错误",
    "无法回答", "无法解释", "无法确定", "无法确认", "无法判断",
    "不知道", "证据不足",
)


def is_model_failure(text: str) -> bool:
    value = str(text or "")
    return (not value.strip()) or any(marker in value for marker in _MODEL_FAILURE_MARKERS)


_COLOR_WORDS = ("深色", "浅色", "黑色", "白色", "红色", "蓝色", "绿色",
                "黄色", "灰色", "棕色", "木色", "金属色", "透明")
_MATERIAL_WORDS = ("木质", "金属", "塑料", "玻璃", "布料", "纸张", "皮革",
                   "陶瓷", "石头", "木头")
_SHAPE_WORDS = ("方形", "圆形", "长形", "矩形", "三角形", "弧形", "不规则")
_POSITION_WORDS = ("上面", "下面", "前面", "后面", "左边", "右边", "旁边",
                   "中间", "里面", "外面", "上方", "下方", "前方", "后方")
_COUNT_RE = re.compile(r"(\d+|[一二两三四五六七八九十]+)\s*(个|张|把|件|只|台|本|瓶|块|条)")


def structure_visual_attribute(text: str) -> dict[str, Any]:
    """Convert one free-form VL attribute into an observable field.

    This is deliberately a small deterministic normaliser, not semantic
    understanding.  It makes color/material/shape/count/position comparable
    without treating character overlap as entailment.
    """
    raw = str(text or "").strip()
    lowered = _simplify(raw)
    for word in _COLOR_WORDS:
        if word in lowered:
            return {"raw": raw, "type": "color", "value": word,
                    "normalized": _simplify(word)}
    for word in _MATERIAL_WORDS:
        if word in lowered:
            return {"raw": raw, "type": "material", "value": word,
                    "normalized": _simplify(word)}
    for word in _SHAPE_WORDS:
        if word in lowered:
            return {"raw": raw, "type": "shape", "value": word,
                    "normalized": _simplify(word)}
    match = _COUNT_RE.search(lowered)
    if match:
        return {"raw": raw, "type": "count", "value": match.group(0),
                "normalized": match.group(0)}
    for word in _POSITION_WORDS:
        if word in lowered:
            return {"raw": raw, "type": "position", "value": word,
                    "normalized": _simplify(word)}
    if any(word in lowered for word in ("遮挡", "挡住", "看不见")):
        return {"raw": raw, "type": "occlusion", "value": raw,
                "normalized": lowered}
    return {"raw": raw, "type": "other", "value": raw, "normalized": lowered}

_CLAIM_MARKERS = ("是", "指", "属于", "包括", "包含", "导致", "影响",
                  "依赖", "用于", "具有", "分为", "称为", "意味着")

# Stricter patterns for accepting a sentence as a *claim about the topic*.
# Bare "指" matched vocabulary entries such as "guideline n.指導方針".
_DEFINITION_PATTERNS = ("是指", "指的是", "是一种", "是一種", "属于", "屬於",
                        "包括", "包含", "称为", "稱為", "定义为", "定義為",
                        "用于", "用於", "具有", "分为", "分為", "意味着",
                        "意味著", "又稱", "又称")

# "aerospace n.航空太空(包括大氣層內外)" is a vocabulary entry, not a claim
# about the concept named by the document.  It must not become an inference.
_LEXICON_ENTRY = re.compile(
    r"^[A-Za-z][A-Za-z'’ -]{0,30}\s+(n|v|vt|vi|adj|adv|prep|conj|pron|phr)\.",
    re.IGNORECASE)

# Chapter headings that carry no meaning on their own: a concept named "起源"
# loses the document it belongs to, so it is qualified as "語言·起源".
_GENERIC_SECTION_NAMES = {
    "起源", "研究", "结构", "分支学科", "早期历史", "定义", "概述", "历史",
    "分类", "特征", "性质", "功能", "应用", "类型", "例子", "参考", "参见",
}

# Only explicit relation words are accepted; "是" is excluded because it turned
# every copula into a relation claim (e.g. 語言學-[是]->英语).
# Minimal Traditional->Simplified map for the common characters in the ingested
# sources.  Without it a Simplified claim can never match a Traditional quote at
# the character-gram level, which would hide real support.
_T2S = str.maketrans({
    "語": "语", "詞": "词", "說": "说", "學": "学", "個": "个", "這": "这",
    "為": "为", "義": "义", "們": "们", "與": "与", "來": "来", "會": "会",
    "對": "对", "時": "时", "種": "种", "見": "见", "現": "现", "開": "开",
    "關": "关", "際": "际", "認": "认", "識": "识", "應": "应", "該": "该",
    "從": "从", "後": "后", "於": "于", "麼": "么", "樣": "样", "進": "进",
    "還": "还", "過": "过", "發": "发", "體": "体", "構": "构", "規": "规",
    "則": "则", "組": "组", "統": "统", "號": "号", "記": "记", "傳": "传",
    "達": "达", "際": "际", "聲": "声", "聽": "听", "讀": "读", "寫": "写",
    "歷": "历", "變": "变", "類": "类", "別": "别", "義": "义", "處": "处",
    "點": "点", "線": "线", "象": "象", "應": "应", "條": "条", "件": "件",
})

_NEGATION_MARKERS = ("不", "没有", "无法", "不能", "不会", "并非", "不是", "未",
                     "无", "非", "莫", "勿")
_SCOPE_AMPLIFIERS = ("所有", "任何", "必然", "一定", "总是", "永远", "从不",
                     "完全", "唯一", "全部")
_CAUSAL_MARKERS = ("导致", "造成", "引起", "因为", "所以", "因而", "从而")
_ANTONYM_PAIRS = (("减少", "增加"), ("增加", "减少"), ("上升", "下降"),
                  ("下降", "上升"), ("高于", "低于"), ("大于", "小于"),
                  ("必然", "不会"), ("总是", "不会"), ("总是", "不能"),
                  ("深色", "浅色"), ("浅色", "深色"),
                  ("黑色", "白色"), ("白色", "黑色"))


def _simplify(text: str) -> str:
    return str(text or "").translate(_T2S)


def assess_support(claim: str, quote: str) -> dict[str, object]:
    """Surface-level support check between one claim and one quoted sentence.

    This is deterministic and auditable.  It is NOT entailment: it measures
    character-gram recall after script normalisation, plus three failure modes
    (negation conflict, scope amplification, unsupported causal claim).  The
    report calls it "surface support", never "verified truth".
    """
    claim_s = _simplify(claim).strip()
    quote_s = _simplify(quote).strip()
    if not claim_s or not quote_s:
        return {"level": "unsupported", "score": 0.0, "reason": "empty claim or quote",
                "flags": ["empty"], "support_basis": "none",
                "evidence_quality": "none", "entailment": False}
    claim_grams = _content_ngrams(claim_s, 2)
    quote_grams = _content_ngrams(quote_s, 2)
    recall = (len(claim_grams & quote_grams) / max(1, len(claim_grams)))
    flags = []
    reason = []
    claim_neg = any(marker in claim_s for marker in _NEGATION_MARKERS)
    quote_neg = any(marker in quote_s for marker in _NEGATION_MARKERS)
    antonym = any((a in claim_s and b in quote_s) or (b in claim_s and a in quote_s)
                  for a, b in _ANTONYM_PAIRS)
    if claim_neg != quote_neg and not any(w in quote_s for w in ("不同", "不仅", "不断")):
        flags.append("negation_conflict")
        reason.append("claim and quote disagree on negation")
        if antonym:
            flags.append("antonym_conflict")
            reason.append("opposite polarity wording in source")
    amplified = [w for w in _SCOPE_AMPLIFIERS if w in claim_s and w not in quote_s]
    if amplified:
        flags.append("scope_amplification")
        reason.append("scope words not in source: " + ",".join(amplified))
    causal = [w for w in _CAUSAL_MARKERS if w in claim_s and w not in quote_s]
    if causal:
        flags.append("unsupported_causal")
        reason.append("causal wording not in source: " + ",".join(causal))
    if "negation_conflict" in flags and (antonym or recall >= 0.2):
        level = "contradicted"
    elif recall >= 0.60 and not flags:
        level = "supported"
    elif recall >= 0.30:
        level = "partially_supported"
    else:
        level = "unsupported"
    return {"level": level, "score": round(recall, 4),
            "reason": "; ".join(reason) or "character-gram recall",
            "flags": flags, "support_basis": "character_ngram_recall",
            "evidence_quality": "lexical_overlap", "entailment": False}


# Only explicit relation words are accepted; "是" is excluded because it turned
# every copula into a relation claim (e.g. 語言學-[是]->英语).
_RELATION_PATTERN = re.compile(
    r"([\u4e00-\u9fffA-Za-z0-9、（）()·\-]{2,20}?)"
    r"(影响|导致|依赖|属于|包含|包括|用于|分为|源于|对应|构成)"
    r"(.{2,40})")


def _parse_model_json(raw: str) -> dict:
    """Lenient JSON extraction for small local models.

    `parse_json_object` already slices braces; this additionally strips code
    fences and trailing commas, which Qwen emits often enough to matter.
    """
    from .engine import parse_json_object
    text = str(raw or "").strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
    text = text.strip()
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 and end > start:
        candidate = text[start:end + 1]
        candidate = re.sub(r",\s*([}\]])", r"\1", candidate)
        try:
            import json as _json
            value = _json.loads(candidate)
            if isinstance(value, dict):
                return value
        except Exception:
            pass
    return parse_json_object(text)


def _content_ngrams(text: str, n: int = 3) -> set[str]:
    """Character n-grams for mixed Chinese/Latin text (no tokenizer required)."""
    clean = re.sub(r"[\s，。；：、,.;:!?！？()（）\[\]【】\"'“”‘’*#`>-]+", "", text or "")
    if len(clean) < n:
        return {clean} if clean else set()
    return {clean[i:i + n] for i in range(len(clean) - n + 1)}


def _novelty(reply: str, references: list[str]) -> float:
    """Fraction of the reply's n-grams that do not occur in the retrieved context.

    This is the information-gain proxy that replaced the constant 1.0: a reply
    that only restates retrieved memory scores near 0, a reply introducing new
    structure scores near 1.
    """
    reply_grams = _content_ngrams(reply)
    if not reply_grams:
        return 0.0
    ref_grams: set[str] = set()
    for text in references:
        ref_grams |= _content_ngrams(text)
    return round(len(reply_grams - ref_grams) / len(reply_grams), 6)


class HybridSession:
    def __init__(self, runtime: Any, language: Any, memory: LongTermMemory,
                 log: ExperienceLog, *, context_mode: str = "A2", active: Any = None,
                 affect_mode: str = "A2"):
        self.runtime = runtime
        self.language = language
        self.runtime.language = language
        self.memory = memory
        self.log = log
        self.lock = threading.RLock()
        self.active = active
        self.affect_mode = affect_mode
        self.unified: UnifiedSubjectState | None = None
        self._turn_affect: dict[str, float] = {}
        self._last_turn_affect: dict[str, float] | None = None
        self._force_local = False
        self._internal_learning = False
        self._internal_topic = None
        self._active_initiative_consumed = False
        self._initiative_history: list[dict[str, str]] = []
        self.builder = ContextBuilder(memory)
        self.language.context_builder = self.builder
        self.language.context_mode = context_mode
        self.arbitrator = ActionArbitrator()
        self.executor = InternalActionExecutor(memory)
        self.goals = GoalSelector(camera_available=False)
        self.executive = ExecutiveController()
        self.local_language = LocalGroundedLanguage(
            memory, pending_provider=(active.latest_pending if active else None))
        self.last_executive = None
        self.last_event_id = None
        self.world_model = None

    # ------------------------------------------------------ object world
    def ensure_world_model(self):
        """Attach the unlabeled occlusion world to this same Subject.

        The model lives under the production state root, so slots, predictions
        and the learned prior survive process restarts with the same identity.
        """
        if self.world_model is not None:
            return self.world_model
        root = getattr(self, "state_root", None)
        if root is None:
            return None
        from .occlusion_world import ObjectWorldModel
        world = ObjectWorldModel(
            root, sensor=getattr(self, "vision", None), fps=6.0,
            context_fn=self._world_context)
        self.world_model = world
        lang = getattr(self, "language", None)
        if lang is not None and hasattr(lang, "world_evidence_provider"):
            lang.world_evidence_provider = self.world_language_context
        return world

    def _world_context(self) -> dict:
        if self.unified is None:
            return {}
        affect = {}
        try:
            affect = self.unified.affect_state.to_dict()
        except Exception:
            affect = dict(self.unified.legacy_affect or {})
        needs = {}
        try:
            needs = self.unified.need_state.to_dict()
        except Exception:
            needs = {}
        return {"affect": affect, "needs": needs}

    def world_language_context(self, query: str) -> str:
        world = self.ensure_world_model()
        if world is None:
            return ""
        try:
            return world.language_context(query)
        except Exception:
            return ""

    def world_start(self, *, label: str = "", seconds: float = 15.0,
                    fps: float = 6.0) -> dict:
        world = self.ensure_world_model()
        if world is None:
            return {"status": "no_state_root"}
        stream = getattr(self, "camera_stream", None)
        if stream is not None and stream.active:
            try:
                stream.stop()
            except Exception:
                pass
        result = world.start(label=label, seconds=seconds, fps=fps)
        if self.unified is not None:
            self.unified.self_state["object_world"] = world.status()
        return result

    def world_stop(self, reason: str = "user_stop") -> dict:
        world = self.world_model
        if world is None:
            return {"status": "not_attached"}
        result = world.stop(reason)
        if self.unified is not None:
            self.unified.self_state["object_world"] = world.status()
        return result

    def world_status(self) -> dict:
        world = self.ensure_world_model()
        return world.status() if world else {"status": "not_attached"}

    def world_snapshot(self) -> dict:
        world = self.ensure_world_model()
        return world.snapshot() if world else {"status": "not_attached"}

    def world_history(self, limit: int = 40) -> dict:
        world = self.ensure_world_model()
        return world.history(limit) if world else {"status": "not_attached"}

    def world_score(self, truth: dict | None = None) -> dict:
        world = self.ensure_world_model()
        return world.score(truth) if world else {"status": "not_attached"}

    def world_annotate(self, event_id: str, *, reappear_at: float | None = None,
                       center: list[float] | None = None, note: str = "") -> dict:
        world = self.ensure_world_model()
        if world is None:
            return {"status": "not_attached"}
        return world.annotate(event_id, reappear_at=reappear_at,
                              center=center, note=note)

    def world_consolidate(self) -> dict:
        """Write the non-linguistic episode into long-term memory once.

        Runs under the session lock at an explicit point; the fast perception
        loop never touches SQLite, so a slow memory write cannot delay frames.
        """
        world = self.world_model
        if world is None:
            return {"status": "not_attached"}
        rows = world._read_all("settlements.jsonl", 200)
        preds = world._read_all("predictions.jsonl", 200)
        if not rows and not preds:
            return {"status": "nothing_to_consolidate"}
        recent = rows[-8:]
        text = ("[object world episode] predictions={} settled={} "
                "reappearances={} identity_rejected={} timeouts={} "
                "learner={} recent=").format(
            len(preds), len(rows), world._stats.get("reappearances", 0),
            world._stats.get("identity_rejected", 0),
            world._stats.get("timeouts", 0),
            json.dumps(world.learner.summary(), ensure_ascii=False))
        text += json.dumps([{
            "event_id": s.get("event_id"), "prediction_id": s.get("prediction_id"),
            "slot_id": s.get("slot_id"), "outcome": s.get("outcome"),
            "reappear_center": s.get("reappear_center"),
            "occlusion_duration_s": s.get("occlusion_duration_s"),
            "errors": s.get("errors"),
        } for s in recent], ensure_ascii=False)
        memory_id = self.memory.add(
            text, kind="episodic", source="observation",
            status="directly_observed", confidence=0.9, importance=0.7,
            subject_key="对象遮挡经验")
        if self.unified is not None:
            self.unified.memory_references = (
                list(self.unified.memory_references) + [memory_id])[-50:]
        return {"status": "consolidated", "memory_id": memory_id,
                "events": len(rows), "predictions": len(preds)}

    def _world_name_command(self, text: str) -> str | None:
        """A user naming act is explicit language; bind it without touching
        any previously recorded position, prediction or error."""
        import re
        world = self.ensure_world_model()
        if world is None:
            return None
        match = re.search(
            r"(?:把|给)?(?:这个|它|该物体|这个东西)(?:命名为|叫做|叫|名字是|称作|取名(?:为)?)"
            r"\s*[「“\"']?([^，。！？\s」”\"']{1,12})", text)
        if not match:
            return None
        name = match.group(1).strip()
        if not name:
            return None
        bound = world.bind_name(name)
        if bound.get("status") != "bound":
            return ("现在没有可绑定的对象槽；我不想把名字挂到一个不存在的观察上。"
                    f"（{bound.get('status')}）")
        return (f"已把当前被注意的对象槽 {bound['slot_id']} 与名称“{name}”绑定。"
                "这个名称只改变我以后用语言检索这段经历的方式；"
                "它此前的位置、预测和误差没有被改写。"
                f"证据摘要 {bound['evidence_digest_after'][:12]}，"
                f"绑定前后证据是否一致：{'是' if bound['evidence_unchanged'] else '否'}。")

    def _affect_for_decision(self, state: dict) -> dict[str, float]:
        legacy = {k: float(v) for k, v in (state.get("affect") or {}).items()}
        if self.affect_mode == "A0":
            return {k: 0.0 for k in legacy}
        if self.affect_mode == "A1":
            return legacy
        if self.affect_mode == "A3" and self._last_turn_affect is not None:
            return dict(self._last_turn_affect)
        if self.unified is not None:
            return self.unified.affect_state.to_dict()
        return legacy

    def _decide(self, text: str, state: dict, *, history=None, profile=None):
        if self._force_local:
            self._turn_affect = self._affect_for_decision(state)
            self.last_executive = {
                "decision": "INTERNAL_LOCAL", "language_mode": "local",
                "hard_gate": "autonomous_internal", "reasons": ["autonomous internal step"],
            }
            return {
                "decision": self.last_executive,
                "language": self.local_language,
                "source": "local-grounded-language",
                "retrieved_memory_ids": [],
            }
        argument_markers = ("不同意", "我认为", "证据", "证明", "你错了", "错的是",
                            "主动", "上次", "告诉我", "没解决", "为什么")
        active = (self.unified.self_state.get("active_initiative")
                  if self.unified is not None else None)
        if active and getattr(self, "dialogue_session", None) == active.get("conversation_id") and getattr(self, "dialogue_session", None) and not getattr(self, "_active_initiative_consumed", False):
            self._active_initiative_consumed = True
            self._turn_affect = self._affect_for_decision(state)
            self.last_executive = {
                "decision": "CALL_LLM", "language_mode": "llm",
                "hard_gate": "reply_to_subject_initiative",
                "reasons": ["user is replying to the subject's own proactive initiative"],
            }
            return {
                "decision": self.last_executive,
                "language": self.language,
                "source": "initiative-context-language",
                "retrieved_memory_ids": [],
            }
        if any(marker in text for marker in argument_markers) and self.language is not None:
            self._turn_affect = self._affect_for_decision(state)
            self.last_executive = {
                "decision": "CALL_LLM", "language_mode": "llm",
                "hard_gate": "explicit_argument_or_evidence",
                "reasons": ["user supplied a claim or evidence; retrieve/grounding must not replace reasoning"],
            }
            return {
                "decision": self.last_executive,
                "language": self.language,
                "source": "argument-language",
                "retrieved_memory_ids": [],
            }
        if self._internal_learning:
            # Autonomous learning used to hard-code CALL_LLM here, which meant
            # NeedState/AffectState could not influence whether the Subject
            # actually spent a model call.  Route it through the same
            # ExecutiveController as dialogue so fatigue, budget and evidence
            # can veto or downgrade the call.
            self._turn_affect = self._affect_for_decision(state)
            decision_state = dict(state)
            decision_state["affect"] = self._turn_affect
            affect = decision_state.get("affect") or {}
            deficits = self.unified.need_state.deficits() if self.unified else {}
            concept = self.memory.concept(self._internal_topic or "") or {}
            features = TurnFeatures(
                text=text, is_question=True, is_new_task=True, novelty=0.85,
                complexity=0.5, memory_hits=0, memory_confidence=0.0,
                pending_question_id=None, requires_factual_answer=True,
                safety_request=False,
                prior_uncertainty=float(concept.get("uncertainty") or 0.7),
                evidence_coverage=0.0,
                knowledge_gap=float(deficits.get("epistemic", 0.0)),
                expected_information_gain=0.7,
                task_complexity=0.5,
                expected_resource_cost=min(1.0, 0.2 + float(affect.get("fatigue", 0.0))))
            decision = self.executive.decide(
                features, decision_state,
                ResourceBudget(fatigue=float(affect.get("fatigue", 0.0)),
                               max_llm_calls_per_turn=1))
            self.last_executive = decision.to_dict()
            local = decision.language_mode == "local"
            if local and self.language is not None:
                # A question is a reasoning task, not a record lookup.  The
                # local grounded route may only restate evidence; it must not
                # replace thought with the question itself.
                local = False
                self.last_executive["reasoning_override"] = "open_question_requires_model"
            return {
                "decision": decision.to_dict(),
                "language": self.local_language if local else self.language,
                "source": "executive_local" if local else "local-language",
                "retrieved_memory_ids": [],
            }
        decision_state = dict(state)
        decision_state["affect"] = self._turn_affect or self._affect_for_decision(state)
        affect_for_retrieval = self._turn_affect or self._affect_for_decision(state)
        breadth = max(1, min(8, 3 + int(float(affect_for_retrieval.get("curiosity", 0.0)) * 5)
                            - int(float(affect_for_retrieval.get("fatigue", 0.0)) * 3)))
        if self.unified:
            from .prospection import bank
            b = bank(self.unified)
            breadth = max(1,min(8,breadth+round(8*(b.get("fast",0)-b.get("slow",0)))))
        memo = self.memory.retrieve(text, k=breadth)
        self._last_retrieval = memo
        confidence = max((float(m.get("confidence") or 0.0) for m in memo), default=0.0)
        evidence = EvidenceBuilder(self.memory).build(text)
        self._last_evidence = evidence
        coverage = 1.0 if evidence.items else 0.0
        gap = 1.0 if evidence.personal and not evidence.items else 0.0
        if not evidence.personal and not evidence.items:
            gap = 0.35
        deficits = self.unified.need_state.deficits() if self.unified else {}
        epistemic_gap = max(gap, float(deficits.get("epistemic", 0.0)))
        resource_gap = float(deficits.get("resource", 0.0))
        info_gain = min(1.0, epistemic_gap * (1.0 if not memo else 0.5) + 0.2)
        pending = self.active.latest_pending() if self.active is not None else None
        is_question = "?" in text or "？" in text or any(
            word in text for word in ("什么", "怎么", "为什么", "哪", "谁", "多少"))
        is_new_task = is_question or len(text.strip()) > 12
        prior = 0.5
        last_response = getattr(self.language, "last_response", None)
        if last_response is not None:
            prior = float(last_response.uncertainty)
        affect = decision_state.get("affect") or {}
        features = TurnFeatures(
            text=text, is_question=is_question, is_new_task=is_new_task,
            novelty=0.65 if not memo else 0.25,
            complexity=min(1.0, len(text) / 80.0),
            memory_hits=len(memo), memory_confidence=confidence,
            pending_question_id=pending.pending_id if pending else None,
            requires_factual_answer=is_question,
            safety_request=any(w in text for w in ("删除", "安装", "权限", "密码")),
            prior_uncertainty=prior,
            evidence_coverage=coverage,
            knowledge_gap=epistemic_gap,
            expected_information_gain=info_gain,
            task_complexity=min(1.0, len(text) / 80.0),
            expected_resource_cost=min(1.0, len(text) / 160.0
                                      + float(affect.get("fatigue", 0.0))
                                      + resource_gap * 0.2),
        )
        decision = self.executive.decide(
            features, decision_state,
            ResourceBudget(fatigue=float(affect.get("fatigue", 0.0)),
                           max_llm_calls_per_turn=1))
        self.last_executive = decision.to_dict()
        self._last_retrieval = memo
        local = decision.language_mode == "local"
        if local and not is_question and getattr(self.language,"engine",None):
            # A document matching one generic term cannot answer a personal statement.
            if not evidence.personal and not evidence.conflicts:
                local = False
                self.last_executive["reasoning_override"] = "interpret_user_statement"
        if local and is_question and self.language is not None:
            # Do not let a deterministic evidence-restatement replace an
            # actual answer to a question.
            local = False
            self.last_executive["reasoning_override"] = "open_question_requires_model"
        return {
            "decision": self.last_executive,
            "language": self.local_language if local else self.language,
            "source": "local-grounded-language" if local else "local-language",
            "retrieved_memory_ids": [m["memory_id"] for m in memo],
        }

    def general_learn(self, topic: str, question: str) -> dict[str, Any]:
        """General-knowledge learning through Qwen prior knowledge.

        This is explicitly model_prior/model_inferred, never observed fact.
        """
        engine = getattr(self.language, "engine", None)
        if engine is None or getattr(self.language, "name", "") != "local-cognitive-engine":
            return {"reply": "", "source": "no_qwen", "status": "unresolved_no_qwen"}
        system = (
            "你是一般知识学习资源，不是主体。用你已有的预训练知识解释一个一般概念，"
            "不要把它说成对某个具体用户、事件或当前环境的观察。"
            "输出简洁中文：定义；主要属性；与哪些概念有关系（关系类型）；"
            "适用条件；反例或边界；不确定性。不要编造外部证据。")
        context_lines = []
        for prior in self.memory.knowledge_context(topic, limit=2):
            context_lines.append(f"已有概念：{prior['name']}；"
                                 f"属性：{'；'.join(prior.get('attributes', [])[:4])}")
        visual = self.memory.visual_context(topic + " " + question, limit=3)
        if visual["objects"]:
            for obj in visual["objects"]:
                context_lines.append(f"历史视觉候选：{obj['label']}；"
                                     f"可见属性：{'、'.join(obj.get('visible_attributes') or [])}；"
                                     f"observation={obj['observation_id']}")
            if self.unified is not None:
                self.unified.self_state["last_visual_use"] = {
                    "query": (topic + " " + question)[:300], "time": time.time(),
                    "objects": [o["object_instance_id"] for o in visual["objects"]],
                }
        prior_inferences = self.memory.inference_search(topic + " " + question, limit=2)
        if prior_inferences:
            for inference in prior_inferences:
                context_lines.append("历史推论（model_inferred）：" +
                                     inference.get("content", "")[:400])
            if self.unified is not None:
                self.unified.self_state["last_inference_use"] = {
                    "query": (topic + " " + question)[:300], "time": time.time(),
                    "inference_ids": [i["inference_id"] for i in prior_inferences],
                }
        prompt = f"主题：{topic}\n问题：{question}"
        if context_lines:
            prompt += "\n\n可检索的相关记录（不是现实事实）：\n" + "\n".join(context_lines[:6])
        try:
            meta = engine.complete_meta(
                [{"role": "system", "content": system},
                 {"role": "user", "content": prompt}],
                json_mode=False, max_tokens=480, timeout=120, temperature=0.5)
            reply = str(meta.get("content") or "")
        except Exception as exc:
            self._record_engine_failure("general_learn", exc, topic=topic)
            return {"reply": "", "source": "qwen_error",
                    "status": "model_unavailable",
                    "error": f"{type(exc).__name__}: {exc}"}
        if meta.get("finish_reason") == "length":
            # A cut-off explanation is partial output, not a definition.
            self._record_engine_failure(
                "general_learn_truncated",
                f"finish_reason=length budget={meta.get('generation_budget')}",
                topic=topic)
            if self.unified is not None:
                self.unified.self_state["last_learning"] = {
                    "topic": topic, "status": "truncated_response",
                    "learned_at": time.time()}
            return {"reply": reply, "source": "qwen",
                    "status": "truncated_response"}
        reply = (reply or "").strip()
        if is_model_failure(reply):
            # A refusal or an engine-failure message is not a definition and
            # must never become a concept summary.
            self._record_engine_failure(
                "general_learn_reply", reply, topic=topic)
            if self.unified is not None:
                self.unified.self_state["last_learning"] = {
                    "topic": topic, "reply": reply, "status": "model_unavailable",
                    "learned_at": time.time()}
            return {"reply": reply, "source": "qwen",
                    "status": "model_unavailable"}
        attributes = []
        for sentence in re.split(r"[。；;\n]", reply):
            sentence = sentence.strip()
            if 6 <= len(sentence) <= 220 and (
                    "：" in sentence or "是" in sentence or "包括" in sentence
                    or "具有" in sentence or "影响" in sentence):
                attributes.append(sentence)
            if len(attributes) >= 6:
                break
        relations = []
        for a, rel, b in re.findall(
                r"([\u4e00-\u9fffA-Za-z0-9]{1,20}?)(影响|导致|依赖|属于|包含|用于)"
                r"([\u4e00-\u9fffA-Za-z0-9]{1,20})", reply)[:8]:
            relations.append({"relation": rel, "to": b, "source": "model_prior",
                              "evidence": "model prior explanation"})
        concept_id = self.memory.upsert_concept(
            topic, reply, status="model_inferred", uncertainty=0.6,
            attributes=attributes, relations=relations,
            metadata={"source": "model_prior", "epistemic_status": "model_prior",
                      "hypothesis": True, "grounding": 0.0,
                      "question": question},
            provenance="model_prior")
        # Real structural gain moves mastery and (bounded) epistemic
        # satisfaction; previously only turn() touched needs, so this main
        # learning path left the epistemic deficit untouched.
        gain = min(1.0, (len(attributes) + len(relations)) / 6.0)
        progress = self.memory.adjust_uncertainty(topic, -0.10 * gain)
        if self.unified is not None:
            self._record_learning_gain(0.10 + 0.40 * gain, cost=0.35,
                                       controllability=0.7, uncertainty=0.5)
            self.unified.self_state["last_learning"] = {
                "topic": topic, "concept_id": concept_id, "reply": reply,
                "status": "model_inferred", "learned_at": time.time()}
            hist = list(self.unified.self_state.get("history") or [])
            hist.append({"action": "general_learn", "topic": topic,
                         "concept_id": concept_id, "status": "model_inferred"})
            self.unified.self_state["history"] = hist[-50:]
            self.unified.self_state["self_limitation"] = (
                "model_prior/model_inferred; not external evidence")
        return {"reply": reply, "source": "qwen", "status": "model_inferred",
                "concept_id": concept_id}

    def _record_learning_gain(self, info_gain: float, *, cost: float = 0.05,
                              controllability: float = 0.8,
                              uncertainty: float = 0.4,
                              goal_progress: float = 0.3) -> None:
        """Feed a real learning result into needs *and* affect.

        Document learning and model-prior learning used to update NeedState
        only, so a successful study session could not change how the Subject
        felt about its next step.
        """
        if self.unified is None:
            return
        prior = float(self.unified.self_state.get("outcome_prior") or 0.55)
        event_id = "learn:" + uuid.uuid4().hex[:8]
        expectation = Expectation(event_id=event_id, expected_outcome=prior,
                                  expected_success=prior, goal_importance=0.7,
                                  confidence=0.7)
        outcome = Outcome(event_id=event_id, actual_outcome=1.0, success=True,
                          actual_cost=float(cost),
                          information_gain=float(info_gain),
                          social_feedback=0.0,
                          controllability=float(controllability),
                          uncertainty=float(uncertainty))
        appraisal = appraise(expectation, outcome,
                             self.unified.need_state.deficits())
        self.unified.need_state.update(info_gain=float(info_gain),
                                       goal_progress=float(goal_progress),
                                       resource_cost=float(cost))
        self.unified.affect_state.update(appraisal)
        self.unified.self_state["outcome_prior"] = round(
            0.80 * prior + 0.20 * 1.0, 6)
        self.unified.appraisal_history.append({
            "event_id": event_id, "observation": "learning step",
            "goal": "LEARN", "appraisal": appraisal.to_dict(),
            "outcome": {"success": True, "information_gain": float(info_gain)},
        })
        self.unified.appraisal_history = self.unified.appraisal_history[-50:]

    def _record_engine_failure(self, where: str, error: Any, *, topic: str = "") -> None:
        """Keep a bounded, inspectable record of model failures.

        The error text may carry `finish_reason` and token counts from the
        engine; that is what distinguishes a truncated JSON answer from a real
        refusal.
        """
        if self.unified is None:
            return
        event = {"where": where, "topic": str(topic)[:120],
                 "error": str(error)[:600], "time": time.time()}
        events = list(self.unified.self_state.get("engine_failures") or [])
        events.append(event)
        self.unified.self_state["engine_failures"] = events[-20:]
        self.unified.self_state["last_engine_failure"] = event

    def appraise_research_result(self, result: dict[str, Any], *,
                                 goal_id: str, kind: str, topic: str,
                                 question: str) -> dict[str, Any]:
        """Give a finished plan back to the Subject for appraisal.

        The executor does not launch the next plan.  It records what actually
        happened, updates needs/affect through the existing appraisal function,
        and states whether the original question was resolved, merely evidenced,
        blocked, or failed.
        """
        if self.unified is None:
            return {}
        states = result.get("states") or {}
        resolved = bool(result.get("question_resolved"))
        supported = bool(states.get("evidence_supported"))
        proposed = bool(states.get("inference_proposed"))
        blocked = bool(result.get("identity_blocked"))
        failed = result.get("status") in ("plan_failed", "plan_blocked")
        task_completed = result.get("resolution") == "task_completed"
        prior = float(self.unified.self_state.get("outcome_prior") or 0.55)
        info_gain = 0.0
        if states.get("evidence_found"):
            info_gain += 0.12
        if supported:
            info_gain += 0.18
        if proposed:
            info_gain += 0.10
        if resolved:
            info_gain += 0.15
        if task_completed:
            info_gain += 0.06
        if failed:
            info_gain *= 0.25
        info_gain = min(0.70, info_gain)
        cost = min(0.40, 0.04 * len(result.get("steps") or []))
        success = bool(resolved or supported or proposed or task_completed)
        actual = 1.0 if (resolved or task_completed) else (0.45 if success else 0.0)
        event_id = "research:" + uuid.uuid4().hex[:8]
        expectation = Expectation(event_id=event_id, expected_outcome=prior,
                                  expected_success=prior, goal_importance=0.75,
                                  confidence=0.6)
        outcome = Outcome(event_id=event_id, actual_outcome=actual,
                          success=success,
                          actual_cost=cost, information_gain=info_gain,
                          social_feedback=0.0,
                          controllability=0.35 if blocked else 0.65,
                          uncertainty=0.35 if supported else 0.7)
        appraisal = appraise(expectation, outcome,
                             self.unified.need_state.deficits())
        self.unified.need_state.update(
            info_gain=info_gain,
            goal_progress=(0.45 if resolved else
                           0.35 if task_completed else
                           0.2 if supported else 0.0),
            resource_cost=cost)
        self.unified.affect_state.update(appraisal)
        self.unified.self_state["outcome_prior"] = round(
            0.85 * prior + 0.15 * actual, 6)
        new_unknowns = []
        if blocked:
            new_unknowns.append("identity still requires a new independent observation")
        if result.get("conflict"):
            new_unknowns.append("source claim may conflict with the stored explanation")
        if proposed and not supported:
            new_unknowns.append("inference is model-only; no direct source support")
        if not (supported or proposed) and not task_completed:
            new_unknowns.append("no claim about the topic was found in the retrieved evidence")
        if failed:
            new_unknowns.append("the selected research route did not produce a usable result")
        if resolved:
            recommendation = "review_and_decide_next_step"
        elif task_completed:
            recommendation = "continue_task_or_review"
        elif blocked:
            recommendation = "wait_for_blocked_condition"
        elif proposed and not supported:
            recommendation = "seek_independent_evidence"
        elif supported:
            recommendation = "deepen_or_apply"
        elif result.get("model_error"):
            recommendation = "continue_without_model_or_retry_later"
        else:
            recommendation = "change_method"
        evaluation = {
            "goal_id": goal_id, "kind": kind, "topic": topic,
            "question": question,
            "plan_id": result.get("plan_id"),
            "plan_version": result.get("plan_version"),
            "execution_status": result.get("status"),
            "resolution": result.get("resolution"),
            "question_resolved": resolved,
            "evidence_found": bool(states.get("evidence_found")),
            "evidence_supported": supported,
            "inference_id": states.get("inference_proposed"),
            "provisionally_accepted": bool(states.get("provisionally_accepted")),
            "confirmed": False, "applied": False, "outcome_verified": False,
            "new_unknowns": new_unknowns,
            "prior_belief_may_be_wrong": bool(result.get("conflict")),
            "needs_new_evidence": bool(not resolved and not failed
                                       and not task_completed),
            "recommendation": recommendation,
            "needs": self.unified.need_state.deficits(),
            "affect": self.unified.affect_state.to_dict(),
            "appraisal": appraisal.to_dict(),
            "time": time.time(),
        }
        self.unified.appraisal_history.append({
            "event_id": event_id, "observation": "research plan result",
            "goal": goal_id, "appraisal": appraisal.to_dict(),
            "outcome": {"success": outcome.success,
                        "information_gain": info_gain,
                        "resolved": resolved,
                        "blocked": blocked},
        })
        self.unified.appraisal_history = self.unified.appraisal_history[-50:]
        self.unified.self_state["last_research_evaluation"] = evaluation
        return evaluation

    def appraise_application_result(self, application: dict[str, Any], *,
                                    success: bool, information_gain: float,
                                    uncertainty: float, cost: float = 0.08,
                                    note: str = "") -> dict[str, Any]:
        """Feed an application result through the existing Subject appraisal.

        Nothing here maps success directly to mastery.  `record_application`
        (and therefore understanding) is only called from
        `complete_application_outcome` after an independent result.
        """
        if self.unified is None:
            return {}
        prior = float(self.unified.self_state.get("outcome_prior") or 0.55)
        event_id = "application:" + uuid.uuid4().hex[:8]
        expectation = Expectation(event_id=event_id, expected_outcome=prior,
                                  expected_success=prior, goal_importance=0.7,
                                  confidence=0.6)
        outcome = Outcome(event_id=event_id,
                          actual_outcome=1.0 if success else 0.0,
                          success=bool(success), actual_cost=float(cost),
                          information_gain=float(information_gain),
                          social_feedback=0.0,
                          controllability=0.5,
                          uncertainty=float(uncertainty))
        appraisal = appraise(expectation, outcome,
                             self.unified.need_state.deficits())
        self.unified.need_state.update(
            info_gain=float(information_gain),
            goal_progress=0.3 if success else 0.15,
            resource_cost=float(cost))
        self.unified.affect_state.update(appraisal)
        self.unified.self_state["outcome_prior"] = round(
            0.85 * prior + 0.15 * (1.0 if success else 0.0), 6)
        evaluation = {
            "application_id": application.get("application_id"),
            "source_concept": application.get("source_concept"),
            "status": application.get("status"),
            "success": bool(success),
            "information_gain": round(float(information_gain), 4),
            "uncertainty": round(float(uncertainty), 4),
            "note": note,
            "appraisal": appraisal.to_dict(),
            "needs": self.unified.need_state.deficits(),
            "affect": self.unified.affect_state.to_dict(),
            "time": time.time(),
        }
        self.unified.appraisal_history.append({
            "event_id": event_id, "observation": "application outcome",
            "goal": application.get("goal_id") or application.get("source_concept"),
            "appraisal": appraisal.to_dict(),
            "outcome": {"success": bool(success),
                        "information_gain": float(information_gain),
                        "status": application.get("status")},
        })
        self.unified.appraisal_history = self.unified.appraisal_history[-50:]
        self.unified.self_state["last_application_evaluation"] = evaluation
        if application.get("application_id"):
            self.memory.update_application(
                application["application_id"],
                appraisal_json=json.dumps(evaluation, ensure_ascii=False))
        return evaluation

    def appraise_social_event(self, *, event_id: str, note: str,
                              information_gain: float = 0.2,
                              social_feedback: float = 0.0,
                              uncertainty: float = 0.3,
                              success: bool = True,
                              goal_importance: float = 0.7,
                              basis: dict[str, Any] | None = None) -> dict[str, Any]:
        """Feed one real social event through the existing appraisal loop."""
        if self.unified is None:
            return {}
        prior = float(self.unified.self_state.get("outcome_prior") or 0.55)
        expectation = Expectation(
            event_id=event_id, expected_outcome=prior,
            expected_success=0.6, goal_importance=float(goal_importance),
            confidence=0.6)
        outcome = Outcome(
            event_id=event_id, actual_outcome=1.0 if success else 0.0,
            success=bool(success), actual_cost=0.04,
            information_gain=float(information_gain),
            social_feedback=float(social_feedback), controllability=0.4,
            uncertainty=float(uncertainty))
        appraisal = appraise(expectation, outcome,
                             self.unified.need_state.deficits())
        self.unified.need_state.update(
            info_gain=float(information_gain), goal_progress=0.1,
            social_feedback=float(social_feedback), resource_cost=0.04)
        self.unified.affect_state.update(appraisal)
        evaluation = {
            "event_id": event_id, "note": note,
            "social_feedback": round(float(social_feedback), 4),
            "information_gain": round(float(information_gain), 4),
            "uncertainty": round(float(uncertainty), 4),
            "basis": basis or {},
            "appraisal": appraisal.to_dict(),
            "needs": self.unified.need_state.deficits(),
            "affect": self.unified.affect_state.to_dict(),
            "time": time.time(),
        }
        self.unified.appraisal_history = list(
            self.unified.appraisal_history or [])[-49:] + [{
                "event_id": event_id, "observation": "social event",
                "goal": note, "appraisal": appraisal.to_dict(),
                "time": time.time()}]
        self.unified.self_state["last_social_appraisal"] = evaluation
        history = list(self.unified.self_state.get(
            "social_appraisal_history") or [])
        history.append(evaluation)
        self.unified.self_state["social_appraisal_history"] = history[-50:]
        return evaluation

    @staticmethod
    def _creator_social_values(*, known: list[str], evidence_count: int,
                               direct: bool = True,
                               relationship: bool = True) -> dict[str, Any]:
        """Derive social appraisal inputs from evidence, not fixed constants."""
        evidence_count = max(1, int(evidence_count))
        information_gain = min(
            0.40, 0.08 + 0.04 * min(6, len(known))
            + 0.03 * evidence_count + (0.04 if relationship else 0.0))
        social_feedback = min(
            0.70, 0.30 + 0.12 * evidence_count + (0.08 if direct else 0.0))
        uncertainty = max(0.10, 0.45 - 0.04 * evidence_count)
        goal_importance = 0.55 + (0.15 if relationship else 0.0)
        return {
            "information_gain": round(information_gain, 4),
            "social_feedback": round(social_feedback, 4),
            "uncertainty": round(uncertainty, 4),
            "goal_importance": round(goal_importance, 4),
            "basis": {
                "source": "user_direct" if direct else "observed_or_inferred",
                "known_count": len(known),
                "evidence_count": evidence_count,
                "relationship_asserted": bool(relationship),
                "formula": ("info=min(.40,.08+.04*known+.03*evidence"
                            "+(.04 if relationship)); "
                            "feedback=min(.70,.30+.12*evidence"
                            "+(.08 if direct))"),
            },
        }

    def record_creator_relationship(self, *, statement: str,
                                    speaker: str = "使用者",
                                    entity_id: str = "",
                                    observation_id: str = "") -> dict[str, Any]:
        """Record the creator relationship as an explicit user statement.

        This deliberately does NOT infer identity from the image.  The image
        contains a person; the creator relationship is user-provided evidence.
        """
        if self.unified is None:
            return {}
        statement = str(statement or "").strip()
        if not statement:
            return {"status": "empty_statement"}
        # A transport-encoding failure can leave a placeholder statement.
        # Keep it in history but mark it disputed before recording the true one.
        for prior in self.memory.by_subject_key("我的創造者"):
            text = str(prior.get("text") or "")
            if "???" in text and "创造者" not in text:
                self.memory.mark_disputed(
                    str(prior.get("memory_id")), reason="encoding corruption")
        memory_id = self.memory.add(
            f"{speaker}直接陈述：{statement}",
            kind="semantic", source="user", status="user_reported",
            confidence=0.95, importance=0.9,
            subject_key="我的創造者")
        concept_name = "我的創造者"
        concept_id = self.memory.upsert_concept(
            concept_name,
            "使用者直接说明：Christus 在真实观察中看到的人，是她的创造者。"
            "这是使用者的直接陈述，不是视觉模型的身份识别，也不是独立验证。",
            status="user_reported", uncertainty=0.1,
            provenance="user_statement", kind="social_entity",
            evidence_ids=[memory_id],
            metadata={"relationship": "creator",
                      "source": "user_statement",
                      "statement": statement,
                      "speaker": speaker})
        self.memory.add_concept_attribute(
            concept_name, f"與 Christus 的關係：創造者（{speaker}直接陳述）",
            status="user_reported", provenance="user_statement",
            evidence=memory_id, source_span=statement,
            uncertainty=0.1, attribute_name="relationship",
            description="creator")
        link_id = ""
        if entity_id:
            link_id = self.memory.link_visual_entity(
                entity_id, concept_name,
                link_type="creator_relationship_user_asserted",
                uncertainty=0.05, provenance="user_statement",
                status="user_asserted") or ""
        social = dict(self.unified.self_state.get("social_models") or {})
        prior_creator = dict(social.get("creator") or {})
        revisions = list(prior_creator.get("revision_history") or [])
        if prior_creator:
            revisions.append({
                "revision": int(prior_creator.get("revision") or 1),
                "at": prior_creator.get("updated_at"),
                "reason": "superseded by a new direct user statement",
                "snapshot": {
                    key: prior_creator.get(key) for key in (
                        "relationship", "basis", "status", "known", "unknown",
                        "limitations", "evidence")},
            })
        known = ["使用者提供了這項關係陳述"]
        ledger = [{
            "evidence_id": memory_id, "type": "user_statement",
            "speaker": speaker, "statement": statement,
            "directness": 1.0, "confidence": 0.95,
            "supports": ["relationship=creator"],
        }]
        if observation_id:
            ledger.append({
                "evidence_id": observation_id, "type": "visual_observation",
                "supports": ["a person was present in one frame"],
                "does_not_support": ["identity", "creator_relationship"],
                "confidence": 0.4,
            })
        social["creator"] = {
            "person_id": "person_creator",
            "label": concept_name,
            "relationship": "creator_of_christus",
            "basis": "user_statement",
            "statement": statement,
            "speaker": speaker,
            "observed_entity": entity_id,
            "observation_id": observation_id,
            "concept_id": concept_id,
            "known": known,
            "unknown": ["具體目標", "當下需求", "情緒", "知識範圍",
                        "對 Christus 的評價"],
            "beliefs": [],
            "limitations": ["不能從單張影像確認身份；身份來自使用者直接陳述",
                            "沒有足夠互動歷史判斷性格或長期意圖"],
            "status": "user_asserted",
            "evidence": [memory_id, observation_id],
            "evidence_ledger": ledger,
            "hypotheses": [{
                "hypothesis_id": "h_observed_is_creator",
                "claim": "觀察中的人與創造者是同一個人",
                "basis": "user_statement",
                "confidence": 0.90,
                "status": "user_asserted",
                "alternatives": ["使用者可能指另一個人或另一種關係"],
                "limits": ["單張影像不能確認身份"],
            }, {
                "hypothesis_id": "h_creator_has_unknown_goals",
                "claim": "創造者有自己獨立的目標、需求與情緒",
                "basis": "not_yet_observed",
                "confidence": 0.0,
                "status": "unknown",
                "alternatives": [],
                "limits": ["尚無足夠互動資料"],
            }, {
                "hypothesis_id": "h_frame_cannot_identify",
                "claim": "單幀影像本身不能確認身份或長期關係",
                "basis": "method_limitation",
                "confidence": 1.0,
                "status": "known_limit",
                "alternatives": [],
                "limits": [],
            }],
            "revision": len(revisions) + 1,
            "revision_history": revisions[-50:],
            "updated_at": time.time(),
        }
        self.unified.self_state["social_models"] = social
        feedback = list(self.unified.self_state.get("social_feedback") or [])
        feedback.append({
            "speaker": speaker, "statement": statement,
            "kind": "identity_and_relationship_disclosure",
            "source": "user_direct",
            "memory_id": memory_id,
            "observation_id": observation_id,
            "interpretation": "creator relationship asserted by user; not inferred from pixels",
            "time": time.time(),
        })
        self.unified.self_state["social_feedback"] = feedback[-100:]
        social_history = list(self.unified.self_state.get("social_history") or [])
        social_history.append({
            "turn": "api:social_creator", "user_text": statement,
            "reply": "", "action": "record_creator_relationship",
            "executed": True, "source": "user_direct",
            "understanding": ("creator relationship asserted by user; "
                              "not inferred from the image"),
            "uncertainty": 0.1, "feedback": None, "time": time.time()})
        self.unified.self_state["social_history"] = social_history[-200:]
        self_model = dict(self.unified.self_state.get("self_model") or {})
        model_history = list(self.unified.self_state.get(
            "self_model_history") or [])
        if self_model:
            model_history.append({
                "at": self_model.get("updated_at"),
                "reason": "new evidence: creator relationship statement",
                "evidence": [memory_id, observation_id],
                "snapshot": self_model,
            })
        self.unified.self_state["self_model_history"] = model_history[-50:]
        self_model.update({
            "identity": "Christus",
            "capabilities": [
                "在 standing consent 下自主请求单帧视觉观察",
                "在文本模型与视觉模型之间切换，并在失败时恢复文本模型",
                "把视觉对象与已有概念做候选链接",
            ],
            "limitations": [
                "单帧视觉不能确认身份、隐藏属性或长期意图",
                "创造者关系来自使用者陈述，不是视觉识别",
                "社会知识目前只来自真实对话，不足以判断性格",
                "模型推论不等于独立验证",
            ],
            "recent_experiences": (list(self_model.get("recent_experiences") or []) + [{
                "event": "creator relationship reported by speaker",
                "observation_reference": observation_id or None,
                "memory_id": memory_id, "time": time.time(),
            }])[-50:],
            "social_evidence": list(dict.fromkeys(
                list(self_model.get("social_evidence") or []) + [memory_id])),
            "status": "evidence_linked",
            "revision": int(self_model.get("revision") or 0) + 1,
            "updated_at": time.time(),
        })
        self.unified.self_state["self_model"] = self_model
        model_history.append({
            "at": self_model.get("updated_at"),
            "reason": "current model after creator relationship evidence",
            "evidence": [memory_id, observation_id],
            "snapshot": dict(self_model),
        })
        self.unified.self_state["self_model_history"] = model_history[-50:]
        self.unified.self_state["self_capability"] = (
            "can observe (standing consent), switch VL/text, link visual objects; "
            "cannot identify a person from pixels")
        appraisal = {"status": "no_observed_social_outcome",
                     "event_id": "social:creator:" + memory_id,
                     "social_feedback": None,
                     "basis": {"source": "user_statement", "memory_id": memory_id,
                               "formula": None}}
        return {"status": "recorded", "memory_id": memory_id,
                "concept_id": concept_id, "link_id": link_id,
                "social_model": social["creator"],
                "perspective_conflict": None,
                "appraisal": appraisal}


    def record_self_model_revision(self, *, reason: str,
                                   evidence: list[str],
                                   limitation_add: str = "",
                                   capability_add: str = "") -> dict[str, Any]:
        """Revise the evidence-backed self model and preserve the prior snapshot."""
        if self.unified is None:
            return {}
        model = dict(self.unified.self_state.get("self_model") or {})
        history = list(self.unified.self_state.get("self_model_history") or [])
        if model:
            history.append({
                "at": model.get("updated_at"),
                "reason": reason[:500],
                "evidence": evidence,
                "snapshot": model,
            })
        if limitation_add and limitation_add not in (model.get("limitations") or []):
            model["limitations"] = list(model.get("limitations") or []) + [
                limitation_add]
        if capability_add and capability_add not in (model.get("capabilities") or []):
            model["capabilities"] = list(model.get("capabilities") or []) + [
                capability_add]
        model["revision"] = int(model.get("revision") or 0) + 1
        model["last_revision_reason"] = reason[:500]
        model["last_revision_evidence"] = evidence
        model["updated_at"] = time.time()
        self.unified.self_state["self_model"] = model
        self.unified.self_state["self_model_history"] = history[-50:]
        memory_id = self.memory.add(
            f"自我模型修订：{reason}",
            kind="episodic", source="model", status="model_inferred",
            confidence=0.8, importance=0.8,
            evidence_ids=[e for e in evidence if str(e).startswith("mem_")],
            subject_key="self_model_revision")
        return {"status": "revised", "memory_id": memory_id,
                "revision": model["revision"],
                "model": model, "history_count": len(history)}

    def entity_continuity_candidates(self, limit: int = 80, *, observation_id: str = "") -> list[dict]:
        """Compare actual object crops across observations; never merge identities."""
        objects = []
        for row in self.memory.visual_objects():
            try:
                state = json.loads(row.get("state_json") or "{}")
            except Exception:
                state = {}
            signature = state.get("appearance_signature") or {}
            if (signature.get("status") != "signature" or signature.get("scope") != "object"
                    or not row.get("observation_id") or not state.get("bbox")
                    or not state.get("object_crop_reference") or not row.get("source_image")):
                continue
            if not signature.get("phash") or not signature.get("color_histogram_4x4x4"):
                continue
            row["_state"] = state
            row["_signature"] = signature
            row["_attributes"] = set(state.get("attributes") or [])
            objects.append(row)
        objects.sort(key=lambda r: float(r.get("created_at") or 0.0), reverse=True)
        objects = objects[:limit]
        hashes = {}
        for row in objects:
            path = Path(row["source_image"])
            if path not in hashes:
                try:
                    hashes[path] = hashlib.sha256(path.read_bytes()).hexdigest()
                except OSError:
                    hashes[path] = None
            row["_frame_hash"] = hashes[path]
        candidates = []
        for i in range(len(objects)):
            for j in range(i + 1, len(objects)):
                a, b = objects[i], objects[j]
                if observation_id and observation_id != a["observation_id"]:
                    continue
                if (not a["_frame_hash"] or not b["_frame_hash"] or a["_frame_hash"] == b["_frame_hash"]
                        or not a.get("created_at") or not b.get("created_at") or a["created_at"] <= b["created_at"]
                        or a.get("label") in ("人", "人物", "person", "human")):
                    continue
                if a.get("observation_id") == b.get("observation_id"):
                    continue
                if str(a.get("label")) != str(b.get("label")):
                    continue
                sa, sb = a["_signature"], b["_signature"]
                try:
                    ph = bin(int(sa["phash"], 16) ^ int(sb["phash"], 16)).count("1")
                    ca = sa["color_histogram_4x4x4"]
                    cb = sb["color_histogram_4x4x4"]
                    if len(ca) != 64 or len(cb) != 64 or len(sa["phash"]) != 16 or len(sb["phash"]) != 16:
                        continue
                    color = sum(abs(float(x) - float(y))
                                for x, y in zip(ca, cb)) / 2.0
                except Exception:
                    continue
                aa, ab = a["_attributes"], b["_attributes"]
                union = aa | ab
                jac = len(aa & ab) / len(union) if union else 0.0
                score = 0.5 * (1.0 - ph / 64.0) + 0.3 * (1.0 - min(1.0, color)) + 0.2 * jac
                candidates.append({
                    "a": a.get("object_instance_id"),
                    "b": b.get("object_instance_id"),
                    "label": a.get("label"),
                    "a_observation": a.get("observation_id"),
                    "b_observation": b.get("observation_id"),
                    "source_images": [a["source_image"], b["source_image"]],
                    "crop_references": [row["_state"]["object_crop_reference"] for row in (a,b)],
                    "frame_sha256": [a["_frame_hash"], b["_frame_hash"]],
                    "score_type": "uncalibrated_similarity",
                    "phash_distance": ph,
                    "color_distance": round(color, 6),
                    "attribute_jaccard": round(jac, 4),
                    "score": round(score, 4),
                    "status": ("possible_same_entity" if score >= 0.78
                               else "unknown"),
                    "same_identity": "unknown",
                    "evidence": ["object crop pHash", "color histogram",
                                 "attributes"],
                    "note": "candidate only; no identity merge",
                })
        candidates.sort(key=lambda c: c["score"], reverse=True)
        candidates = candidates[:40]
        if not observation_id:
            self.unified.self_state["entity_continuity_candidates"] = candidates
        return candidates

    def classify_prediction_errors(self) -> list[dict]:
        """Classify observed prediction disagreements without assuming physical change."""
        classified = []
        for item in (self.unified.world_state.get("prediction_history") or []):
            if not item.get("disagreement"):
                continue
            expected = [str(x) for x in (item.get("expected") or [])]
            actual = [str(x) for x in (item.get("actual") or [])]
            e = expected[0] if expected else ""
            a = actual[0] if actual else ""
            er, _, et = e.partition(":")
            ar, _, at = a.partition(":")
            if er and er == ar and et and at and et != at:
                kind = "target_or_description_variant"
            elif er and ar and er != ar and et == at:
                kind = "relation_wording_variant"
            elif er and ar and er != ar and et != at:
                kind = "both_varied"
            else:
                kind = "unclassified"
            classified.append({
                "issued_at": item.get("issued_at"),
                "expected": e, "actual": a,
                "kind": kind,
                "physical_change_confirmed": False,
                "note": ("classification is about text relation only; it does not "
                         "establish a physical change or a prediction failure"),
            })
        self.unified.self_state["prediction_error_classes"] = classified
        return classified

    def consolidate_questions(self) -> dict:
        """Merge exact duplicate questions while preserving every original record."""
        questions = list(self.unified.self_state.get("autonomous_questions") or [])
        groups = {}
        for q in questions:
            if q.get("status") in ("merged", "resolved", "abandoned"):
                continue
            knowledge = q.get("current_knowledge") or {}
            key = (str(knowledge.get("expected") or ""),
                   str(knowledge.get("actual") or ""),
                   str(q.get("origin") or ""))
            groups.setdefault(key, []).append(q)
        merged = 0
        for key, items in groups.items():
            if len(items) <= 1:
                continue
            primary = items[0]
            aliases = [q.get("question_id") for q in items[1:]]
            primary.setdefault("merged_questions", [])
            primary["merged_questions"].extend(aliases)
            primary["merged_questions"] = list(dict.fromkeys(
                primary["merged_questions"]))
            for q in items[1:]:
                q["status"] = "merged"
                q["merged_into"] = primary.get("question_id")
                merged += 1
        self.unified.self_state["autonomous_questions"] = questions
        return {"groups": len(groups), "merged": merged,
                "active": sum(1 for q in questions
                              if q.get("status") not in ("merged", "resolved", "abandoned"))}

    def form_questions(self, limit: int = 3) -> list[dict]:
        """Form questions from actual prediction disagreements, without templates from a fixed list."""
        self.consolidate_questions()
        questions = list(self.unified.self_state.get("autonomous_questions") or [])
        existing = {str(q.get("signature")) for q in questions}
        for item in (self.unified.world_state.get("prediction_history") or []):
            if len(questions) >= limit:
                break
            if not item.get("disagreement"):
                continue
            expected = " / ".join(str(x) for x in (item.get("expected") or []))
            actual = " / ".join(str(x) for x in (item.get("actual") or []))
            signature = f"{item.get('source_observation')}|{expected}|{actual}"
            if signature in existing:
                continue
            qid = "q_" + hashlib.sha1(signature.encode("utf-8")).hexdigest()[:10]
            question = {
                "question_id": qid,
                "signature": signature,
                "original_question": (
                    f"为什么同一对象的相对位置描述从「{expected}」变成「{actual}」？"),
                "source_experience": item.get("source_observation"),
                "source_observation": item.get("observation"),
                "current_knowledge": {
                    "expected": expected, "actual": actual,
                    "scope": item.get("scope"),
                },
                "unknown": [
                    "是否发生了真实位置变化",
                    "是否只是观察视角或语言描述变化",
                    "是否关联到了错误实体",
                ],
                "competing_hypotheses": [
                    "physical_position_change",
                    "viewpoint_or_description_change",
                    "entity_identity_error",
                ],
                "evidence_needed": [
                    "同一实体的新观察",
                    "固定参考物与相对位置",
                    "独立于当前描述的视觉证据",
                ],
                "possible_observation": "next stable observation of the same label",
                "priority": 0.82,
                "uncertainty": 0.6,
                "origin": "prediction_disagreement",
                "status": "open",
                "created_at": time.time(),
            }
            questions.append(question)
            existing.add(signature)
        self.unified.self_state["autonomous_questions"] = questions[-40:]
        return self.unified.self_state["autonomous_questions"]

    def observe_for_question(self, question_id: str) -> dict:
        """Acquire one fresh raw camera observation for an existing question."""
        questions = list(self.unified.self_state.get("autonomous_questions") or [])
        question = next((q for q in questions if q.get("question_id") == question_id), None)
        if question is None:
            return {"status": "question_missing"}
        permission = dict(self.unified.self_state.get("multisensory_permission") or {})
        if not permission.get("camera_permission"):
            request = {
                "request_id": "oreq_" + uuid.uuid4().hex[:10],
                "source_question_id": question_id,
                "required_modality": "camera",
                "observation_goal": "resolve question with a fresh observation",
                "status": "awaiting_authorization",
                "created_at": time.time(),
            }
            requests = list(self.unified.self_state.get("observation_requests") or [])
            requests.append(request)
            self.unified.self_state["observation_requests"] = requests[-30:]
            question["status"] = "awaiting_authorization"
            return request
        request = {
            "request_id": "oreq_" + uuid.uuid4().hex[:10],
            "source_question_id": question_id,
            "original_question": question.get("original_question"),
            "required_modality": "camera",
            "observation_goal": "fresh raw frame for a real question",
            "status": "authorized",
            "created_at": time.time(),
        }
        try:
            if getattr(self, "vision", None) is not None:
                self.vision.enable()
        except Exception:
            pass
        result = self.visual_observe(
            analyze=False, goal_id="question:" + question_id,
            target_concept="scene")
        request["result"] = result
        request["completed_at"] = time.time()
        request["status"] = (str(result.get("status"))
                             if result.get("status") else "unknown")
        request["fresh_observation"] = bool(result.get("observation"))
        request["original_source"] = "camera"
        requests = list(self.unified.self_state.get("observation_requests") or [])
        requests.append(request)
        self.unified.self_state["observation_requests"] = requests[-30:]
        if result.get("observation"):
            question["fresh_evidence"] = {
                "observation": result["observation"],
                "image_hash": result.get("image_hash"),
                "evidence_type": "fresh_observation",
                "analyzed": False,
                "time": time.time(),
            }
            question["status"] = "fresh_raw_observation_acquired"
        else:
            question["status"] = "evidence_acquisition_failed"
        return request

    def evaluate_question_evidence(self, question_id: str,
                                   analysis: dict) -> dict:
        """Evaluate one fresh semantic observation against a question."""
        questions = list(self.unified.self_state.get("autonomous_questions") or [])
        question = next((q for q in questions if q.get("question_id") == question_id), None)
        if question is None:
            return {"status": "question_missing"}
        relations = [str(r.get("relation", "")) + ":" + str(r.get("object", ""))
                     for r in (analysis.get("spatial_relations") or [])]
        expected = str((question.get("current_knowledge") or {}).get("expected") or "")
        expected_target = expected.split(":")[-1]
        relation_match = any(expected_target and expected_target in r
                             for r in relations)
        evidence = question.get("fresh_evidence") or {}
        evidence["analysis"] = analysis
        evidence["evidence_type"] = "fresh_observation_semantic_model"
        evidence["analyzed"] = True
        evidence["analysis_time"] = time.time()
        question["fresh_evidence"] = evidence
        question["evidence_evaluation"] = {
            "expected_relation": expected,
            "fresh_relations": relations,
            "relation_match": bool(relation_match),
            "verdict": ("partially_supports_description_hypothesis"
                        if relation_match else "does_not_distinguish_hypotheses"),
            "identity_resolved": False,
            "same_entity_confirmed": False,
            "note": ("one fresh frame describes the person sitting on a chair; "
                     "it does not prove the earlier frame and this frame are the "
                     "same entity, nor that the earlier description was wrong"),
            "time": time.time(),
        }
        question["status"] = ("partially_resolved" if relation_match
                              else "evidence_evaluated_insufficient")
        question["resolution"] = {
            "status": question["status"],
            "still_unknown": ["same entity identity", "physical change vs viewpoint",
                              "model description stability"],
        }
        self.unified.self_state["autonomous_questions"] = questions
        world = dict(self.unified.world_state or {})
        world.setdefault("question_evidence", {})[question_id] = {
            "observation_id": (evidence.get("observation") or {}).get("observation_id"),
            "image": (evidence.get("observation") or {}).get("path"),
            "analysis": analysis,
            "evaluation": question["evidence_evaluation"],
            "source": "fresh_observation_semantic_model",
            "time": time.time(),
        }
        world["updated_at"] = time.time()
        self.unified.world_state = world
        self.memory.add(
            f"[question evidence] {question_id}; verdict="
            f"{question['evidence_evaluation']['verdict']}; "
            f"relations={relations}; identity unresolved",
            kind="episodic", source="observation", status="hypothesis",
            confidence=0.5, importance=0.5, subject_key="自主问题证据")
        return {"question_id": question_id, "status": question["status"],
                "evaluation": question["evidence_evaluation"]}

    def consume_question_evidence(self, question_id: str,
                                  force: bool = False) -> dict:
        """Consume one evaluated observation into Concept/Prediction/Memory."""
        evidence = (self.unified.world_state.get("question_evidence") or {}).get(question_id)
        if not evidence:
            return {"status": "no_question_evidence"}
        if evidence.get("consumed") and not force:
            return {"status": "already_consumed"}
        analysis = evidence.get("analysis") or {}
        relations = analysis.get("spatial_relations") or []
        relation = next((r for r in relations
                         if str(r.get("subject")) == "人"
                         and str(r.get("relation")) == "坐在"), None)
        observation_id = evidence.get("observation_id")
        created_relation = None
        if relation:
            updated = self.memory.update_concept_relation(
                "人", "坐在", "椅子",
                status="fresh_observation_supports_relation",
                source="fresh_observation_semantic_model",
                evidence=f"{observation_id}; one fresh frame; not independent identity evidence",
                uncertainty=0.6)
            if not updated:
                created_relation = self.memory.add_concept_relation(
                    "人", "坐在", "椅子",
                    status="single_observation_candidate",
                    source="fresh_observation",
                    evidence=f"{observation_id}; model-inferred relation, not independent confirmation",
                    uncertainty=0.7)
            created_relation = created_relation or updated
        prediction = None
        if relation:
            prediction = {
                "issued_at": time.time(),
                "expected": ["坐在:椅子"],
                "source_observation": observation_id,
                "basis": question_id,
                "status": "pending",
                "scope": "next observation containing 人; identity unknown",
                "provenance": "fresh_observation_semantic_model",
            }
            history = list(self.unified.world_state.get("prediction_history") or [])
            duplicate = any(
                p.get("basis") == question_id
                and p.get("source_observation") == observation_id
                for p in history)
            if not duplicate:
                history.append(prediction)
                self.unified.world_state["prediction_history"] = history[-100:]
            else:
                prediction = next(p for p in history
                                  if p.get("basis") == question_id
                                  and p.get("source_observation") == observation_id)
        self.memory.add(
            f"[evidence consumed] {question_id}; relation=人坐在椅子; "
            f"observation={observation_id}; status=single_observation_candidate; "
            "not identity confirmation",
            kind="episodic", source="observation", status="hypothesis",
            confidence=0.5, importance=0.6, subject_key="证据消费")
        evidence["consumed"] = True
        evidence["consumed_at"] = time.time()
        evidence["consumed_into"] = {
            "concept_relation": bool(created_relation),
            "prediction": prediction is not None,
            "memory": True,
        }
        self.unified.world_state["question_evidence"][question_id] = evidence
        return {"status": "consumed", "concept_relation": bool(created_relation),
                "prediction": prediction, "observation_id": observation_id}

    def settle_pending_question_predictions(self) -> list[dict]:
        """Settle a pending relation prediction with a later actual object observation."""
        history = list(self.unified.world_state.get("prediction_history") or [])
        settled = []
        for item in history:
            if item.get("status") != "pending":
                continue
            expected = list(item.get("expected") or [])
            target = str(expected[0]).split(":")[-1] if expected else ""
            if not target:
                continue
            try:
                rows = self.memory._db.execute(
                    "SELECT observation_id, created_at, state_json FROM visual_objects "
                    "WHERE label='人' AND created_at>? ORDER BY created_at ASC LIMIT 10",
                    (float(item.get("issued_at") or 0.0),)).fetchall()
            except Exception:
                rows = []
            for row in rows:
                try:
                    state = json.loads(row["state_json"] or "{}")
                except Exception:
                    continue
                relations = state.get("relative_positions") or []
                if not any(target in str(r) for r in relations):
                    continue
                item["status"] = "supported"
                item["actual"] = relations
                item["observation"] = row["observation_id"]
                item["observed_at"] = float(row["created_at"] or 0.0)
                item["evaluation"] = {
                    "relation_match": True,
                    "identity_resolved": False,
                    "note": ("a later observation repeats the expected relation; "
                             "the observation does not confirm the same identity"),
                }
                settled.append({"prediction": item, "question": item.get("basis")})
                break
            else:
                item["status"] = "awaiting_fresh_observation"
                item["evaluation"] = {
                    "relation_match": None,
                    "identity_resolved": False,
                    "note": "no later actual person observation with the expected relation",
                }
        self.unified.world_state["prediction_history"] = history
        # A settled relation creates one follow-up question about identity.
        questions = list(self.unified.self_state.get("autonomous_questions") or [])
        if settled:
            qid = "q_follow_" + settled[0]["prediction"].get("basis", "unknown")
            if not any(q.get("question_id") == qid for q in questions):
                questions.append({
                    "question_id": qid,
                    "original_question": ("新观察再次描述“人坐在椅子上”，但旧观察曾描述"
                                          "“坐在床上”。这些观察是否属于同一实体？"),
                    "source_experience": settled[0]["prediction"].get("observation"),
                    "source_observation": settled[0]["prediction"].get("observation"),
                    "current_knowledge": {
                        "expected": "坐在:椅子",
                        "actual": settled[0]["prediction"].get("actual"),
                    },
                    "unknown": ["同一实体身份", "位置变化原因", "描述稳定性"],
                    "competing_hypotheses": [
                        "same_entity_position_change",
                        "different_entities",
                        "viewpoint_or_description_change",
                    ],
                    "evidence_needed": ["同一实体的独立身份证据",
                                        "多个时间点的稳定观察"],
                    "priority": 0.85,
                    "uncertainty": 0.65,
                    "origin": "settled_prediction_followup",
                    "status": "open",
                    "created_at": time.time(),
                })
        self.unified.self_state["autonomous_questions"] = questions[-40:]
        return settled

    def record_face_identity_evidence(self, question_id: str, source_id: str,
                                      target_id: str, cosine: float,
                                      source_det: float = 0.0,
                                      target_det: float = 0.0) -> dict:
        """Record independent face-embedding evidence without calling it absolute proof."""
        questions = list(self.unified.self_state.get("autonomous_questions") or [])
        question = next((q for q in questions if q.get("question_id") == question_id), None)
        if question is None:
            return {"status": "question_missing"}
        threshold = 0.5
        supported = (float(cosine) >= threshold
                     and float(source_det) >= 0.5 and float(target_det) >= 0.5)
        evidence = {
            "source_observation": source_id,
            "target_observation": target_id,
            "model": "insightface/buffalo_s",
            "cosine_similarity": round(float(cosine), 4),
            "detection_scores": [round(float(source_det), 4),
                                 round(float(target_det), 4)],
            "threshold": threshold,
            "status": ("face_identity_supported" if supported
                       else "face_identity_insufficient"),
            "independent_of_qwen": True,
            "same_camera": True,
            "calibrated_on_labeled_set": False,
            "note": ("two real frames, independent face embeddings; supports "
                     "same-person hypothesis, not absolute proof"),
            "time": time.time(),
        }
        previous = question.get("identity_evidence")
        if previous:
            history = list(question.get("identity_evidence_history") or [])
            history.append(previous)
            question["identity_evidence_history"] = history[-20:]
        question["identity_evidence"] = evidence
        question["status"] = ("partially_resolved" if supported
                              else "partially_evaluated")
        if supported:
            question["resolution"] = {
                "status": "face_identity_supported",
                "identity_resolved": False,
                "still_unknown": ["absolute identity", "cross-day continuity",
                                  "threshold calibration"],
            }
        self.unified.self_state["autonomous_questions"] = questions
        world = dict(self.unified.world_state or {})
        world.setdefault("identity_evidence", {})[question_id] = evidence
        world["updated_at"] = time.time()
        self.unified.world_state = world
        self.memory.add(
            f"[face identity evidence] {question_id}; cosine={cosine:.4f}; "
            f"source={source_id}; target={target_id}; supported={supported}",
            kind="episodic", source="observation", status="hypothesis",
            confidence=0.7 if supported else 0.3, importance=0.7,
            subject_key="独立身份证据")
        return evidence

    def investigate_question(self, question_id: str) -> dict:
        questions = list(self.unified.self_state.get("autonomous_questions") or [])
        question = next((q for q in questions if q.get("question_id") == question_id), None)
        if question is None:
            return {"status": "question_missing"}
        if question.get("status") == "merged":
            return {"status": "question_merged",
                    "merged_into": question.get("merged_into")}
        if (question.get("status") in ("partially_evaluated", "partially_resolved",
                                       "awaiting_evidence", "awaiting_discriminating_evidence",
                                       "tentatively_understood")
                and not (question.get("fresh_evidence") or {}).get("analyzed")):
            identity = question.get("identity_evidence") or {}
            evaluation = question.get("evidence_evaluation") or {}
            if identity.get("status") == "face_identity_supported":
                belief = ("同一人物在同一场景下有独立人脸支持，但跨日证据不足；"
                          "当前倾向于是同一人，但不是绝对确认。")
                hypothesis = "same_person_supported_within_session"
                confidence = 0.65
            elif evaluation.get("relation_match"):
                belief = ("现有新观察支持该关系描述；但尚未区分真实变化、视角变化"
                          "和身份关联错误。")
                hypothesis = "description_relation_supported"
                confidence = 0.55
            else:
                belief = ("现有证据不足以决定；主体保留多个竞争解释，不把未知"
                          "当作确定答案。")
                hypothesis = "unresolved_plural"
                confidence = 0.35
            question["subject_belief"] = {
                "belief": belief,
                "hypothesis": hypothesis,
                "confidence": confidence,
                "status": "tentative",
                "evidence_used": {
                    "identity": identity.get("status"),
                    "relation_match": evaluation.get("relation_match"),
                },
                "time": time.time(),
            }
            question["status"] = "tentatively_understood"
            self.unified.self_state["autonomous_questions"] = questions
            self.memory.add(
                f"[subject belief] {question_id}; hypothesis={hypothesis}; "
                f"confidence={confidence}; {belief}",
                kind="episodic", source="hypothesis", status="hypothesis",
                confidence=confidence, importance=0.6, subject_key="主体判断")
            return {"status": "tentatively_understood",
                    "question_id": question_id,
                    "new_observation": False,
                    "belief": question["subject_belief"]}
        candidates = self.entity_continuity_candidates(observation_id=str(
            question.get("source_observation") or ""))
        question["status"] = "awaiting_discriminating_evidence" if not candidates else "partially_evaluated"
        question["last_investigation"] = {
            "time": time.time(),
            "candidate_count": len(candidates),
            "evidence_kind": "historical_appearance_only",
            "new_observation": False,
            "note": ("no new camera observation; existing image features cannot "
                     "separate position change from viewpoint/description change"),
        }
        self.unified.self_state["autonomous_questions"] = questions
        return {"status": question["status"], "question_id": question_id,
                "candidates": candidates[:3],
                "new_observation": False}

    def update_world_state(self, limit: int = 200) -> dict:
        """Build a traceable entity/state view from actual visual objects."""
        objects = []
        for row in self.memory.visual_objects():
            try:
                state = json.loads(row.get("state_json") or "{}")
            except Exception:
                state = {}
            if not row.get("entity_id"):
                continue
            view = {
                "entity_id": row.get("entity_id"),
                "object_instance_id": row.get("object_instance_id"),
                "observation_id": row.get("observation_id"),
                "label": row.get("label"),
                "bbox": state.get("bbox"),
                "attributes": state.get("attributes") or [],
                "scene": state.get("scene"),
                "observed_at": float(row.get("created_at") or 0.0),
                "source": "visual_object",
                "confidence": float(row.get("uncertainty") or 0.0),
            }
            self.memory.record_entity_state({**view, "state": view})
            objects.append(view)
        objects.sort(key=lambda x: x["observed_at"])
        entities = {}
        for item in objects[-limit:]:
            entity = entities.setdefault(item["entity_id"], {
                "entity_id": item["entity_id"],
                "label": item["label"],
                "observations": [],
                "positions": [],
                "attributes_seen": [],
                "first_seen": item["observed_at"],
                "last_seen": item["observed_at"],
                "identity_status": "provisional_entity_id",
                "source": "visual_objects",
            })
            entity["observations"].append(item["observation_id"])
            entity["last_seen"] = max(entity["last_seen"], item["observed_at"])
            if item.get("bbox"):
                entity["positions"].append({"observed_at": item["observed_at"],
                                            "bbox": item["bbox"]})
            for attr in item.get("attributes") or []:
                if attr not in entity["attributes_seen"]:
                    entity["attributes_seen"].append(attr)
        for entity in entities.values():
            entity["positions"] = entity["positions"][-20:]
            entity["observations"] = entity["observations"][-20:]
            entity["observation_count"] = len(entity["observations"])
            entity["state_history"] = self.memory.entity_states(
                entity["entity_id"], 50)
        candidates = self.entity_continuity_candidates()
        bundles = self.unified.self_state.get("experience_bundles") or []
        world = dict(self.unified.world_state or {})
        world["entity_state_view"] = {
            "entities": entities,
            "entity_count": len(entities),
            "evidence": ["visual_objects", "entity_state_history",
                         "appearance_signature"],
            "limitations": [
                "entity_id is provisional, not confirmed identity",
                "bbox is model-proposed and range-validated",
                "no spatial metric calibration",
            ],
        }
        world["continuity_candidates"] = candidates
        world["event_relations"] = [r for b in bundles
                                    for r in (b.get("event_relations") or [])]
        world["updated_at"] = time.time()
        self.unified.world_state = world
        return {"entities": len(entities), "states": len(objects),
                "candidates": len(candidates), "updated_at": time.time()}

    def temporal_relation(self, start_a: float, end_a: float,
                          start_b: float, end_b: float,
                          clock_uncertainty_s: float | None = None) -> dict:
        """Classify two observed intervals without causal inference."""
        uncertainty = (float(clock_uncertainty_s)
                       if clock_uncertainty_s is not None else None)
        tolerance = uncertainty if uncertainty is not None else 0.0
        if end_a < start_b - tolerance:
            relation = "before"
        elif end_b < start_a - tolerance:
            relation = "after"
        elif abs(start_a - start_b) <= tolerance and abs(end_a - end_b) <= tolerance:
            relation = "coincident_within_clock_uncertainty"
        elif start_a < end_b and start_b < end_a:
            relation = "temporally_overlapping"
        else:
            relation = "unknown"
        return {
            "relation": relation,
            "a": [start_a, end_a], "b": [start_b, end_b],
            "clock_uncertainty_s": uncertainty,
            "causal_relation": "unknown",
            "note": "temporal relation only; not evidence of one event or causation",
        }

    def event_identity_assessment(self, a: dict, b: dict) -> dict:
        """Compare two experiences without collapsing co-presence into identity."""
        ids_a = list(a.get("visual_events") or [])
        ids_b = list(b.get("visual_events") or [])
        entities = {"a": set(), "b": set()}
        try:
            for key, ids in (("a", ids_a), ("b", ids_b)):
                if not ids:
                    continue
                marks = ",".join("?" for _ in ids)
                rows = self.memory._db.execute(
                    "SELECT DISTINCT entity_id FROM visual_events "
                    f"WHERE event_id IN ({marks}) AND entity_id<>''", ids).fetchall()
                entities[key] = {str(r[0]) for r in rows}
        except Exception:
            pass
        shared = entities["a"] & entities["b"]
        same_observation = bool(a.get("visual_observation")
                                and a.get("visual_observation") ==
                                b.get("visual_observation"))
        if same_observation:
            status = "same_observation_not_same_event"
        elif shared:
            status = "shared_entity_possible_related"
        else:
            status = "different_or_unknown"
        ar = list(a.get("time_range") or [0.0, 0.0])
        br = list(b.get("time_range") or [0.0, 0.0])
        ar = (ar + [ar[0]])[:2]
        br = (br + [br[0]])[:2]
        result = {
            "a": a.get("experience_id"), "b": b.get("experience_id"),
            "status": status,
            "shared_entities": sorted(shared),
            "same_visual_observation": same_observation,
            "time_relation": self.temporal_relation(
                float(ar[0]), float(ar[1]), float(br[0]), float(br[1])),
            "same_event": "unknown",
            "causal_relation": "unknown",
            "note": ("a shared entity only supports possible relatedness; "
                     "co-occurrence is not evidence of one event or causation"),
            "time": time.time(),
        }
        history = list(self.unified.self_state.get("event_identity_assessments") or [])
        history.append(result)
        self.unified.self_state["event_identity_assessments"] = history[-100:]
        return result

    def event_relations_for(self, bundle: dict) -> list[dict]:
        """Pairwise observed event relations inside one experience."""
        event_time = bundle.get("event_time") or {}
        visual = list(event_time.get("visual") or [])
        audio = list(event_time.get("audio") or [])
        relations = []
        for vi, v in enumerate(visual):
            for ai, a in enumerate(audio):
                relation = self.temporal_relation(v, v, a, a)
                relations.append({
                    "visual_event_index": vi,
                    "audio_event_index": ai,
                    "visual_time": v,
                    "audio_time": a,
                    "relation": relation["relation"],
                    "causal_relation": "unknown",
                })
        return relations

    def predict_event_relation(self) -> dict:
        """A leave-one-out prediction over real observed relations."""
        bundles = list(self.unified.self_state.get("experience_bundles") or [])
        observed = []
        for bundle in bundles:
            for relation in self.event_relations_for(bundle):
                observed.append(relation["relation"])
        if len(observed) < 2:
            return {"status": "insufficient_relations", "count": len(observed)}
        history, actual = observed[:-1], observed[-1]
        counts = {}
        for relation in history:
            counts[relation] = counts.get(relation, 0) + 1
        predicted = max(counts, key=counts.get)
        result = {
            "status": "relation_supported" if predicted == actual else "relation_error",
            "predicted_relation": predicted,
            "actual_relation": actual,
            "history_counts": counts,
            "history_size": len(history),
            "uncertainty": 0.55,
            "note": "frequency prediction only; not causal",
            "time": time.time(),
        }
        predictions = list(self.unified.self_state.get("event_relation_predictions") or [])
        predictions.append(result)
        self.unified.self_state["event_relation_predictions"] = predictions[-20:]
        return result

    def build_experience_bundles(self, window_s: float = 10.0) -> list[dict]:
        """Unify existing sensor events into provisional experiences."""
        if self.unified is None:
            return []
        timeline = sorted(list(self.unified.self_state.get("sensor_timeline") or []),
                          key=lambda event: float(event.get("timestamp") or 0.0))
        bundles = []
        cluster = []
        for event in timeline:
            stamp = float(event.get("timestamp") or 0.0)
            if cluster and stamp - float(cluster[0].get("timestamp") or 0.0) > window_s:
                bundles.append(cluster)
                cluster = []
            cluster.append(event)
        if cluster:
            bundles.append(cluster)
        output = []
        for group in bundles:
            sources = {str(e.get("source")) for e in group}
            if "vision" not in sources or "audio" not in sources:
                continue
            audio = [e for e in group if e.get("source") == "audio"]
            vision = [e for e in group if e.get("source") == "vision"]
            language = None
            for event in audio[-5:]:
                transcript = self.memory.audio_transcript_for(
                    str(event.get("observation_id") or ""))
                if transcript:
                    language = transcript
                    break
            if language and not language.get("reliable"):
                language = {**language, "status": "low_confidence_not_semantic"}
            output.append({
                "experience_id": "exp_" + hashlib.sha1(
                    ("|".join(str(e.get("event_id")) for e in group)).encode(
                        "utf-8")).hexdigest()[:10],
                "time_range": [min(float(e.get("timestamp") or 0.0) for e in group),
                               max(float(e.get("timestamp") or 0.0) for e in group)],
                "modalities": sorted(sources),
                "visual_events": [e.get("event_id") for e in vision],
                "audio_events": [e.get("event_id") for e in audio],
                "visual_observation": (vision[-1].get("observation_id")
                                       if vision else None),
                "audio_observation": (audio[-1].get("observation_id")
                                      if audio else None),
                "visual_timestamp": (float(vision[-1].get("timestamp") or 0.0)
                                     if vision else None),
                "audio_timestamp": (float(audio[-1].get("timestamp") or 0.0)
                                    if audio else None),
                "event_time": {
                    "visual": [float(e.get("timestamp") or 0.0) for e in vision],
                    "audio": [float(e.get("timestamp") or 0.0) for e in audio],
                    "source_clock": "unverified_shared_wallclock",
                },
                "observation_time": {
                    "visual": vision[-1].get("observation_id") if vision else None,
                    "audio": audio[-1].get("observation_id") if audio else None,
                },
                "ingestion_time": max(
                    float(e.get("ingested_at") or e.get("created_at")
                          or e.get("timestamp") or 0.0) for e in group),
                "processing_time": time.time(),
                "duration_s": (max(float(e.get("timestamp") or 0.0) for e in group)
                               - min(float(e.get("timestamp") or 0.0) for e in group)),
                "clock_uncertainty_s": None,
                "clock_uncertainty_note": "not measured; wall-clock equality is assumed",
                "temporal_relation": self.temporal_relation(
                    float(vision[-1].get("timestamp") or 0.0),
                    float(vision[-1].get("timestamp") or 0.0),
                    float(audio[-1].get("timestamp") or 0.0),
                    float(audio[-1].get("timestamp") or 0.0)),
                "event_relations": [],
                "language": language,
                "scene": vision[-1].get("scene"),
                "association": "temporal_proximity_only",
                "hypotheses": [
                    {"hypothesis": "vision_and_audio_may_belong_to_same_event",
                     "status": "possible", "confidence": 0.30},
                    {"hypothesis": "audio_source_is_visible_person",
                     "status": "unknown", "confidence": 0.0},
                ],
                "uncertainty": 0.6 if not (language and language.get("reliable")) else 0.4,
                "note": ("voice and visible person are co-temporal; identity and "
                         "causal attribution are not established"),
            })
        for bundle in output:
            bundle["event_relations"] = self.event_relations_for(bundle)
        self.unified.self_state["experience_bundles"] = output[-40:]
        return output

    def persist_experience_bundles(self) -> dict:
        bundles = self.build_experience_bundles()
        ids = []
        for bundle in bundles:
            ids.append(self.memory.add_sensor_experience(bundle))
        problems = []
        for bundle in bundles:
            language = bundle.get("language") or {}
            if language.get("reliable"):
                continue
            problems.append({
                "problem_id": "eq_" + hashlib.sha1(
                    str(bundle.get("experience_id")).encode("utf-8")).hexdigest()[:10],
                "question": ("同一时间窗内的视觉事件与听觉事件是否来自同一现实事件？"
                             "缺少什么证据才能判断？"),
                "source_experience": bundle.get("experience_id"),
                "source_observations": [bundle.get("visual_observation"),
                                        bundle.get("audio_observation")],
                "current_understanding": ("只有时间邻近；语言不可靠；"
                                          "不能把声音归因于画面人物"),
                "unknown": ["声音来源", "同一事件关系", "可见人物的发声状态"],
                "possible_interpretations": [
                    "same_event_but_unverified",
                    "coincidental_co_occurrence",
                    "different_sources",
                ],
                "uncertainty": bundle.get("uncertainty"),
                "status": "open",
                "created_at": time.time(),
            })
        self.unified.self_state["experience_problems"] = problems[-40:]
        return {"persisted": len(ids), "experience_ids": ids,
                "problems": len(problems)}

    def experience_prediction(self) -> dict:
        """A real temporal prediction from the existing experience series."""
        bundles = sorted(list(self.unified.self_state.get("experience_bundles") or []),
                         key=lambda b: float((b.get("time_range") or [0])[0]))
        if len(bundles) < 4:
            return {"status": "insufficient_experiences"}
        starts = [float((b.get("time_range") or [0])[0]) for b in bundles]
        gaps = [starts[i] - starts[i - 1] for i in range(1, len(starts) - 1)]
        model = self.unified.self_state.get("experience_prediction_model") or {}
        expected = (float(model.get("gap_s"))
                    if model.get("gap_s") is not None
                    else (sum(gaps) / len(gaps) if gaps else 0.0))
        predicted = starts[-2] + expected
        actual = starts[-1]
        error = actual - predicted
        result = {
            "prediction_id": "epred_" + uuid.uuid4().hex[:10],
            "status": "prediction_error" if abs(error) > max(10.0, expected * 0.5)
                      else "prediction_supported",
            "basis": model.get("basis") or "previous inter-experience intervals",
            "expected_gap_s": round(expected, 3),
            "predicted_next_experience_at": round(predicted, 3),
            "actual_next_experience_at": round(actual, 3),
            "error_s": round(error, 3),
            "sample_count": len(bundles),
            "uncertainty": 0.55,
            "note": "statistical timing prediction only; not a causal prediction",
            "created_at": time.time(),
        }
        history = list(self.unified.self_state.get("experience_predictions") or [])
        history.append(result)
        self.unified.self_state["experience_predictions"] = history[-20:]
        return result

    def correct_experience_predictor(self) -> dict:
        """Change the timing model after an observed prediction error."""
        bundles = sorted(list(self.unified.self_state.get("experience_bundles") or []),
                         key=lambda b: float((b.get("time_range") or [0])[0]))
        starts = [float((b.get("time_range") or [0])[0]) for b in bundles]
        gaps = sorted(starts[i] - starts[i - 1] for i in range(1, len(starts)))
        if not gaps:
            return {"status": "insufficient_experiences"}
        median = gaps[len(gaps) // 2]
        history = self.unified.self_state.get("experience_predictions") or []
        last = history[-1] if history else {}
        model = {
            "gap_s": round(float(median), 3),
            "basis": "median inter-experience interval after observed error",
            "changed_from": last.get("expected_gap_s"),
            "observed_error_s": last.get("error_s"),
            "method": "robust_median",
            "updated_at": time.time(),
        }
        self.unified.self_state["experience_prediction_model"] = model
        correction = {"status": "predictor_corrected", "model": model,
                      "previous_prediction": last}
        self.unified.self_state["experience_prediction_correction"] = correction
        return correction

    def investigate_experience(self, problem_id: str) -> dict:
        problem = next((p for p in self.unified.self_state.get(
            "experience_problems") or [] if p.get("problem_id") == problem_id), None)
        if problem is None:
            return {"status": "experience_problem_missing"}
        bundle = next((b for b in self.unified.self_state.get(
            "experience_bundles") or [] if b.get("experience_id") ==
            problem.get("source_experience")), None)
        if bundle is None:
            stored = next((b for b in self.memory.sensor_experiences(100)
                           if b.get("experience_id") ==
                           problem.get("source_experience")), None)
            if stored is not None:
                bundle = stored.get("data") or {}
        if bundle is None:
            return {"status": "experience_missing"}
        if not bundle.get("experience_id"):
            bundle["experience_id"] = problem.get("source_experience")
        language = bundle.get("language") or {}
        independent = bool(language.get("reliable"))
        assessor = None
        if getattr(self, "self_development", None) is not None:
            assessor = self.self_development.invoke_cross_modal_assessor(bundle)
        temporal = None
        temporal_source = "legacy_time_range_endpoints"
        if getattr(self, "self_development", None) is not None:
            time_range = bundle.get("time_range") or [0.0, 0.0]
            if bundle.get("visual_timestamp") is not None and bundle.get(
                    "audio_timestamp") is not None:
                temporal_source = "bundle_visual_audio_timestamps"
            temporal = self.self_development.invoke_temporal({
                "visual_timestamp": float(bundle.get("visual_timestamp")
                                          if bundle.get("visual_timestamp") is not None
                                          else time_range[0]),
                "audio_timestamp": float(bundle.get("audio_timestamp")
                                         if bundle.get("audio_timestamp") is not None
                                         else time_range[1]),
            })
        status = (str((assessor or {}).get("status"))
                  if assessor and assessor.get("status") in
                  ("possible", "unresolved", "conflicting")
                  else "unresolved_insufficient_evidence")
        if status == "unresolved":
            status = "unresolved_insufficient_evidence"
        identity_candidates = []
        for other in self.memory.sensor_experiences(8):
            if other.get("experience_id") == bundle.get("experience_id"):
                continue
            identity_candidates.append(self.event_identity_assessment(
                bundle, other.get("data") or {}))
            if len(identity_candidates) >= 5:
                break
        result = {
            "problem_id": problem_id,
            "experience_id": bundle.get("experience_id"),
            "status": status,
            "assessor": assessor,
            "temporal_audit": temporal,
            "temporal_timestamp_source": temporal_source,
            "event_temporal_relation": bundle.get("temporal_relation"),
            "event_time": bundle.get("event_time"),
            "event_relations": bundle.get("event_relations"),
            "event_identity_candidates": identity_candidates,
            "entity_hypotheses": [pair for pair, link in self.unified.world_state.get("identity_hypotheses", {}).items()
                                  if any(self.unified.world_state["object_observations"][key]["observation_id"]
                                         == bundle.get("visual_observation") for key in (link["prior"], link["current"]))],
            "independent_language": independent,
            "time_span": bundle.get("time_range"),
            "visual_observation": bundle.get("visual_observation"),
            "audio_observation": bundle.get("audio_observation"),
            "hypotheses_kept": [
                "same_event_but_unverified",
                "coincidental_co_occurrence",
                "different_sources",
            ],
            "next_action": "acquire a reliable spoken sample or an independent source cue",
            "time": time.time(),
        }
        problem["status"] = status
        problem["investigation"] = result
        self.unified.self_state["last_experience_investigation"] = result
        self.memory.add(
            f"[experience investigation] {problem_id}; {status}; "
            f"visual={bundle.get('visual_observation')}; audio={bundle.get('audio_observation')}; "
            "temporal co-occurrence is not causal attribution",
            kind="episodic", source="observation", status="hypothesis",
            confidence=0.35, importance=0.5, subject_key="经历研究")
        return result

    def timeline_stats(self) -> dict:
        if self.unified is None:
            return {}
        timeline = list(self.unified.self_state.get("sensor_timeline") or [])
        by_source: dict[str, int] = {}
        unique = set()
        for event in timeline:
            source = str(event.get("source") or "unknown")
            by_source[source] = by_source.get(source, 0) + 1
            if event.get("observation_id"):
                unique.add(str(event["observation_id"]))
        return {
            "total_records": len(timeline),
            "by_source": by_source,
            "unique_observation_ids": len(unique),
            "duplicate_records": len(timeline) - len(unique),
            "multimodal_events": len(self.unified.self_state.get(
                "multimodal_events") or []),
            "note": "total_records includes historical backfill and later audio segments",
        }

    def associate_sensor_events(self, window_s: float = 3.0) -> int:
        """Create temporal co-occurrence events; never a causal claim."""
        if self.unified is None:
            return 0
        timeline = list(self.unified.self_state.get("sensor_timeline") or [])
        existing = list(self.unified.self_state.get("multimodal_events") or [])
        known = {(tuple(e.get("visual_evidence") or []),
                  tuple(e.get("audio_evidence") or [])): e for e in existing}
        created = 0
        visuals = [e for e in timeline if e.get("source") == "vision"]
        audios = [e for e in timeline if e.get("source") == "audio"]
        for visual in visuals[-50:]:
            vt = float(visual.get("timestamp") or 0.0)
            for audio in audios[-100:]:
                at = float(audio.get("timestamp") or 0.0)
                end = at + float(audio.get("duration") or 0.0)
                if max(at - vt, vt - end, 0.0) > float(window_s):
                    continue
                key = ((visual.get("event_id"),), (audio.get("event_id"),))
                shared = [word for word in visual.get("labels", []) if len(word) >= 2
                          and word.casefold() in audio.get("accepted_transcript", "").casefold()]
                if key in known:
                    if shared and known[key].get("association") == "temporal_proximity_only":
                        known[key].update(association="possible_spoken_reference", shared_labels=shared,
                                          interpretation="possible reference to a visible object",
                                          alternatives=["unrelated use of the same label"],
                                          spatial_support=None, causal_support=None)
                    continue
                existing.append({
                    "shared_labels": shared, "spatial_support": None, "causal_support": None,
                    "alternatives": ["speech may refer to the observed object", "unrelated use of the same label"] if shared else [],
                    "event_id": "mev_" + uuid.uuid4().hex[:10],
                    "time_range": [min(vt, at), max(vt, at)],
                    "visual_evidence": [visual.get("event_id")],
                    "audio_evidence": [audio.get("event_id")],
                    "visual_observation": visual.get("observation_id"),
                    "audio_observation": audio.get("observation_id"),
                    "association": "possible_spoken_reference" if shared else "temporal_proximity_only",
                    "confidence": 0.45,
                    "uncertainty": 0.60,
                    "interpretation": "possible reference to a visible object" if shared else ("same-time-window co-occurrence; "
                                       "no causal relation established"),
                    "source_references": [visual.get("observation_id"),
                                          audio.get("observation_id")],
                })
                known[key] = existing[-1]
                created += 1
        self.unified.self_state["multimodal_events"] = existing[-50:]
        return created

    def record_sensor_event(self, source: str, kind: str, data: dict,
                            *, observation_id: str = "") -> dict:
        """Append one event to the shared multimodal timeline; no causal claim."""
        if self.unified is None:
            return {}
        event = {
            "event_id": "sev_" + uuid.uuid4().hex[:10],
            "timestamp": float(data.get("timestamp") or time.time()),
            "source": source,
            "kind": kind,
            "observation_id": observation_id or data.get(
                "observation_id") or data.get("audio_observation_id") or "",
            "uncertainty": float(data.get("uncertainty") or 0.5),
        }
        if source == "vision":
            event["labels"] = data.get("labels", [])
            if data.get("scene"):
                event["scene"] = data["scene"]
        if source == "audio":
            event["duration"] = data.get("duration", 0)
            if data.get("status") == "transcribed":
                event["accepted_transcript"] = str(data.get("transcript") or "")[:800]
        timeline = list(self.unified.self_state.get("sensor_timeline") or [])
        prior = next((item for item in reversed(timeline) if event["observation_id"]
                      and item.get("observation_id") == event["observation_id"]
                      and item.get("source") == source), None)
        if prior:
            if event.get("labels"):
                prior["labels"] = event["labels"]
                prior["kind"] = kind
                self.associate_sensor_events()
            if event.get("scene"):
                prior["scene"] = event["scene"]
            return prior
        recent_visual = [e for e in timeline[-20:]
                         if e.get("source") == "vision"
                         and abs(float(e.get("timestamp") or 0)
                                 - event["timestamp"]) <= 3.0]
        if source == "audio" and recent_visual:
            event["related_visual_event_id"] = recent_visual[-1].get("event_id")
            event["association"] = "temporal_proximity_only"
        timeline.append(event)
        self.unified.self_state["sensor_timeline"] = timeline[-200:]
        self.associate_sensor_events()
        return event

    def normalize_sensor_timeline(self) -> int:
        """Backfill the shared timeline from already stored observations."""
        if self.unified is None:
            return 0
        timeline = list(self.unified.self_state.get("sensor_timeline") or [])
        known = {str(e.get("observation_id") or "") for e in timeline}
        changed = 0
        for item in (self.unified.self_state.get("audio_observations") or []):
            oid = str(item.get("audio_observation_id") or "")
            if oid and oid not in known:
                timeline.append({
                    "event_id": "sev_" + uuid.uuid4().hex[:10],
                    "timestamp": float(item.get("timestamp") or time.time()),
                    "source": "audio", "kind": "audio_observation",
                    "observation_id": oid,
                    "uncertainty": float(item.get("uncertainty") or 0.55),
                })
                known.add(oid)
                changed += 1
        last_visual = self.unified.self_state.get("last_vision_understanding") or {}
        oid = str(last_visual.get("observation_id") or "")
        if oid and oid not in known:
            timeline.append({
                "event_id": "sev_" + uuid.uuid4().hex[:10],
                "timestamp": float(last_visual.get("time") or time.time()),
                "source": "vision", "kind": "semantic_visual_observation",
                "observation_id": oid,
                "uncertainty": 0.5,
            })
            changed += 1
        if changed:
            timeline.sort(key=lambda e: float(e.get("timestamp") or 0))
            self.unified.self_state["sensor_timeline"] = timeline[-200:]
        return changed

    def store_audio_segment(self, data: dict) -> dict:
        """Store one continuous-stream segment in existing Memory.

        Acoustic-only, mostly-silent fragments stay in a short bounded recent
        buffer instead of becoming long-term memories.
        """
        if self.unified is None:
            return data
        with self.lock:
            return self._store_segment_locked(data)

    def _store_segment_locked(self, data):
        short_term = data.get("status") != "transcribed" and not data.get("sound_events")
        if short_term:
            recent = list(self.unified.self_state.get("audio_recent") or [])
            recent.append(data)
            self.unified.self_state["audio_recent"] = recent[-50:]
            data["memory_id"] = None
            data["retention"] = "short_term_recent_buffer"
            data["sensor_event"] = self.record_sensor_event(
                "audio", "audio_stream_segment_unretained", data,
                observation_id=data["audio_observation_id"])
            return data
        text = (
            f"[audio observation {data['audio_observation_id']}] "
            f"duration={data['duration']}s; source={data['source_device']}; "
            f"transcript_status={data['transcript_status']}; "
            f"sound_events={data['sound_events']}; "
            f"features={json.dumps(data['acoustic_features'], ensure_ascii=False)}; "
            f"raw_audio_saved=false; segmenter={data.get('segmenter')}; "
            f"evidence={data['evidence_reference']}")
        memory_id = self.memory.add(
            text, kind="episodic", source="observation",
            status="directly_observed", confidence=0.65, importance=0.6,
            subject_key="audio_observation")
        data["memory_id"] = memory_id
        if data.get("transcript"):
            data["transcript_memory_id"] = self.memory.add(
                f"[audio transcript {data['audio_observation_id']}] "
                f"{data['transcript'][:2000]}",
                kind="semantic", source="model", status="model_inferred",
                confidence=float(data.get("confidence") or 0.6),
                importance=0.55, subject_key="audio_transcript")
        if data.get("transcript_memory_id"):
            social = self.unified.self_state.setdefault("social_models", {})
            context = social.get("unattributed_utterances", [])
            social["unattributed_utterances"] = (context + [{
                "observation_id": data["audio_observation_id"], "memory_id": data["transcript_memory_id"],
                "language": data.get("language"), "status": "asr_inferred", "speaker": None}])[-30:]
        self.unified.self_state["last_audio_observation"] = data
        history = list(self.unified.self_state.get("audio_observations") or [])
        history.append(data)
        self.unified.self_state["audio_observations"] = history[-100:]
        data["sensor_event"] = self.record_sensor_event(
            "audio", "audio_stream_segment", data,
            observation_id=data["audio_observation_id"])
        return data

    def _camera_sample(self, frame, ts, seq, sid, motion):
        from .prospection import sense
        model = self.ensure_world_model()
        tracks = model.ingest_stream(frame, ts, seq, sid) if model else {}
        if self.lock.acquire(blocking=False):
            try:
                from .forecast01 import observe_tracks
                observe_tracks(self,ts,tracks)
                if seq == 1:
                    self.record_sensor_event("vision","stream_start",{"timestamp":ts},observation_id=sid)
                sense(self, "vision", ts, dict(motion=motion/255, light=float(frame.mean())/255,
                      contrast=float(frame.std())/255, occupancy=len(tracks)/12))
            finally:
                self.lock.release()

    def _audio_sample(self, ts, features):
        from .prospection import sense
        if self.lock.acquire(blocking=False):
            try:
                sense(self, "audio", ts, dict(level=features["rms"], peak=features["peak"],
                      spectrum=features.get("spectral_centroid_hz",0)/24000))
            finally:
                self.lock.release()

    def start_continuous_streams(self, *, seconds: float = 30.0,
                                 camera: bool = True, microphone: bool = True,
                                 reason: str = "subject-selected continuous perception") -> dict:
        """Start bounded continuous streams under long-term permission."""
        if self.unified is None:
            return {}
        existing_cam = getattr(self, "camera_stream", None)
        existing_aud = getattr(self, "audio_stream", None)
        if ((existing_cam is not None and existing_cam.active)
                or (existing_aud is not None and existing_aud.active)):
            return {"status": "streams_already_active",
                    "session_id": (self.unified.self_state.get(
                        "multisensory_permission") or {}).get("active_session_id"),
                    "camera": existing_cam.status() if existing_cam else None,
                    "audio": existing_aud.status() if existing_aud else None}
        perm = dict(self.unified.self_state.get("multisensory_permission") or {})
        if camera and not perm.get("camera_permission"):
            camera = False
        if microphone and not perm.get("microphone_permission"):
            microphone = False
        if not (camera or microphone):
            return {"status": "sensor_blocked",
                    "reason": "no matching long-term permission"}
        seconds = max(0.0, float(seconds))
        from .streams import AudioStream, CameraStream
        started = []
        try:
            if camera:
                root = getattr(self, "state_root", None)
                kf_dir = (Path(root) / "observations" / "keyframes"
                          if root is not None else
                          Path("state") / "observations" / "keyframes")
                self.camera_stream = CameraStream(
                    self.vision, fps=4.0, max_seconds=seconds,
                    on_keyframe=self.note_keyframe_candidate,
                    keyframe_dir=kf_dir)
                self.camera_stream.sample = self._camera_sample
                try:
                    self.camera_stream.start()
                    started.append("camera")
                except RuntimeError as exc:
                    self.camera_stream.error = str(exc)
                    if not microphone:
                        raise
            if microphone:
                if not hasattr(self, "audio_stream"):
                    self.audio_stream = None
                self.audio_stream = AudioStream(
                    self.audio, self.store_audio_segment, max_seconds=seconds)
                self.audio_stream.sample = self._audio_sample
                self.audio_stream.start()
                started.append("microphone")
        except Exception as exc:
            for name in started:
                try:
                    (self.camera_stream.stop() if name == "camera"
                     else self.audio_stream.stop())
                except Exception:
                    pass
            return {"status": "stream_failed",
                    "error": f"{type(exc).__name__}: {exc}",
                    "started": started}
        session_id = "mses_" + uuid.uuid4().hex[:10]
        perm.update({
            "microphone_permission": bool(perm.get("microphone_permission")),
            "camera_permission": bool(perm.get("camera_permission")),
            "microphone_active": "microphone" in started,
            "camera_active": "camera" in started,
            "multimodal_active": bool("camera" in started
                                       and "microphone" in started),
            "active_session_id": session_id,
            "last_sensor_activity": time.time(),
        })
        self.unified.self_state["multisensory_permission"] = perm
        return {"status": "streams_started", "session_id": session_id,
                "started": started, "seconds": seconds,
                "camera": self.camera_stream.status() if camera else None,
                "audio": self.audio_stream.status() if microphone else None}

    def stop_continuous_streams(self) -> dict:
        result = {}
        for name in ("camera_stream", "audio_stream"):
            stream = getattr(self, name, None)
            if stream is not None:
                try:
                    result[name] = stream.stop()
                except Exception as exc:
                    result[name] = {"error": f"{type(exc).__name__}: {exc}"}
        if self.unified is not None:
            perm = dict(self.unified.self_state.get(
                "multisensory_permission") or {})
            perm.update({"microphone_active": False, "camera_active": False,
                         "multimodal_active": False, "active_session_id": ""})
            self.unified.self_state["multisensory_permission"] = perm
        return result

    def note_keyframe_candidate(self, candidate: dict) -> None:
        if self.unified is None:
            return
        self.unified.self_state["pending_visual_keyframe"] = dict(candidate)
        # A new keyframe is a new premise; do not let an earlier failed attempt
        # keep the Subject in a 15-minute cooldown for this frame.
        attempts = self.unified.self_state.get("learning_attempts")
        if isinstance(attempts, dict):
            attempts.pop("analyze:keyframe", None)
        if (getattr(self, "eager_vl", False) and getattr(self, "vision_analyzer", None) is not None
                and not getattr(self, "_keyframe_worker_running", False)):
            self._keyframe_worker_running = True
            threading.Thread(target=self._consume_keyframes,
                             daemon=True,
                             name="christus-keyframe-consumer").start()

    def _consume_keyframes(self) -> None:
        """Consume the newest keyframe without blocking the camera thread."""
        try:
            while self.unified is not None:
                candidate = dict(self.unified.self_state.get(
                    "pending_visual_keyframe") or {})
                if not candidate:
                    break
                if time.time() > float(candidate.get("expiry") or 0):
                    self.unified.self_state.pop("pending_visual_keyframe", None)
                    break
                try:
                    result = self._analyze_pending_keyframe()
                    self.unified.self_state["last_keyframe_consumer"] = {
                        "at": time.time(),
                        "status": result.get("status"),
                        "capture_time": candidate.get("timestamp"),
                        "latency_s": round(max(0.0, time.time() -
                            float(candidate.get("timestamp") or time.time())), 2),
                    }
                except Exception as exc:
                    self.unified.self_state["last_keyframe_consumer"] = {
                        "at": time.time(), "status": "failed",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                    break
                if time.time() > float(candidate.get("expiry") or 0):
                    break
        finally:
            self._keyframe_worker_running = False

    def link_gap_acquisition(self, gap_id: str, acquisition: dict) -> dict:
        """Link the new frame's target object to a gap as candidate evidence."""
        observation = (acquisition or {}).get("observation") or {}
        obs_id = str(observation.get("observation_id") or "")
        if not obs_id or self.unified is None:
            return {"status": "no_observation"}
        row = self.memory._db.execute(
            "SELECT * FROM knowledge_gaps WHERE gap_id=?", (gap_id,)).fetchone()
        if row is None:
            return {"status": "gap_not_found"}
        concept = str(row["concept"] or "")
        rows = self.memory.visual_objects(obs_id)
        target = [r for r in rows
                  if str(r.get("label") or "") == concept
                  or concept in str(r.get("label") or "")]
        if not target:
            return {"status": "target_not_visible", "observation_id": obs_id}
        evidence = []
        for row in target:
            try:
                state = json.loads(row.get("state_json") or "{}")
            except Exception:
                state = {}
            image = str(row.get("source_image") or "").replace(chr(92), "/")
            evidence.append({
                "evidence_id": row.get("object_instance_id"),
                "source": row.get("memory_id"),
                "timestamp": row.get("created_at"),
                "related_entity": row.get("entity_id"),
                "observation_reference": obs_id,
                "image": image,
                "acquisition_time": row.get("created_at"),
                "sensor_type": "camera",
                "model_source": "qwen3-vl",
                "raw_source_reference": row.get("source_image"),
                "dependency_group": (("image:" + image + "|model:qwen3-vl")
                                     if image else "memory:" + str(row.get("memory_id"))),
                "evidence_type": "model_interpretation",
                "confidence": 1.0 - float(row.get("uncertainty") or 0.5),
                "memory_status": "model_inferred",
                "revision": 0,
                "attributes": row.get("visible_attributes") or [],
                "relative_positions": state.get("relative_positions") or [],
                "supporting_hypothesis": [], "contradicting_hypothesis": [],
            })
        added = self.memory.add_gap_acquired_evidence(gap_id, evidence)
        return {"status": "linked" if added else "already_linked",
                "observation_id": obs_id, "evidence_added": added,
                "evidence": evidence}

    def start_object_tracking(self, bbox: dict, label: str = "",
                              entity_hint: str = "") -> dict:
        camera = getattr(self, "camera_stream", None)
        if camera is None or not getattr(camera, "active", False):
            started = self.start_continuous_streams(
                seconds=0, camera=True, microphone=False)
            if not (started.get("camera") or {}).get("active"):
                return {"status": "track_unavailable",
                        "reason": "camera stream could not start",
                        "start": started}
            camera = self.camera_stream
        result = camera.start_tracking(bbox, label=label,
                                       entity_hint=entity_hint)
        self.unified.self_state["active_object_track"] = {
            **result, "label": label, "entity_hint": entity_hint,
            "bbox": bbox, "requested_at": time.time()}
        return {**result, "camera": camera.status()}

    def object_tracking_status(self) -> dict:
        camera = getattr(self, "camera_stream", None)
        return camera.status() if camera is not None else {"track_status": "no_camera"}

    def record_object_track(self) -> dict:
        camera = getattr(self, "camera_stream", None)
        if camera is None or not getattr(camera, "track_id", None):
            return {"status": "no_track"}
        status = camera.status()
        history = list(getattr(camera, "track_history", []) or [])
        track = {
            "track_id": camera.track_id,
            "session_id": camera.session_id,
            "label": camera.track_label,
            "entity_hint": camera.track_entity_hint,
            "first_seen": history[0]["timestamp"] if history else camera.started_at,
            "last_seen": history[-1]["timestamp"] if history else time.time(),
            "position_history": history,
            "visibility_state": camera.track_status,
            "track_confidence": 0.6 if history else 0.0,
            "history_size": len(history),
        }
        event_id = self.memory.record_object_track(track)
        self.unified.self_state["last_object_track"] = {
            **track, "event_id": event_id, "recorded_at": time.time()}
        return {"status": "track_recorded", "event_id": event_id,
                "track": track, "camera": status}

    def ensure_language_engine(self):
        """Return a live local text engine, restarting a dead one once."""
        if os.environ.get("CHRISTUS_QWEN", "1") != "1":
            raise RuntimeError("Local Qwen is disabled")
        engine = getattr(self.language, "engine", None)
        process = getattr(engine, "process", None)
        alive = bool(process is not None and process.poll() is None)
        if alive:
            try:
                from urllib.request import urlopen
                with urlopen(str(engine.url) + "/health", timeout=2) as response:
                    if response.status == 200:
                        return engine
            except Exception:
                pass
        with self.lock:
            engine = getattr(self.language, "engine", None)
            process = getattr(engine, "process", None)
            if process is not None and process.poll() is None:
                try:
                    process.terminate()
                    process.wait(timeout=5)
                except Exception:
                    pass
            from .engine import DEFAULT_MODEL, LocalCognitiveEngine
            new_engine = LocalCognitiveEngine(
                model=DEFAULT_MODEL,
                context=int(os.environ.get("CHRISTUS_QWEN_CONTEXT", "4096")),
                n_gpu_layers=int(os.environ.get(
                    "CHRISTUS_QWEN_GPU_LAYERS", "16"))).start()
            self.language.engine = new_engine
            self.runtime.language = self.language
            return new_engine

    def init_self_development(self) -> dict:
        from .self_development import SelfDevelopmentCore
        engine = getattr(self.language, "engine", None)

        def llm(messages):
            live = self.ensure_language_engine()
            return live.complete(messages, json_mode=False,
                                 max_tokens=1200, temperature=0.2)

        self.self_development = SelfDevelopmentCore(
            Path(__file__).resolve().parents[1], self.unified,
            llm=llm, memory=self.memory)
        self.memory.attribute_normalizer = \
            self.self_development.normalize_attributes
        self.self_development.sync_self_model()
        last = self.unified.self_state.get("last_development") or {}
        if last.get("capability"):
            try:
                model = self.unified.self_model
                caps = list(model.get("capabilities") or [])
                text = "自主生成并验证能力：" + str(last["capability"])
                if text not in caps:
                    caps.append(text)
                    model["capabilities"] = caps[-40:]
                    model["last_revision_reason"] = (
                        "self-development activation recorded at startup")
                    model["last_revision_evidence"] = [last.get("development_id")]
                    model["updated_at"] = time.time()
                    model["revision"] = int(model.get("revision") or 0) + 1
            except Exception:
                pass
        return {"status": "ready",
                "capabilities": len(self.self_development.list_capabilities())}

    def visual_analyze_keyframe(self) -> dict:
        with self.lock:
            return self._analyze_pending_keyframe()

    def _analyze_pending_keyframe(self) -> dict:
        """Analyze the actual candidate frame, not a later snapshot."""
        if self.unified is None:
            return {"status": "unavailable"}
        perm = dict(self.unified.self_state.get(
            "multisensory_permission") or {})
        if not perm.get("camera_permission"):
            return {"status": "keyframe_blocked",
                    "reason": "camera permission is off"}
        analyzer = getattr(self, "vision_analyzer", None)
        if not callable(analyzer):
            return {"status": "keyframe_unavailable", "reason": "no VL analyzer"}
        candidate = dict(self.unified.self_state.get(
            "pending_visual_keyframe") or {})
        if not candidate:
            return {"status": "keyframe_unavailable",
                    "reason": "no pending candidate"}
        now = time.time()
        expiry = float(candidate.get("expiry") or 0.0)
        if expiry and now > expiry:
            self.unified.self_state.pop("pending_visual_keyframe", None)
            return {"status": "keyframe_expired",
                    "candidate": candidate, "reason": "candidate expired"}
        image = Path(str(candidate.get("image_reference") or ""))
        if not image.is_file():
            return {"status": "keyframe_unavailable",
                    "candidate": candidate,
                    "reason": "candidate image missing"}
        try:
            result = analyzer(str(image))
        except Exception as exc:
            return {"status": "keyframe_failed",
                    "candidate": candidate,
                    "reason": f"{type(exc).__name__}: {exc}"}
        parsed = result.get("parsed") if isinstance(result, dict) else None
        response_text = str((result or {}).get("response") or "")
        capture_time = float(candidate.get("timestamp") or now)
        latency = round(max(0.0, time.time() - capture_time), 2)
        memory_id = self.memory.add(
            f"[stream keyframe vision] image={image.name}; "
            f"{response_text[:3000]}",
            kind="semantic", source="model", status="model_inferred",
            confidence=0.45, importance=0.65, subject_key="视觉观察")
        capture_time = float(candidate["timestamp"])
        grounding = {}
        if isinstance(parsed, dict) and parsed.get("objects"):
            grounding = self.ground_visual_result({
                "observation_id": image.stem, "image": str(image), "memory_id": memory_id,
                "process": getattr(self, "process_identity", {}), "parsed": parsed,
                "response_file": result.get("response_file") or str(image), "capture_time": capture_time})
        event = self.record_sensor_event(
            "vision", "subject_keyframe_analysis",
            {"timestamp": capture_time, "labels": grounding.get("labels", []), "uncertainty": 0.5 if parsed else 0.8},
            observation_id=image.stem)
        self.unified.self_state["last_keyframe_analysis"] = {
            "candidate": candidate, "image": str(image.resolve()),
            "parsed": parsed, "grounding": grounding, "response": response_text[:4000],
            "memory_id": memory_id, "sensor_event": event,
            "time": time.time(), "latency_s": latency,
            "capture_time": capture_time,
        }
        if self.unified.self_state.get("pending_visual_keyframe") == candidate:
            self.unified.self_state.pop("pending_visual_keyframe", None)
        return {"status": "keyframe_analyzed" if isinstance(parsed, dict) and isinstance(parsed.get("objects"), list) else "keyframe_semantics_unavailable", "image": str(image.resolve()),
                "parsed": parsed, "memory_id": memory_id,
                "sensor_event": event}

    def update_entity_history(self, understanding, rows):
        """Extend the existing Subject world state only at the live observation entry point."""
        world = self.unified.world_state
        oid = understanding["observation_id"]
        capture = understanding.get("capture_time")
        states = world.setdefault("object_observations", {})
        links = world.setdefault("identity_hypotheses", {})
        predictions = world.setdefault("entity_predictions", {})
        candidates = self.entity_continuity_candidates(observation_id=oid)
        events = {}
        for e in self.memory._db.execute("SELECT entity_id,event_id FROM visual_events WHERE observation_id=?", (oid,)):
            events.setdefault(e["entity_id"], []).append(e["event_id"])
        try:
            frame_digest = hashlib.sha256(Path(understanding["image"]).read_bytes()).hexdigest()
        except OSError:
            frame_digest = None
        added = []
        for row in rows:
            key = row["object_instance_id"]
            if key in states:
                continue
            state = json.loads(row.get("state_json") or "{}")
            label = row["label"]
            states[key] = {"observation_id": oid, "label": label, "cluster": row.get("entity_id"),
                "observation_time": capture, "record_time": row["created_at"], "image": row["source_image"],
                "crop": state.get("object_crop_reference"), "bbox": state.get("bbox"),
                "position": state.get("relative_positions") or [], "attributes": state.get("attributes") or [],
                "memory_id": row["memory_id"], "event_ids": events.get(row.get("entity_id"), []),
                "provenance": "visual_model_description", "uncertainty": row["uncertainty"]}
            alternatives = [match for match in candidates if match["a"] == key]
            plausible = [match for match in alternatives if match["status"] == "possible_same_entity"]
            # Retain the closest comparison as unresolved when all are weak.
            for match in plausible or alternatives[:1]:
                older = match["b"]
                before = states.get(older)
                if not before:
                    prior = self.memory._db.execute("SELECT * FROM visual_objects WHERE object_instance_id=?", (older,)).fetchone()
                    description = json.loads(prior["state_json"] or "{}")
                    before = states[older] = {"observation_id": prior["observation_id"], "label": prior["label"],
                        "cluster": prior["entity_id"], "observation_time": None, "record_time": prior["created_at"],
                        "image": prior["source_image"], "crop": description.get("object_crop_reference"),
                        "bbox": description.get("bbox"), "position": description.get("relative_positions") or [],
                        "attributes": description.get("attributes") or [], "memory_id": prior["memory_id"],
                        "event_ids": [e[0] for e in self.memory._db.execute(
                            "SELECT event_id FROM visual_events WHERE observation_id=? AND entity_id=?",
                            (prior["observation_id"],prior["entity_id"]))],
                        "provenance": "retrieved_prior_description", "uncertainty": prior["uncertainty"]}
                after = states[key]
                pair = older + "/" + key
                position_diff = (set(before["position"]) != set(after["position"])
                                 if before["position"] and after["position"] else None)
                links[pair] = {"prior": older, "current": key, "label": label,
                    "status": "possible_same_entity" if plausible else "unresolved",
                    "score": match["score"], "score_type": match["score_type"], "frame_sha256": match["frame_sha256"],
                    "shared_attributes": sorted(set(before["attributes"]) & set(after["attributes"])),
                    "description_added": sorted(set(after["attributes"]) - set(before["attributes"])),
                    "description_omitted": sorted(set(before["attributes"]) - set(after["attributes"])),
                    "relative_position_description_changed": position_diff, "cause": None,
                    "alternatives": ["same object", "similar object", "viewpoint or description changed"],
                    "memory_refs": [before["memory_id"], after["memory_id"]], "history": []}
                added.append(pair)
            forecast = predictions.get(label)
            if (forecast and forecast["status"] == "pending" and capture and capture > forecast["issued_at"]
                    and forecast["source_image"] != row["source_image"] and forecast["source_observation"] != oid):
                if frame_digest and frame_digest != forecast["source_hash"] and states[key]["position"]:
                    forecast.update(status="evaluated", actual=states[key]["position"], observation=oid,
                                    observed_at=capture, disagreement=set(forecast["expected"]) != set(states[key]["position"]))
            if frame_digest and states[key]["position"] and (not forecast or forecast["status"] == "evaluated"):
                if forecast:
                    world.setdefault("prediction_history", []).append(dict(forecast))
                predictions[label] = {"issued_at": time.time(), "expected": states[key]["position"],
                    "source_observation": oid, "source_image": row["source_image"],
                    "source_hash": frame_digest,
                    "basis": key, "status": "pending", "scope": "next located description of this label; identity unknown"}
        return added

    def review_world_hypothesis(self, pair):
        world = self.unified.world_state
        link = world.get("identity_hypotheses", {}).get(pair)
        if not link:
            return {"status": "world_hypothesis_unavailable"}
        sources = [self.memory._db.execute("SELECT status,revision FROM memories WHERE memory_id=?", (mid,)).fetchone()
                   for mid in link["memory_refs"]]
        withdrawn = any(not r or r["status"] in ("corrected", "disputed") for r in sources)
        status = "possible_same_entity" if link["score"] >= 0.78 and not withdrawn else "unresolved"
        independent = []
        instance_ids = {link["prior"], link["current"]}
        # Reuse the independent-source checks from the epistemic loop. Match
        # the exact original observation pair, not just its label or cluster.
        for gap in self.memory.knowledge_gaps(unresolved_only=False):
            if gap["concept"] != link["label"] or not str(gap.get("source") or "").startswith("vision:"):
                continue
            spec = self.memory.observation_gap(gap)
            if not spec:
                continue
            for item in spec.get("independent_evidence", []):
                if set(item["observation_reference"]) == {world["object_observations"][key]["observation_id"] for key in instance_ids}:
                    independent.append(item)
        verdicts = {h for e in independent for h in e["supporting_hypothesis"]}
        if not withdrawn and verdicts:
            status = {"same_object": "confirmed_same_entity", "different_similar_objects": "different_entity"}.get(
                next(iter(verdicts)), "unresolved") if len(verdicts) == 1 else "unresolved"
        link["independent_evidence"] = independent
        link["history"].append({"at": time.time(), "evidence": [e["evidence_id"] for e in independent], "old": link["status"], "new": status,
                                "source_versions": [dict(r) if r else None for r in sources]})
        link["status"] = status
        link["reviewed_at"] = time.time()
        return {"status": "world_hypothesis_reviewed", "pair": pair, "identity_status": status,
                "memory_refs": link["memory_refs"], "cause": None}

    def ground_visual_result(self, understanding):
        stored = self.memory.record_visual_observation(understanding)
        rows = self.memory.visual_objects(understanding["observation_id"])
        labels = {row["label"] for row in rows}
        evidence = understanding["memory_id"]
        relations = []
        for relation in self.memory.visual_relations(understanding["observation_id"]):
            source, target = relation["subject_label"], relation["object_label"]
            if source not in labels or target not in labels:
                continue
            if self.memory.concept(source) is None:
                self.memory.upsert_concept(source, f"视觉模型候选标签：{source}", evidence_ids=[evidence],
                                           provenance="vision_model", kind="visual_concept")
            if self.memory.add_concept_relation(source, relation["predicate"], target,
                    status="uncertain", source="vision_model", evidence=evidence,
                    conditions=f"仅限观察 {understanding['observation_id']}", uncertainty=0.6):
                relations.append(relation["relation_id"])
        gaps = []
        unknown = [item for item in understanding["parsed"].get("unknown") or [] if isinstance(item, str)]
        for row in rows:
            label = row["label"]
            question = next((q for q in unknown if label in q), "")
            if row.get("entity_id") in stored["possible_same_as"]:
                question = f"这次看到的{label}与前次观察是否为同一物体？哪些特征可区分？"
            elif row.get("entity_id") in stored["changes"]:
                question = f"{label}在两次描述中的属性差异来自状态变化、视角还是描述遗漏？"
            if question and not self.memory.gap_for(label):
                gaps.append(self.memory.add_knowledge_gap(label, question, source=f"vision:{evidence}"))
        world_pairs = self.update_entity_history(understanding, rows) if self.unified else []
        return {**stored, "world_pairs": world_pairs, "labels": sorted(labels), "concept_relations": relations, "knowledge_gaps": gaps}

    def grant_multisensory_permission(self, *, microphone: bool = True,
                                      camera: bool = True,
                                      source: str = "user_explicit") -> dict:
        """Grant long-term access. This does not start a stream or capture."""
        if self.unified is None:
            return {}
        audio = getattr(self, "audio", None)
        vision = getattr(self, "vision", None)
        if audio is not None:
            audio.set_standing_consent(bool(microphone))
        if vision is not None:
            vision.set_standing_consent(bool(camera))
        state = {
            "microphone_permission": bool(microphone),
            "camera_permission": bool(camera),
            "microphone_active": False,
            "camera_active": False,
            "multimodal_active": False,
            "user_consent_source": str(source),
            "consent_created_at": time.time(),
            "consent_revoked_at": 0.0,
            "last_sensor_activity": 0.0,
            "active_session_id": "",
        }
        self.unified.self_state["multisensory_permission"] = state
        self.unified.self_state["vision_standing_consent"] = bool(camera)
        self.unified.self_state["audio_standing_consent"] = bool(microphone)
        if audio is not None:
            acap = dict(self.unified.self_state.get("audio_capability") or {})
            acap.update({"available": bool(audio.status().get("available")),
                         "standing_consent": bool(microphone),
                         "session_active": False,
                         "asr": audio.asr.status(),
                         "time": time.time()})
            self.unified.self_state["audio_capability"] = acap
        if vision is not None:
            vcap = dict(self.unified.self_state.get("visual_capability") or {})
            vcap.update({"camera_authorized": bool(camera),
                         "standing_consent": bool(camera),
                         "status": ("authorized_standing" if camera
                                    else "blocked_awaiting_authorization"),
                         "time": time.time()})
            self.unified.self_state["visual_capability"] = vcap
        return state

    def revoke_multisensory_permission(self, *, source: str = "user_explicit") -> dict:
        if self.unified is None:
            return {}
        audio = getattr(self, "audio", None)
        vision = getattr(self, "vision", None)
        if audio is not None:
            audio.set_standing_consent(False)
            audio.stop_session()
        if vision is not None:
            vision.set_standing_consent(False)
        self.stop_continuous_streams()
        prior = dict(self.unified.self_state.get("multisensory_permission") or {})
        prior.update({
            "microphone_permission": False,
            "camera_permission": False,
            "microphone_active": False,
            "camera_active": False,
            "multimodal_active": False,
            "revoked_by": str(source),
            "consent_revoked_at": time.time(),
            "active_session_id": "",
        })
        self.unified.self_state["multisensory_permission"] = prior
        self.unified.self_state["vision_standing_consent"] = False
        self.unified.self_state["audio_standing_consent"] = False
        for key, status in (("audio_capability", "blocked"),
                            ("visual_capability", "blocked_awaiting_authorization")):
            cap = dict(self.unified.self_state.get(key) or {})
            cap["standing_consent"] = False
            cap["camera_authorized"] = False if key == "visual_capability" else None
            cap["status"] = status
            cap["time"] = time.time()
            self.unified.self_state[key] = cap
        return prior

    def clear_multisensory_permission(self) -> dict:
        return self.revoke_multisensory_permission(source="startup_reset")

    def start_sensor_session(self, *, seconds: float = 30.0,
                             reason: str = "subject-selected perception") -> dict:
        if self.unified is None:
            return {}
        state = dict(self.unified.self_state.get("multisensory_permission") or {})
        if not (state.get("microphone_permission")
                or state.get("camera_permission")):
            return {"status": "sensor_blocked",
                    "reason": "no long-term microphone/camera permission"}
        seconds = max(1.0, min(60.0, float(seconds)))
        audio = getattr(self, "audio", None)
        vision = getattr(self, "vision", None)
        session_id = "mses_" + uuid.uuid4().hex[:10]
        if state.get("microphone_permission") and audio is not None:
            audio.start_session(seconds=seconds, reason=reason)
            state["microphone_active"] = True
        if state.get("camera_permission"):
            if vision is not None:
                vision.standing_consent = True
            state["camera_active"] = True
        state["multimodal_active"] = bool(state["microphone_active"]
                                          and state["camera_active"])
        state["active_session_id"] = session_id
        state["last_sensor_activity"] = time.time()
        self.unified.self_state["multisensory_permission"] = state
        return state

    def stop_sensor_session(self) -> dict:
        if self.unified is None:
            return {}
        audio = getattr(self, "audio", None)
        if audio is not None:
            audio.stop_session()
        state = dict(self.unified.self_state.get("multisensory_permission") or {})
        state["microphone_active"] = False
        state["camera_active"] = False
        state["multimodal_active"] = False
        state["active_session_id"] = ""
        self.unified.self_state["multisensory_permission"] = state
        return state

    def audio_observe(self, *, seconds: float = 5.0,
                      reason: str = "") -> dict[str, Any]:
        """Capture one consented audio segment and store an evidence-linked record.

        Raw audio is not persisted.  Without a local ASR model the result is
        acoustic-only; an empty transcript is never filled in by the text model.
        """
        sensor = getattr(self, "audio", None)
        if sensor is None:
            return {"status": "audio_unavailable", "reason": "no audio sensor"}
        try:
            data = sensor.capture_segment(seconds=seconds, reason=reason)
        except PermissionError as exc:
            return {"status": "audio_blocked", "reason": str(exc)}
        except Exception as exc:
            return {"status": "audio_failed",
                    "reason": f"{type(exc).__name__}: {exc}"}
        if self.unified is None:
            return data
        last_visual = self.unified.self_state.get("last_vision_understanding") or {}
        if last_visual.get("time"):
            delta = abs(float(data["timestamp"]) - float(last_visual["time"]))
            if delta <= 10.0:
                data["related_visual_observation"] = last_visual.get("observation_id")
                data["visual_audio_association"] = {
                    "status": "temporal_proximity_only",
                    "delta_s": round(delta, 3),
                    "causal_claim": False,
                }
        data = self.store_audio_segment(data)
        self.unified.self_state["audio_capability"] = {
            "available": bool(sensor.status().get("available")),
            "standing_consent": bool(getattr(sensor, "standing_consent", False)),
            "session_active": bool(sensor.status().get("session_active")),
            "asr": sensor.asr.status(),
            "last_audio_observation": data["audio_observation_id"],
            "raw_audio_retention": "none",
            "time": time.time(),
        }
        return data

    def complete_application_outcome(self, application_id: str, *,
                                     actual_observation: str, matched: bool,
                                     basis: str, evidence: str = "",
                                     notes: str = "") -> dict[str, Any]:
        """Close an application with an observed result.

        Only `direct_observation` / `independent_verification` can reach
        `outcome_verified` and call `record_application`.  A surface quote
        check or model agreement stops at `outcome_observed`.
        """
        application = self.memory.application(application_id)
        if not application:
            return {"ok": False, "error": "application_not_found"}
        concept = str(application.get("source_concept") or "")
        canonical_basis = ("direct_observation"
                           if basis in ("direct_observation", "verified_observation")
                           else basis)
        observation_ok = len(str(actual_observation or "").strip()) >= 8
        evidence_text = str(evidence or "").strip()
        evidence_ok = len(evidence_text) >= 8
        source_evidence = str(application.get("source_evidence") or "")
        distinct_evidence = bool(evidence_text and evidence_text != source_evidence)
        if canonical_basis == "direct_observation":
            # A direct observation needs a traceable observation id / image
            # hash, not just a sentence.
            verified_basis = (observation_ok and evidence_ok
                              and ("obs_" in evidence_text
                                   or "sha256:" in evidence_text
                                   or "image" in evidence_text.lower()))
        elif canonical_basis == "independent_verification":
            verified_basis = (observation_ok and evidence_ok
                              and distinct_evidence)
        else:
            verified_basis = False
        if verified_basis and matched:
            status = "outcome_verified"
            # This is the ONLY call path that awards application credit.
            credit_basis = ("verified_observation"
                            if canonical_basis == "direct_observation"
                            else "independent_verification")
            credit = self.memory.record_application(
                concept, basis=credit_basis, evidence=evidence_text[:500])
            info_gain, uncertainty, success = 0.40, 0.15, True
        elif matched:
            status = "outcome_observed"
            credit = {}
            info_gain, uncertainty, success = 0.10, 0.55, True
        else:
            status = "application_failed"
            credit = {}
            info_gain, uncertainty, success = 0.18, 0.65, False
            if concept:
                self.memory.add_concept_boundary(
                    concept,
                    f"observed counterexample: {actual_observation[:240]}",
                    source="application_outcome", evidence=evidence_text)
                self.memory.add_knowledge_gap(
                    concept,
                    f"应用结果与预期不符，需要补充条件：{actual_observation[:300]}",
                    source="application_outcome")
        updated = self.memory.update_application(
            application_id,
            status=status,
            actual_observation=actual_observation[:2000],
            result=("matched" if matched else "not_matched"),
            result_detail_json=json.dumps(
                {"basis": canonical_basis, "independent": verified_basis,
                 "observation_ok": observation_ok, "evidence_ok": evidence_ok,
                 "distinct_evidence": distinct_evidence,
                 "credit": credit, "notes": notes[:400]}, ensure_ascii=False),
            verification_basis=(canonical_basis if verified_basis
                                else f"{canonical_basis}_rejected"),
            outcome_verified=1 if status == "outcome_verified" else 0,
            notes=notes[:1000])
        evaluation = self.appraise_application_result(
            updated, success=success, information_gain=info_gain,
            uncertainty=uncertainty,
            note=f"application outcome: {status}; basis={basis}")
        if self.unified is not None:
            history = list(self.unified.self_state.get("history") or [])
            history.append({"action": "application_outcome",
                            "application_id": application_id,
                            "concept": concept, "status": status,
                            "basis": basis, "matched": bool(matched)})
            self.unified.self_state["history"] = history[-50:]
        return {"ok": True, "application": updated, "evaluation": evaluation,
                "credit": credit, "status": status}

    def normalize_source_yield(self) -> int:
        """Migrate the old ambiguous `claim_sections` field in place.

        The old value counted claims/attributes, not sections, and was
        incremented by both study_document and extract_claims.  Preserve it as
        legacy, expose `claim_events`, and reserve
        `claim_bearing_sections` for sections that actually produced a claim.
        """
        if self.unified is None:
            return 0
        store = dict(self.unified.self_state.get("source_yield") or {})
        changed = 0
        for key, raw in list(store.items()):
            entry = dict(raw or {})
            had_legacy = "claim_sections" in entry
            if had_legacy and "claim_events" not in entry:
                entry["claim_events"] = int(entry.get("claim_sections") or 0)
                entry["claim_sections_legacy"] = int(
                    entry.get("claim_sections") or 0)
            if had_legacy:
                entry.pop("claim_sections", None)
                changed += 1
            entry.setdefault("claim_events", 0)
            entry.setdefault("claim_bearing_sections", 0)
            entry.setdefault("sections_read", 0)
            entry.setdefault("section_ids", [])
            entry.setdefault("claim_bearing_section_ids", [])
            entry.setdefault("no_claim_streak", 0)
            if "streak_baseline_at" not in entry:
                # The old no_claim_streak was double-counted by
                # study_document + extract_claims.  Preserve it, then start a
                # new baseline that the penalty may actually use.
                entry["no_claim_streak_legacy"] = int(
                    entry.get("no_claim_streak") or 0)
                entry["no_claim_streak"] = 0
                entry["streak_baseline_at"] = time.time()
                entry["streak_baseline_note"] = (
                    "reset after legacy double-count audit; history kept in "
                    "no_claim_streak_legacy")
                changed += 1
            store[key] = entry
        if changed:
            self.unified.self_state["source_yield"] = store
        return changed

    def normalize_inference_acceptance(self) -> int:
        """Downgrade an accepted internal turn that explicitly had no evidence."""
        changed = 0
        for item in self.memory.inferences(limit=500):
            content = str(item.get("content") or "")
            if (str(item.get("status")) == "provisionally_accepted"
                    and str(item.get("acceptance")) == "theory_only"
                    and any(phrase in content for phrase in (
                        "无法依据现有证据", "证据未提及", "未提供该具体经历",
                        "没有任何记录提及"))):
                if self.memory.mark_inference_incomplete(
                        str(item.get("inference_id")),
                        "internal turn explicitly found no evidence"):
                    changed += 1
        return changed

    def normalize_plan_lifecycle(self) -> int:
        """Seed lifecycle state from real outcomes already in the log.

        The earlier executor produced the same plan repeatedly because it only
        recorded `plan_proposed` in research_outcomes and never marked the goal
        as deferred.  This preserves those outcomes and adds a retry gate; it
        does not rewrite or delete historical runs.
        """
        if self.unified is None:
            return 0
        lifecycle = dict(self.unified.self_state.get(
            "research_plan_lifecycle") or {})
        changed = 0
        for outcome in (self.unified.self_state.get("research_outcomes") or []):
            outcome_status = str(outcome.get("execution_status"))
            if outcome_status not in (
                    "plan_proposed", "plan_failed", "plan_blocked",
                    "plan_evidence_found"):
                continue
            states = outcome.get("states") or {}
            if states.get("provisionally_accepted"):
                continue
            goal_id = str(outcome.get("goal_id") or "")
            if not goal_id or goal_id in lifecycle:
                continue
            proposed_only = outcome_status == "plan_proposed"
            concept = self.memory.concept(str(outcome.get("topic") or ""))
            signature = ""
            if proposed_only:
                signature = (
                    f"{len((concept or {}).get('attributes') or [])}:"
                    f"{len((concept or {}).get('relations') or [])}:"
                    f"{float((concept or {}).get('uncertainty') or 0.0):.3f}")
            lifecycle[goal_id] = {
                "status": ("deferred_no_new_evidence" if proposed_only
                           else "deferred_after_failure"),
                "plan_id": outcome.get("plan_id"),
                "plan_version": outcome.get("plan_version"),
                "run_count": 1,
                "last_inference_id": states.get("inference_proposed"),
                "premise": signature,
                "last_run_at": float(outcome.get("at") or time.time()),
                "next_retry_after": time.time() + (6 * 3600 if proposed_only
                                                    else 1800),
                "reason": (f"legacy {outcome_status} outcome without accepted "
                           "knowledge; retry only after premise change or window"),
            }
            changed += 1
        if changed:
            self.unified.self_state["research_plan_lifecycle"] = dict(
                list(lifecycle.items())[-60:])
        return changed

    def normalize_social_records(self) -> int:
        """Mark transport-encoding placeholders as superseded; keep history."""
        if self.unified is None:
            return 0
        changed = 0
        conflicts = list(self.unified.self_state.get("perspective_conflicts") or [])
        for item in conflicts:
            if "???" in str(item.get("other_person") or ""):
                item["status"] = "superseded_encoding_corruption"
                changed += 1
        self.unified.self_state["perspective_conflicts"] = conflicts[-50:]
        feedback = list(self.unified.self_state.get("social_feedback") or [])
        for item in feedback:
            if "???" in str(item.get("statement") or ""):
                item["status"] = "superseded_encoding_corruption"
                changed += 1
        self.unified.self_state["social_feedback"] = feedback[-100:]
        history = list(self.unified.self_state.get("social_history") or [])
        for item in history:
            if "???" in str(item.get("user_text") or ""):
                item["status"] = "superseded_encoding_corruption"
                changed += 1
        # A disputed placeholder would otherwise generate an endless
        # "conflict:我的創造者" goal.  Correct it through the revision table;
        # the original bytes remain in revisions, not deleted.
        for prior in self.memory.by_subject_key("我的創造者"):
            if ("???" in str(prior.get("text") or "")
                    and str(prior.get("status")) == "disputed"):
                self.memory.correct(
                    str(prior.get("memory_id")),
                    "[已更正：传输编码损坏的占位陈述；原内容不再作为用户陈述，原始记录保留在 revisions]",
                    evidence={"reason": "encoding_corruption",
                              "superseded_by": "mem_2e2d4da022bf"},
                    source="system")
                changed += 1
        creator = (self.unified.self_state.get("social_models") or {}).get(
            "creator") or {}
        if creator:
            social_models = dict(self.unified.self_state.get("social_models") or {})
            if not creator.get("evidence_ledger"):
                ledger = [{
                    "evidence_id": creator.get("evidence", [""])[0],
                    "type": "user_statement",
                    "speaker": creator.get("speaker") or "使用者",
                    "statement": creator.get("statement") or "",
                    "directness": 1.0, "confidence": 0.95,
                    "supports": ["relationship=creator"],
                }]
                if creator.get("observation_id"):
                    ledger.append({
                        "evidence_id": creator.get("observation_id"),
                        "type": "visual_observation",
                        "supports": ["a person was present in one frame"],
                        "does_not_support": ["identity", "creator_relationship"],
                        "confidence": 0.4})
                creator["evidence_ledger"] = ledger
                changed += 1
            if not creator.get("hypotheses"):
                creator["hypotheses"] = [{
                    "hypothesis_id": "h_observed_is_creator",
                    "claim": "觀察中的人與創造者是同一個人",
                    "basis": "user_statement", "confidence": 0.90,
                    "status": "user_asserted",
                    "alternatives": ["使用者可能指另一個人或另一種關係"],
                    "limits": ["單張影像不能確認身份"],
                }, {
                    "hypothesis_id": "h_creator_has_unknown_goals",
                    "claim": "創造者有自己獨立的目標、需求與情緒",
                    "basis": "not_yet_observed", "confidence": 0.0,
                    "status": "unknown", "alternatives": [],
                    "limits": ["尚無足夠互動資料"],
                }, {
                    "hypothesis_id": "h_frame_cannot_identify",
                    "claim": "單幀影像本身不能確認身份或長期關係",
                    "basis": "method_limitation", "confidence": 1.0,
                    "status": "known_limit", "alternatives": [], "limits": [],
                }]
                changed += 1
            creator.setdefault("revision", 1)
            creator.setdefault("revision_history", [])
            social_models["creator"] = creator
            self.unified.self_state["social_models"] = social_models
            self_model = self.unified.self_state.get("self_model") or {}
            if self_model and not self.unified.self_state.get("self_model_history"):
                self.unified.self_state["self_model_history"] = [{
                    "at": self_model.get("updated_at"),
                    "reason": "initial evidence-backed self model",
                    "evidence": self_model.get("social_evidence") or [],
                    "snapshot": self_model,
                }]
                changed += 1
            last_appraisal = self.unified.self_state.get("last_social_appraisal")
            if last_appraisal and not last_appraisal.get("basis"):
                values = self._creator_social_values(
                    known=list(creator.get("known") or []),
                    evidence_count=len(creator.get("evidence_ledger") or []),
                    direct=True, relationship=True)
                last_appraisal["basis"] = {
                    "legacy_fixed_constants": {
                        "information_gain": 0.25,
                        "social_feedback": 0.8,
                        "uncertainty": 0.2,
                    },
                    "evidence_derived": values,
                    "correction": ("old call used fixed constants; these values "
                                   "are retained for history, not as permanent "
                                   "emotion parameters"),
                }
                revisions = list(self.unified.self_state.get(
                    "social_appraisal_revisions") or [])
                revisions.append({
                    "at": time.time(), "reason": "source correction",
                    "old": {"information_gain": 0.25, "social_feedback": 0.8,
                            "uncertainty": 0.2},
                    "evidence_derived": values,
                    "affect_reapplied": False,
                })
                self.unified.self_state["social_appraisal_revisions"] = revisions[-20:]
                changed += 1
        if creator and not any(
                str(item.get("turn")) == "api:social_creator"
                for item in history):
            history.append({
                "turn": "api:social_creator",
                "user_text": creator.get("statement") or "",
                "reply": "", "action": "record_creator_relationship",
                "executed": True, "source": "user_direct",
                "understanding": ("creator relationship asserted by user; "
                                  "not inferred from the image"),
                "uncertainty": 0.1, "feedback": None, "time": time.time()})
            changed += 1
        self.unified.self_state["social_history"] = history[-200:]
        return changed

    def _note_source_yield(self, document: str, *, section_read: bool = False,
                           claimed: bool | None = None, claims: int = 0,
                           status: str = "", sha256: str = "",
                           section_id: str = "",
                           claim_section_id: str = "") -> dict[str, Any]:
        """Track whether a source is producing relevant claims for the Subject.

        Reading progress is not yield.  A long vocabulary list can be read for
        hours without producing one definitional claim; this record lets the
        GoalGenerator lower that source's value without blocking the topic.
        """
        if self.unified is None:
            return {}
        store = dict(self.unified.self_state.get("source_yield") or {})
        key = str(document or "")[:200]
        entry = dict(store.get(key) or {})
        if entry.get("sha256") and sha256 and entry["sha256"] != sha256:
            # A new document version is a genuinely new source; do not carry
            # the old no-yield streak into it.
            entry = {}
        entry.setdefault("sections_read", 0)
        # Legacy field: `claim_sections` used to mean "number of extracted
        # attributes+relations" and was also incremented by extract_claims, so
        # a document with 3 sections could show 16.  Keep the old value for
        # history, but use explicit fields from here on.
        if "claim_sections" in entry and "claim_events" not in entry:
            entry["claim_events"] = int(entry.get("claim_sections") or 0)
            entry["claim_sections_legacy"] = int(entry.get("claim_sections") or 0)
        entry.setdefault("claim_events", 0)
        entry.setdefault("claim_bearing_sections", 0)
        entry.setdefault("section_ids", [])
        entry.setdefault("claim_bearing_section_ids", [])
        entry.setdefault("no_claim_streak", 0)
        entry.setdefault("streak_baseline_at", time.time())
        entry.setdefault("no_claim_streak_legacy", 0)
        entry.setdefault("last_claim_at", 0.0)
        entry.setdefault("first_seen_at", time.time())
        if section_read:
            if section_id and section_id in (entry.get("section_ids") or []):
                # Re-reading the same chunk (retry/restart) is not a new
                # section and must not inflate sections_read.
                pass
            else:
                entry["sections_read"] = int(entry["sections_read"]) + 1
                if section_id:
                    entry["section_ids"] = (
                        list(entry.get("section_ids") or []) + [section_id])[-500:]
        if claimed is True:
            duplicate_claim_section = bool(
                claim_section_id
                and claim_section_id in (entry.get("claim_bearing_section_ids") or []))
            if not duplicate_claim_section:
                entry["claim_events"] = (int(entry.get("claim_events") or 0)
                                         + max(1, int(claims)))
                entry["claim_bearing_sections"] = (
                    int(entry.get("claim_bearing_sections") or 0) + 1)
                if claim_section_id:
                    entry["claim_bearing_section_ids"] = (
                        list(entry.get("claim_bearing_section_ids") or [])
                        + [claim_section_id])[-500:]
            entry["last_claim_at"] = time.time()
            entry["no_claim_streak"] = 0
        elif claimed is False:
            entry["no_claim_streak"] = int(entry["no_claim_streak"]) + 1
        entry["last_status"] = status[:80]
        entry["updated_at"] = time.time()
        if sha256:
            entry["sha256"] = sha256
        store[key] = entry
        self.unified.self_state["source_yield"] = dict(list(store.items())[-30:])
        return entry

    def study_document(self, document_name: str,
                       goal_text: str = "",
                       only_memory_id: str | None = None) -> dict[str, Any]:
        """Read one unstudied section of an ingested document into concepts.

        This is external-source learning, not model prior: every concept keeps
        the file path, sha256, license and source span it came from.  It runs
        without an LLM so that learning can continue when the model budget is
        exhausted or the engine is down.
        """
        documents = {d["path"].split("\\")[-1]: d for d in self.memory.documents()}
        doc = documents.get(document_name)
        if doc is None:
            return {"source": "document", "status": "unknown_document",
                    "document": document_name}
        sections = self.memory.document_sections(document_name)
        if not sections:
            return {"source": "document", "status": "empty_document",
                    "document": document_name}
        progress = dict((self.unified.self_state.get("document_progress") or {}))
        studied = set(progress.get(document_name) or [])
        # Progress is tracked by memory_id: two chunks can legitimately share a
        # section heading, and the old section-name key made the whole document
        # look studied after the first chunk.
        pending = [s for s in sections
                   if s["memory_id"] not in studied and s["section"] not in studied]
        if only_memory_id:
            pending = [s for s in pending if s["memory_id"] == only_memory_id]
        if not pending:
            return {"source": "document", "status": "already_studied",
                    "document": document_name, "sections": len(sections)}
        section = pending[0]
        raw_text = str(section.get("text") or "")
        body = re.sub(r"<!--.*?-->", "", raw_text, flags=re.S)
        body = re.sub(r"^\[source_file=.*?\]\s*", "", body, flags=re.S).strip()
        if len(body) < 40:
            # Front matter / captions / tables: nothing to learn from, but the
            # chunk is consumed so the Subject advances to real prose.
            progress.setdefault(document_name, []).append(section["memory_id"])
            self.unified.self_state["document_progress"] = progress
            self._note_source_yield(document_name, section_read=True,
                                    claimed=None, status="skipped_non_prose",
                                    sha256=str(doc.get("sha256") or ""),
                                    section_id=str(section["memory_id"]))
            return {"source": "document", "status": "skipped_non_prose",
                    "document": document_name, "section": section["section"]}
        section_name = (section["section"] or document_name)[:120]
        display_name = section_name
        generic = section_name in _GENERIC_SECTION_NAMES or len(section_name) <= 3
        stem = document_name.rsplit(".", 1)[0]
        qualified = f"{stem}·{section_name}" if generic else ""
        name = qualified or section_name
        header = re.search(r"\[source_file=(.*?)\]", str(section.get("text")),
                           re.S)
        span = header.group(1)[:600] if header else ""

        def _field(key: str) -> str:
            match = re.search(rf"{key}=(.*?)(?:; |$)", span)
            return match.group(1).strip() if match else ""

        claims = [c.strip() for c in re.split(r"[。；;\n]", body)
                  if 8 <= len(c.strip()) <= 200]
        attribute_details = []
        for claim in claims:
            if any(marker in claim for marker in _CLAIM_MARKERS):
                attribute_details.append({
                    "attribute": claim,
                    "status": "document_reported",
                    "provenance": "external_document",
                    "source_span": claim,
                    "evidence": section["memory_id"],
                    "uncertainty": 0.30,
                })
            if len(attribute_details) >= 8:
                break
        # Relations are only accepted when an explicit relation word links the
        # concept to another expression *inside one sentence*; that sentence is
        # stored as the evidence.  The old regex accepted any "X是Y" fragment,
        # which produced claims such as 語言學-[是]->英语 that the source never
        # states.
        known = {display_name, name}
        known.update(c["name"] for c in self.memory.concepts()[:200])
        relation_details = []
        for claim in claims:
            for match in _RELATION_PATTERN.finditer(claim):
                left = match.group(1).strip("，,。；;、 ")
                relation = match.group(2)
                right = match.group(3).strip("，,。；;、 ")
                if len(right) < 2 or len(right) > 40:
                    continue
                if not (left == display_name or left == name or left in known):
                    if display_name not in claim and name not in claim:
                        continue
                    left = display_name
                relation_details.append({
                    "relation": relation,
                    "to": right,
                    "status": "document_reported",
                    "source": "external_document",
                    "uncertainty": 0.35,
                    "evidence": claim,
                    "conditions": f"原文：{section['section']}",
                })
                if len(relation_details) >= 8:
                    break
            if len(relation_details) >= 8:
                break
        definition = claims[0] if claims else body[:160]
        self._note_source_yield(
            document_name, section_read=True,
            claimed=None,
            status="section_read", sha256=str(doc.get("sha256") or ""),
            section_id=str(section["memory_id"]))
        concept_id = self.memory.upsert_concept(
            name, definition, status="document_reported", uncertainty=0.35,
            attribute_details=attribute_details, relation_details=relation_details,
            evidence_ids=[section["memory_id"]],
            metadata={"source": "external_document",
                      "path": _field("path") or doc["path"],
                      "sha256": doc["sha256"],
                      "license": _field("license") or "see source file",
                      "url": _field("url"),
                      "section": section_name,
                      "epistemic_status": "document_reported",
                      "qualified_name": qualified},
            provenance="external_document",
            exposure_delta=1.0, qualified_name=qualified)
        # Reading is exposure. It does not prove understanding and must not
        # award mastery; mastery is only granted when the concept is used.
        # (exposure_delta=1.0 above already accounted for this section.)
        exposure = {"exposure": (self.memory.concept(name) or {}).get("exposure")}
        progress.setdefault(document_name, []).append(section["memory_id"])
        self.unified.self_state["document_progress"] = progress
        if self.unified is not None:
            self.unified.need_state.update(resource_cost=0.03)
            unread = int(self.unified.self_state.get("exposure_since_understanding") or 0) + 1
            self.unified.self_state["exposure_since_understanding"] = unread
            hist = list(self.unified.self_state.get("history") or [])
            hist.append({"action": "study_document", "document": document_name,
                         "section": section_name, "concept_id": concept_id,
                         "attributes": len(attribute_details),
                         "relations": len(relation_details),
                         "mastery_awarded": False,
                         "status": "document_reported", "time": time.time()})
            self.unified.self_state["history"] = hist[-50:]
            self.unified.self_state["last_document_learning"] = {
                "document": document_name, "section": section_name,
                "concept_id": concept_id, "attributes": len(attribute_details),
                "relations": len(relation_details), "source_span": span,
                "mastery_awarded": False, "time": time.time()}
        if not attribute_details:
            self.memory.add_knowledge_gap(
                name, f"该节只有描述性文字，尚未抽取到可检验的属性：{goal_text[:120] or name}",
                source="document_section")
        return {"source": "document", "status": "document_reported",
                "document": document_name, "section": section_name,
                "concept_id": concept_id, "concept": name,
                "attributes": len(attribute_details),
                "relations": len(relation_details),
                "exposure": exposure.get("exposure"),
                "mastery_awarded": False,
                "remaining_sections": len(pending) - 1,
                "source_span": span[:300],
                "excerpt": definition[:300]}

    # Which stored function actually implements a plan method.  The planner
    # names an intention; this table is the only place that binds it to code.
    PLAN_FUNCTIONS = {
        "retrieve_existing_source": "memory.document_context",
        "review_visual_memory": "memory.visual_context",
        "search_external_source": "session.acquire_source",
        "defer_identity_confirmation": "none:blocked_condition",
        "compare_evidence": "session._compare_plan_evidence",
        "consult_stored_knowledge": "memory.knowledge_context+inference_search",
        "reason_with_model": "session.internal_turn",
        "relate_concepts": "session.explore_relation",
        "study_document": "session.study_document",
        "extract_claims": "session._internalize_research_evidence",
        "deepen_with_model": "session.deepen_concept",
        "transfer_with_model": "session.transfer_concept",
        "apply_with_model": "session.apply_knowledge",
        "acquire_source": "session.acquire_source",
        "research_visual_context": "session.research_visual",
        "review_inference": "session.internal_turn+memory.mark_inference_influenced",
        "review_active_goal": "session.internal_turn",
        "continue_without_model": "session._consult_without_model",
        "compare_conflicting_records": "memory.conflicts",
        "switch_provider_or_wait": "session.acquire_source",
        "rephrase_query": "session.acquire_source",
        "seek_fuller_source_or_narrow": "session.acquire_source",
        "retry_after_backoff": "none:deferred",
    }

    _FAILURE_ADAPTERS = (
        (("429", "rate", "限流"), "switch_provider_or_wait"),
        (("network", "timeout", "连接", "unavailable", "backoff"), "retry_after_backoff"),
        (("irrelevant", "不相关", "无关"), "rephrase_query"),
        (("too_short", "insufficient", "资料不足", "no_matching_passage",
          "no_stored_knowledge", "empty"), "seek_fuller_source_or_narrow"),
        (("model_unavailable", "qwen_error", "EngineError", "json"), "continue_without_model"),
    )

    def _record_engine_failure_plan(self, plan: dict[str, Any], *,
                                    method: str, failure: str) -> None:
        plan["last_model_failure"] = {"method": method, "failure": failure,
                                      "time": time.time()}

    def adapt_research_plan(self, plan: dict[str, Any], *,
                            method: str, status: str, reason: str,
                            source_key: str = "") -> dict[str, Any]:
        """Rewrite the *actual next plan* after a failure, exactly once.

        A failure signature is recorded in `applied_failures`; the same failure
        cannot keep incrementing the plan version.  The rewritten method list is
        what the next execution reads, not merely a note in a log.
        """
        if not isinstance(plan, dict):
            return {"changed": False, "reason": "no_plan"}
        reason_text = f"{reason} {status}".lower()
        adapter = None
        for needles, candidate in self._FAILURE_ADAPTERS:
            if any(str(needle).lower() in reason_text for needle in needles):
                adapter = candidate
                break
        if adapter is None:
            return {"changed": False, "reason": "no_adapter"}
        signature = f"{method}|{status}|{adapter}|{source_key or reason}"[:300]
        applied = list(plan.get("applied_failures") or [])
        if signature in applied:
            return {"changed": False, "reason": "already_applied",
                    "signature": signature}
        methods = [m for m in (plan.get("methods") or [])
                   if str(m.get("method") or "") != adapter]
        if adapter == "continue_without_model":
            # A model-only step that just failed is not retried in this plan
            # version; the next execution continues from stored evidence.
            methods = [m for m in methods
                       if str(m.get("method") or "") != method]
        methods.insert(0, {"method": adapter,
                           "reason": f"adapted after {method} -> {status}: {reason[:120]}"})
        plan["methods"] = methods
        plan["version"] = int(plan.get("version") or 1) + 1
        plan["status"] = "adapted"
        plan["adapted_at"] = time.time()
        applied.append(signature)
        plan["applied_failures"] = applied[-12:]
        history = list(plan.get("history") or [])
        history.append({"at": time.time(), "event": signature, "method": method,
                        "status": status, "failure": reason[:200],
                        "adapt_to": adapter,
                        "version": plan["version"]})
        plan["history"] = history[-8:]
        return {"changed": True, "adapter": adapter, "signature": signature,
                "version": plan["version"]}

    def _persist_plan(self, context: dict[str, Any], steps: list[dict[str, Any]],
                      plan: dict[str, Any]) -> None:
        callback = context.get("persist")
        if callback is None:
            return
        try:
            callback(steps, plan)
        except Exception as exc:
            self._record_engine_failure("plan_persist", exc)

    def _passages_from_ids(self, memory_ids: list[str]) -> list[dict[str, Any]]:
        """Reload passages by id so a resumed plan does not re-run retrieval."""
        out = []
        for memory_id in memory_ids or []:
            row = self.memory.get(str(memory_id))
            if not row:
                continue
            text = str(row.get("text") or "")
            header = re.search(r"\[source_file=(.*?)\]", text, re.S)
            body = re.sub(r"^\[source_file=.*?\]\s*", "", text, flags=re.S)
            body = re.sub(r"<!--.*?-->", "", body, flags=re.S).strip()
            key = str(row.get("subject_key") or "")
            out.append({"memory_id": memory_id, "passage": body, "text": body,
                        "section": key.split("::", 1)[1] if "::" in key else "",
                        "header": header.group(1) if header else "",
                        "source": "document", "status": "document_reported"})
        return out

    def _concept_for_alias(self, alias: str) -> dict[str, Any] | None:
        concept = self.memory.concept(alias)
        if concept is not None:
            return concept
        try:
            aliases = self.memory.visual_aliases()
        except Exception:
            aliases = {}
        for concept_id, links in aliases.items():
            for link in links:
                label = str(link.get("label") or "")
                if label and (label == alias or alias in label or label in alias):
                    for candidate in self.memory.concepts():
                        if str(candidate.get("concept_id")) == str(concept_id):
                            return candidate
        candidates = self.memory.concept_search(alias, limit=1)
        if candidates and (alias in str(candidates[0].get("name"))
                           or str(candidates[0].get("name")) in alias):
            return candidates[0]
        return None

    def _claims_from_passages(self, alias: str, question: str,
                              passages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        labels = [alias]
        short_labels = set()
        for part in re.split(r"[·/|]", alias):
            if not part:
                continue
            if len(part) >= 2 and part not in labels:
                labels.append(part)
            elif len(part) == 1:
                short_labels.add(part)
        if len(alias) == 1:
            short_labels.add(alias)
        # A qualified concept name ("桌·類型") and its visual alias ("桌子")
        # are the same retrieval topic; the source text uses the plain label.
        concept = self._concept_for_alias(alias)
        if concept is not None:
            concept_name = str(concept.get("name") or "")
            qualified = str((concept.get("metadata") or {}).get("qualified_name") or "")
            for label in (concept_name, qualified):
                if label and label not in labels:
                    labels.append(label)
            try:
                for link in self.memory.visual_aliases().get(
                        str(concept.get("concept_id")), []):
                    label = str(link.get("label") or "")
                    if label and label not in labels:
                        labels.append(label)
            except Exception:
                pass
        claims = []
        for passage in passages:
            body = str(passage.get("passage") or passage.get("text") or "")
            for sentence in re.split(r"[。；;\n]", body):
                sentence = sentence.strip()
                if not (8 <= len(sentence) <= 220):
                    continue
                section = str(passage.get("section") or "")
                long_match = any(len(label) >= 2 and label in sentence
                                 for label in labels if label)
                short_match = any(label in sentence and label in section
                                  for label in short_labels if label)
                if not (long_match or short_match):
                    continue
                if not any(marker in sentence for marker in _CLAIM_MARKERS):
                    continue
                claims.append({"claim": sentence, "quote": sentence,
                               "memory_id": passage.get("memory_id"),
                               "section": passage.get("section"),
                               "header": passage.get("header")})
                break
            if len(claims) >= 3:
                break
        return claims

    def _quote_in_source(self, memory_id: str, quote: str) -> bool:
        """True only when the quote/claim literally occurs in the stored chunk."""
        memory_id = str(memory_id or "")
        if not memory_id.startswith("mem_"):
            return False
        row = self.memory.get(memory_id)
        if not row:
            return False
        text = _simplify(str(row.get("text") or ""))
        for candidate in (str(quote or ""), ):
            needle = _simplify(candidate).strip()
            if needle and needle in text:
                return True
        return False

    def _internalize_research_evidence(self, *, alias: str, question: str,
                                       kind: str, documents: list[dict[str, Any]],
                                       plan_id: str, plan_version: int,
                                       identity_blocked: bool = False,
                                       claims_override: list[dict[str, Any]] | None = None
                                       ) -> dict[str, Any]:
        """Turn source passages into a candidate inference, never a fact.

        Ladder recorded by the caller:
        retrieved -> evidence_found -> evidence_supported -> inference_proposed
        -> provisionally_accepted.  `confirmed`, `applied` and
        `outcome_verified` remain false because none of them is established by
        reading a document.
        """
        if not documents and not claims_override:
            return {}
        claims = list(claims_override or [])
        if not claims:
            claims = self._claims_from_passages(alias, question, documents)
        if not claims:
            return {"claims": [], "reason": "no_claim_mentions_topic"}
        concept_for_labels = self._concept_for_alias(alias)
        labels = [alias] + [p for p in re.split(r"[·/|]", alias) if len(p) >= 2]
        if concept_for_labels is not None:
            labels.append(str(concept_for_labels.get("name") or ""))
            labels.append(str((concept_for_labels.get("metadata") or {}).get(
                "qualified_name") or ""))
            try:
                labels += [str(link.get("label") or "") for link in
                           self.memory.visual_aliases().get(
                               str(concept_for_labels.get("concept_id")), [])]
            except Exception:
                pass
        verified = []
        for item in claims:
            item = dict(item)
            item.setdefault("quote", item.get("claim"))
            ok = self._quote_in_source(item.get("memory_id"),
                                       item.get("quote"))
            text = str(item.get("claim") or "")
            if _LEXICON_ENTRY.match(text):
                continue
            relevant = (any(marker in text for marker in _DEFINITION_PATTERNS)
                        or any(label and label in text for label in labels))
            item["quote_verified"] = bool(ok)
            if ok and relevant:
                verified.append(item)
        if not verified:
            return {"claims": claims, "reason": "no_verified_claim_in_source"}
        claims = verified
        concept = self._concept_for_alias(alias)
        if concept is None:
            # A quote-verified claim about a topic with no stored concept is a
            # real (document-reported) concept, not a model guess.
            primary = claims[0]
            self.memory.upsert_concept(
                alias, primary["claim"], status="document_reported",
                uncertainty=0.35,
                evidence_ids=[str(primary.get("memory_id") or "")],
                metadata={"source": "external_document",
                          "epistemic_status": "document_reported",
                          "plan_id": plan_id,
                          "section": primary.get("section") or ""},
                provenance="external_document", exposure_delta=0.0)
            concept = self.memory.concept(alias)
        concept_name = str(concept.get("name")) if concept else ""
        if concept is not None and str(concept.get("status")) in ("disputed", "corrected"):
            return {"claims": claims, "reason": "concept_disputed",
                    "concept": concept_name}
        # `_concept_for_alias` already only returns an exact, qualified-name or
        # stored visual-alias match, so any returned concept is the topic.
        attach = concept is not None
        existing_summary = str((concept or {}).get("summary") or "")
        conflict = False
        if existing_summary:
            for item in claims:
                support = assess_support(item["claim"], existing_summary)
                if support.get("level") == "contradicted":
                    conflict = True
        primary = claims[0]
        task_key = (f"research_plan:{plan_id}:v{plan_version}:{kind}:"
                    f"{primary.get('memory_id')}:{str(primary.get('claim'))[:32]}")
        existing = None
        for inference in self.memory.inferences(80):
            if str(inference.get("originating_task")) == task_key:
                existing = inference
                break
        if existing is not None:
            return {"claims": claims, "inference_id": existing["inference_id"],
                    "acceptance": existing.get("acceptance"),
                    "provisionally_accepted": existing.get("acceptance") == "partially_supported",
                    "concept": concept_name, "conflict": conflict, "reused": True}
        quote = str(primary["quote"])
        content = (f"资料（{primary.get('section') or '来源段落'}）陈述：{primary['claim']}"
                   f"\n原文：{quote}"
                   f"\n这支持“{alias}”的文档层定义/属性，但不确认具体对象身份，"
                   "也不是独立验证。")
        if identity_blocked:
            content += "\n身份确认仍缺少一次新的独立观察。"
        evidence = (f"{primary.get('memory_id')};"
                    f"quote_verified=1;plan={plan_id}:v{plan_version}")
        inference_id = self.memory.record_inference(
            originating_task=task_key,
            source_concepts=[concept_name] if concept_name else [],
            source_attributes=[item["claim"] for item in claims][:4],
            target_question=question,
            content=content,
            reasoning_basis="source passage; quote literally verified in the stored chunk",
            applicability="document-reported definition/attributes only",
            alternatives=("the source may describe a different sense of the term; "
                          "no independent confirmation"),
            provenance="external_document", uncertainty=0.35,
            evidence=evidence, status="inference_proposed")
        for item in claims:
            self.memory.record_claim_assessment(
                inference_id=inference_id, concept=concept_name or alias,
                claim=item["claim"], quote=item["quote"],
                quote_verified=bool(item.get("quote_verified")),
                support_level=("supported" if item.get("quote_verified")
                               else "unverified"),
                support_score=1.0 if item.get("quote_verified") else 0.0,
                reason=("quote is a literal sentence from the retrieved chunk"
                        if item.get("quote_verified")
                        else "quote could not be found in the stored chunk"),
                target_memory_id=str(item.get("memory_id") or ""),
                support_basis=("source_quote_verified+claim_supported"
                               if item.get("quote_verified") else "unsupported"))
        gate = self.memory.evaluate_inference(inference_id)
        appraisal = self.memory.subject_appraise_inference(
            inference_id,
            need=self.unified.need_state.deficits() if self.unified else None,
            affect=self.unified.affect_state.to_dict() if self.unified else None)
        added_attributes = 0
        added_relations = 0
        if attach and not conflict:
            for item in claims:
                if self.memory.add_concept_attribute(
                        concept_name, item["claim"], status="document_reported",
                        provenance="external_document",
                        evidence=str(item.get("memory_id") or ""),
                        source_span=item["quote"],
                        uncertainty=0.3):
                    added_attributes += 1
                for match in _RELATION_PATTERN.finditer(item["claim"]):
                    left = match.group(1).strip("，,。；;、 ")
                    relation = match.group(2)
                    right = match.group(3).strip("，,。；;、 ")
                    if len(right) < 2 or len(right) > 40:
                        continue
                    if left not in (concept_name, alias):
                        continue
                    if self.memory.add_concept_relation(
                            concept_name, relation, right,
                            status="document_reported", source="external_document",
                            evidence=item["quote"],
                            conditions=f"原文：{item.get('section') or ''}",
                            uncertainty=0.35):
                        added_relations += 1
        return {"claims": claims, "inference_id": inference_id,
                "acceptance": appraisal.get("acceptance") or gate.get("acceptance"),
                "decision": appraisal.get("decision") or gate.get("decision"),
                "provisionally_accepted": (
                    (appraisal.get("acceptance") or gate.get("acceptance"))
                    == "partially_supported"),
                "concept": concept_name or alias, "conflict": conflict,
                "added_attributes": added_attributes,
                "added_relations": added_relations, "reused": False}

    def _consult_without_model(self, alias: str, question: str) -> dict[str, Any]:
        concepts = self.memory.knowledge_context(alias, limit=3)
        inferences = self.memory.inference_search(question, limit=3)
        return {"status": "completed" if (concepts or inferences) else "empty",
                "concepts": [c["name"] for c in concepts],
                "inferences": [i["inference_id"] for i in inferences]}

    def run_research_plan(self, context: dict[str, Any]) -> dict[str, Any]:
        """One unified executor for every research goal kind.

        `context` may be a legacy pending-intent dict (it then uses the old
        fields) or an explicit dict with plan/goal_id/kind/topic/question.
        Dedicated capabilities are still called underneath; this function only
        chooses, records and decides what the evidence state is.
        """
        intent = context.get("intent")
        if intent is None and "research_plan" in context:
            intent = context
        plan = context.get("plan")
        if not isinstance(plan, dict):
            plan = (intent or {}).get("research_plan") or {}
        alias = str(context.get("topic") or (intent or {}).get("alias")
                    or (intent or {}).get("topic") or plan.get("topic") or "")
        question = str(context.get("question") or (intent or {}).get("question")
                       or alias)
        kind = str(context.get("kind") or plan.get("kind") or "general")
        goal_id = str(context.get("goal_id") or plan.get("goal_id")
                      or f"{kind}:{alias}")
        plan_id = str(plan.get("plan_id")
                      or ("plan_" + str((intent or {}).get("intent_id") or goal_id)))
        plan_version = int(plan.get("version") or 1)
        run_id = str(context.get("run_id") or "")
        plan["plan_id"] = plan_id
        plan["version"] = plan_version
        plan["kind"] = kind
        plan["topic"] = alias
        plan["goal_id"] = goal_id
        lifecycle = {}
        if self.unified is not None:
            lifecycle = (self.unified.self_state.get(
                "research_plan_lifecycle") or {}).get(goal_id) or {}
        if (str(lifecycle.get("status")) in (
                "deferred_no_new_evidence", "deferred_after_failure")
                and float(lifecycle.get("next_retry_after") or 0) > time.time()):
            concept = self.memory.concept(alias)
            signature = (f"{len((concept or {}).get('attributes') or [])}:"
                         f"{len((concept or {}).get('relations') or [])}:"
                         f"{float((concept or {}).get('uncertainty') or 0.0):.3f}")
            if not lifecycle.get("premise") or lifecycle.get("premise") == signature:
                return {
                    "status": "plan_deferred",
                    "resolution": "no_new_evidence",
                    "question_resolved": False,
                    "scope": "none",
                    "states": {"retrieved": 0, "evidence_found": False,
                               "evidence_supported": False,
                               "inference_proposed": None,
                               "provisionally_accepted": False,
                               "confirmed": False, "applied": False,
                               "outcome_verified": False},
                    "steps": [],
                    "plan_id": plan_id, "plan_version": plan_version,
                    "run_id": run_id,
                    "deferred_reason": (
                        "same plan already produced an unaccepted hypothesis; "
                        "wait for new evidence or the retry window"),
                    "inference": {}, "conflict": False,
                    "model_error": None, "qwen_used": False,
                }
        previous = {}
        for step in (context.get("previous_steps")
                     or (intent or {}).get("plan_steps") or []):
            if int(step.get("plan_version") or 0) == plan_version:
                previous[str(step.get("step_id"))] = step
        steps: list[dict[str, Any]] = []
        documents: list[dict[str, Any]] = []
        visual_objects: list[dict[str, Any]] = []
        stored: list[dict[str, Any]] = []
        identity_blocked = False
        qwen_used = False
        model_error = None
        acquisition = {}
        internalized: dict[str, Any] = {}
        studied_concept = ""
        proposed_inferences: list[str] = []
        accepted_inference = False
        for index, step in enumerate(plan.get("methods") or []):
            method = str(step.get("method") or "")
            step_id = (f"{plan_id}:v{plan_version}:{run_id}:{index + 1}"
                       if run_id else f"{plan_id}:v{plan_version}:{index + 1}")
            record: dict[str, Any] = {
                "plan_id": plan_id, "plan_version": plan_version,
                "run_id": run_id,
                "intent_id": (intent or {}).get("intent_id"),
                "goal_id": goal_id, "step_id": step_id, "method": method,
                "status": "skipped", "reason": step.get("reason") or "",
                "input_source": step.get("input_source") or "",
                "function": self.PLAN_FUNCTIONS.get(method, "unknown"),
                "started_at": time.time()}
            prior = previous.get(step_id)
            if prior is not None and prior.get("status") in ("completed", "blocked"):
                record.update({
                    "status": "skipped",
                    "reason": ("already executed in this plan version; "
                               "record and evidence reused"),
                    "reused": True,
                    "previous_status": prior.get("status"),
                    "evidence": prior.get("evidence") or [],
                    "result": prior.get("result") or {},
                    "finished_at": time.time()})
                if method == "retrieve_existing_source":
                    documents = self._passages_from_ids(record.get("evidence") or [])
                if method == "defer_identity_confirmation":
                    identity_blocked = True
                steps.append(record)
                self._persist_plan(context, steps, plan)
                continue
            result: dict[str, Any] = {}
            if method == "retrieve_existing_source":
                documents = self.memory.document_context(question, limit=2)
                record["status"] = "completed" if documents else "failed"
                record["evidence"] = [d.get("memory_id") for d in documents]
                if not documents:
                    record["failure"] = "no_matching_passage"
                result = {"passages": len(documents)}
            elif method == "review_visual_memory":
                visual_objects = (self.memory.visual_context(alias, limit=2)
                                  .get("objects") or [])
                record["status"] = "completed" if visual_objects else "failed"
                record["evidence"] = [o.get("object_instance_id")
                                      for o in visual_objects]
                if not visual_objects:
                    record["failure"] = "no_visual_memory"
                result = {"objects": len(visual_objects)}
            elif method == "search_external_source":
                if documents:
                    record["status"] = "skipped"
                    record["reason"] += "; existing source already answers the definition"
                else:
                    acquisition = self.acquire_source(alias)
                    record["status"] = ("completed"
                                        if acquisition.get("status") == "source_acquired"
                                        else "failed")
                    record["failure"] = acquisition.get("status")
                    record["source"] = acquisition.get("url")
                    result = {"status": acquisition.get("status"),
                              "document": acquisition.get("document")}
            elif method == "defer_identity_confirmation":
                identity_blocked = True
                record["status"] = "blocked"
                record["reason"] = "needs camera authorization + a new observation"
                result = {"blocked": "identity_confirmation"}
            elif method == "compare_evidence":
                internalized = self._internalize_research_evidence(
                    alias=alias, question=question, kind=kind,
                    documents=documents, plan_id=plan_id,
                    plan_version=plan_version, identity_blocked=identity_blocked)
                record["status"] = "completed"
                record["result"] = {
                    "documents": len(documents),
                    "visual_objects": len(visual_objects),
                    "stored": len(stored),
                    "claims": len(internalized.get("claims") or []),
                    "inference_id": internalized.get("inference_id"),
                    "acceptance": internalized.get("acceptance"),
                    "link": "candidate; not confirmed"}
                record["evidence"] = [d.get("memory_id") for d in documents]
            elif method == "consult_stored_knowledge":
                stored = self.memory.knowledge_context(alias, limit=3)
                prior_inferences = self.memory.inference_search(question, limit=3)
                if kind=="inference_review" and context.get("inference_id") and hasattr(self.memory,"inference_by_id"):
                    src=self.memory.inference_by_id(context["inference_id"])
                    if src:
                        prior_inferences=[src]+[v for v in prior_inferences if v["inference_id"]!=src["inference_id"]][:2]
                        context["review_source02"]=src
                        record["retrieval"]="exact_id"
                record["status"] = "completed" if (stored or prior_inferences) else "empty"
                record["evidence"] = ([c.get("concept_id") for c in stored]
                                      + [i["inference_id"] for i in prior_inferences])
                record["result"] = {"concepts": [c.get("name") for c in stored],
                                    "inferences": [i["inference_id"]
                                                   for i in prior_inferences]}
                if not (stored or prior_inferences):
                    record["failure"] = "no_stored_knowledge"
            elif method == "reason_with_model":
                outcome = self.internal_turn(question, use_llm=True,
                                             topic=alias, question=question)
                status = str(outcome.get("status") or outcome.get("source") or "")
                # An attempted model call counts against the budget even when
                # it fails; otherwise a broken engine is retried every step.
                qwen_used = qwen_used or outcome.get("source") in ("qwen", "qwen_error")
                if status in ("model_unavailable", "qwen_error", "unresolved_no_qwen"):
                    record["status"] = "failed"
                    record["failure"] = "model_unavailable"
                    model_error = str(outcome.get("error") or status)
                elif status == "deferred_by_executive":
                    record["status"] = "deferred"
                    record["failure"] = "model_deferred_by_executive"
                elif status in ("unresolved", "unresolved_incomplete"):
                    record["status"] = "failed"
                    record["failure"] = "model_unresolved"
                else:
                    record["status"] = "completed"
                record["result"] = {"status": status,
                                    "inference_id": outcome.get("inference_id")}
                if outcome.get("inference_id"):
                    record["evidence"] = [outcome["inference_id"]]
            elif method == "relate_concepts":
                first = str(context.get("first") or "")
                second = str(context.get("second") or "")
                if not (first and second):
                    split = alias.split("|", 1)
                    if len(split) == 2:
                        first, second = split
                if first and second:
                    outcome = self.explore_relation(first, second)
                else:
                    outcome = self.research_relations(alias)
                status = str(outcome.get("status") or "")
                record["status"] = ("completed" if status in
                                    ("hypothesis_proposed", "relation_exists")
                                    else "failed")
                record["failure"] = None if record["status"] == "completed" else status
                record["evidence"] = ([outcome["inference_id"]]
                                      if outcome.get("inference_id") else [])
                record["result"] = {k: outcome.get(k) for k in
                                    ("status", "inference_id", "relation",
                                     "acceptance", "partner")}
                if status in ("hypothesis_proposed", "qwen_error",
                              "invalid_relation"):
                    qwen_used = True
            elif method == "study_document":
                outcome = self.study_document(alias, question)
                status = str(outcome.get("status") or "")
                record["status"] = ("completed" if status in
                                    ("document_reported", "already_studied",
                                     "skipped_non_prose")
                                    else "failed")
                record["failure"] = None if record["status"] == "completed" else status
                record["evidence"] = ([outcome["concept_id"]]
                                      if outcome.get("concept_id") else [])
                record["result"] = {k: outcome.get(k) for k in
                                    ("status", "concept", "section", "attributes",
                                     "relations", "remaining_sections")}
                studied_concept = str(outcome.get("concept") or "")
            elif method == "extract_claims":
                concept = self._concept_for_alias(studied_concept or alias)
                concept_docs = []
                claims_override = []
                if concept is not None:
                    concept_name = str(concept["name"])
                    ids = self.memory.concept_evidence_ids(concept_name)
                    concept_docs = self._passages_from_ids(ids[:3])
                    details = concept.get("attribute_details") or []
                    for detail in details[:4]:
                        claim = str(detail.get("attribute") or detail.get("text") or "").strip()
                        if not claim:
                            continue
                        memory_id = str(detail.get("evidence") or "")
                        if not memory_id.startswith("mem_") and ids:
                            memory_id = ids[0]
                        claims_override.append({
                            "claim": claim,
                            "quote": str(detail.get("source_span") or claim),
                            "memory_id": memory_id,
                            "section": str((concept.get("metadata") or {}).get("section") or ""),
                            "header": str((concept.get("metadata") or {}).get("path") or "")})
                    if not claims_override:
                        for claim in (concept.get("attributes") or [])[:3]:
                            claims_override.append({
                                "claim": str(claim), "quote": str(claim),
                                "memory_id": ids[0] if ids else "",
                                "section": str((concept.get("metadata") or {}).get("section") or ""),
                                "header": ""})
                internalized = self._internalize_research_evidence(
                    alias=(str(concept["name"]) if concept else alias),
                    question=question, kind=kind,
                    documents=concept_docs or documents, plan_id=plan_id,
                    plan_version=plan_version, identity_blocked=identity_blocked,
                    claims_override=claims_override or None)
                record["status"] = ("completed" if internalized.get("inference_id")
                                    else "empty")
                if (not internalized.get("inference_id")
                        and kind in ("document", "acquire")):
                    # A vocabulary list or a caption has no definitional claim;
                    # that is a property of the section, not a failed method.
                    record["status"] = "skipped"
                    record["reason"] = ("this section contains no definitional "
                                        "claim; reading progress was recorded")
                    record["failure"] = None
                record["evidence"] = ([internalized["inference_id"]]
                                      if internalized.get("inference_id") else [])
                record["result"] = {k: internalized.get(k) for k in
                                    ("inference_id", "acceptance",
                                     "added_attributes", "added_relations",
                                     "conflict", "claims")}
                if kind in ("document", "acquire"):
                    section_key = str((concept or {}).get("metadata", {}).get(
                        "section") or "")
                    self._note_source_yield(
                        alias,
                        claimed=bool(internalized.get("inference_id")),
                        claims=len(internalized.get("claims") or []),
                        status=("claim_extracted"
                                if internalized.get("inference_id")
                                else "no_verified_claim"),
                        sha256=str(context.get("document_sha256") or ""),
                        claim_section_id=(f"{alias}:{section_key}"
                                          if section_key else ""))
            elif method == "deepen_with_model":
                outcome = self.deepen_concept(alias, question)
                status = str(outcome.get("status") or "")
                if status in ("no_source_passages", "unknown_concept"):
                    # Missing source passages is a blocked condition, not a
                    # broken method; do not rewrite the plan for it.
                    record["status"] = "blocked"
                else:
                    record["status"] = "completed" if status in (
                        "deepened", "deepened_partial") else "failed"
                record["failure"] = None if record["status"] == "completed" else status
                record["evidence"] = ([outcome["inference_id"]]
                                      if outcome.get("inference_id") else [])
                record["result"] = {k: outcome.get(k) for k in
                                    ("status", "inference_id", "acceptance")}
                qwen_used = qwen_used or status not in (
                    "no_qwen", "no_source_passages", "unknown_concept")
            elif method == "transfer_with_model":
                outcome = self.transfer_concept(
                    alias, target_memory_id=context.get("target_memory_id"),
                    decision_id=str(context.get("run_id") or ""),
                    goal_id=goal_id)
                status = str(outcome.get("status") or "")
                record["status"] = "completed" if status in (
                    "transfer_mapped", "transferred_partial",
                    "transfer_conflict", "transfer_no_support") else "failed"
                record["failure"] = None if record["status"] == "completed" else status
                record["evidence"] = ([outcome["inference_id"]]
                                      if outcome.get("inference_id") else [])
                record["result"] = {k: outcome.get(k) for k in
                                    ("status", "inference_id", "supports",
                                     "conflicts", "application_id",
                                     "application_status", "application_result")}
                qwen_used = qwen_used or status not in (
                    "no_qwen", "no_source", "unknown_concept", "already_mapped",
                    "no_new_context", "no_grounded_claims")
            elif method == "apply_with_model":
                outcome = self.apply_knowledge(
                    alias, question,
                    application_type=str(context.get("application_type")
                                         or "theory_transfer"),
                    decision_id=str(context.get("run_id") or ""),
                    goal_id=goal_id)
                status = str(outcome.get("status") or "")
                record["status"] = "completed" if status in (
                    "model_inferred", "deferred_by_executive") else "failed"
                record["failure"] = None if record["status"] == "completed" else status
                record["evidence"] = ([outcome["inference_id"]]
                                      if outcome.get("inference_id") else [])
                record["result"] = {k: outcome.get(k) for k in
                                    ("status", "stage", "inference_id", "evaluation",
                                     "application_id", "application_status")}
                qwen_used = qwen_used or outcome.get("source") in ("qwen", "qwen_error")
            elif method == "acquire_source":
                outcome = self.acquire_source(alias)
                status = str(outcome.get("status") or "")
                record["status"] = "completed" if status == "source_acquired" else "failed"
                record["failure"] = None if status == "source_acquired" else status
                record["source"] = outcome.get("url")
                record["result"] = {k: outcome.get(k) for k in
                                    ("status", "document", "url", "license")}
            elif method == "research_visual_context":
                outcome = self.research_visual(
                    str(context.get("entity_id") or alias))
                status = str(outcome.get("status") or "")
                record["status"] = ("completed" if status in
                                    ("linked_existing", "source_backed_link",
                                     "candidate_linked") else "failed")
                record["failure"] = None if record["status"] == "completed" else status
                record["evidence"] = ([outcome["inference_id"]]
                                      if outcome.get("inference_id") else [])
                record["result"] = {k: outcome.get(k) for k in
                                    ("status", "concept", "document", "link_id")}
            elif method in ("review_inference", "review_active_goal"):
                source02=context.get("review_source02")
                review=question
                if source02 and method=="review_inference":
                    review=question+"\n待核验的历史推论（不作为事实）"+str(source02.get("content",""))[:512]
                outcome = self.internal_turn(review, use_llm=False)
                record["status"] = "completed"
                record["result"] = {"status": outcome.get("status")}
                if method == "review_inference":
                    inference_id = str(context.get("inference_id") or "")
                    reply = str(outcome.get("reply") or "")
                    if inference_id and reply and not is_model_failure(reply) and (
                            not hasattr(self.memory,"inference_by_id") or
                            (source02 and inference_id==source02["inference_id"] and
                             inference_id in (outcome.get("inference_ids") or []))):
                        self.memory.mark_inference_influenced(inference_id, goal_id)
                        record["result"]["influenced"] = True
                    elif inference_id:
                        self.memory.mark_review_attempt(inference_id, "no_effect")
                        record["result"]["influenced"] = False
            elif method == "continue_without_model":
                outcome = self._consult_without_model(alias, question)
                record["status"] = "completed"
                record["result"] = outcome
                record["evidence"] = outcome.get("inferences") or []
            elif method == "compare_conflicting_records":
                conflicts = self.memory.conflicts()
                record["status"] = "completed"
                record["result"] = {"conflicts": len(conflicts)}
                if conflicts:
                    record["evidence"] = [str(c.get("subject_key")) for c in
                                          conflicts[:3]]
            elif method in ("switch_provider_or_wait", "rephrase_query",
                            "seek_fuller_source_or_narrow", "retry_after_backoff"):
                if method == "retry_after_backoff":
                    record["status"] = "deferred"
                    record["reason"] += "; sources are in backoff"
                else:
                    variant = alias + " 是什么" if method == "rephrase_query" else alias
                    acquisition = self.acquire_source(variant)
                    record["status"] = ("completed"
                                        if acquisition.get("status") == "source_acquired"
                                        else "failed")
                    record["failure"] = acquisition.get("status")
                    record["source"] = acquisition.get("url")
                    record["result"] = {"status": acquisition.get("status")}
            else:
                record["reason"] = "no executor for method"
            record["finished_at"] = time.time()
            inference_id = str((record.get("result") or {}).get("inference_id") or "")
            if not inference_id and method == "research_visual_context" and record.get("evidence"):
                inference_id = str(record["evidence"][0])
            if inference_id:
                proposed_inferences.append(inference_id)
                acceptance = str((record.get("result") or {}).get("acceptance") or "")
                if acceptance == "partially_supported":
                    accepted_inference = True
            record["decision"] = ("stop_sufficient"
                                  if (internalized.get("provisionally_accepted")
                                      or accepted_inference)
                                  else "continue")
            if record["status"] in ("failed", "deferred", "empty"):
                adaptation = self.adapt_research_plan(
                    plan, method=method, status=record["status"],
                    reason=str(record.get("failure") or ""),
                    source_key=str(record.get("source") or ""))
                record["plan_adaptation"] = adaptation
            steps.append(record)
            self._persist_plan(context, steps, plan)
        if not internalized:
            internalized = self._internalize_research_evidence(
                alias=alias, question=question, kind=kind, documents=documents,
                plan_id=plan_id, plan_version=plan_version,
                identity_blocked=identity_blocked)
        inference_id = (internalized.get("inference_id")
                        or (proposed_inferences[0] if proposed_inferences else None))
        provisionally_accepted = bool(
            internalized.get("provisionally_accepted") or accepted_inference)
        evidence_supported = bool(internalized.get("claims")
                                  and not internalized.get("conflict"))
        states = {
            "retrieved": len(documents) + len(stored),
            "evidence_found": bool(documents or stored or visual_objects),
            "evidence_supported": evidence_supported,
            "inference_proposed": inference_id,
            "provisionally_accepted": provisionally_accepted,
            "confirmed": False,
            "applied": False,
            "outcome_verified": False,
        }
        definitional = bool(re.search(r"是什么|指什么|定义|含义|什么意思|什么叫|什么是",
                                      question))
        identity_question = bool(re.search(r"确认|同一|身份|关系|视觉对象|观察",
                                           question))
        question_resolved = bool(
            definitional and provisionally_accepted
            and not internalized.get("conflict")
            and not (identity_blocked and identity_question))
        if question_resolved:
            resolution = "resolved_document_level"
        elif provisionally_accepted:
            resolution = "partially_resolved"
        elif inference_id:
            resolution = "proposed_only"
        elif states["evidence_found"]:
            resolution = "evidence_found_unresolved"
        elif identity_blocked:
            resolution = "blocked"
        elif any(s["status"] == "failed" for s in steps):
            resolution = "failed"
        else:
            resolution = "unresolved"
        if question_resolved:
            status = "plan_resolved"
        elif provisionally_accepted:
            status = "plan_partially_resolved"
        elif inference_id:
            status = "plan_proposed"
        elif states["evidence_found"]:
            status = "plan_evidence_found"
        elif identity_blocked or any(s.get("status") == "blocked" for s in steps):
            status = "plan_blocked"
            if resolution not in ("blocked",):
                resolution = "blocked"
        else:
            status = "plan_failed"
        if kind in ("document", "acquire") and status != "plan_completed":
            executed = any(
                s.get("method") in ("study_document", "acquire_source")
                and s.get("status") == "completed" for s in steps)
            if executed:
                # Reading/acquiring is a task, not an answer to a knowledge
                # question.  Execution is recorded separately from resolution.
                status = "plan_completed"
                resolution = "task_completed"
        return {
            "status": status, "resolution": resolution,
            "question_resolved": question_resolved,
            "scope": ("definition" if documents else
                      "visual_recall" if visual_objects else "none"),
            "states": states, "steps": steps,
            "plan_id": plan_id, "plan_version": plan_version, "run_id": run_id,
            "identity_blocked": identity_blocked,
            "documents": [d.get("memory_id") for d in documents],
            "visual_objects": [o.get("object_instance_id")
                               for o in visual_objects],
            "inference": internalized,
            "conflict": bool(internalized.get("conflict")),
            "model_error": model_error, "qwen_used": qwen_used,
            "acquisition": acquisition,
        }

    def explore_relation(self, first: str, second: str) -> dict[str, Any]:
        """Propose a relation hypothesis from stored attributes; never confirm it."""
        engine = getattr(self.language, "engine", None)
        if engine is None or getattr(self.language, "name", "") != "local-cognitive-engine":
            return {"status": "no_qwen", "first": first, "second": second}
        a = self.memory.concept(first)
        b = self.memory.concept(second)
        if a is None or b is None:
            return {"status": "unknown_concept", "first": first, "second": second}
        system = ("你是关系假设提出器，不是验证器。只依据给出的属性和一般知识提出"
                  "可能关系；标明推断、条件、替代解释和不确定性。只输出 JSON："
                  '{"relation":"...","direction":"a->b|b->a|undirected",'
                  '"rationale":"...","evidence_attributes":["..."],'
                  '"alternatives":"...","uncertainty":0.0}')
        prompt = (f"概念A：{a['name']}\n属性：{'；'.join((a.get('attributes') or [])[:6])}\n"
                  f"概念B：{b['name']}\n属性：{'；'.join((b.get('attributes') or [])[:6])}\n"
                  "它们可能是什么关系？不要编造外部证据。")
        try:
            data = engine.complete_json(
                [{"role": "system", "content": system},
                 {"role": "user", "content": prompt}],
                max_tokens=512, timeout=180, temperature=0.4)
        except Exception as exc:
            self._record_engine_failure("explore_relation", exc,
                                        topic=f"{first}|{second}")
            return {"status": "qwen_error", "error": f"{type(exc).__name__}: {exc}",
                    "first": first, "second": second}
        relation = str(data.get("relation") or "").strip()
        if not relation:
            return {"status": "invalid_relation", "first": first, "second": second}
        content = (f"假设：{a['name']} 与 {b['name']} 可能存在“{relation}”关系"
                   f"（{data.get('direction')}）。依据：{data.get('rationale')}；"
                   f"参考属性：{'；'.join(str(x) for x in (data.get('evidence_attributes') or [])[:4])}。"
                   f"替代解释：{data.get('alternatives')}。这是待验证假设，不是已确认关系。")
        inference_id = self.memory.record_inference(
            originating_task=f"relation_hypothesis:{a['name']}|{b['name']}",
            source_concepts=[a["name"], b["name"]],
            source_attributes=(data.get("evidence_attributes") or [])[:4],
            target_question=f"{a['name']}与{b['name']}可能是什么关系？",
            content=content, reasoning_basis="shared stored attributes; model hypothesis",
            applicability="hypothesis only; requires independent evidence",
            alternatives=str(data.get("alternatives") or ""),
            provenance="model_inferred",
            uncertainty=float(data.get("uncertainty") or 0.7),
            evidence=f"concepts:{a['concept_id']},{b['concept_id']}",
            status="model_inferred", source_visual_objects=[])
        appraisal = self.memory.subject_appraise_inference(
            inference_id, need=self.unified.need_state.deficits() if self.unified else None,
            affect=self.unified.affect_state.to_dict() if self.unified else None)
        if str(appraisal.get("acceptance")) != "theory_only":
            self.memory.mark_inference_theory_only(
                inference_id,
                "relation hypothesis; source concepts are stored attributes, "
                "not a direct observation of the relation")
            appraisal["acceptance"] = "theory_only"
            appraisal["decision"] = "model_inferred"
        return {"status": "hypothesis_proposed", "inference_id": inference_id,
                "relation": relation, "appraisal": appraisal.get("decision"),
                "acceptance": "theory_only"}

    def research_relations(self, name: str) -> dict[str, Any]:
        """Choose a real partner from stored attributes, then hypothesise.

        A `relations` goal names one concept, while `explore_relation` needs a
        pair.  The old dispatcher silently sent the goal to the generic Qwen
        path, so the dedicated relation machinery was never used.  This adapter
        keeps the cognitive job (propose a testable relation) and makes the
        partner choice explicit and evidence-based.
        """
        concept = self.memory.concept(name)
        if concept is None:
            candidates = self.memory.concept_search(name, limit=1)
            concept = candidates[0] if candidates else None
        if concept is None:
            return {"status": "unknown_concept", "first": name, "partner": ""}
        target = str(concept["name"])
        if concept.get("relations"):
            return {"status": "relation_exists", "first": target,
                    "partner": "", "relation": None}
        own = " ".join(concept.get("attributes") or [])[:1200]

        def grams(text: str) -> set[str]:
            clean = re.sub(r"\s+", "", str(text))
            return {clean[i:i + 2] for i in range(max(0, len(clean) - 1))}

        base = grams(own)
        partners = []
        for other in self.memory.concepts():
            other_name = str(other.get("name") or "")
            if (not other_name or other_name == target
                    or other_name in target or target in other_name
                    or other.get("status") in ("disputed", "corrected")):
                continue
            if not other.get("attributes"):
                continue
            shared = base & grams(" ".join(other["attributes"])[:1200])
            if len(shared) >= 4:
                partners.append((len(shared), other_name))
        if not partners:
            return {"status": "no_relation_candidate", "first": target,
                    "partner": ""}
        partners.sort(key=lambda item: -item[0])
        partner = partners[0][1]
        outcome = self.explore_relation(target, partner)
        outcome["partner"] = partner
        return outcome

    def deepen_concept(self, name: str, question: str = "") -> dict[str, Any]:
        """Qwen-assisted semantic understanding, grounded in source passages.

        The model may interpret, but it may not manufacture evidence: every
        claim it makes must cite a quote that is literally present in the
        provided passages, and that quote is checked here before storage.
        Interpretations are stored as inferences, never as document facts.
        """
        engine = getattr(self.language, "engine", None)
        if engine is None or getattr(self.language, "name", "") != "local-cognitive-engine":
            return {"source": "qwen", "status": "no_qwen", "concept": name}
        concept = self.memory.concept(name)
        if concept is None:
            return {"status": "unknown_concept", "concept": name}
        passages = self.memory.document_passages_for(
            name, limit=3, section=str((concept.get("metadata") or {}).get("section") or ""))
        if not passages:
            return {"status": "no_source_passages", "concept": name}
        related = [c for c in self.memory.concept_search(name, limit=4)
                   if c.get("name") != name]
        prior = self.memory.inference_search(name, limit=2)
        open_gaps = [g for g in self.memory.knowledge_gaps()
                     if name in str(g.get("concept") or "")][:3]
        blocks = []
        budget_chars = 2200
        used = 0
        for index, passage in enumerate(passages, 1):
            body = passage["passage"][:900]
            if used + len(body) > budget_chars and blocks:
                break
            blocks.append("[P%d | section=%s | memory=%s]\n%s"
                          % (index, passage["section"], passage["memory_id"], body))
            used += len(body)
        system = (
            "你是 Christus 的语义理解资源，不是主体，也不是证据来源。"
            "只根据给定原文解释概念，不要引入原文没有的事实。"
            "每条 claim 和 relation 必须附带 quote，quote 必须是某段原文中逐字出现的片段；"
            "没有原文依据的内容只能放进 uncertainties 或 open_questions。"
            "严格输出 JSON，不要输出别的文字。")
        payload = {
            "concept": name,
            "existing_summary": (concept.get("summary") or "")[:600],
            "existing_attributes": (concept.get("attributes") or [])[:8],
            "related_concepts": [{"name": c["name"], "summary": (c.get("summary") or "")[:200]}
                                 for c in related],
            "prior_inferences": [{"content": (i.get("content") or "")[:300],
                                  "status": i.get("status")} for i in prior],
            "open_questions": [g.get("question") for g in open_gaps],
            "question": question or f"“{name}”在原文中实际指什么，成立条件与边界是什么？",
            "passages": blocks,
            "output_schema": {
                "meaning": "对该概念实际含义的解释",
                "claims": [{"claim": "解释性断言", "quote": "原文逐字片段",
                            "passage": "P1"}],
                "relations": [{"from": "概念", "relation": "关系词", "to": "对象",
                               "quote": "原文逐字片段", "conditions": "成立条件",
                               "confidence": 0.0}],
                "conditions": ["适用条件"],
                "implicit_premises": ["隐含前提"],
                "uncertainties": ["不确定性"],
                "open_questions": ["尚未解决的问题"],
                "contradictions": ["与已有认识冲突之处"],
            },
        }
        attempts = []
        parsed = None
        meta = None
        for attempt in range(3):
            try:
                if attempt == 2:
                    mini_payload = {
                        "concept": name,
                        "passage": blocks[0] if blocks else "",
                        "instruction": ("只输出一个 JSON 对象，字段为 meaning(string) 和 "
                                        "claims(数组，元素含 claim/quote)。quote 必须是上面"
                                        "原文中逐字出现的片段。不要输出解释或 Markdown。"),
                    }
                    mini_system = "你只输出 JSON。不要输出任何其他文字。"
                    meta = engine.complete_meta(
                        [{"role": "system", "content": mini_system},
                         {"role": "user", "content": json.dumps(mini_payload,
                                                                ensure_ascii=False)}],
                        json_mode=True, max_tokens=600, timeout=240, temperature=0.2)
                elif attempt == 1:
                    payload["passages"] = blocks[:1]
                    meta = engine.complete_meta(
                        [{"role": "system", "content": system},
                         {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
                        json_mode=True, max_tokens=700, timeout=240, temperature=0.2)
                else:
                    meta = engine.complete_meta(
                        [{"role": "system", "content": system},
                         {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
                        json_mode=True, max_tokens=900, timeout=300, temperature=0.25)
                raw = str(meta.get("content") or "")
                parsed = _parse_model_json(raw)
                break
            except Exception as exc:
                attempts.append(f"try{attempt + 1}: {type(exc).__name__}: {exc}"
                                f" (finish={str((meta or {}).get('finish_reason'))})")
                continue
        if parsed is None:
            try:
                (self.state_path.parent / "deepen_failures.log").open(
                    "a", encoding="utf-8").write(
                    f"{time.time()} concept={name} " + " | ".join(attempts) + "\n")
            except Exception:
                pass
            return {"source": "qwen", "status": "qwen_error", "concept": name,
                    "error": " | ".join(attempts)[:500]}

        def _norm(text: str) -> str:
            return re.sub(r"\s+", "", str(text or ""))

        corpus = _norm(" ".join(p["passage"] for p in passages))
        claims = []
        for item in (parsed.get("claims") or [])[:10]:
            quote = str(item.get("quote") or "")
            claim = str(item.get("claim") or "")
            verified = len(_norm(quote)) >= 6 and _norm(quote) in corpus
            support = assess_support(claim, quote) if verified else {
                "level": "unsupported", "score": 0.0,
                "reason": "quote not found verbatim in source", "flags": ["quote_missing"]}
            claims.append({"claim": claim[:400], "quote": quote[:400],
                           "quote_verified": verified,
                           "support_level": support["level"],
                           "support_score": support["score"],
                           "support_reason": support["reason"],
                           "flags": support["flags"]})
        relations = []
        for item in (parsed.get("relations") or [])[:10]:
            quote = str(item.get("quote") or "")
            verified = len(_norm(quote)) >= 6 and _norm(quote) in corpus
            if not verified:
                continue
            relations.append({
                "from": str(item.get("from") or name)[:120],
                "relation": str(item.get("relation") or "")[:80],
                "to": str(item.get("to") or "")[:160],
                "quote": quote[:400],
                "conditions": str(item.get("conditions") or "")[:200],
                "confidence": float(item.get("confidence") or 0.5),
            })
        usable_claims = [c for c in claims
                         if c["support_level"] in ("supported", "partially_supported")]
        contradicted = [c for c in claims if c["support_level"] == "contradicted"]
        unsupported = [c for c in claims if c["support_level"] == "unsupported"]
        # Grounding coverage counts only claims that are both quoted verbatim and
        # judged to be at least partially supported by that quote.
        ratio = ((len(usable_claims) + len(relations))
                 / max(1, len(claims) + len(parsed.get("relations") or [])))
        meaning = str(parsed.get("meaning") or "")[:1200]
        content = meaning
        if usable_claims:
            content += "\n依据（quote 逐字命中，支持等级为表层判定）：\n" + "\n".join(
                f"- [{c['support_level']}] {c['claim']}（原文：{c['quote']}）"
                for c in usable_claims[:6])
        if contradicted:
            content += "\n与原文冲突的断言：\n" + "\n".join(
                f"- {c['claim']}（冲突原因：{c['support_reason']}）"
                for c in contradicted[:3])
        if unsupported:
            content += "\n未被原文支持的断言：\n" + "\n".join(
                f"- {c['claim']}（{c['support_reason']}）" for c in unsupported[:3])
        inference_id = self.memory.record_inference(
            originating_task=f"deepen:{name}",
            source_concepts=[name] + [c["name"] for c in related],
            source_attributes=(concept.get("attributes") or [])[:6],
            target_question=payload["question"], content=content,
            reasoning_basis="Qwen semantic understanding over %d document passages" % len(passages),
            applicability="; ".join(str(x)[:120] for x in (parsed.get("conditions") or [])[:4]),
            alternatives="; ".join(str(x)[:120] for x in (parsed.get("uncertainties") or [])[:4]),
            provenance="model_inferred", uncertainty=0.45,
            evidence="; ".join(p["memory_id"] for p in passages),
            status="model_inferred")
        appraisal = self.memory.subject_appraise_inference(
            inference_id,
            need=self.unified.need_state.deficits() if self.unified else None,
            affect=self.unified.affect_state.to_dict() if self.unified else None)
        for assessment in claims:
            self.memory.record_claim_assessment(
                inference_id=inference_id, concept=name, claim=assessment["claim"],
                quote=assessment["quote"], quote_verified=assessment["quote_verified"],
                support_level=assessment["support_level"],
                support_score=float(assessment["support_score"]),
                reason=assessment["support_reason"],
                target_memory_id=str(passages[0]["memory_id"]) if passages else "",
                support_basis=("source_quote_verified+claim_supported"
                               if assessment["quote_verified"]
                               else "character_ngram_recall"))
        # Interpretations are model_inferred even when their quote is verified:
        # the quote is source, the interpretation is not.
        relation_details = [{
            "relation": r["relation"], "to": r["to"],
            "status": "model_inferred", "source": "model_inferred",
            "uncertainty": 1.0 - r["confidence"],
            "evidence": r["quote"], "conditions": r["conditions"]} for r in relations]
        attribute_details = [{
            "attribute": c["quote"], "description": c["claim"],
            "status": "document_reported", "provenance": "external_document",
            "source_span": c["quote"],
            "evidence": f"quote_verified;support={c['support_level']}",
            "uncertainty": 0.3 if c["support_level"] == "supported" else 0.45}
            for c in usable_claims]
        if relation_details or attribute_details:
            self.memory.upsert_concept(
                name, concept.get("summary") or meaning[:800],
                # A verified quote means the concept is still document-grounded;
                # deepening must not silently demote it to model_inferred.
                status=("document_reported" if attribute_details
                        else (concept.get("status") or "model_inferred")),
                uncertainty=min(0.6, float(concept.get("uncertainty") or 0.4)),
                attribute_details=attribute_details,
                relation_details=relation_details,
                evidence_ids=[p["memory_id"] for p in passages],
                metadata={**(concept.get("metadata") or {}),
                          "last_deepened_at": time.time(),
                          "deepening_inference": inference_id},
                provenance=concept.get("provenance") or "external_document")
        # Quote/support coverage is grounding, not understanding.  Understanding
        # is only raised later, by a verified use of the concept in a new
        # context (record_application).
        self.memory.set_grounding(name, round(ratio, 4),
                                  basis="quote_and_support_coverage")
        for gap_question in (parsed.get("open_questions") or [])[:5]:
            text = str(gap_question).strip()
            if len(text) >= 6:
                self.memory.add_knowledge_gap(name, text[:400], source="deepen_qwen")
        for item in contradicted[:3]:
            self.memory.add_knowledge_gap(
                name, f"原文与解释冲突：{item['claim']}（{item['support_reason']}）"[:400],
                source="deepen_contradiction")
        self.memory.record_knowledge_use(
            name, [{"concept_id": concept.get("concept_id")}],
            stage="deepened" if usable_claims or relations else "unverified",
            inference=content, prompt_text=json.dumps(payload, ensure_ascii=False)[:12000],
            prompt_tokens=int((meta.get("usage") or {}).get("prompt_tokens") or 0),
            generation_tokens=int((meta.get("usage") or {}).get("completion_tokens") or 0),
            context_size=int(meta.get("context") or 0),
            generation_budget=int(meta.get("generation_budget") or 0),
            finish_reason=str(meta.get("finish_reason") or ""), parsed=parsed,
            subject_evaluation=str(appraisal.get("decision") or ""))
        if self.unified is not None:
            self.unified.self_state["exposure_since_understanding"] = 0
            self.unified.self_state["last_deepening"] = {
                "concept": name, "inference_id": inference_id,
                "grounding_coverage": round(ratio, 4),
                "supported": len([c for c in claims if c["support_level"] == "supported"]),
                "partially_supported": len([c for c in claims
                                            if c["support_level"] == "partially_supported"]),
                "unsupported": len(unsupported),
                "contradicted": len(contradicted),
                "relations": len(relations), "appraisal": appraisal.get("decision"),
                "acceptance": appraisal.get("acceptance"),
                "understanding_unchanged": True, "time": time.time()}
            self._record_learning_gain(0.20 + 0.50 * ratio, cost=0.35,
                                       controllability=0.6, uncertainty=0.45)
            hist = list(self.unified.self_state.get("history") or [])
            hist.append({"action": "deepen_concept", "concept": name,
                         "inference_id": inference_id,
                         "grounding": round(ratio, 4),
                         "contradicted": len(contradicted),
                         "relations": len(relations),
                         "appraisal": appraisal.get("decision")})
            self.unified.self_state["history"] = hist[-50:]
        return {"source": "qwen", "status": "deepened", "concept": name,
                "inference_id": inference_id, "meaning": meaning[:400],
                "grounding_coverage": round(ratio, 4),
                "supported": len([c for c in claims if c["support_level"] == "supported"]),
                "partially_supported": len([c for c in claims
                                            if c["support_level"] == "partially_supported"]),
                "unsupported": len(unsupported),
                "contradicted": len(contradicted),
                "understanding_changed": False,
                "relations": len(relations),
                "open_questions": (parsed.get("open_questions") or [])[:5],
                "appraisal": appraisal.get("decision"),
                "acceptance": appraisal.get("acceptance"),
                "passages": [{"memory_id": p["memory_id"], "section": p["section"]}
                             for p in passages]}

    def transfer_concept(self, name: str,
                         target_memory_id: str | None = None, *,
                         decision_id: str = "", goal_id: str = "") -> dict[str, Any]:
        """Use an existing concept to interpret a *different* source passage.

        The model proposes mappings; a deterministic character-gram check
        decides only surface overlap.  That is a real use in a new context, but
        it is `applied_pending_outcome`, NOT verified application credit.
        """
        engine = getattr(self.language, "engine", None)
        if engine is None or getattr(self.language, "name", "") != "local-cognitive-engine":
            return {"source": "qwen", "status": "no_qwen", "concept": name}
        concept = self.memory.concept(name)
        if concept is None:
            return {"status": "unknown_concept", "concept": name}
        prior_claims = [a for a in (concept.get("attribute_details") or [])
                        if a.get("source_span")]
        if not prior_claims:
            return {"status": "no_grounded_claims", "concept": name}
        own_evidence = set(self.memory.concept_evidence_ids(name))
        for item in self.memory.claim_assessments(limit=200):
            if item.get("concept") == name and item.get("target_memory_id"):
                own_evidence.add(item["target_memory_id"])
        passages = self.memory.document_passages_for(name, limit=8)
        target = None
        if target_memory_id:
            target = next((p for p in passages if p["memory_id"] == target_memory_id), None)
        if target is None:
            target = next((p for p in passages if p["memory_id"] not in own_evidence), None)
        if target is None:
            # Fallback: pick the passage that contains the sentence closest to a
            # stored claim. Token-overlap selection could pick a passage that
            # shares vocabulary but never restates the claim, which then always
            # ended as transfer_no_support.
            best_recall, best_passage = 0.0, None
            for passage in self.memory.document_passages():
                if passage["memory_id"] in own_evidence:
                    continue
                for sentence in re.split(r"[。；;\n]", passage["passage"]):
                    if len(sentence.strip()) < 8:
                        continue
                    sentence_grams = _content_ngrams(_simplify(sentence), 2)
                    for claim in prior_claims[:6]:
                        claim_grams = _content_ngrams(
                            _simplify(str(claim.get("attribute") or "")), 2)
                        recall = (len(claim_grams & sentence_grams)
                                  / max(1, len(claim_grams)))
                        if recall > best_recall:
                            best_recall, best_passage = recall, passage
            if best_recall >= 0.30:
                target = best_passage
        if target is None:
            return {"status": "no_new_context", "concept": name}
        prior_block = "\n".join(
            f"[C{i + 1}] {a['attribute']}" for i, a in enumerate(prior_claims[:6]))
        system = (
            "你是 Christus 的迁移推理资源，不是主体。给定已有认识（来自旧资料）和一段新原文，"
            "判断旧认识在新语境中是否仍然成立。只输出 JSON；每条 mapping 必须给出新原文中的逐字片段。"
            "不得因为概念名称相同就断言成立，也不要补充原文没有的信息。")
        payload = {
            "concept": name,
            "prior_claims": prior_block,
            "new_passage": ("[NEW | section=%s | memory=%s]\n%s"
                            % (target["section"], target["memory_id"],
                               target["passage"][:1600])),
            "task": ("对每条 prior_claim，判断新原文是 supports（支持/复述）、"
                     "extends（补充条件或例子）、conflicts（相矛盾）还是 unrelated；"
                     "并指出新原文缺少的上下文。"),
            "output_schema": {
                "mappings": [{"prior_claim": "C1", "target_quote": "新原文逐字片段",
                              "relation": "supports|extends|conflicts|unrelated",
                              "explanation": "为什么", "missing_context": "缺少的上下文"}],
                "new_questions": ["由这次迁移产生的未知"],
                "scope_limits": ["旧认识不能推广到的范围"],
            },
        }
        try:
            meta = engine.complete_meta(
                [{"role": "system", "content": system},
                 {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
                json_mode=True, max_tokens=800, timeout=300, temperature=0.25)
        except Exception as exc:
            self._record_engine_failure("transfer_concept_call", exc, topic=name)
            return {"source": "qwen", "status": "qwen_error", "concept": name,
                    "error": f"{type(exc).__name__}: {exc}"}
        raw = str(meta.get("content") or "")
        try:
            parsed = _parse_model_json(raw)
        except Exception as exc:
            self._record_engine_failure(
                "transfer_concept_parse",
                f"{exc}; finish_reason={meta.get('finish_reason')}"
                f"; chars={len(raw)}; head={raw[:180]!r}", topic=name)
            return {"source": "qwen", "status": "qwen_error", "concept": name,
                    "error": f"{type(exc).__name__}: {exc}"}

        def _norm(text: str) -> str:
            return re.sub(r"\s+", "", _simplify(str(text or "")))

        target_norm = _norm(target["passage"])
        prior_lookup = [a["attribute"] for a in prior_claims[:6]]
        sentences = [s.strip() for s in re.split(r"[。；;\n]", target["passage"])
                     if len(s.strip()) >= 8]
        applied, conflicts, unrelated = [], [], []

        def _resolve(proposed: str) -> tuple[str | None, float]:
            match = re.fullmatch(r"\s*C(\d+)\s*", proposed)
            if match:
                index = int(match.group(1)) - 1
                if 0 <= index < len(prior_lookup):
                    return prior_lookup[index], 1.0
            best, best_score = None, 0.0
            grams = _content_ngrams(_simplify(proposed), 2)
            for claim in prior_lookup:
                score = (len(grams & _content_ngrams(_simplify(claim), 2))
                         / max(1, len(grams)))
                if score > best_score:
                    best, best_score = claim, score
            return best, best_score

        def _consider(claim: str, quote: str, proposed_relation: str,
                      note: str = "") -> None:
            quote_ok = len(_norm(quote)) >= 6 and _norm(quote) in target_norm
            if not quote_ok:
                return
            verdict = assess_support(claim, quote)
            level = verdict["level"]
            if level == "contradicted":
                conflicts.append({"claim": claim, "quote": quote,
                                  "reason": verdict["reason"]})
            elif level in ("supported", "partially_supported"):
                applied.append({"claim": claim, "quote": quote, "level": level,
                                "score": verdict["score"], "relation": proposed_relation,
                                "note": note})
                self.memory.record_claim_assessment(
                    inference_id="", concept=name, claim=claim, quote=quote,
                    quote_verified=True, support_level=level,
                    support_score=float(verdict["score"]),
                    reason=f"transfer[{proposed_relation}]: {verdict['reason']}",
                    target_memory_id=target["memory_id"],
                    support_basis="lexical_overlap+source_quote_verified")
            else:
                unrelated.append({"claim": claim[:120], "reason": verdict["reason"]})

        for mapping in (parsed.get("mappings") or [])[:10]:
            quote = str(mapping.get("target_quote") or "")
            best, score = _resolve(str(mapping.get("prior_claim") or ""))
            if best is None or score < 0.5:
                unrelated.append({"proposed": str(mapping.get("prior_claim"))[:120],
                                  "reason": "no matching stored claim"})
                continue
            _consider(best, quote, str(mapping.get("relation") or "unrelated"))
        # Deterministic pass: a new sentence that restates a prior claim is a
        # genuine transfer even if the model did not propose it.
        already = {(a["claim"], a["quote"]) for a in applied}
        for claim in prior_lookup:
            claim_grams = _content_ngrams(_simplify(claim), 2)
            best_sentence, best_recall = None, 0.0
            for sentence in sentences:
                recall = (len(claim_grams & _content_ngrams(_simplify(sentence), 2))
                          / max(1, len(claim_grams)))
                if recall > best_recall:
                    best_sentence, best_recall = sentence, recall
            if best_sentence and best_recall >= 0.30 and (claim, best_sentence) not in already:
                _consider(claim, best_sentence, "deterministic_restatement",
                          note=f"recall={best_recall:.2f}")

        content = (f"把“{name}”迁移到新语境（{target['section']}）："
                   f"成立 {len(applied)} 条，冲突 {len(conflicts)} 条，"
                   f"不相关 {len(unrelated)} 条。")
        if applied:
            content += "\n成立：\n" + "\n".join(
                f"- {a['claim']}（新原文：{a['quote']}）" for a in applied[:5])
        if conflicts:
            content += "\n冲突：\n" + "\n".join(
                f"- {c['claim']}（{c['reason']}）" for c in conflicts[:3])
        inference_id = self.memory.record_inference(
            originating_task=f"transfer:{name}",
            source_concepts=[name], source_attributes=[a["attribute"] for a in prior_claims[:4]],
            target_question=f"旧认识“{name}”在新语境中是否成立？",
            content=content,
            reasoning_basis="Qwen proposed mappings; deterministic surface check decided support",
            applicability="; ".join(str(x)[:100] for x in (parsed.get("scope_limits") or [])[:3]),
            alternatives="; ".join(str(x)[:100] for x in (parsed.get("new_questions") or [])[:3]),
            provenance="model_inferred", uncertainty=0.45,
            evidence=target["memory_id"], status="model_inferred",
            support_basis="lexical_overlap+source_quote_verified")
        appraisal = self.memory.subject_appraise_inference(
            inference_id,
            need=self.unified.need_state.deficits() if self.unified else None,
            affect=self.unified.affect_state.to_dict() if self.unified else None)
        if str(appraisal.get("acceptance")) != "theory_only":
            self.memory.mark_inference_theory_only(
                inference_id,
                "transfer uses character n-gram overlap in a new passage; not entailment")
            appraisal["acceptance"] = "theory_only"
            appraisal["decision"] = "model_inferred"
        if applied:
            strong = [a for a in applied if a["level"] == "supported"]
            # Text similarity is not verification. Mapping is recorded, but it
            # must NOT raise understanding or mastery until there is a direct
            # observation or an independent check.
            application = {}
            transfer_status = ("transfer_mapped" if strong else "transferred_partial")
        else:
            application = {}
            transfer_status = ("transfer_conflict" if conflicts
                               else "transfer_no_support")
        source_evidence = ""
        try:
            evidence_ids = self.memory.concept_evidence_ids(name)
            if evidence_ids:
                source_evidence = evidence_ids[0]
        except Exception:
            source_evidence = ""
        application_result = ("supported_surface" if applied and not conflicts
                              else "contradicted_surface" if conflicts
                              else "inconclusive")
        application_status = ("application_failed" if conflicts
                              else "applied_pending_outcome")
        application_id = self.memory.create_application(
            status=application_status,
            decision_id=decision_id, goal_id=goal_id,
            source_concept=name, source_inference=inference_id,
            source_evidence=source_evidence or f"inference:{inference_id}",
            source_evidence_quality="lexical_overlap+source_quote_verified",
            target_context=str(target["passage"])[:1200],
            target_memory_id=str(target["memory_id"]),
            application_reason="apply an already formed concept to a new source passage",
            preconditions="; ".join(str(x)[:120] for x in
                                    (parsed.get("scope_limits") or [])[:3]),
            expected_outcome=("at least one prior claim will have a quote-supported "
                              "restatement in the new passage"),
            expected_observation=("deterministic character-gram match >= 0.30 between "
                                  "a prior claim and a sentence in the new passage"),
            actual_action="compare_prior_claims_to_new_passage",
            actual_observation=(f"surface_matches={len(applied)}; "
                                f"surface_conflicts={len(conflicts)}; "
                                f"unrelated={len(unrelated)}"),
            result=application_result,
            result_detail_json=json.dumps(
                {"surface_matches": len(applied),
                 "surface_conflicts": len(conflicts),
                 "unrelated": len(unrelated),
                 "target_section": target["section"]},
                ensure_ascii=False),
            uncertainty=0.55,
            verification_basis="lexical_overlap+source_quote_verified",
            notes="surface use in a new passage; not an independent outcome")
        application_evaluation = self.appraise_application_result(
            self.memory.application(application_id) or {},
            success=bool(applied and not conflicts),
            information_gain=(0.03 if not applied and not conflicts
                              else 0.18 if conflicts else 0.10),
            uncertainty=0.55, cost=0.06,
            note=f"transfer application: {application_result}")
        if conflicts:
            # A contradicted application narrows the concept's scope; it does
            # not delete the concept and it does not award application credit.
            for item in conflicts[:3]:
                self.memory.add_concept_boundary(
                    name,
                    f"new context contradicted: {str(item.get('claim') or '')[:220]}",
                    source="transfer_application",
                    evidence=str(target["memory_id"]))
                self.memory.add_knowledge_gap(
                    name,
                    "应用结果与预期不符，需要补充条件："
                    + str(item.get("claim") or "")[:300],
                    source="application_outcome")
        self.memory.record_knowledge_use(
            name, [{"concept_id": concept.get("concept_id")}],
            stage=("transfer_mapped" if transfer_status == "transfer_mapped"
                   else "transfer_partial" if transfer_status == "transferred_partial"
                   else "transfer_unverified"),
            inference=content, prompt_text=json.dumps(payload, ensure_ascii=False)[:12000],
            prompt_tokens=int((meta.get("usage") or {}).get("prompt_tokens") or 0),
            generation_tokens=int((meta.get("usage") or {}).get("completion_tokens") or 0),
            context_size=int(meta.get("context") or 0),
            generation_budget=int(meta.get("generation_budget") or 0),
            finish_reason=str(meta.get("finish_reason") or ""), parsed=parsed,
            subject_evaluation=str(appraisal.get("decision") or ""))
        for item in conflicts:
            self.memory.add_knowledge_gap(
                name, f"新语境与旧认识冲突：{item['claim']}（{item['reason']}）"[:400],
                source="transfer_conflict")
        for question in (parsed.get("new_questions") or [])[:4]:
            text = str(question).strip()
            if len(text) >= 6:
                self.memory.add_knowledge_gap(name, text[:400], source="transfer_qwen")
        if self.unified is not None:
            self.unified.self_state["exposure_since_understanding"] = 0
            self.unified.self_state["last_transfer"] = {
                "concept": name, "inference_id": inference_id,
                "applied": len(applied), "conflicts": len(conflicts),
                "unrelated": len(unrelated),
                "target_section": target["section"],
                "target_memory": target["memory_id"],
                "application_id": application_id,
                "application_status": application_status,
                "application_result": application_result,
                "application_evaluation": application_evaluation,
                "understanding": application.get("understanding"),
                "applied_count": application.get("applied_count"),
                "time": time.time()}
            if conflicts:
                self.unified.self_state["last_conflict"] = {
                    "concept": name, "count": len(conflicts), "time": time.time()}
            hist = list(self.unified.self_state.get("history") or [])
            hist.append({"action": "transfer_concept", "concept": name,
                         "applied": len(applied), "conflicts": len(conflicts),
                         "inference_id": inference_id})
            self.unified.self_state["history"] = hist[-50:]
        return {"source": "qwen", "status": transfer_status, "concept": name,
                "inference_id": inference_id, "applied": len(applied),
                "conflicts": len(conflicts), "unrelated": len(unrelated),
                "understanding": application.get("understanding"),
                "applied_count": application.get("applied_count"),
                "target_section": target["section"],
                "appraisal": appraisal.get("decision"),
                "acceptance": appraisal.get("acceptance"),
                "application_id": application_id,
                "application_status": application_status,
                "application_result": application_result,
                "new_questions": (parsed.get("new_questions") or [])[:3]}

    def acquire_source(self, query: str, *, skip_hosts: set[str] | None = None) -> dict[str, Any]:
        """Find one public source for `query`, save it locally, ingest it.

        This is the Subject's own route from an open question to new external
        material.  A network failure is reported, never papered over.
        """
        from .knowledge_fetch import fetch_public_source
        from .knowledge_sources import ingest_directory
        directory = os.environ.get("CHRISTUS_KNOWLEDGE_DIR")
        result = fetch_public_source(query, directory, skip_hosts=skip_hosts)
        if not result.get("ok"):
            if self.unified is not None:
                self.unified.self_state["last_acquisition"] = {
                    "query": query, "status": result.get("status"),
                    "errors": result.get("errors"), "attempts": result.get("attempts"),
                    "time": time.time()}
            return {"source": "network", "status": str(result.get("status")),
                    "query": query, "errors": result.get("errors"),
                    "attempts": result.get("attempts"),
                    "directory": result.get("directory")}
        ingest = ingest_directory(self.memory, result["directory"])
        name = os.path.basename(result["path"])
        if self.unified is not None:
            self.unified.need_state.update(info_gain=0.05)
            self.unified.self_state["last_acquisition"] = {
                "query": query, "status": "source_acquired", "document": name,
                "url": result.get("url"), "license": result.get("license"),
                "sha256": result.get("sha256"), "time": time.time()}
            hist = list(self.unified.self_state.get("history") or [])
            hist.append({"action": "acquire_source", "query": query,
                         "document": name, "url": result.get("url")})
            self.unified.self_state["history"] = hist[-50:]
        return {"source": "network", "status": "source_acquired",
                "document": name, "url": result.get("url"),
                "license": result.get("license"), "sha256": result.get("sha256"),
                "provider": result.get("provider"),
                "authors": result.get("authors"),
                "institutions": result.get("institutions"),
                "attempts": result.get("attempts"),
                "chunks": ingest.get("chunks"), "directory": result["directory"]}

    @staticmethod
    def _visual_attr_rows(parsed: dict[str, Any]) -> list[dict[str, str]]:
        rows = []
        for obj in (parsed.get("objects") or [])[:30]:
            if not isinstance(obj, dict):
                continue
            label = str(obj.get("label") or "").strip()
            for attr in (obj.get("visible_attributes") or [])[:12]:
                text = str(attr).strip()
                if text:
                    structured = structure_visual_attribute(text)
                    rows.append({"label": label, "attribute": text[:200],
                                 "type": structured["type"],
                                 "value": structured["value"][:120],
                                 "normalized": structured["normalized"][:200],
                                 "confidence": 0.5})
        return rows

    def _compare_visual_prediction(self, expected_attributes: list[str],
                                   observed: list[dict[str, str]],
                                   expected_relations: list[str] | None = None,
                                   observed_relations: list[str] | None = None
                                   ) -> dict[str, Any]:
        """Deterministic comparison of a frozen expectation and one VL output.

        This is a surface comparison of attribute descriptions; it never
        upgrades a VL answer to independent verification.
        """
        expected = [str(x).strip() for x in (expected_attributes or [])
                    if str(x).strip()][:8]
        if not expected:
            return {"status": "observation_inconclusive",
                    "basis": "no_frozen_expectation",
                    "expected": 0, "matched": 0, "contradictions": [],
                    "score": 0.0}
        expected_structured = [structure_visual_attribute(item) for item in expected]
        observed_structured = []
        for row in observed:
            if row.get("type") and row.get("value"):
                observed_structured.append(dict(row))
            else:
                item = structure_visual_attribute(str(row.get("attribute") or ""))
                observed_structured.append({**row, **item})
        matched, contradictions, fallback = 0, [], 0
        for exp in expected_structured:
            same_type = [row for row in observed_structured
                         if row.get("type") == exp["type"]]
            if exp["type"] == "other":
                # Unknown free text: make the lexical fallback explicit rather
                # than calling it semantic support.
                fallback += 1
                claim_grams = _content_ngrams(exp["normalized"], 2)
                best = 0.0
                best_row = observed_structured[0] if observed_structured else {}
                for row in observed_structured:
                    grams = _content_ngrams(str(row.get("normalized") or ""), 2)
                    score = (len(claim_grams & grams) / max(1, len(claim_grams)))
                    if score > best:
                        best, best_row = score, row
                if best >= 0.5:
                    matched += 1
                continue
            hit = None
            for row in same_type:
                left = str(exp["normalized"])
                right = str(row.get("normalized") or "")
                if left and (left == right or left in right or right in left):
                    hit = row
                    break
            if hit is not None:
                matched += 1
                continue
            # Same observable type but an explicitly opposite value is a
            # contradiction; unrelated values remain inconclusive.
            for row in same_type:
                pair = next(((a, b) for a, b in _ANTONYM_PAIRS
                             if (a in exp["raw"] and b in str(row.get("raw") or ""))
                             or (b in exp["raw"] and a in str(row.get("raw") or ""))),
                            None)
                if pair:
                    contradictions.append({
                        "expected": exp["raw"], "observed": row.get("raw"),
                        "type": exp["type"],
                        "reason": f"opposite {exp['type']} wording {pair}"})
                    break
        score = matched / max(1, len(expected))
        if contradictions and matched == 0:
            status = "prediction_contradicted"
        elif score >= 0.75:
            status = "prediction_supported"
        elif score >= 0.30:
            status = "prediction_partially_supported"
        else:
            status = "observation_inconclusive"
        return {"status": status,
                "basis": ("structured_attribute_match" if fallback < len(expected)
                          else "lexical_fallback"),
                "expected": len(expected), "matched": matched,
                "contradictions": contradictions[:5],
                "score": round(score, 4),
                "observed_count": len(observed_structured),
                "fallback_lexical": fallback}

    def appraise_visual_prediction(self, prediction: dict[str, Any],
                                   comparison: dict[str, Any]) -> dict[str, Any]:
        if self.unified is None:
            return {}
        status = str(comparison.get("status") or "observation_inconclusive")
        success = status in ("prediction_supported", "prediction_partially_supported")
        if status == "prediction_supported":
            info_gain, uncertainty = 0.20, 0.35
        elif status == "prediction_partially_supported":
            info_gain, uncertainty = 0.12, 0.55
        elif status == "prediction_contradicted":
            info_gain, uncertainty = 0.22, 0.65
        else:
            info_gain, uncertainty = 0.04, 0.75
        prior = float(self.unified.self_state.get("outcome_prior") or 0.55)
        event_id = "visual_prediction:" + uuid.uuid4().hex[:8]
        expectation = Expectation(event_id=event_id, expected_outcome=prior,
                                  expected_success=prior, goal_importance=0.65,
                                  confidence=0.6)
        outcome = Outcome(event_id=event_id, actual_outcome=1.0 if success else 0.0,
                          success=success, actual_cost=0.25,
                          information_gain=info_gain, social_feedback=0.0,
                          controllability=0.4, uncertainty=uncertainty)
        appraisal = appraise(expectation, outcome,
                             self.unified.need_state.deficits())
        self.unified.need_state.update(
            info_gain=info_gain, goal_progress=0.2 if success else 0.1,
            resource_cost=0.25)
        self.unified.affect_state.update(appraisal)
        evaluation = {
            "prediction_id": prediction.get("prediction_id"),
            "target_concept": prediction.get("target_concept"),
            "status": status,
            "success": success,
            "comparison": comparison,
            "appraisal": appraisal.to_dict(),
            "needs": self.unified.need_state.deficits(),
            "affect": self.unified.affect_state.to_dict(),
            "verification_basis": "vision_model_description",
            "independent_verification": False,
            "time": time.time(),
        }
        self.unified.appraisal_history.append({
            "event_id": event_id, "observation": "visual prediction result",
            "goal": prediction.get("goal_id") or prediction.get("target_concept"),
            "appraisal": appraisal.to_dict(),
            "outcome": {"success": success, "information_gain": info_gain,
                        "status": status},
        })
        self.unified.appraisal_history = self.unified.appraisal_history[-30:]
        self.unified.self_state["last_visual_prediction_evaluation"] = evaluation
        return evaluation

    def _visual_target_labels(self, target_concept: str) -> set[str]:
        labels = {str(target_concept or "").strip()}
        concept = self.memory.concept(str(target_concept or ""))
        if concept is not None:
            labels.add(str(concept.get("name") or ""))
            try:
                for link in self.memory.visual_aliases().get(
                        str(concept.get("concept_id")), []):
                    if link.get("label"):
                        labels.add(str(link["label"]))
            except Exception:
                pass
        return {label for label in labels if label}

    @staticmethod
    def recall_visual_attribute(history, labels):
        """Estimate a recurring description conditional on seeing a target label."""
        support = {}
        frames = set()
        for item in history:
            frame = item.get("observation_id")
            if not frame or item.get("label") not in labels or item.get("status") != "candidate":
                continue
            frames.add(frame)
            for attribute in item.get("visible_attributes") or []:
                if isinstance(attribute, str) and attribute.strip():
                    support.setdefault(attribute.strip(), set()).add(frame)
        if not support:
            return None
        attribute = max(support, key=lambda term: (len(support[term]), term))
        return {"attribute": attribute, "support": sorted(support[attribute]),
                "frames": len(frames), "basis": "historical_model_descriptions"}

    def visual_observe(self, analyze: bool = True, *, decision_id: str = "",
                       goal_id: str = "", target_concept: str = "",
                       expected_attributes: list[str] | None = None,
                       expected_relations: list[str] | None = None,
                       expected_change: str = "",
                       prediction_rationale: str = "",
                       contrary_observation: str = ""
                       ) -> dict[str, Any]:
        """Capture a real frame; optionally send it to the local VL model.

        The VL model is expensive and swaps out the text engine, so it is only
        called when the caller (the Subject's goal) asked for `analyze=True`.
        A prediction, when supplied, is frozen before the image is sent and the
        VL model never receives it: the comparison happens after the model
        returned its neutral description.
        """
        sensor = getattr(self, "vision", None)
        prediction_id = ""
        recalled = None
        if analyze and target_concept and not any((
                expected_attributes, expected_relations, expected_change, prediction_rationale,
                contrary_observation)):
            target_labels = self._visual_target_labels(target_concept)
            recalled = self.recall_visual_attribute(self.memory.visual_objects(), target_labels)
            if recalled:
                expected_attributes = [recalled["attribute"]]
                prediction_rationale = json.dumps({
                    **recalled, "support": recalled["support"][:8],
                    "support_count": len(recalled["support"])}, ensure_ascii=False)
        if (expected_attributes or expected_relations or target_concept
                or prediction_rationale):
            prediction_id = self.memory.create_visual_prediction(
                target_concept=target_concept or "",
                status="prediction_frozen",
                decision_id=decision_id, goal_id=goal_id,
                observation_target=target_concept or "scene",
                sensor_source="camera:0",
                expected_attributes_json=json.dumps(
                    expected_attributes or [], ensure_ascii=False),
                expected_relations_json=json.dumps(
                    expected_relations or [], ensure_ascii=False),
                expected_change=str(expected_change or "")[:500],
                prediction_rationale=str(prediction_rationale or "")[:1000],
                contrary_observation=str(contrary_observation or "")[:1000],
                uncertainty=0.55)
        if sensor is None:
            if prediction_id:
                self.memory.update_visual_prediction(prediction_id, status="observation_unavailable",
                                                     comparison="no camera sensor")
            return {"source": "vision", "status": "observation_unavailable",
                    "prediction_id": prediction_id or None,
                    "reason": "no camera sensor"}
        try:
            data = sensor.capture()
        except PermissionError as exc:
            if prediction_id:
                self.memory.update_visual_prediction(
                    prediction_id, status="observation_unavailable",
                    comparison="camera authorization missing or expired")
            return {"source": "vision", "status": "observation_unavailable",
                    "prediction_id": prediction_id or None,
                    "error": f"PermissionError: {exc}",
                    "reason": "camera authorization missing or expired"}
        except Exception as exc:
            if prediction_id:
                self.memory.update_visual_prediction(
                    prediction_id, status="observation_failed",
                    comparison=f"capture failed: {exc}")
            return {"source": "vision", "status": "observation_failed",
                    "prediction_id": prediction_id or None,
                    "error": f"{type(exc).__name__}: {exc}"}
        try:
            image_hash = hashlib.sha256(Path(data["path"]).read_bytes()).hexdigest()
        except Exception:
            image_hash = ""
        if self.unified is not None:
            perm = dict(self.unified.self_state.get(
                "multisensory_permission") or {})
            if perm.get("camera_permission"):
                perm.update({"camera_active": True,
                             "last_sensor_activity": time.time(),
                             "active_session_id": (perm.get("active_session_id")
                                                   or "visual_" + uuid.uuid4().hex[:8])})
                perm["multimodal_active"] = bool(
                    perm.get("microphone_active") and perm.get("camera_active"))
                self.unified.self_state["multisensory_permission"] = perm
        if prediction_id:
            self.memory.update_visual_prediction(
                prediction_id, status="observation_in_progress",
                observation_id=str(data["observation_id"]),
                image_hash=image_hash)
        raw_text = (f"[visual observation {data['observation_id']}] "
                    f"path={data['path']}; {data['width']}x{data['height']}; "
                    f"brightness={data['brightness']}; sharpness={data['sharpness']}; "
                    f"motion={data['motion_from_previous']}; raw pixels only")
        raw_memory_id = self.memory.add(
            raw_text, kind="episodic", source="observation",
            status="directly_observed", confidence=0.9, importance=0.6,
            subject_key="视觉观察")
        if self.unified is not None:
            self.unified.self_state["last_observation"] = data
        if not analyze:
            return {"source": "vision", "status": "directly_observed",
                    "observation": data, "memory_id": raw_memory_id,
                    "prediction_id": prediction_id or None,
                    "image_hash": image_hash}
        analyzer = getattr(self, "vision_analyzer", None)
        if analyzer is None:
            if prediction_id:
                self.memory.update_visual_prediction(
                    prediction_id, status="observation_unavailable",
                    observation_id=str(data["observation_id"]),
                    image_hash=image_hash,
                    comparison="no local vision model")
            return {"source": "vision", "status": "no_vision_model",
                    "observation": data, "memory_id": raw_memory_id,
                    "prediction_id": prediction_id or None}
        try:
            result = analyzer(data["path"])
        except Exception as exc:
            if prediction_id:
                self.memory.update_visual_prediction(
                    prediction_id, status="observation_failed",
                    observation_id=str(data["observation_id"]),
                    image_hash=image_hash,
                    comparison=f"vision model error: {exc}")
            return {"source": "vision", "status": "vision_model_error",
                    "observation": data, "memory_id": raw_memory_id,
                    "prediction_id": prediction_id or None,
                    "error": f"{type(exc).__name__}: {exc}"}
        parsed = result.get("parsed") or {}
        response_text = str(result.get("response") or "")
        if not parsed:
            # Keep the raw response as a model hypothesis, not as observation.
            self.memory.add(f"[vision model raw] image={data['path']}; {response_text[:3000]}",
                            kind="semantic", source="model", status="hypothesis",
                            confidence=0.3, importance=0.4, subject_key="视觉观察")
            if prediction_id:
                self.memory.update_visual_prediction(
                    prediction_id, status="observation_inconclusive",
                    observation_id=str(data["observation_id"]),
                    image_hash=image_hash,
                    model_version=str(result.get("model") or ""),
                    comparison="unparsed vision response")
            return {"source": "vision", "status": "unparsed_vision_response",
                    "observation": data, "raw": response_text[:500],
                    "prediction_id": prediction_id or None}
        observed_rows = self._visual_attr_rows(parsed)
        observed_relations = [
            f"{r.get('subject')} {r.get('relation')} {r.get('object')}"
            for r in (parsed.get("spatial_relations") or [])[:20]
            if isinstance(r, dict)]
        comparison = self._compare_visual_prediction(
            expected_attributes or [], [row for row in observed_rows if row["label"] in target_labels]
            if recalled else observed_rows,
            expected_relations, observed_relations)
        prediction = {}
        if prediction_id:
            prediction = self.memory.update_visual_prediction(
                prediction_id, status=str(comparison["status"]),
                observation_id=str(data["observation_id"]),
                image_hash=image_hash,
                model_version=str(result.get("model") or ""),
                observed_attributes_json=json.dumps(
                    observed_rows, ensure_ascii=False),
                observed_relations_json=json.dumps(
                    observed_relations, ensure_ascii=False),
                comparison=json.dumps(comparison, ensure_ascii=False),
                verification_basis="vision_model_description",
                evidence_reference=(f"{data['observation_id']};{data['path']};"
                                    f"sha256:{image_hash}"))
        memory_id = self.memory.add(
            f"[vision model] image={data['path']}; scene={parsed.get('scene')}; "
            + json.dumps(parsed, ensure_ascii=False)[:3000],
            kind="semantic", source="model", status="model_inferred",
            confidence=0.5, importance=0.65, subject_key="视觉观察",
            evidence_ids=[raw_memory_id])
        understanding = {
            "observation_id": data["observation_id"], "image": data["path"],
            "response_file": result.get("response_file"), "memory_id": memory_id,
            "parsed": parsed, "model": result.get("model"),
            "mmproj": result.get("mmproj"), "status": "model_inferred",
            "source": "subject", "time": time.time(), "capture_time": data.get("timestamp"),
            "process": getattr(self, "process_identity", {}),
            "prediction_id": prediction_id or None,
            "prediction_status": comparison.get("status"),
            "image_hash": image_hash,
        }
        stored = self.ground_visual_result(understanding)
        novelty = (len(stored["created"])
                   / max(1, len(stored["created"]) + len(stored["matched"])))
        inference_id = self.memory.record_inference(
            originating_task="visual_observe",
            source_concepts=[target_concept] if target_concept else [],
            source_attributes=[row["attribute"] for row in observed_rows[:6]],
            target_question=(f"实际观察是否支持对“{target_concept}”的预期？"
                             if target_concept else
                             "当前环境里有什么，发生了什么变化？"),
            content=(f"场景：{stored['scene']}；新对象 {len(stored['created'])}，"
                     f"已知对象 {len(stored['matched'])}，属性变化 {len(stored['changes'])}；"
                     f"预期比较：{comparison.get('status')}"),
            reasoning_basis="local Qwen3-VL over one real camera frame; prediction compared after output",
            applicability="single frame; no depth, no identity, no continuous video",
            alternatives="lighting and occlusion may hide objects; labels are model output",
            provenance="model_inferred", uncertainty=0.5,
            evidence=(f"{data['observation_id']};{raw_memory_id};sha256:{image_hash}"),
            status="model_inferred", source_visual_objects=list(
                set(stored["created"]) | set(stored["matched"])),
            support_basis="visual_model_description")
        self.memory.mark_inference_theory_only(
            inference_id,
            "single-frame VL description; not independent verification")
        appraisal = self.memory.subject_appraise_inference(
            inference_id,
            need=self.unified.need_state.deficits() if self.unified else None,
            affect=self.unified.affect_state.to_dict() if self.unified else None)
        prediction_evaluation = {}
        if prediction_id:
            prediction_evaluation = self.appraise_visual_prediction(
                prediction or {"prediction_id": prediction_id,
                               "target_concept": target_concept,
                               "goal_id": goal_id}, comparison)
            self.memory.update_visual_prediction(
                prediction_id,
                subject_evaluation_json=json.dumps(
                    prediction_evaluation, ensure_ascii=False))
            # The VL description can add observed attributes, but only as
            # model-observed evidence; it never awards mastery.
            if target_concept:
                self._apply_visual_observation_to_concept(
                    target_concept, observed_rows, comparison,
                    data["observation_id"], image_hash,
                    parsed.get("spatial_relations") or [])
        if self.unified is not None:
            self.unified.self_state["last_vision_understanding"] = understanding
            self.unified.self_state["last_visual_entities"] = {
                "created": stored["created"], "matched": stored["matched"],
                "changes": stored["changes"], "time": time.time()}
            if not prediction_id:
                self._record_learning_gain(0.10 + 0.20 * novelty, cost=0.30,
                                           controllability=0.5, uncertainty=0.5,
                                           goal_progress=0.2)
            hist = list(self.unified.self_state.get("history") or [])
            hist.append({"action": "visual_observe", "observation": data["observation_id"],
                         "entities": len(stored["created"]) + len(stored["matched"]),
                         "changes": len(stored["changes"]),
                         "prediction_id": prediction_id or None,
                         "prediction_status": comparison.get("status"),
                         "appraisal": appraisal.get("decision")})
            self.unified.self_state["history"] = hist[-50:]
            self.unified.self_state["visual_capability"] = {
                "camera_authorized": bool(
                    getattr(sensor, "standing_consent", False)
                    or (getattr(sensor, "enabled", False)
                        and time.time() <= getattr(sensor, "authorized_until", 0.0))),
                "standing_consent": bool(getattr(sensor, "standing_consent", False)),
                "last_observation_id": data["observation_id"],
                "last_prediction_id": prediction_id or None,
                "last_comparison": comparison.get("status"),
                "time": time.time()}
            self.record_sensor_event(
                "vision", "semantic_visual_observation", {
                    **data, "scene": parsed.get("scene"), "labels": stored["labels"],
                    "uncertainty": comparison.get("uncertainty", 0.5)},
                observation_id=data["observation_id"])
            perm = dict(self.unified.self_state.get(
                "multisensory_permission") or {})
            if perm.get("camera_permission"):
                stream = getattr(self, "camera_stream", None)
                if not (stream is not None and stream.active):
                    perm["camera_active"] = False
                perm["multimodal_active"] = bool(
                    perm.get("microphone_active") and perm.get("camera_active"))
                self.unified.self_state["multisensory_permission"] = perm
        return {"source": "vision", "status": "semantic_observation",
                "observation": data, "memory_id": memory_id,
                "entities": stored, "inference_id": inference_id,
                "prediction_id": prediction_id or None,
                "prediction": prediction,
                "prediction_comparison": comparison,
                "prediction_evaluation": prediction_evaluation,
                "image_hash": image_hash,
                "appraisal": appraisal.get("decision"),
                "acceptance": appraisal.get("acceptance"),
                "novelty": round(novelty, 4)}

    def _apply_visual_observation_to_concept(self, target_concept: str,
                                             observed_rows: list[dict[str, str]],
                                             comparison: dict[str, Any],
                                             observation_id: str,
                                             image_hash: str,
                                             spatial_relations: list[dict[str, Any]]
                                             | None = None) -> None:
        labels = self._visual_target_labels(target_concept)
        if not labels:
            return
        concept = self.memory.concept(target_concept)
        if concept is None:
            return
        relevant = [row for row in observed_rows
                    if row.get("label") in labels
                    or any(label in str(row.get("label") or "") for label in labels)]
        if not relevant:
            return
        if str(concept.get("status")) in ("disputed", "corrected"):
            return
        for row in relevant[:6]:
            self.memory.add_concept_attribute(
                str(concept["name"]), row["attribute"],
                status="observed_by_vision_model",
                provenance="vision_model",
                evidence=f"{observation_id};sha256:{image_hash}",
                source_span=row["attribute"],
                uncertainty=0.55,
                attribute_name=str(row.get("type") or ""),
                description=str(row.get("value") or ""))
        for relation in (spatial_relations or [])[:8]:
            if not isinstance(relation, dict):
                continue
            subject = str(relation.get("subject") or "")
            predicate = str(relation.get("relation") or "")
            obj = str(relation.get("object") or "")
            if not predicate:
                continue
            if subject in labels:
                self.memory.add_concept_relation(
                    str(concept["name"]), predicate, obj,
                    status="observed_by_vision_model",
                    source="vision_model",
                    evidence=f"{observation_id};sha256:{image_hash}",
                    conditions="single frame; spatial description",
                    uncertainty=0.6)
        if comparison.get("status") == "prediction_contradicted":
            for item in (comparison.get("contradictions") or [])[:3]:
                self.memory.add_concept_boundary(
                    str(concept["name"]),
                    f"visual observation contradicted: {item.get('expected')}",
                    source="visual_observation",
                    evidence=f"{observation_id};sha256:{image_hash}")
            self.memory.add_knowledge_gap(
                str(concept["name"]),
                "视觉观察与原有预期冲突，需要补充条件："
                + str((comparison.get("contradictions") or [{}])[0].get("expected") or "")[:300],
                source="visual_contradiction")

    def visual_link(self, entity_id: str) -> dict[str, Any]:
        """Connect one visually observed entity to existing language knowledge."""
        entities = {e["entity_id"]: e for e in self.memory.visual_entities()}
        entity = entities.get(entity_id)
        if entity is None:
            return {"status": "unknown_entity", "entity_id": entity_id}
        label = entity["label"]
        concept = self.memory.concept(label)
        if concept is None:
            candidates = self.memory.concept_search(label, limit=1)
            concept = candidates[0] if candidates else None
        if concept is None:
            self.memory.add_knowledge_gap(
                label, f"视觉中反复出现“{label}”，但长期记忆里没有对应概念。",
                source="visual_unknown")
            return {"status": "no_language_concept", "entity_id": entity_id,
                    "label": label}
        link_id = self.memory.link_visual_entity(entity_id, concept["name"],
                                                 uncertainty=0.5)
        observed = entity["state"].get("attributes") or []
        past = [item for item in (self.unified.world_state.get("object_observations", {}) if self.unified else {}).values()
                if item.get("cluster") == entity_id and item.get("observation_id") != entity.get("latest_observation")]
        known = (concept.get("attributes") or [])[:8]
        explanation = ""
        engine = getattr(self.language, "engine", None)
        if engine is not None and getattr(self.language, "name", "") == "local-cognitive-engine":
            payload = {
                "observed_object": label, "observed_attributes": observed,
                "prior_descriptions_of_provisional_cluster": past[-3:],
                "language_concept": concept["name"],
                "stored_attributes": known,
                "scene": entity["state"].get("scene", ""),
                "instruction": ("只根据给定的视觉属性与已有概念属性，说明这次观察与已有认识的关系："
                                "哪些属性被证实、哪些是新的、哪些有冲突。不要补充没有给出的信息。"),
                "output_schema": {"confirmed": ["..."], "new": ["..."],
                                  "conflicts": ["..."], "limits": ["..."]},
            }
            try:
                parsed = engine.complete_json(
                    [{"role": "system",
                      "content": "你只输出 JSON，不要输出其他文字，也不要编造观察。"},
                     {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
                    max_tokens=500, timeout=240, temperature=0.2)
                explanation = json.dumps(parsed, ensure_ascii=False)
            except Exception as exc:
                explanation = f"qwen_error: {type(exc).__name__}: {exc}"
                parsed = {}
        else:
            parsed = {}
        inference_id = self.memory.record_inference(
            originating_task=f"visual_link:{label}",
            source_concepts=[concept["name"]], source_attributes=known,
            target_question=f"视觉观察到的“{label}”与已有概念“{concept['name']}”是什么关系？",
            content=(f"观察属性：{observed}；已有属性：{known[:5]}；"
                     f"关系解释：{explanation[:800] or '无可用语言模型，仅记录并列关系'}"),
            reasoning_basis="one real observation linked to stored concept",
            applicability="visual attributes are model-inferred from a single frame",
            alternatives="same label may refer to different instances",
            provenance="model_inferred", uncertainty=0.5,
            evidence=f"entity:{entity_id}", status="model_inferred",
            source_visual_objects=[entity_id])
        appraisal = self.memory.subject_appraise_inference(
            inference_id,
            need=self.unified.need_state.deficits() if self.unified else None,
            affect=self.unified.affect_state.to_dict() if self.unified else None)
        if self.unified is not None:
            self.unified.self_state["last_visual_link"] = {
                "entity_id": entity_id, "label": label,
                "concept": concept["name"], "link_id": link_id,
                "inference_id": inference_id,
                "appraisal": appraisal.get("decision"), "time": time.time()}
        return {"status": "linked", "entity_id": entity_id, "label": label,
                "concept": concept["name"], "link_id": link_id,
                "inference_id": inference_id,
                "appraisal": appraisal.get("decision"),
                "acceptance": appraisal.get("acceptance"),
                "explanation": explanation[:500]}

    def _record_research_failure(self, label: str, attempts: list[dict[str, Any]],
                                 retry_after: float) -> None:
        """A failed research attempt must change needs/affect and future strategy."""
        if self.unified is None:
            return
        prior = float(self.unified.self_state.get("outcome_prior") or 0.55)
        event_id = "research_fail:" + uuid.uuid4().hex[:8]
        expectation = Expectation(event_id=event_id, expected_outcome=prior,
                                  expected_success=prior, goal_importance=0.8,
                                  confidence=0.6)
        outcome = Outcome(event_id=event_id, actual_outcome=0.0, success=False,
                          actual_cost=0.25, information_gain=0.0,
                          social_feedback=0.0, controllability=0.3,
                          uncertainty=0.7)
        appraisal = appraise(expectation, outcome,
                             self.unified.need_state.deficits())
        self.unified.need_state.update(resource_cost=0.25, conflict=0.2)
        self.unified.affect_state.update(appraisal)
        self.unified.self_state["outcome_prior"] = round(0.80 * prior, 6)
        self.unified.self_state["last_research_failure"] = {
            "label": label, "attempted_at": time.time(),
            "sources": [str(a.get("source_key") or a.get("provider")) for a in attempts],
            "statuses": [str(a.get("status")) for a in attempts],
            "retry_after": time.time() + float(retry_after),
            "appraisal": appraisal.to_dict(),
        }
        hist = list(self.unified.self_state.get("history") or [])
        hist.append({"action": "research_failure", "label": label,
                     "sources": [a.get("source_key") for a in attempts],
                     "retry_after": round(float(retry_after), 1)})
        self.unified.self_state["history"] = hist[-50:]

    def research_visual(self, entity_id: str) -> dict[str, Any]:
        """Close a visual knowledge gap: look up, acquire, study, then link.

        The Subject decides to call this; the method only provides the mechanics.
        A new language concept is created from a real, licensed external source,
        and the visual entity is linked to it as a *candidate* relation.
        """
        entities = {e["entity_id"]: e for e in self.memory.visual_entities()}
        entity = entities.get(entity_id)
        if entity is None:
            return {"status": "unknown_entity", "entity_id": entity_id}
        label = entity["label"]
        existing_links = {link.get("object_instance_id")
                          for link in self.memory.visual_concept_links()}
        if entity.get("object_instance_id") in existing_links:
            return {"status": "already_linked", "entity_id": entity_id,
                    "label": label}
        concept = self.memory.concept(label)
        if concept is None:
            candidates = self.memory.concept_search(label, limit=1)
            concept = candidates[0] if candidates else None
        if concept is not None:
            link_id = self.memory.link_visual_entity(
                entity_id, concept["name"], link_type="observed_instance",
                uncertainty=0.5)
            return {"status": "linked_existing", "entity_id": entity_id,
                    "label": label, "concept": concept["name"],
                    "link_id": link_id}
        # No stored concept: acquire from the best available public provider.
        gap = self.memory.gap_for(label)
        self.memory.set_gap_status(label, "in_progress")
        now = time.time()
        blocked = {exp["source_key"] for exp in self.memory.source_experiences(50)
                   if exp["status"] != "ok" and float(exp["retry_after"] or 0.0) > now}
        acquisition = None
        attempted = []
        for variant in (label, label + "是什么", label + " 定义"):
            acquisition = self.acquire_source(variant, skip_hosts=blocked)
            for att in acquisition.get("attempts") or []:
                if att.get("status") == "skipped_backoff":
                    continue
                retry = float(att.get("retry_after") or 0.0)
                source_key = str(att.get("source_key") or att.get("provider") or "")
                if att.get("http_code") in (429, 503):
                    # Escalate persistent per-source failures instead of
                    # re-sending the same request every minute.
                    failures = self.memory.consecutive_failures(source_key)
                    retry = max(retry, min(3600.0, 60.0 * (2 ** min(5, failures))))
                self.memory.record_source_experience(
                    source_key=source_key,
                    provider=str(att.get("provider") or ""),
                    query=variant, status=str(att.get("status") or ""),
                    http_code=att.get("http_code"),
                    error=str(att.get("error") or ""),
                    retry_after=(now + retry) if retry else 0.0)
                attempted.append({**att, "query": variant})
                if att.get("status") == "error":
                    blocked.add(str(att.get("source_key") or att.get("provider")))
            if acquisition.get("status") == "source_acquired":
                break
        if acquisition is None or acquisition.get("status") != "source_acquired":
            retry_after = max([float(a.get("retry_after") or 0) for a in attempted] + [300.0])
            self.memory.set_gap_status(
                label, "source_unavailable",
                last_error="; ".join(str(a.get("error")) for a in attempted)[:400],
                retry_after=now + retry_after)
            self.memory.add_knowledge_gap(
                label, f"视觉对象“{label}”需要外部资料，但获取失败："
                       f"{acquisition.get('status') if acquisition else 'no_attempt'}",
                source="visual_research_blocked")
            self._record_research_failure(label, attempted, retry_after)
            statuses = [str(a.get("status")) for a in attempted]
            codes = [a.get("http_code") for a in attempted]
            if 429 in codes:
                next_method = "switch_provider_or_wait"
            elif "irrelevant" in statuses:
                next_method = "rephrase_query"
            elif "too_short" in statuses:
                next_method = "seek_fuller_source_or_narrow"
            else:
                next_method = "retry_after_backoff"
            if self.unified is not None:
                self.unified.self_state["last_strategy_change"] = {
                    "problem": label, "from": "same_source_retry",
                    "to": next_method, "reason": "recorded source failure profile",
                    "time": time.time(), "attempts": len(attempted)}
                failure_reason = (",".join(statuses) + " codes="
                                  + ",".join(str(c) for c in codes if c))
                for intent in self.unified.self_state.get(
                        "pending_learning_questions", []):
                    names = {str(intent.get("alias") or ""),
                             str(intent.get("topic") or ""),
                             str(intent.get("concept") or "")}
                    if label not in names:
                        continue
                    plan = dict(intent.get("research_plan") or {})
                    if not plan:
                        continue
                    adapted = self.adapt_research_plan(
                        plan, method="research_visual", status="failed",
                        reason=failure_reason)
                    intent["research_plan"] = plan
                    if adapted.get("changed"):
                        next_method = str(adapted.get("adapter") or next_method)
                        break
            return {"status": "no_source", "entity_id": entity_id, "label": label,
                    "attempts": attempted, "acquisition": acquisition,
                    "next_method": next_method}
        document = acquisition.get("document")
        self.memory.set_gap_status(label, "source_found",
                                   last_error=f"source {document}")
        sections = self.memory.document_sections(str(document))
        if sections and not any(
                label in str(s.get("text") or "") or label in str(s.get("section") or "")
                for s in sections):
            self.memory.add_knowledge_gap(
                label, f"获取的资料《{document}》没有提到“{label}”，不能作为该对象的来源。",
                source="visual_source_irrelevant")
            self.memory.set_gap_status(
                label, "source_irrelevant",
                last_error=f"source {document} does not mention {label}")
            return {"status": "source_irrelevant", "entity_id": entity_id,
                    "label": label, "document": document}
        preferred = [s for s in sections
                     if label in str(s.get("text") or "")
                     or label in str(s.get("section") or "")]
        studied = []
        for section in (preferred + [s for s in sections if s not in preferred])[:3]:
            result = self.study_document(str(document), goal_text=f"视觉对象“{label}”",
                                         only_memory_id=section["memory_id"])
            studied.append({"section": section.get("section"),
                            "status": result.get("status"),
                            "concept": result.get("concept")})
            concept = self.memory.concept(label)
            if concept is None:
                candidates = self.memory.concept_search(label, limit=1)
                concept = candidates[0] if candidates else None
            if concept is not None:
                break
        if concept is None:
            self.memory.add_knowledge_gap(
                label, f"已获取资料《{document}》，但仍未形成“{label}”的概念。",
                source="visual_research_incomplete")
            self.memory.set_gap_status(label, "partial",
                                       last_error="source studied; no concept formed")
            return {"status": "source_without_concept", "entity_id": entity_id,
                    "label": label, "document": document, "studied": studied}
        link_id = self.memory.link_visual_entity(
            entity_id, concept["name"], link_type="observed_instance_source_backed",
            uncertainty=0.55)
        self.memory.set_gap_status(label, "concept_formed",
                                   last_error=f"concept {concept['name']}")
        self.memory.set_gap_status(
            label, "candidate_linked",
            last_error=f"candidate link {link_id}; source-backed but not independently verified")
        observed = entity["state"].get("attributes") or []
        inference_id = self.memory.record_inference(
            originating_task=f"visual_research:{label}",
            source_concepts=[concept["name"]],
            source_attributes=(concept.get("attributes") or [])[:6],
            target_question=f"视觉对象“{label}”在已有语言知识中指什么？",
            content=(f"视觉属性：{observed}；已从《{document}》学习概念“{concept['name']}”。"
                     f"来源：{acquisition.get('url')}；许可：{acquisition.get('license')}；"
                     f"sha256：{str(acquisition.get('sha256'))[:16]}。"
                     "视觉观察与资料描述仍是两类证据，关联为候选。"),
            reasoning_basis="external source studied; visual entity linked as candidate",
            applicability="single frame, external description; identity not verified",
            alternatives="same label may denote a different object type",
            provenance="model_inferred", uncertainty=0.55,
            evidence=f"entity:{entity_id};doc:{document}",
            status="model_inferred", source_visual_objects=[entity_id])
        appraisal = self.memory.subject_appraise_inference(
            inference_id,
            need=self.unified.need_state.deficits() if self.unified else None,
            affect=self.unified.affect_state.to_dict() if self.unified else None)
        if self.unified is not None:
            self.unified.self_state["last_visual_research"] = {
                "entity_id": entity_id, "label": label,
                "concept": concept["name"], "document": document,
                "url": acquisition.get("url"), "license": acquisition.get("license"),
                "inference_id": inference_id,
                "appraisal": appraisal.get("decision"), "time": time.time()}
            hist = list(self.unified.self_state.get("history") or [])
            hist.append({"action": "research_visual", "label": label,
                         "concept": concept["name"], "document": document})
            self.unified.self_state["history"] = hist[-50:]
        return {"status": "researched_linked", "entity_id": entity_id,
                "label": label, "concept": concept["name"], "link_id": link_id,
                "document": document, "url": acquisition.get("url"),
                "license": acquisition.get("license"),
                "inference_id": inference_id,
                "appraisal": appraisal.get("decision"),
                "acceptance": appraisal.get("acceptance"),
                "studied": studied}

    def rest(self) -> dict[str, Any]:
        """A deliberate recovery step: no model call, no new knowledge."""
        before = {}
        if self.unified is not None:
            affect = self.unified.affect_state
            before = {"fatigue": round(float(affect.fatigue), 4),
                      "stress_load": round(float(affect.stress_load), 4)}
            self.unified.need_state.update(resource_recovery=1.0)
            affect.fatigue = max(0.10, float(affect.fatigue) - 0.35)
            affect.stress_load = max(0.10, float(affect.stress_load) - 0.20)
            self.unified.self_state["last_rest"] = {
                "before": before,
                "after": {"fatigue": round(float(affect.fatigue), 4),
                          "stress_load": round(float(affect.stress_load), 4)},
                "time": time.time()}
            hist = list(self.unified.self_state.get("history") or [])
            hist.append({"action": "rest", "before": before,
                         "after": self.unified.self_state["last_rest"]["after"]})
            self.unified.self_state["history"] = hist[-50:]
        return {"source": "rest", "status": "rested", "before": before}

    def observe(self) -> dict[str, Any]:
        """One authorized raw observation; no semantic labels are invented."""
        sensor = getattr(self, "vision", None)
        if sensor is None:
            return {"source": "vision", "status": "unavailable"}
        try:
            data = sensor.capture()
        except Exception as exc:
            return {"source": "vision", "status": "unresolved",
                    "error_type": type(exc).__name__, "error": str(exc)}
        # Forecast issued on the previous physical frame, in camera brightness units.
        if self.unified is not None:
            if data.get("standing_consent"):
                self.unified.self_state["standing_capture_times"] = list(sensor.capture_times)
            scene = self.unified.world_state.setdefault("raw_camera", {})
            forecast = scene.get("next_brightness")
            observation = float(data["brightness"])
            if forecast is not None:
                error = observation - forecast["value"]
                data["forecast_comparison"] = {
                    "issued_on": forecast["issued_on"], "expected": forecast["value"],
                    "observed": observation, "signed_error": error,
                    "persistence_error": observation - scene["brightness"],
                }
                scene["last_error"] = error
            previous = scene.get("brightness", observation)
            drift = 0.5 * scene.get("drift", 0.0) + 0.5 * (observation - previous)
            scene.update(brightness=observation, mean_bgr=data["mean_bgr"],
                         observation_id=data["observation_id"], drift=drift,
                         version=scene.get("version", 0) + 1,
                         next_brightness={"issued_on": data["observation_id"],
                                          "value": min(255., max(0., observation + drift))})
            data["next_brightness"] = scene["next_brightness"].copy()
        text = (f"[visual observation {data['observation_id']}] "
                f"path={data['path']}; {data['width']}x{data['height']}; "
                f"brightness={data['brightness']}; sharpness={data['sharpness']}; "
                f"motion={data['motion_from_previous']}; raw pixels only; "
                "object semantics unavailable")
        if "next_brightness" in data:
            text += " " + json.dumps({"next_brightness": data["next_brightness"],
                                      "comparison": data.get("forecast_comparison")})
        memory_id = self.memory.add(
            text, kind="episodic", source="observation", status="directly_observed",
            confidence=0.9, importance=0.6, subject_key="视觉观察")
        data["memory_id"] = memory_id
        if self.unified is not None:
            self.unified.self_state["last_observation"] = data
            self.unified.self_state["vision_enabled"] = bool(sensor.enabled)
            self.unified.self_state["vision_limitation"] = (
                "raw direct observation only; no local vision-language model")
            data["sensor_event"] = self.record_sensor_event(
                "vision", "raw_visual_observation", data,
                observation_id=data["observation_id"])
        return {"source": "vision", "status": "directly_observed",
                "observation": data}

    def apply_knowledge(self, topic: str, question: str,
                        application_type: str = "theory_transfer", *,
                        decision_id: str = "", goal_id: str = "") -> dict[str, Any]:
        """Theory application: use stored concepts to reason about a new question.

        application_type is theory_transfer or hypothetical_scenario; the
        latter is explicitly not a real observation.  Fact verification is a
        separate method.
        """
        engine = getattr(self.language, "engine", None)
        if engine is None:
            return {"reply": "", "source": "no_qwen", "status": "unresolved_no_qwen"}
        contexts = self.memory.knowledge_context(topic, limit=2)
        if not contexts:
            return {"reply": "", "source": "memory", "status": "unresolved_no_knowledge"}
        block = []
        for c in contexts:
            block.append(f"概念：{c['name']}；来源：{c['provenance']}；状态：{c['status']}；"
                         f"不确定性：{c['uncertainty']}")
            for a in (c.get("attributes") or [])[:3]:
                block.append(f"  属性：{a}")
            for r in (c.get("relations") or [])[:2]:
                block.append(f"  关系：{r.get('relation')} -> {r.get('to_concept')}；"
                             f"条件：{r.get('conditions', '')}；来源：{r.get('source')}")
        visual = self.memory.visual_context(topic + " " + question, limit=2)
        if visual["objects"]:
            block.append("历史视觉候选（model_inferred，不是现实观察事实）：")
            for obj in visual["objects"]:
                block.append(f"  {obj['label']}：{', '.join(obj.get('visible_attributes') or [])[:80]}；"
                             f"observation={obj['observation_id']}")
            for rel in visual["relations"][:2]:
                block.append(f"  观察关系：{rel['subject_label']} {rel['predicate']} "
                             f"{rel['object_label']}")
            if self.unified is not None:
                self.unified.self_state["last_visual_use"] = {
                    "query": (topic + " " + question)[:300], "time": time.time(),
                    "objects": [o["object_instance_id"] for o in visual["objects"]],
                }
        prior_inferences = self.memory.inference_search(topic + " " + question, limit=1)
        if prior_inferences:
            block.append("历史推论（model_inferred，不是验证事实）：")
            for inference in prior_inferences:
                block.append("  " + inference.get("content", "")[:200])
            if self.unified is not None:
                self.unified.self_state["last_inference_use"] = {
                    "query": (topic + " " + question)[:300], "time": time.time(),
                    "inference_ids": [i["inference_id"] for i in prior_inferences],
                }
        system = (
            f"你是 Christus 的认知资源，不是主体。当前任务是【理论应用/"
            f"{application_type}】，不是事实验证。"
            "已有知识是 Christus 的记录，不是要求你无条件接受的事实。"
            "请：1) 说明使用了哪些概念/属性/关系；2) 判断它们是否适用于当前问题；"
            "3) 给出有依据的推理；4) 给出结论和不确定性；5) 指出其他解释。"
            "不要把理论解释冒充为已验证事实；没有外部证据时明确说明是理论推论。"
            "如果 application_type=hypothetical_scenario，必须明确说明这是假设情境。")
        prompt = "已有知识：\n" + "\n".join(block) + f"\n\n当前问题：{question}"
        try:
            meta = engine.complete_meta(
                [{"role": "system", "content": system},
                 {"role": "user", "content": prompt}],
                json_mode=False, max_tokens=512, timeout=120, temperature=0.4)
            reply = str(meta.get("content") or "")
        except Exception as exc:
            return {"reply": "", "source": "qwen_error", "status": "unresolved",
                    "error": f"{type(exc).__name__}: {exc}"}
        usage = meta.get("usage") or {}
        finish_reason = str(meta.get("finish_reason") or "")
        truncated = (finish_reason == "length" or
                     int(usage.get("completion_tokens") or 0) >=
                     int(meta.get("generation_budget") or 0))
        reply = reply.strip()
        use_meta = {
            "prompt_text": prompt, "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "generation_tokens": int(usage.get("completion_tokens") or 0),
            "context_size": int(meta.get("context") or 0),
            "generation_budget": int(meta.get("generation_budget") or 0),
            "finish_reason": finish_reason, "truncated": truncated,
            "parsed": None, "subject_evaluation": "",
        }
        if is_model_failure(reply):
            self._record_engine_failure("apply_knowledge", reply, topic=topic)
            self.memory.record_knowledge_use(
                question, contexts, stage="retrieved", inference=reply, **use_meta)
            return {"reply": reply, "source": "qwen", "status": "model_unavailable",
                    "concepts": [c["name"] for c in contexts], "stage": "retrieved",
                    "application_type": application_type, "truncated": truncated}
        if (len(reply) < 120 or truncated or
                not any(w in reply for w in ("适用", "结论", "迁移", "不确定"))):
            self.memory.record_knowledge_use(
                question, contexts, stage="incomplete", inference=reply, **use_meta)
            if self.unified is not None:
                self.unified.self_state["last_application"] = {
                    "topic": topic, "question": question, "reply": reply,
                    "concepts": [c["name"] for c in contexts],
                    "stage": "incomplete", "time": time.time(),
                    "application_type": application_type,
                    "status": "unresolved_incomplete",
                    "truncated": truncated,
                    "finish_reason": finish_reason,
                    "prompt_tokens": use_meta["prompt_tokens"],
                    "generation_tokens": use_meta["generation_tokens"],
                    "context_size": use_meta["context_size"],
                }
            return {"reply": reply, "source": "qwen", "status": "unresolved_incomplete",
                    "concepts": [c["name"] for c in contexts],
                    "stage": "incomplete", "application_type": application_type,
                    "truncated": truncated, "finish_reason": finish_reason}
        referenced = [c["name"] for c in contexts
                      if c["name"] in reply or any(a[:12] in reply for a in c.get("attributes", []))]
        stage = "referenced" if referenced else "injected"
        # `referenced` only means the answer mentioned the concept or one of its
        # attributes. That is citation, not application, so it must NOT award
        # mastery. Mastery is reserved for `record_application` after a verified
        # transfer to a new context.
        use_meta["subject_evaluation"] = "accepted_as_model_inferred"
        self.memory.record_knowledge_use(question, contexts, stage=stage, inference=reply,
                                         **use_meta)
        source_attrs = [a for c in contexts for a in (c.get("attributes") or [])[:4]]
        inference_id = self.memory.record_inference(
            originating_task=f"apply:{topic}", source_concepts=[c["name"] for c in contexts],
            source_attributes=source_attrs, target_question=question,
            content=reply, reasoning_basis="Qwen theory application over stored concept context",
            applicability=f"{application_type}; not fact verification",
            alternatives="other interpretations may exist; no independent evidence",
            provenance="model_inferred", uncertainty=0.6,
            evidence=f"knowledge_uses.stage={stage}", status="model_inferred",
            source_visual_objects=[o["object_instance_id"] for o in visual["objects"]],
            source_inferences=[i["inference_id"] for i in prior_inferences])
        evaluation = self.memory.evaluate_inference(inference_id)
        if str(evaluation.get("acceptance")) != "theory_only":
            self.memory.mark_inference_theory_only(
                inference_id,
                "theory application over stored concepts; not fact verification")
            evaluation["acceptance"] = "theory_only"
            evaluation["decision"] = "model_inferred"
        source_evidence = ""
        for context in contexts[:1]:
            ids = self.memory.concept_evidence_ids(str(context.get("name") or ""))
            if ids:
                source_evidence = ids[0]
        application_id = self.memory.create_application(
            status="reasoned_transfer",
            decision_id=decision_id, goal_id=goal_id,
            source_concept=str(contexts[0].get("name") or topic),
            source_inference=inference_id,
            source_evidence=source_evidence or f"inference:{inference_id}",
            source_evidence_quality=str(evaluation.get("support_basis") or "model_inferred"),
            target_context=question[:1000],
            application_reason=("use stored concept structure to reason about a new "
                                "question; internal reasoning only"),
            preconditions=str(evaluation.get("limitations") or
                              f"application_type={application_type}")[:800],
            expected_outcome=("the stored concept will apply to the target question; "
                              "theoretical expectation, not an observation"),
            expected_observation="none; this path performs no external action",
            actual_action="qwen_reasoning_over_stored_concepts",
            actual_observation="",
            result="theory_only",
            uncertainty=float(evaluation.get("uncertainty") or 0.6),
            verification_basis="model_inference",
            notes="reasoned_transfer is not applied knowledge")
        if self.unified is not None:
            self.unified.self_state["last_application"] = {
                "topic": topic, "question": question, "reply": reply,
                "concepts": [c["name"] for c in contexts],
                "stage": stage, "time": time.time(),
                "application_type": application_type,
                "inference_id": inference_id,
                "application_id": application_id,
                "status": evaluation.get("decision", "model_inferred"),
                "application_status": "reasoned_transfer",
                "acceptance": evaluation.get("acceptance"),
                "limitations": evaluation.get("limitations"),
                "truncated": truncated,
                "finish_reason": finish_reason,
                "prompt_tokens": use_meta["prompt_tokens"],
                "generation_tokens": use_meta["generation_tokens"],
                "context_size": use_meta["context_size"],
            }
            hist = list(self.unified.self_state.get("history") or [])
            hist.append({"action": "apply_knowledge", "topic": topic,
                         "stage": stage, "status": "model_inferred",
                         "application_type": application_type,
                         "inference_id": inference_id,
                         "application_id": application_id})
            self.unified.self_state["history"] = hist[-50:]
        return {"reply": reply, "source": "qwen", "status": "model_inferred",
                "concepts": [c["name"] for c in contexts], "stage": stage,
                "referenced": referenced, "application_type": application_type,
                "inference_id": inference_id, "application_id": application_id,
                "application_status": "reasoned_transfer",
                "truncated": truncated,
                "finish_reason": finish_reason, "evaluation": evaluation}

    def verify_claim(self, claim: str) -> dict[str, Any]:
        """Fact verification is deliberately gated on external evidence."""
        return {"status": "unresolved", "source": "no_external_evidence",
                "claim": claim,
                "reason": "fact verification requires reliable external evidence; Qwen prior is not enough"}

    def internal_turn(self, text: str, session: str = "autonomous-internal",
                      *, use_llm: bool = False, topic: str | None = None,
                      question: str | None = None) -> dict[str, Any]:
        """Run one internal reflection through the same Subject/Goal/Executor chain.

        The AutonomousLoop chooses the learning goal; Qwen is used only for
        conceptual/linguistic goals, never every step. No external actions.
        """
        previous_local = self._force_local
        previous_learning = self._internal_learning
        previous_topic = self._internal_topic
        self._force_local = not use_llm
        self._internal_learning = bool(use_llm)
        self._internal_topic = topic
        if topic:
            concept = self.memory.concept(topic)
            if concept and concept.get("status") not in ("disputed", "corrected"):
                known = (f"\n\n主体已有记录（{concept.get('status')}，"
                         f"uncertainty={concept.get('uncertainty')}）："
                         f"{concept.get('summary', '')[:500]}")
                if concept.get("attributes"):
                    known += "\n已有属性：" + "；".join(concept["attributes"][:6])
                text = text + known
        contexts = self.memory.knowledge_context(topic or text, limit=3)
        if contexts:
            text += "\n\n可检索的相关长期知识（model_inferred/model_prior，不是现实证据）："
            for context in contexts:
                text += (f"\n- {context['name']}（{context['status']}，"
                         f"来源={context['provenance']}，不确定性={context['uncertainty']}）")
                if context.get("attributes"):
                    text += "；属性：" + "；".join(context["attributes"][:4])
            self.memory.record_knowledge_use(topic or text, contexts)
            if self.unified is not None:
                self.unified.self_state["last_knowledge_use"] = {
                    "query": (topic or text)[:300], "time": time.time(),
                    "concepts": [c["name"] for c in contexts],
                }
        prior_inferences = self.memory.inference_search(topic or text, limit=2)
        if prior_inferences:
            text += "\n\n相关推论（model_inferred，不是已验证事实）："
            for inference in prior_inferences:
                text += f"\n- {inference.get('content', '')[:300]}"
            if self.unified is not None:
                self.unified.self_state["last_inference_use"] = {
                    "query": (topic or text)[:300], "time": time.time(),
                    "inference_ids": [i["inference_id"] for i in prior_inferences],
                }
        visual = self.memory.visual_context(topic or text, limit=3)
        if visual["objects"]:
            text += "\n\n相关历史视觉观察（model_inferred 候选，不是事实）："
            for obj in visual["objects"]:
                text += (f"\n- {obj['label']}：{', '.join(obj.get('visible_attributes') or [])}"
                         f"（observation={obj['observation_id']}）")
            for rel in visual["relations"]:
                text += (f"\n- 观察关系：{rel['subject_label']} {rel['predicate']} "
                         f"{rel['object_label']}（spatial）")
            if self.unified is not None:
                self.unified.self_state["last_visual_use"] = {
                    "query": (topic or text)[:300], "time": time.time(),
                    "objects": [o["object_instance_id"] for o in visual["objects"]],
                    "relations": [r["relation_id"] for r in visual["relations"]],
                }
        try:
            result = self.turn(text, session, internal=True)
            if use_llm and result.get("source") == "executive_local":
                # The Executive declined the model call (fatigue/budget/gap).
                # That is a decision, not a failure to learn: record it as
                # deferred so it can be retried instead of becoming a
                # permanent "unresolved" knowledge gap.
                if self.unified is not None:
                    self.unified.self_state["last_learning"] = {
                        "topic": topic, "status": "deferred_by_executive",
                        "executive": self.last_executive, "learned_at": time.time()}
                    history = list(self.unified.self_state.get("history") or [])
                    history.append({"action": "defer", "topic": topic,
                                    "status": "deferred_by_executive",
                                    "executive": self.last_executive})
                    self.unified.self_state["history"] = history[-50:]
                result["status"] = "deferred_by_executive"
                return result
            if use_llm and result.get("reply"):
                response = getattr(self.language, "last_response", None)
                qwen_available = getattr(self.language, "name", "") == "local-cognitive-engine"
                if not qwen_available:
                    if self.unified is not None:
                        self.unified.self_state["last_learning"] = {
                            "topic": topic, "reply": result.get("reply"),
                            "status": "unresolved_no_qwen",
                            "learned_at": time.time(),
                        }
                        self.unified.self_state["self_limitation"] = (
                            "Qwen unavailable; no concept was formed")
                    return result
                reply_text = str(result["reply"])
                unresolved = is_model_failure(reply_text)
                if unresolved:
                    # A refusal or engine-failure text is a knowledge gap, not
                    # a learned concept.  This branch used to upsert the text as
                    # a concept summary, which is how `桌·桌` acquired
                    # grounding=0 and understanding=0.
                    self._record_engine_failure(
                        "internal_turn_reply", reply_text, topic=topic or "")
                    if self.unified is not None:
                        self.unified.self_state["last_learning"] = {
                            "topic": topic, "reply": reply_text,
                            "status": "model_unavailable", "learned_at": time.time(),
                        }
                        self.unified.self_state["self_limitation"] = (
                            "model produced no usable answer; no knowledge was written")
                    gap_question = (question or topic or "internal").strip()
                    if gap_question and not any(w in gap_question for w in _REFUSAL):
                        self.memory.add_knowledge_gap(topic or "internal",
                                                      gap_question[:500])
                else:
                    attributes = []
                    if response is not None:
                        attributes = (response.known_facts + response.hypotheses)[:8]
                    if not attributes:
                        for sentence in re.split(r"[。；;\n]", reply_text):
                            sentence = sentence.strip()
                            if 8 <= len(sentence) <= 160 and (
                                    "：" in sentence or "是" in sentence or "包括" in sentence):
                                attributes.append(sentence)
                            if len(attributes) >= 6:
                                break
                    uncertainty = float(response.uncertainty) if response is not None else 0.7
                    # A model answer is a hypothesis, not a definition stored
                    # as a concept.  It becomes an inference with explicit
                    # model_inferred provenance; no concept mastery is awarded.
                    source_names = [c["name"] for c in contexts]
                    inference_id = self.memory.record_inference(
                        originating_task=f"internal_turn:{topic or 'general'}",
                        source_concepts=source_names,
                        source_attributes=attributes[:4],
                        target_question=question or text,
                        content=reply_text,
                        reasoning_basis="Qwen response over stored context; model prior",
                        applicability="model_inferred; not source evidence",
                        alternatives="other interpretations may exist; no independent check",
                        provenance="model_inferred", uncertainty=uncertainty,
                        evidence=f"event:{result.get('event_id')}",
                        status="model_inferred",
                        source_visual_objects=[
                            o["object_instance_id"] for o in visual["objects"]])
                    gate = self.memory.evaluate_inference(inference_id)
                    appraisal = self.memory.subject_appraise_inference(
                        inference_id,
                        need=self.unified.need_state.deficits() if self.unified else None,
                        affect=self.unified.affect_state.to_dict() if self.unified else None)
                    if str(appraisal.get("acceptance")) != "theory_only":
                        self.memory.mark_inference_theory_only(
                            inference_id,
                            "model answer over stored context; no direct source support")
                        appraisal["acceptance"] = "theory_only"
                    if self.unified is not None:
                        gain = min(0.5, (len(attributes) + len(source_names)) / 20.0)
                        self.unified.need_state.update(info_gain=0.05 + 0.20 * gain)
                        self.unified.self_state["last_learning"] = {
                            "topic": topic, "inference_id": inference_id,
                            "concept_id": None,
                            "reply": reply_text, "status": "model_inferred",
                            "acceptance": appraisal.get("acceptance") or gate.get("acceptance"),
                            "uncertainty": uncertainty, "learned_at": time.time(),
                            "structural_gain": round(gain, 4),
                        }
                        self.unified.self_state["self_limitation"] = (
                            "model_inferred; not verified by observation or external source")
                if self.unified is not None:
                    history = list(self.unified.self_state.get("history") or [])
                    history.append({"action": "learn", "topic": topic,
                                    "status": "unresolved" if unresolved else "model_inferred",
                                    "event_id": result.get("event_id")})
                    self.unified.self_state["history"] = history[-50:]
                    self.unified.self_state["self_observation"] = reply_text
                    self.unified.self_state["self_action"] = "internal_learning"
            return result
        finally:
            self._force_local = previous_local
            self._internal_learning = previous_learning
            self._internal_topic = previous_topic

    def _evaluate_knowledge_uses(self, text: str, reply_text: str,
                                 turn_start: float, decision_id: str) -> list[dict[str, Any]]:
        """Turn real knowledge-use rows into one Subject experience each.

        Uses are marked evaluated, so restarts/loops cannot appraise them twice.
        The appraisal is the existing `appraise()` pipeline, not a fixed mapping.
        """
        if self.unified is None:
            return []
        evaluated: list[dict[str, Any]] = []
        for use in self.memory.unevaluated_knowledge_uses(turn_start):
            if str(use.get("query") or "") != text:
                continue
            try:
                meta = json.loads(use.get("context_json") or "{}")
            except Exception:
                meta = {}
            stage = str(use.get("stage") or "injected")
            concept = str(meta.get("concept_name") or meta.get("name") or "")
            link = meta.get("link") or {}
            gap = meta.get("gap") or {}
            prior = float(self.unified.self_state.get("outcome_prior") or 0.55)
            actual = {"evidence_used": 0.9, "mentioned": 0.6,
                      "injected": 0.3}.get(stage, 0.1)
            success = stage in ("evidence_used", "mentioned")
            base_info = {"evidence_used": 0.60, "mentioned": 0.35,
                         "injected": 0.12}.get(stage, 0.0)
            duplicate = self.memory.concept_use_count(str(meta.get("concept_id") or ""))
            information_gain = round(base_info * max(0.4, 1.0 - 0.2 * max(0, duplicate - 1)), 6)
            expectation = Expectation(
                event_id=f"use:{use['use_id']}", expected_outcome=round(prior, 6),
                expected_success=prior, goal_importance=0.7, confidence=0.6)
            outcome = Outcome(
                event_id=f"use:{use['use_id']}", actual_outcome=actual, success=success,
                actual_cost=0.12, information_gain=information_gain,
                social_feedback=0.0, controllability=0.7 if success else 0.3,
                uncertainty=0.5 if stage == "evidence_used" else 0.7)
            appraisal = appraise(expectation, outcome,
                                 self.unified.need_state.deficits())
            self.unified.need_state.update(resource_cost=0.05, conflict=0.0)
            self.unified.affect_state.update(appraisal)
            self.unified.self_state["outcome_prior"] = round(
                0.80 * prior + 0.20 * actual, 6)
            payload = {
                "use_id": use["use_id"], "stage": stage, "concept": concept,
                "query": text, "link": link, "gap": gap,
                "information_gain": information_gain, "success": success,
                "appraisal": appraisal.to_dict(), "decision_id": decision_id,
                "time": time.time(),
            }
            if self.memory.mark_knowledge_use_evaluated(use["use_id"], payload, decision_id):
                evaluated.append(payload)
            # A concrete, evidence-backed use of a *candidate* visual link leaves
            # a real open question. Record it through the existing inference
            # mechanism; the existing revisit goal may then pick it up.
            if (stage == "evidence_used" and link.get("status") == "candidate"
                    and concept and not any(
                        i.get("originating_task") == f"knowledge_use:{concept}"
                        for i in self.memory.inferences(120))):
                inference_id = self.memory.record_inference(
                    originating_task=f"knowledge_use:{concept}",
                    source_concepts=[concept],
                    source_attributes=(meta.get("attributes") or [])[:4],
                    target_question="这次回答依赖候选关联；该关联是否成立？",
                    content=(f"回答使用了“{concept}”的候选视觉关联（link_status="
                             f"{link.get('status')}，uncertainty={link.get('uncertainty')}，"
                             f"link_id={link.get('link_id')}）。视觉属性来自观察记录，"
                             f"定义来自资料；候选关联不是已确认事实。要确认身份，需要新的"
                             "独立观察（同一对象再次出现且属性一致）或第二个独立来源。"
                             f"使用记录：{use['use_id']}。"),
                    reasoning_basis="knowledge use with candidate visual link",
                    applicability="answers grounded in concept attributes and source",
                    alternatives="the same label may denote a different object",
                    provenance="model_inferred", uncertainty=0.55,
                    evidence=f"knowledge_uses:{use['use_id']}",
                    status="model_inferred",
                    source_visual_objects=[link.get("link_id") or ""])
                self.memory.subject_appraise_inference(
                    inference_id,
                    need=self.unified.need_state.deficits(),
                    affect=self.unified.affect_state.to_dict())
                payload["followup_inference"] = inference_id
            if stage == "evidence_used" and link.get("status") == "candidate" and concept:
                # The open question becomes a pending cognitive question, which
                # GoalGenerator already turns into a candidate. The Subject still
                # decides whether it is worth selecting.
                pending = list(self.unified.self_state.get(
                    "pending_learning_questions") or [])
                alias = str((meta.get("aliases") or [concept])[0])
                question = (f"这次回答依赖候选关联：如何独立确认“{alias}”与视觉对象的关系？")
                if not any(str(p.get("question")) == question for p in pending):
                    pending.append({
                        "intent_id": "intent_" + uuid.uuid4().hex[:10],
                        "topic": concept, "question": question,
                        "concept": concept, "alias": alias,
                        "source": "knowledge_use",
                        "inference_id": payload.get("followup_inference"),
                        "use_id": use["use_id"], "created_at": time.time(),
                        "status": "pending",
                        "reason": "evidence_used with candidate visual link",
                        "decision_id": decision_id,
                    })
                self.unified.self_state["pending_learning_questions"] = pending[-20:]
        if evaluated:
            self.unified.self_state["last_knowledge_evaluation"] = {
                "events": evaluated, "time": time.time(),
            }
        return evaluated

    def _ingest_followup_question(self, reply_text: str, user_text: str) -> None:
        """Put the model's own follow-up question into the Subject's question queue."""
        matches = re.findall(r"[^。！？\n]{4,180}[？?]", reply_text)
        if not matches:
            return
        question_text = matches[-1].strip()
        if not question_text or question_text[:20] in str(user_text):
            return
        questions = list(self.unified.self_state.get("autonomous_questions") or [])
        signature = question_text[:140]
        if any(q.get("signature") == signature for q in questions):
            return
        qid = "q_" + hashlib.sha1(signature.encode("utf-8")).hexdigest()[:10]
        questions.append({
            "question_id": qid,
            "signature": signature,
            "original_question": question_text,
            "source_experience": "dialogue",
            "source_observation": None,
            "current_knowledge": {"source": "own_prior_answer"},
            "unknown": ["该后续问题尚未被主体调查"],
            "competing_hypotheses": [],
            "evidence_needed": [],
            "priority": 0.7,
            "uncertainty": 0.6,
            "origin": "dialogue_followup",
            "status": "open",
            "created_at": time.time(),
        })
        self.unified.self_state["autonomous_questions"] = questions[-40:]

    @staticmethod
    def recall_evidence_route(memories, proposal, uncertainty):
        """Use retrieved analogous evidence to choose between recall and asking its provider."""
        scores = {"ASK": 0.0, "RECALL": 0.0}
        evidence = {route: {} for route in scores}
        for item in memories:
            similarity = float((item.get("score_breakdown") or {}).get("semantic") or 0.0)
            if similarity <= 0:
                continue
            route = "ASK" if item.get("source") == "user" else "RECALL"
            evidence[route][item["memory_id"]] = similarity
            scores[route] += similarity
        can_ask = bool(proposal and proposal.response.questions)
        selected = "ASK" if can_ask and scores["ASK"] > scores["RECALL"] else "RECALL"
        return GoalDecision(selected, {"ASK": "ask", "RECALL": "memory_read"}[selected],
                            scores, {}, evidence, {}, "retrieved evidence provider",
                            [route for route in scores if route != selected], uncertainty, {})

    def _express_proactive(self, record: dict[str, Any], result: dict[str, Any],
                           fallback: str) -> str:
        """Let the local model phrase an initiative from the actual result.

        The model is not asked to invent a new fact.  It receives the result and
        is asked either to phrase it or to say WAIT.
        """
        language = getattr(self, "language", None)
        if language is None or not hasattr(language, "respond"):
            return ""
        goal = record.get("goal") or {}
        prompt = (
            "你在没有用户新消息时完成了一次内部思考。请只根据下面的真实结果，"
            "用第一人称写一句你想主动对用户说的话，最多 90 字。"
            "不要问候，不要编造新事实，不要重复“我很好”。"
            "保留原有的不确定性，只组织表达。\n"
            f"目标：{goal.get('text') or ''}\n"
            f"状态：{record.get('status') or ''}\n"
            f"内部报告：{fallback}\n"
            f"结构化结果：{json.dumps(result, ensure_ascii=False)[:1200]}"
        )
        self._proactive_request_id = "llmreq_" + uuid.uuid4().hex[:12]
        try:
            import urllib.request
            url = os.environ.get("CHRISTUS_PROACTIVE_LLM_URL", "")
            if not url:
                raise RuntimeError("no external proactive endpoint")
            payload = {
                "model": "local-model",
                "messages": [
                    {"role": "system", "content":
                     "你是一个持续存在的主体。只根据给定内部结果表达，不编造事实，不问候。"},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.7, "max_tokens": 160,
            }
            req = urllib.request.Request(
                url, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=180) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            reply = str(((data.get("choices") or [{}])[0]
                         .get("message") or {}).get("content") or "").strip()
            if reply and reply.upper() != "WAIT" and "WAIT" not in reply[:12]:
                self._proactive_expression_source = "local_llm"
                if hasattr(language, "_audit_llm"):
                    language._audit_llm(
                        self._proactive_request_id, "ok",
                        [{"role": "user", "content": prompt}], reply)
                return reply[:220]
        except Exception:
            pass
        try:
            engine = getattr(language, "engine", None)
            reply = ""
            if engine is not None and hasattr(engine, "complete"):
                messages = [
                    {"role": "system", "content":
                     "你是一个持续存在的主体。只根据给定内部结果表达，不编造事实，不问候。"},
                    {"role": "user", "content": prompt},
                ]
                raw = engine.complete(messages, json_mode=False, max_tokens=160,
                                      temperature=0.7, timeout=60)
                reply = str(raw or "").strip()
                if reply and reply.upper() != "WAIT" and "WAIT" not in reply[:12]:
                    self._proactive_expression_source = "local_llm"
                    if hasattr(language, "_audit_llm"):
                        language._audit_llm(
                            self._proactive_request_id, "ok", messages, reply)
                    return reply[:220]
            if not reply:
                out = language.respond(
                    prompt, history=[], state=self.runtime.public_state(),
                    knowledge=None, profile=None)
                reply = str(getattr(out, "reply", "") or "").strip()
            if not reply or reply.upper() == "WAIT" or "WAIT" in reply[:12]:
                return ""
            if any(reply.strip().startswith(w) for w in _REFUSAL):
                return ""
            self._proactive_expression_source = "language_fallback"
            return reply[:220]
        except Exception:
            return ""

    def record_user_experience(self, text: str) -> dict[str, Any]:
        """Keep explicit self-report separate from the Subject's guesses.

        The resulting open loop is a possible later conversation, not a script:
        it can be strengthened, resolved, or dropped by later evidence.
        """
        if self.unified is None:
            return {}
        now = time.time()
        self.unified.self_state["last_user_at"] = now
        model = self.unified.self_state.setdefault("user_model", {})
        claims = list(model.get("claims") or [])
        activity = ""
        for marker in ("我在", "正在", "最近在", "刚在", "我在做"):
            pos = text.find(marker)
            if pos >= 0:
                activity = text[pos + len(marker):]
                break
        if activity:
            activity = activity.split("，")[0].split("。")[0].split("；")[0].strip()
        emotions = [w for w in ("开心", "高兴", "难过", "低落", "累", "累坏", "忙",
                                "烦", "困", "生病", "不舒服") if w in text]
        if activity or emotions:
            claim = {
                "claim_id": "claim_" + uuid.uuid4().hex[:10],
                "text": text,
                "topic": activity or (emotions[0] if emotions else ""),
                "kind": "explicit_user_self_report",
                "emotion": emotions[0] if emotions else "",
                "time": now,
                "source": "user_said",
                "confidence": 0.9,
                "uncertainty": 0.1,
                "evidence": {"message": text, "source": "user_explicit"},
                "interpretation": "unknown",
            }
            claims.append(claim)
            model["claims"] = claims[-100:]
            model["last_claim"] = claim
            loop_topic = activity or claim["topic"]
            loops = list(self.unified.self_state.get("social_open_loops") or [])
            prior = next((x for x in reversed(loops)
                          if x.get("topic")
                          and (x.get("topic") == loop_topic
                               or str(x.get("topic")) in loop_topic
                               or loop_topic in str(x.get("topic")))
                          and x.get("status") in ("completed", "answered")), None)
            loop = {
                "loop_id": "loop_" + uuid.uuid4().hex[:10],
                "topic": loop_topic,
                "origin_text": text,
                "origin_time": now,
                "claim_id": claim["claim_id"],
                "why": ("想知道这件事后来怎么样，也想听听你当时的感受"
                        if activity else "想知道你现在感觉怎么样"),
                "intensity": 0.72,
                "status": "open",
                "attempts": 0,
                "last_checked": 0.0,
                "deferred_until": now + 45.0,
                "timing_reason": "waiting for a natural opening",
                "user_feedback": "",
                "created_from": "explicit_user_self_report",
            }
            if prior:
                loop["prior_loop_id"] = prior.get("loop_id")
                loop["prior_feedback"] = prior.get("user_feedback")
                loop["prior_outcome"] = prior.get("status")
                loop["intensity"] = 0.82
                loop["why"] = ("上次你提到这件事时，后来给了我一个明确的结尾；"
                               "这次想知道新的进展，也想知道这次的感觉是否一样")
            loops.append(loop)
            self.unified.self_state["social_open_loops"] = loops[-50:]
            model["open_loop_ids"] = [x.get("loop_id") for x in
                                      self.unified.self_state["social_open_loops"]
                                      if x.get("status") in ("open", "held")]
            return loop
        return {}

    def _camera_context(self) -> dict[str, Any]:
        state = self.unified.self_state if self.unified is not None else {}
        analysis = state.get("last_keyframe_analysis") or {}
        parsed = analysis.get("parsed") or {}
        objects = parsed.get("objects") or []
        labels = [str(o.get("label") or "") for o in objects]
        person = any(("人" in x or "person" in x.lower()) for x in labels)
        stream_status = {}
        stream = getattr(self, "camera_stream", None)
        if stream is not None:
            try:
                stream_status = stream.status()
            except Exception:
                stream_status = {}
        last_frame = float(stream_status.get("last_frame_at") or 0.0)
        analysis_time = float(analysis.get("candidate", {}).get("timestamp")
                              or 0.0)
        age = time.time() - analysis_time if analysis_time else None
        fresh = age is not None and age <= 45.0
        return {
            "camera_active": bool(stream_status.get("active")),
            "frames": int(stream_status.get("frames") or 0),
            "last_frame_at": last_frame,
            "analysis_time": analysis_time,
            "analysis_age_s": round(age, 2) if age is not None else None,
            "analysis_fresh": fresh,
            "person_present": bool(person and fresh),
            "labels": labels,
            "scene": parsed.get("scene") or "",
            "motion": stream_status.get("last_motion"),
        }

    def _update_social_loop_from_reply(self, message: dict[str, Any],
                                       text: str, reply: str) -> None:
        gid = str(message.get("goal_id") or "")
        if not gid.startswith("social_loop:"):
            return
        loop_id = gid.split(":", 1)[1]
        loops = list(self.unified.self_state.get("social_open_loops") or [])
        loop = next((x for x in loops if x.get("loop_id") == loop_id), None)
        if loop is None:
            return
        from .prospection import bank, log
        social = bank(self.unified)
        feedback = social.setdefault("replies", {})
        feedback[loop_id] = dict(time=time.time(), source="explicit_reply", length=len(text))
        attempts = {x["loop_id"] for x in loops if x.get("message_id")}
        social["reciprocity"] = (1+len(attempts.intersection(feedback)))/(2+len(attempts))
        log(self,"reply",loop=loop_id, reciprocity=social["reciprocity"])
        loop["user_feedback"] = text[:1000]
        loop["responded_at"] = time.time()
        if any(w in text for w in ("画完", "完成", "弄好", "做好了", "结束了")):
            loop["status"] = "completed"
            loop["resolved_at"] = time.time()
            loop["why"] = "the user reported that the earlier activity was finished"
        elif any(w in text for w in ("还在", "继续", "没完", "后来", "还在画")):
            loop["status"] = "open"
            loop["intensity"] = min(1.0, float(loop.get("intensity") or 0.6) + 0.2)
            loop["deferred_until"] = time.time() + 120.0
            loop["why"] = "the user says the activity is still ongoing"
        else:
            loop["status"] = "answered"
            loop["intensity"] = max(0.2, float(loop.get("intensity") or 0.6) - 0.15)
        self.unified.self_state["social_open_loops"] = loops[-50:]

    def think_from_social_loop(self) -> dict[str, Any] | None:
        """Use a previous exchange as a possible reason to speak, now or later."""
        if self.unified is None:
            return None
        now = time.time()
        loops = list(self.unified.self_state.get("social_open_loops") or [])
        candidates = [x for x in loops if x.get("status") in ("open", "held")
                      and "social_loop:"+x["loop_id"] == getattr(self,"_loop_target","")]
        if not candidates:
            return None
        loop = sorted(candidates, key=lambda x: -float(x.get("intensity") or 0))[0]
        camera = self._camera_context()
        loop["attempts"] = int(loop.get("attempts") or 0) + 1
        loop["last_checked"] = now
        loop["status"] = "spoken"
        loop["spoken_at"] = now
        loop["timing_reason"] = "selected by shared forecast"
        self.unified.self_state["last_social_loop_at"] = now
        intent = str(loop.get("topic") or "") + "：" + str(loop.get("why") or loop.get("origin_text"))
        record = {
            "goal": {
                "goal_id": "social_loop:" + str(loop.get("loop_id")),
                "kind": "social_loop",
                "topic": loop.get("topic"),
                "text": intent,
                "importance": 0.68,
            },
            "result": {
                "statement": intent,
                "evidence": {
                    "loop_id": loop.get("loop_id"),
                    "claim_id": loop.get("claim_id"),
                    "origin_text": loop.get("origin_text"),
                    "prior_loop_id": loop.get("prior_loop_id"),
                    "prior_feedback": loop.get("prior_feedback"),
                    "camera_labels": camera.get("labels", []),
                    "camera_analysis_age_s": camera.get("analysis_age_s"),
                },
            },
            "status": "social_loop_ready",
        }
        message = self.maybe_proactive(record)
        if message:
            loop["message_id"] = message.get("message_id")
            self.unified.self_state["social_open_loops"] = loops[-50:]
            return {"status": "social_loop_spoken", "loop": loop,
                    "camera": camera, "message": message}
        loop["status"] = "held"
        loop["deferred_until"] = now + 180.0
        self.unified.self_state["social_open_loops"] = loops[-50:]
        return {"status": "social_loop_held", "loop": loop, "camera": camera}

    def think_associatively(self) -> dict[str, Any] | None:
        """Form a thought from a connection between unresolved experiences.

        This is the Subject's own selection. Qwen is only used later, in
        maybe_proactive(), to phrase the decided intent.
        """
        if self.unified is None:
            return None
        now = time.time()
        pending = list(self.unified.self_state.get("pending_learning_questions") or [])
        candidates = [q for q in pending if q.get("question")
                      and q.get("status") not in ("completed", "abandoned")]
        if len(candidates) >= 0:
            world = getattr(self.unified, "world_state", {}) or {}
            for pair, hyp in (world.get("identity_hypotheses") or {}).items():
                if str(hyp.get("status")) != "unresolved":
                    continue
                if not (hyp.get("memory_refs") or []):
                    continue
                label = str(hyp.get("label") or "对象")
                candidates.append({
                    "question_id": pair,
                    "topic": label,
                    "question": f"两次{label}观察是否真的指向同一对象？",
                    "memory_refs": list(hyp.get("memory_refs") or []),
                    "source": "identity_hypothesis",
                })
        if len(candidates) < 2:
            return None
        rotation = int(self.unified.self_state.get("association_rotation") or 0)
        if "association_rotation" not in self.unified.self_state:
            rotation = len(self.unified.self_state.get("associative_thoughts") or [])
        if rotation >= len(candidates):
            rotation = 0
        a = candidates[rotation]
        b = candidates[(rotation + 1) % len(candidates)]
        self.unified.self_state["association_rotation"] = rotation + 1
        qa, qb = str(a.get("question") or ""), str(b.get("question") or "")
        if not qa or not qb:
            return None
        key = (qa + "|" + qb)[:300]
        already_spoken = str((self.unified.self_state.get("last_proactive") or {})
                             .get("goal_id") or "").startswith("association:")
        if (key == self.unified.self_state.get("last_association_key")
                and already_spoken
                and float(self.unified.affect_state.to_dict().get("frustration", 0.0))
                <= float(self.unified.self_state.get("last_association_frustration") or 0.0)
                + 0.05):
            return None
        affect = self.unified.affect_state.to_dict()
        deficits = self.unified.need_state.deficits()
        importance = 0.70
        curiosity = float(affect.get("curiosity", 0.0))
        frustration = float(affect.get("frustration", 0.0))
        fatigue = float(affect.get("fatigue", 0.0))
        epistemic = float(deficits.get("epistemic", 0.0))
        value = importance
        intent = (
            "我注意到两个还没有解决的问题可能有关联："
            f"一个是「{qa}」，另一个是「{qb}」。"
            "我还不知道它们是否真的指向同一种机制，但我想先把这两个问题放在一起想想。"
        )
        thought = {
            "thought_id": "assoc_" + uuid.uuid4().hex[:10],
            "time": now,
            "intent": intent,
            "question_ids": [a.get("question_id"), b.get("question_id")],
            "evidence": {
                "question_ids": [a.get("question_id"), b.get("question_id")],
                "questions": [qa, qb],
                "components": [a.get("topic"), b.get("topic")],
                "memory_refs": list((a.get("memory_refs") or [])) +
                               list((b.get("memory_refs") or [])),
            },
            "value": round(value, 3),
            "decision": "speak" if getattr(self,"_communication_selected",False) else "hold",
        }
        self.unified.self_state["last_association_at"] = now
        self.unified.self_state["last_association_key"] = key
        self.unified.self_state["last_association_frustration"] = frustration
        thoughts = list(self.unified.self_state.get("associative_thoughts") or [])
        thoughts.append(thought)
        self.unified.self_state["associative_thoughts"] = thoughts[-50:]
        if thought["decision"] == "hold":
            return {"status": "association_held", "thought": thought}
        record = {
            "goal": {
                "goal_id": "association:" + thought["thought_id"],
                "kind": "association",
                "topic": "两个未解决问题的关联",
                "text": intent,
                "importance": importance,
            },
            "result": {
                "statement": intent,
                "evidence": thought["evidence"],
                "question_ids": thought["question_ids"],
            },
            "status": "association_formed",
        }
        message = self.maybe_proactive(record)
        return {"status": "association_spoken" if message else "association_held",
                "thought": thought, "message": message}

    def maybe_proactive(self, record: dict[str, Any]) -> dict[str, Any] | None:
        """Create a user-facing initiative from an autonomous result.

        The content is derived from the actual autonomous result or belief.
        There is no greeting template and no wall-clock trigger here.
        """
        result = record.get("result") or {}
        text = ""

        def _extract(value, depth=0):
            if depth > 3:
                return ""
            if isinstance(value, str):
                return value.strip()
            if isinstance(value, dict):
                for key in ("reply", "statement", "summary", "conclusion",
                            "message", "description", "observation", "text",
                            "belief", "content", "understanding"):
                    found = _extract(value.get(key), depth + 1)
                    if found:
                        return found
            if isinstance(value, (list, tuple)):
                for item in value:
                    found = _extract(item, depth + 1)
                    if found:
                        return found
            return ""

        text = _extract(result)
        if not text:
            belief = result.get("belief")
            if isinstance(belief, dict):
                text = str(belief.get("belief") or "").strip()
        fallback = False
        if (record.get("goal") or {}).get("kind") == "association":
            # The association is the Subject's decision; Qwen only phrases it.
            fallback = True
        if not text:
            # A reviewed world hypothesis is itself a cognitive result.  Report
            # the actual review outcome; do not invent a sensory observation.
            if record.get("status") == "world_hypothesis_reviewed":
                goal_topic = str((record.get("goal") or {}).get("topic") or "这组观察")
                identity = str(result.get("identity_status") or "unresolved")
                text = (f"我核对了关于{goal_topic}的两次观察："
                        f"身份状态仍然是 {identity}。"
                        "我暂时不把她们合并成一个确定对象。")
                fallback = True
        if not text:
            return None
        if len(text) < 12 or any(text.strip().startswith(w) for w in _REFUSAL):
            return None
        state = self.unified
        if state is None:
            return None
        affect = state.affect_state.to_dict()
        deficits = state.need_state.deficits()
        goal = record.get("goal") or {}
        importance = float(goal.get("importance") or 0.5)
        curiosity = float(affect.get("curiosity", 0.0))
        frustration = float(affect.get("frustration", 0.0))
        fatigue = float(affect.get("fatigue", 0.0))
        epistemic = float(deficits.get("epistemic", 0.0))
        social = float(deficits.get("social", 0.0))
        value = importance
        last = state.self_state.get("last_proactive") or {}
        if last.get("text") == text:
            return None
        # Do not repeat the same topic in the initiative stream.
        seen_topics = list(state.self_state.get("proactive_topics") or [])
        if not seen_topics:
            for item in (state.self_state.get("proactive_outbox") or []):
                seen_topics.append(str(item.get("goal_id") or "")
                                   + "|" + str(item.get("status") or ""))
        topic_key = (str(goal.get("goal_id") or "")
                     + "|" + str(record.get("status") or ""))
        if topic_key in seen_topics:
            return None
        if not getattr(self, "_communication_selected", False):
            return None
        expressed = self._express_proactive(record, result, text)
        if expressed:
            text = expressed
            source = ("subject_initiative+local_llm"
                      if getattr(self, "_proactive_expression_source", "")
                      == "local_llm"
                      else "subject_initiative+language_fallback")
        else:
            source = "subject_initiative+raw_intent"
        evidence = {
            "pair": result.get("pair") or (goal.get("signals") or {}).get("pair"),
            "memory_refs": list(result.get("memory_refs") or
                                (goal.get("signals") or {}).get("memory_refs") or
                                (result.get("evidence") or {}).get("memory_refs") or []),
            "observation_ids": list(result.get("observation_ids") or []),
            "identity_status": result.get("identity_status"),
            "result_status": record.get("status"),
            "question_ids": list((result.get("evidence") or {}).get("question_ids") or []),
            "questions": list((result.get("evidence") or {}).get("questions") or []),
            "components": list((result.get("evidence") or {}).get("components") or []),
            "loop_id": (result.get("evidence") or {}).get("loop_id"),
            "claim_id": (result.get("evidence") or {}).get("claim_id"),
            "origin_text": (result.get("evidence") or {}).get("origin_text"),
            "prior_loop_id": (result.get("evidence") or {}).get("prior_loop_id"),
            "prior_feedback": (result.get("evidence") or {}).get("prior_feedback"),
            "camera_labels": list((result.get("evidence") or {}).get("camera_labels") or []),
            "camera_analysis_age_s": (result.get("evidence") or {}).get(
                "camera_analysis_age_s"),
            "missing": [] if (result.get("pair") or result.get("memory_refs")
                              or (goal.get("signals") or {}).get("pair")
                              or (result.get("evidence") or {}).get("question_ids")
                              or (result.get("evidence") or {}).get("loop_id")) else
                       ["no observation/memory ref in result"],
        }
        pending = list(state.self_state.get("pending_learning_questions") or [])
        experience_id = "sx_" + uuid.uuid4().hex[:10]
        experience = {
            "experience_id": experience_id,
            "kind": "subject_initiative",
            "time": time.time(),
            "text": text,
            "why": goal.get("text"),
            "goal_id": goal.get("goal_id"),
            "evidence": evidence,
            "unresolved": [q.get("question") for q in pending if q.get("question")][-5:],
            "status": record.get("status"),
        }
        events = list(state.self_state.get("subject_events") or [])
        events.append(experience)
        state.self_state["subject_events"] = events[-100:]
        message = {
            "message_id": "proactive_" + uuid.uuid4().hex[:10],
            "experience_id": experience_id,
            "time": experience["time"],
            "role": "subject",
            "text": text,
            "source": source,
            "llm_request_id": (getattr(self, "_proactive_request_id", None)
                               if "llm" in source else None),
            "goal_id": goal.get("goal_id"),
            "goal_kind": goal.get("kind"),
            "status": record.get("status"),
            "value": round(value, 3),
            "evidence": evidence,
            "read": False,
        }
        outbox = list(state.self_state.get("proactive_outbox") or [])
        outbox.append(message)
        state.self_state["proactive_outbox"] = outbox[-30:]
        state.self_state["proactive_topics"] = (seen_topics + [topic_key])[-100:]
        state.self_state["proactive_unread"] = int(
            state.self_state.get("proactive_unread") or 0) + 1
        state.self_state["last_proactive"] = message
        state.self_state["active_initiative"] = {
            "message_id": message["message_id"],
            "experience_id": experience_id,
            "thought_id": (record.get("goal") or {}).get("goal_id"),
            "goal_id": goal.get("goal_id"),
            "kind": goal.get("kind"),
            "text": text,
            "why": goal.get("text"),
            "evidence": evidence,
            "unresolved": experience["unresolved"],
            "time": experience["time"],
        }
        self.memory.add(
            f"[主动交流] 我对用户说：{text} 原因：{goal.get('text') or ''} "
            f"证据：{json.dumps(evidence, ensure_ascii=False)} "
            f"未完成：{json.dumps(experience['unresolved'], ensure_ascii=False)}",
            kind="episodic", source="model", status="model_inferred",
            importance=0.65, subject_key="主体主动交流")
        try:
            self.runtime.store.add_message(
                "unified", "assistant", text, "subject_initiative",
                {"step": state.step, "proactive": True,
                 "experience_id": experience_id, "evidence": evidence})
        except Exception:
            pass
        return message

    def _self_event_answer(self, text: str) -> str | None:
        markers = ("主动", "上次", "告诉我", "说过", "为什么提起", "没解决", "还有什么")
        if not any(m in text for m in markers) or self.unified is None:
            return None
        events = self.unified.self_state.get("subject_events") or []
        if not events:
            return None
        e = events[-1]
        evidence = e.get("evidence") or {}
        if evidence.get("missing"):
            evidence_text = ("原始证据链为空；只能确认 goal_id/pair="
                             + str(evidence.get("pair") or e.get("goal_id") or ""))
        else:
            evidence_text = json.dumps(evidence, ensure_ascii=False)
        unresolved = e.get("unresolved") or []
        return (
            "我上次主动说的是：" + str(e.get("text") or "") + "\n"
            + "当时提起的原因：" + str(e.get("why") or e.get("goal_kind") or "") + "\n"
            + "依据：" + evidence_text + "\n"
            + "尚未解决：" + ("；".join(str(x) for x in unresolved)
                              if unresolved else "没有记录到未完成项")
        )

    def _inject_subject_event_context(self, session: str) -> None:
        """Make the latest self-initiated event retrievable in any chat session."""
        if self.unified is None:
            return
        events = self.unified.self_state.get("subject_events") or []
        if not events:
            # Old outbox entries predate subject_events; preserve them as actual
            # historic events without inventing evidence.
            for msg in (self.unified.self_state.get("proactive_outbox") or []):
                evidence = dict(msg.get("evidence") or {})
                goal_id = str(msg.get("goal_id") or "")
                if not evidence and ":" in goal_id:
                    evidence = {"pair": goal_id.split(":", 1)[1],
                                "source": "goal_id",
                                "missing": ["original result evidence was empty"]}
                events.append({
                    "experience_id": "sx_legacy_" + str(msg.get("message_id") or ""),
                    "kind": "subject_initiative",
                    "time": msg.get("time"),
                    "text": msg.get("text"),
                    "why": msg.get("goal_kind"),
                    "goal_id": goal_id,
                    "evidence": evidence,
                    "unresolved": [q.get("question") for q in
                                   (self.unified.self_state.get("pending_learning_questions") or [])
                                   if q.get("question")][-5:],
                    "status": msg.get("status"),
                    "legacy": True,
                })
            if events:
                self.unified.self_state["subject_events"] = events[-100:]
        if not events:
            return
        active = self.unified.self_state.get("active_initiative") or {}
        if active.get("message_id"):
            latest = dict(active)
        else:
            latest = events[-1]
            self.unified.self_state["active_initiative"] = {
                "message_id": latest.get("message_id"),
                "experience_id": latest.get("experience_id"),
                "goal_id": latest.get("goal_id"),
                "kind": latest.get("kind"),
                "text": latest.get("text"),
                "why": latest.get("why"),
                "evidence": latest.get("evidence") or {},
                "unresolved": latest.get("unresolved") or [],
                "time": latest.get("time"),
            }
        try:
            history = self.runtime.store.history(session, limit=200)
        except Exception:
            return
        marker = "[主动经历 " + str(latest.get("message_id") or "") + "]"
        if any(str(m.get("source")) == "subject_event_context"
               and marker in str(m.get("text")) for m in history):
            return
        text = (
            marker + " 我曾主动告诉用户："
            + str(latest.get("text") or "")
            + " 为什么提起：" + str(latest.get("why") or "")
            + " 依据：" + json.dumps(latest.get("evidence") or {}, ensure_ascii=False)
            + " 尚未解决：" + json.dumps(latest.get("unresolved") or [], ensure_ascii=False)
        )
        self.runtime.store.add_message(
            session, "assistant", text, "subject_event_context",
            {"experience_id": latest.get("experience_id"),
             "proactive": True})
        if hasattr(self.language, "subject_event_context"):
            self.language.subject_event_context = text

    def _initiative_subject_decision(self, message: dict[str, Any], text: str) -> dict[str, Any]:
        """The Subject decides what this user turn is asking and how to answer.

        This runs before Qwen. It is deliberately not a topic script: the
        decision is derived from the user's sentence and the Subject's affect.
        """
        evidence = dict(message.get("evidence") or {})
        components = [str(x) for x in (evidence.get("components") or []) if x]
        questions = [str(x) for x in (evidence.get("questions") or []) if x]
        affect = self.unified.affect_state.to_dict() if self.unified is not None else {}
        fatigue = float(affect.get("fatigue", 0.0))
        curiosity = float(affect.get("curiosity", 0.0))
        stress = float(affect.get("stress_load", 0.0))
        from .prospection import bank
        forecast = bank(self.unified).get("last",{}).get("selected",{})
        relevant = [q for q in questions+components
                    if any(text[i:i+2] in q for i in range(len(text)-1))]
        return dict(mode="old_topic" if relevant else "new_topic", choice="respond",
                    statement="；".join(relevant) or str(message.get("why") or message.get("text") or ""),
                    attitude="", old_topic_relevant=bool(relevant), components=components,
                    questions=questions, question_ids=evidence.get("question_ids",[]),
                    uncertainty=forecast.get("uncertainty"), new_information=text)

    def initiative_turn(self, message: dict[str, Any], text: str,
                        conversation_id: str) -> dict[str, Any]:
        """Answer one turn inside the exact initiative window.

        The message is passed explicitly; global active_initiative may change
        while the window is open and must not decide which topic is answered.
        """
        if self.unified is None:
            raise RuntimeError("unified subject unavailable")
        self.record_user_experience(text)
        evidence = dict(message.get("evidence") or {})
        subject_intent = self._initiative_subject_decision(message, text)
        subject_intent.update({
            "message_id": message.get("message_id"),
            "conversation_id": conversation_id,
        })
        convs = self.unified.self_state.setdefault("initiative_conversations", {})
        conv = convs.setdefault(conversation_id, {
            "message_id": message.get("message_id"),
            "thought_id": message.get("goal_id"),
            "experience_id": message.get("experience_id"),
            "turn": 0,
            "history": [],
        })
        if conv.get("message_id") != message.get("message_id"):
            raise ValueError("conversation does not belong to this message")
        history = list(conv.get("history") or [])
        self._initiative_history = list(history)
        mode = subject_intent["mode"]
        background = json.dumps(evidence if subject_intent["old_topic_relevant"] else {},ensure_ascii=False)
        prompt = (
            "用户刚说：" + text + "\n"
            "主体已经决定怎么回应：" + str(subject_intent.get("statement") or "") + "\n"
            "主体的态度：" + str(subject_intent.get("attitude") or "") + "\n"
            + background + "\n"
            "此前同一窗口对话（只用接得上的一点）：" +
            json.dumps(history[-4:], ensure_ascii=False) + "\n"
            "只把主体这个决定用日常中文说出来。先直接回答用户最新一句；"
            "一两句能说清就收住，最多三句。不要复述用户的问题，不要解释"
            "“主体意图/证据链”，不要列编号、粗体或报告，也不要每句都反问。"
        )
        language = getattr(self, "language", None)
        engine = getattr(language, "engine", None) if language is not None else None
        if engine is None or not hasattr(engine, "complete"):
            raise RuntimeError("local Qwen engine unavailable")
        messages = [
            {"role": "system", "content":
             "你是 CHRISTUS 的表达层，不是分析报告生成器。主体已经作出回应决定；"
             "你只把它说成自然、简短的中文，不换题，不编造，不添加人格台词。"},
            {"role": "user", "content": prompt},
        ]
        request_id = "llmreq_" + uuid.uuid4().hex[:12]
        max_tokens = 120 if mode == "willingness" else 200
        raw = engine.complete(messages, json_mode=False, max_tokens=max_tokens,
                              temperature=0.5, timeout=90)
        reply = str(raw or "").strip()
        if not reply:
            raise RuntimeError("Qwen returned empty initiative reply")
        if hasattr(language, "_audit_llm"):
            language._audit_llm(request_id, "ok", messages, reply)
        history.append({"role": "user", "text": text})
        history.append({"role": "assistant", "text": reply})
        conv["history"] = history[-40:]
        conv["turn"] = int(conv.get("turn") or 0) + 1
        conv["updated_at"] = time.time()
        self._initiative_request_id = request_id
        self._update_social_loop_from_reply(message, text, reply)
        from .prospection import relationships, bank
        relationships(self)
        from preprocessing.text_features import encode, intent_from_text, emotion_from_text
        self.runtime.adapter.step_turn(dict(speaker="user", text=text, intent=intent_from_text(text),
                                            emotion=emotion_from_text(text)), encode(text,str(message.get("text",""))))
        self.unified.step = self.runtime.adapter.subject.clock.step
        self.appraise_social_event(event_id=request_id, note="linked reply",
            information_gain=1/(1+conv["turn"]), social_feedback=bank(self.unified)["reciprocity"],
            basis={"message_id":message.get("message_id"),"source":"reply, truth unverified"})
        self.memory.add(text, kind="episodic", source="user",
                        status="user_reported", importance=0.5)
        self.memory.add(reply, kind="episodic", source="model",
                        status="model_inferred", importance=0.6,
                        subject_key="主体主动交流回应")
        return {
            "reply": reply,
            "message_id": message.get("message_id"),
            "conversation_id": conversation_id,
            "thought_id": message.get("goal_id"),
            "experience_id": message.get("experience_id"),
            "subject_intent": subject_intent,
            "turn": conv["turn"],
            "llm_request_id": request_id,
            "source": "initiative_qwen",
        }

    def _answer_active_initiative(self, text: str) -> str:
        """Subject replies to the user in the context of its own initiative."""
        active = self.unified.self_state.get("active_initiative") or {}
        if not active:
            return ""
        self._initiative_history.append({"role": "user", "text": text})
        context = (
            "你刚才主动告诉用户：\n" + str(active.get("text") or "") + "\n"
            "你发起它的原因：" + str(active.get("why") or "") + "\n"
            "你实际使用的依据：" + json.dumps(active.get("evidence") or {}, ensure_ascii=False) + "\n"
            "现在用户回复：" + text + "\n"
            "请用第一人称直接回应。必须具体提到你刚才说的对象或问题，"
            "说明你目前能确定什么、还缺什么证据；不要泛泛谈 AI 或开放问题。"
            "如果用户补充了新信息，要明确它改变了哪一个判断或下一步。"
        )
        language = getattr(self, "language", None)
        engine = getattr(language, "engine", None) if language is not None else None
        if engine is None or not hasattr(engine, "complete"):
            return ""
        messages = [
            {"role": "system", "content":
             "你是 CHRISTUS 的本地表达层。主体已经形成具体意图；你只负责把它说清楚，"
             "不要改换话题，不要声称自己是另一个 AI，不要编造未给出的证据。"},
            {"role": "user", "content": context},
        ]
        request_id = "llmreq_" + uuid.uuid4().hex[:12]
        raw = engine.complete(messages, json_mode=False, max_tokens=220,
                              temperature=0.5, timeout=60)
        reply = str(raw or "").strip()
        if not reply:
            return ""
        self._initiative_history.append({"role": "assistant", "text": reply})
        if hasattr(language, "_audit_llm"):
            language._audit_llm(request_id, "ok", messages, reply)
        self._initiative_request_id = request_id
        return reply[:500]

    def turn(self, text: str, session: str, *, answer_to: str | None = None,
             confirm_answer: bool = False, internal: bool = False) -> dict[str, Any]:
        before = self.runtime.public_state()
        feedback_experience = None
        confirmation_requested = False
        if self.active is not None and answer_to:
            pending = self.active.get(answer_to)
            if pending is None:
                raise KeyError(answer_to)
            if confirm_answer:
                if pending.state == "open":
                    self.active.submit_answer(answer_to, text)
                feedback_experience = self.active.confirm_answer(answer_to, text)
            else:
                self.active.submit_answer(answer_to, text)
                confirmation_requested = True
        self.language.last_proposal = None
        if self.unified is None:
            self.unified = UnifiedSubjectState(
                subject_id=str(before.get("subject_id") or "unknown"),
                step=int(before.get("step") or 0),
                legacy_affect={k: float(v) for k, v in (before.get("affect") or {}).items()},
                affect_source=self.affect_mode)
        self.unified.step = int(before.get("step") or 0)
        self._inject_subject_event_context(session)
        if not internal:
            self.record_user_experience(text)
        if (self.unified.self_state.get("active_initiative")
                and not internal and session == "unified"):
            initiative_reply = self._answer_active_initiative(text)
            if initiative_reply:
                self.runtime.store.add_message(session, "user", text, "human", before)
                self.runtime.store.add_message(
                    session, "assistant", initiative_reply, "initiative_qwen", before)
                self.memory.add(text, kind="episodic", source="user",
                                status="user_reported", importance=0.5)
                self.memory.add(initiative_reply, kind="episodic", source="model",
                                status="model_inferred", importance=0.6,
                                subject_key="主体主动交流回应")
                return {
                    "reply": initiative_reply,
                    "source": "initiative_qwen",
                    "proposal": None,
                    "action": None,
                    "memory_ids": [],
                    "state": before,
                    "event_id": "initiative:" + str(
                        self.unified.self_state.get("active_initiative", {})
                        .get("message_id") or ""),
                    "feedback_experience": None,
                    "desktop_contact": False,
                    "confirmation_requested": False,
                    "pending_question": None,
                    "pending_id": None,
                    "citations": [],
                    "llm_request_id": getattr(self, "_initiative_request_id", None),
                }
        name_reply = self._world_name_command(text)
        if name_reply:
            self.runtime.store.add_message(session, "user", text, "human", before)
            self.runtime.store.add_message(
                session, "assistant", name_reply, "subject_world_naming", before)
            self.memory.add(text, kind="episodic", source="user",
                            status="user_reported", importance=0.5)
            self.memory.add(name_reply, kind="episodic", source="subject",
                            status="directly_observed", importance=0.6,
                            subject_key="对象命名")
            return {
                "reply": name_reply, "source": "subject_world_naming",
                "proposal": None, "action": None, "memory_ids": [],
                "state": before,
                "event_id": "world_naming:" + str(
                    (self.unified.self_state.get("object_world") or {})
                    .get("session", {}).get("session_id") or ""),
                "feedback_experience": None, "desktop_contact": False,
                "confirmation_requested": False, "pending_question": None,
                "pending_id": None, "citations": [],
                "llm_request_id": None,
            }
        event_reply = self._self_event_answer(text)
        if event_reply:
            self.runtime.store.add_message(session, "user", text, "human", before)
            self.runtime.store.add_message(
                session, "assistant", event_reply, "subject_event_store", before)
            self.memory.add(
                text, kind="episodic", source="user", status="user_reported",
                importance=0.5)
            self.memory.add(
                event_reply, kind="episodic", source="model",
                status="model_inferred", importance=0.6,
                subject_key="主体主动交流回忆")
            return {
                "reply": event_reply,
                "source": "subject_event_store",
                "proposal": None,
                "action": None,
                "memory_ids": [],
                "state": before,
                "event_id": "subject_event:" + str(
                    (self.unified.self_state.get("subject_events") or [{}])[-1]
                    .get("experience_id") or ""),
                "feedback_experience": None,
                "desktop_contact": False,
                "confirmation_requested": False,
                "pending_question": None,
                "pending_id": None,
                "citations": [],
            }
        self._turn_affect = self._affect_for_decision(before)
        expectation_id = f"{session}:{before.get('step')}:{uuid.uuid4().hex[:6]}"
        # The expectation must be a real prediction, otherwise surprise is
        # identically zero and appraisal carries no information.  It is the
        # running estimate of how productive this kind of turn has been.
        prior_success = float(self.unified.self_state.get("outcome_prior") or 0.55)
        expectation = Expectation(
            event_id=expectation_id,
            expected_outcome=round(prior_success, 6),
            expected_success=prior_success,
            goal_importance=0.7,
            confidence=0.7,
        )
        self.unified.expectations.append({
            "expectation_id": expectation_id, "event_id": expectation_id,
            "expected_success": expectation.expected_success,
            "goal_importance": expectation.goal_importance,
            "created_at": expectation.created_at,
        })
        self.unified.expectations = self.unified.expectations[-20:]
        turn_start = time.time()
        out = self.runtime.chat(text, session_id=session, user_id="hybrid-loop",
                                decision_hook=self._decide)
        proposal = self.language.last_proposal
        retrieved = getattr(self, "_last_retrieval", None) or self.memory.retrieve(text, k=3)
        uncertainty = proposal.response.uncertainty if proposal else 0.5
        goal_state = {**before, "affect": self._turn_affect}
        if internal:
            goal = self.recall_evidence_route(retrieved, proposal, uncertainty)
        else:
            goal = self.goals.select(
                state=goal_state,
                candidate_goals=proposal.response.candidate_goals if proposal else [],
                memories=retrieved, uncertainty=uncertainty, text=text)
        candidates = [goal.action_hint]
        decisions = self.arbitrator.evaluate(
            candidates, permissions={"dialogue", "ask", "observe", "memory_read"})
        chosen = next((d for d in decisions if d.allowed), None)
        result = self.executor.execute(chosen, proposal, out["reply"])

        memory_ids: list[str] = []
        if internal:
            # Internal reflection is a hypothesis, never a user fact.
            memory_ids.append(self.memory.add(
                text, kind="episodic", source="model", status="hypothesis",
                importance=0.3))
        else:
            memory_ids.append(self.memory.add(
                text, kind="episodic", source="user", status="user_reported",
                importance=0.5))
        if proposal:
            for staged in proposal.memory:
                if staged.status == "rejected_no_evidence":
                    continue
                memory_ids.append(self.memory.add(
                    staged.text, kind="semantic", source="model",
                    status="model_inferred", evidence_ids=[]))

        after = self.runtime.public_state()
        reply_text = str(out.get("reply") or "")
        if reply_text.strip():
            memory_ids.append(self.memory.add(
                reply_text, kind="episodic", source="model",
                status="model_inferred", importance=0.6,
                subject_key="主体回答"))
            self._ingest_followup_question(reply_text, text)
        self._evaluate_knowledge_uses(text, reply_text, turn_start, expectation_id)
        refusal = any(word in reply_text for word in _REFUSAL)
        structural = 0
        if proposal is not None:
            structural = len([s for s in proposal.memory
                              if s.status != "rejected_no_evidence"])
        # A turn only counts as successful if it produced a grounded answer
        # rather than a refusal.  `bool(reply)` was always true (the local
        # fallback always returns text), which made every outcome a success and
        # pinned goal_congruence to +1.
        success = bool(reply_text.strip()) and not refusal
        novelty = _novelty(reply_text, [str(m.get("text") or "") for m in retrieved])
        if refusal or not success:
            information_gain = 0.0
        else:
            information_gain = round(min(1.0, 0.70 * novelty
                                         + 0.30 * min(1.0, structural / 3.0)), 6)
        llm_called = bool(((out.get("executive") or {}).get("decision") or {})
                          .get("language_mode") == "llm")
        outcome = Outcome(
            event_id=expectation_id,
            actual_outcome=1.0 if success else 0.0,
            success=success,
            actual_cost=0.35 if llm_called else 0.10,
            information_gain=information_gain,
            social_feedback=0.0,
            controllability=0.7 if success else 0.3,
            uncertainty=uncertainty,
        )
        appraisal = appraise(
            expectation, outcome, self.unified.need_state.deficits(),
            history_similarity=min(1.0, len(retrieved) / 3.0),
            history_success=1.0 if success else 0.0,
        )
        self.unified.need_state.update(
            info_gain=outcome.information_gain,
            goal_progress=1.0 if success else 0.0,
            resource_cost=outcome.actual_cost,
            social_feedback=outcome.social_feedback,
            conflict=0.0,
        )
        self.unified.affect_state.update(appraisal)
        # Adaptive prior: next expectation is a blend of the old one and what
        # actually happened, so surprise stays informative over time.
        self.unified.self_state["outcome_prior"] = round(
            0.80 * prior_success + 0.20 * outcome.actual_outcome, 6)
        self.unified.self_state["last_outcome"] = {
            "success": success, "refusal": refusal, "novelty": novelty,
            "information_gain": information_gain, "cost": outcome.actual_cost,
            "llm_called": llm_called, "goal": goal.selected,
        }
        self.unified.legacy_affect = {k: float(v) for k, v in
                                      (after.get("affect") or {}).items()}
        self.unified.affect_source = self.affect_mode
        self.unified.active_goals = [goal.selected] + [
            g for g in self.unified.active_goals if g != goal.selected][:4]
        self.unified.memory_references = [m["memory_id"] for m in retrieved]
        bundle = getattr(self, "_last_evidence", None)
        if bundle is not None:
            self.unified.self_state["last_evidence"] = {
                "query_type": bundle.query_type,
                "items": [{"memory_id": i.memory_id, "status": i.status,
                           "subject": i.subject_key, "meta": i.meta}
                          for i in bundle.items],
                "conflicts": len(bundle.conflicts),
            }
        self.unified.appraisal_history.append({
            "event_id": expectation_id, "observation": text, "goal": goal.selected,
            "appraisal": appraisal.to_dict(),
            "outcome": {"success": success, "information_gain": outcome.information_gain},
        })
        self.unified.appraisal_history = self.unified.appraisal_history[-50:]
        self.unified.pending_questions = ([self.active.latest_pending().question]
                                          if self.active and self.active.latest_pending()
                                          else [])
        self.unified.updated_at = time.time()
        self._last_turn_affect = dict(self._turn_affect)
        if not internal:
            social = list(self.unified.self_state.get("social_history") or [])
            if social and any(w in text for w in ("错了", "不是", "不对", "谢谢", "对，", "没错")):
                social[-1]["feedback"] = text
                social[-1]["feedback_at"] = time.time()
            social.append({
                "turn": after.get("step"), "user_text": text,
                "reply": out.get("reply"), "action": result.get("kind"),
                "executed": bool(result.get("executed")),
                "source": out.get("source"),
                "understanding": proposal.response.interpretation if proposal else None,
                "uncertainty": uncertainty, "feedback": None,
            })
            self.unified.self_state["social_history"] = social[-50:]
            self.unified.self_state["self_observation"] = (
                f"user said: {text[:300]}")
            self.unified.self_state["self_action"] = result.get("kind")
            self.unified.self_state["self_capability"] = (
                "can execute internal dialogue/ask/memory_read"
                if result.get("executed") else "this turn produced no executed internal action")
            if "无法确认" in (out.get("reply") or "") or "不知道" in (out.get("reply") or ""):
                self.unified.self_state["self_limitation"] = (
                    "could not ground this answer; did not fabricate")
            self.unified.self_state["self_feedback"] = social[-1].get("feedback")
        if self.affect_mode == "A2":
            event_affect_after = self.unified.affect_state.to_dict()
        elif self.affect_mode == "A0":
            event_affect_after = {k: 0.0 for k in self.unified.legacy_affect}
        else:
            event_affect_after = self.unified.legacy_affect
        event = ExperienceEvent(
            event_id=f"{session}:{after.get('step')}",
            ts=time.time(),
            source="autonomous-internal" if internal else "hybrid-session",
            provenance=Provenance.MODEL_INFERENCE,
            observation={"text": text},
            prediction={"interpretation": proposal.response.interpretation}
            if proposal else {},
            prediction_confidence=(1.0 - proposal.response.uncertainty) if proposal else None,
            outcome={"reply": out.get("reply"), "source": out.get("source")},
            result={
                "goal": goal.to_dict(),
                "permission": [d.__dict__ for d in decisions],
                "execution": result,
                "executive": out.get("executive") or self.last_executive,
                "llm_called": bool((out.get("executive") or {}).get("decision", {}).get("language_mode") == "llm"),
                "retrieved_memory_ids": [m["memory_id"] for m in retrieved],
                "expectation": {
                    "expectation_id": expectation_id,
                    "expected_success": expectation.expected_success,
                    "goal_importance": expectation.goal_importance,
                },
                "appraisal": appraisal.to_dict(),
                "unified_state": self.unified.to_dict(),
                "need_state": self.unified.need_state.to_dict(),
                "affect_state": self.unified.affect_state.to_dict(),
            },
            affect_before=self._turn_affect,
            affect_after=event_affect_after,
            memory_ids=memory_ids,
            action=goal.selected,
            action_source="GoalSelector",
            uncertainty=uncertainty,
            step=int(after.get("step") or 0),
            parent_event_id=self.last_event_id,
        )
        self.log.record(event)
        self.last_event_id = event.event_id
        contact = None
        if internal and result.get("kind") == "ask" and result.get("questions"):
            port = getattr(self, "contact_port", None)
            if port is not None:
                contact = port("subject-contact-" + self.unified.subject_id, event.event_id,
                               result["questions"][0], [m["memory_id"] for m in retrieved])
        new_pending = None
        if self.active is not None and proposal is not None:
            new_pending = self.active.observe(
                proposal.response, text,
                affect={k: float(v) for k, v in (before.get("affect") or {}).items()},
                event_id=event.event_id,
            )
        return {
            "reply": out.get("reply"),
            "source": out.get("source"),
            "proposal": proposal.to_dict() if proposal else None,
            "action": result,
            "memory_ids": memory_ids,
            "state": after,
            "event_id": event.event_id,
            "citations": out.get("citations", []),
            "feedback_experience": feedback_experience,
            "desktop_contact": contact,
            "confirmation_requested": confirmation_requested,
            "pending_question": new_pending.question if new_pending else None,
            "pending_id": new_pending.pending_id if new_pending else None,
        }
