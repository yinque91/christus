"""Parse a natural-language / Markdown general-knowledge answer.

The parser is deliberately conservative: headings and list markers are never
attributes.  Every accepted item keeps the source span that it came from.
"""
from __future__ import annotations

import re

_HEADING = re.compile(r"^\s*(?:\*\*)?\s*(?:#{1,6}\s*)?(?:[-*+]\s*)?(.+?)\s*(?:\*\*)?\s*[：:]?\s*$")
_MARKER = re.compile(r"^\s*(?:[-*+]\s+|\d+[.)]\s+)")


def _clean(line: str) -> str:
    line = line.replace("**", "").replace("`", "").strip()
    line = _MARKER.sub("", line).strip()
    return line


def _section_of(line: str) -> str | None:
    s = line.replace("**", "").strip().rstrip("：:")
    if not s or len(s) > 40:
        return None
    if any(k in s for k in ("定义", "含义")):
        return "definition"
    if any(k in s for k in ("主要属性", "核心属性", "属性")):
        return "attributes"
    if any(k in s for k in ("关系", "关联")):
        return "relations"
    if any(k in s for k in ("适用条件", "条件", "边界")):
        return "conditions"
    if any(k in s for k in ("例子", "示例")):
        return "examples"
    if any(k in s for k in ("反例", "反证")):
        return "counterexamples"
    if any(k in s for k in ("不确定", "尚未", "未解决")):
        return "unresolved"
    if any(k in s for k in ("类别", "类型")):
        return "category"
    return None


def parse_answer(text: str) -> dict:
    text = text or ""
    text = re.sub(r"```(?:json|markdown|md)?", "", text)
    text = text.replace("```", "")
    lines = text.splitlines()
    section = "definition"
    result = {"definition": "", "attributes": [], "relations": [],
              "conditions": [], "examples": [], "counterexamples": [],
              "unresolved": [], "category": []}
    for raw in lines:
        if not raw.strip():
            continue
        clean = _clean(raw)
        if not clean:
            continue
        sec = _section_of(raw)
        if sec is not None:
            section = sec
            continue
        span = raw.strip()
        if section == "definition":
            if len(clean) >= 12 and not _section_of(clean):
                result["definition"] = (result["definition"] + " " + clean).strip()
            continue
        if section == "attributes":
            if "：" in clean or ":" in clean:
                name, desc = re.split(r"[：:]", clean, maxsplit=1)
                if 2 <= len(name.strip()) <= 40 and len(desc.strip()) >= 8:
                    result["attributes"].append({
                        "attribute_name": name.strip(),
                        "description": desc.strip(),
                        "source_span": span,
                    })
            continue
        if section == "relations":
            if "：" in clean or ":" in clean:
                left, right = re.split(r"[：:]", clean, maxsplit=1)
                subtype = ""
                m = re.search(r"属于(.+?)关系", right)
                if m:
                    subtype = m.group(1).strip()
                if 2 <= len(left.strip()) <= 80 and len(right.strip()) >= 6:
                    result["relations"].append({
                        "object": left.strip(),
                        "relation_type": subtype or "相关",
                        "description": right.strip(),
                        "direction": "subject->object",
                        "source_span": span,
                    })
            continue
        if section in ("conditions", "examples", "counterexamples", "unresolved", "category"):
            if len(clean) >= 8:
                result[section].append({"text": clean, "source_span": span})
    return result
