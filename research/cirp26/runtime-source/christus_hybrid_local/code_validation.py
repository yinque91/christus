"""Static code validation for LLM-generated snippets.

This does not execute code. It only checks Python syntax and extracts the first
fenced block / definition, so invalid output is reported instead of accepted.
"""
from __future__ import annotations

import ast
import re
from typing import Any


def extract_code(text: str) -> str:
    fenced = re.findall(r"```(?:python)?\s*(.*?)```", text or "", re.S)
    if fenced:
        return fenced[0].strip()
    lines = (text or "").splitlines()
    start = next((i for i, line in enumerate(lines)
                  if line.lstrip().startswith(("def ", "class ", "import ", "from "))), None)
    return "\n".join(lines[start:]).strip() if start is not None else (text or "").strip()


def validate_python(text: str) -> dict[str, Any]:
    code = extract_code(text)
    if not code:
        return {"ok": False, "error": "empty code", "line": None, "code": code}
    try:
        ast.parse(code)
    except SyntaxError as error:
        return {"ok": False, "error": str(error.msg), "line": error.lineno,
                "code": code}
    return {"ok": True, "error": None, "line": None, "code": code}
