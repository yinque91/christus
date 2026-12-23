"""OpenAI-compatible local LLM engine (LM Studio / llama-server).

This avoids launching a second GPU model when the user already has one loaded.
"""
from __future__ import annotations

import json
import os
import urllib.request


class ExternalLLMEngine:
    name = "external-openai-compatible"

    def __init__(self, url: str | None = None, model: str | None = None):
        self.url = (url or os.environ.get(
            "CHRISTUS_EXTERNAL_LLM_URL",
            "http://127.0.0.1:65373/v1/chat/completions"))
        self.model = model or os.environ.get("CHRISTUS_EXTERNAL_LLM_MODEL", "local-model")
        self.requests = 0
        self.started_at = 0.0
        self.process = None

    def _post(self, messages, *, json_mode=False, temperature=0.6,
              max_tokens=512, timeout=240.0):
        body = {"model": self.model, "messages": messages,
                "temperature": temperature, "max_tokens": max_tokens}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        req = urllib.request.Request(
            self.url, data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        self.requests += 1
        return str(((data.get("choices") or [{}])[0].get("message") or {})
                   .get("content") or "")

    def complete(self, messages, *, json_mode=False, temperature=0.6,
                 max_tokens=512, timeout=240.0, seed=42):
        return self._post(messages, json_mode=json_mode,
                          temperature=temperature, max_tokens=max_tokens,
                          timeout=timeout)

    def complete_json(self, messages, **kwargs):
        content = self._post(messages, json_mode=True,
                             temperature=kwargs.get("temperature", 0.4),
                             max_tokens=kwargs.get("max_tokens", 512),
                             timeout=kwargs.get("timeout", 240.0))
        content = content.strip()
        if content.startswith("```"):
            content = content.strip("`")
            if content.startswith("json"):
                content = content[4:]
        data = json.loads(content)
        if not isinstance(data, dict):
            raise ValueError("model did not return a JSON object")
        return data

    def start(self):
        return self

    def close(self):
        return None

    def status(self):
        return {"name": self.name, "url": self.url, "model": self.model,
                "running": True, "requests": self.requests}
