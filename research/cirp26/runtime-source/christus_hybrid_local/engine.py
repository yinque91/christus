"""Local llama.cpp cognitive engine (no cloud, no API key).

The engine owns one llama-server process. It can switch models by restarting.
`complete_json` is the only path used by the cognitive interface; it always
returns parsed JSON or raises, so a caller can fall back without pretending.
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import time
from pathlib import Path
from typing import Any, Iterator
from urllib.error import URLError
from urllib.request import Request, urlopen

DEFAULT_MODEL = Path(
    r"USER_HOME\workspace\moss\models\Qwen3.5-9B-Q4_K_M.gguf"
)
DEFAULT_SERVER = Path(
    r"USER_HOME\.lmstudio\extensions\backends\llama.cpp-win-x86_64-vulkan-avx2-2.64.0\llama-server.exe"
)


class EngineError(RuntimeError):
    pass


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def parse_json_object(text: str) -> dict[str, Any]:
    text = (text or "").strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:]
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise EngineError("model did not return a JSON object")
    try:
        value = json.loads(text[start:end + 1])
    except json.JSONDecodeError as error:
        raise EngineError(f"invalid JSON from model: {error}") from error
    if not isinstance(value, dict):
        raise EngineError("model JSON is not an object")
    return value


class LocalCognitiveEngine:
    def __init__(self, model: str | Path = DEFAULT_MODEL,
                 server: str | Path = DEFAULT_SERVER, *,
                 context: int = 2048, n_gpu_layers: int = 24,
                 port: int | None = None, log_path: str | Path | None = None):
        self.model = Path(model)
        self.server = Path(server)
        self.context = int(context)
        self.n_gpu_layers = int(n_gpu_layers)
        self.port = int(port) if port else _free_port()
        self.log_path = Path(log_path) if log_path else Path(
            os.environ.get("TEMP", ".")) / "christus_hybrid_llama.log"
        self.process: subprocess.Popen | None = None
        self.started_at = 0.0
        self.requests = 0

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self) -> "LocalCognitiveEngine":
        for path in (self.model, self.server):
            if not path.is_file():
                raise EngineError(f"missing local file: {path}")
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.process = subprocess.Popen(
            [str(self.server), "-m", str(self.model), "--host", "127.0.0.1",
             "--port", str(self.port), "-c", str(self.context), "-np", "1",
             "-ngl", str(self.n_gpu_layers), "--reasoning", "off", "--no-webui"],
            stdout=open(self.log_path, "wb"), stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise EngineError(f"llama-server exited; see {self.log_path}")
            try:
                with urlopen(self.url + "/health", timeout=2) as response:
                    if response.status == 200:
                        self.started_at = time.time()
                        return self
            except (URLError, TimeoutError, OSError):
                time.sleep(1.0)
        self.close()
        raise EngineError("llama-server health check timed out")

    def complete_meta(self, messages: list[dict[str, str]], *, json_mode: bool = True,
                      temperature: float = 0.6, max_tokens: int = 512,
                      timeout: float = 240.0, seed: int = 42) -> dict[str, Any]:
        if self.process is None or self.process.poll() is not None:
            raise EngineError("engine is not running")
        body: dict[str, Any] = {
            "messages": messages,
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
            "seed": int(seed),
            "stream": False,
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        request = Request(
            self.url + "/v1/chat/completions",
            json.dumps(body, ensure_ascii=False).encode("utf-8"),
            {"Content-Type": "application/json; charset=utf-8"},
        )
        self.requests += 1
        try:
            with urlopen(request, timeout=timeout) as response:
                payload = json.load(response)
        except (URLError, TimeoutError, OSError) as error:
            raise EngineError(f"completion failed: {error}") from error
        try:
            choice = payload["choices"][0]
            return {
                "content": str(choice["message"]["content"]),
                "finish_reason": choice.get("finish_reason"),
                "usage": payload.get("usage") or {},
                "context": int(self.context),
                "generation_budget": int(max_tokens),
            }
        except (KeyError, IndexError, TypeError) as error:
            raise EngineError("malformed completion payload") from error

    def complete(self, messages: list[dict[str, str]], *, json_mode: bool = True,
                 temperature: float = 0.6, max_tokens: int = 512,
                 timeout: float = 240.0, seed: int = 42) -> str:
        return str(self.complete_meta(
            messages, json_mode=json_mode, temperature=temperature,
            max_tokens=max_tokens, timeout=timeout, seed=seed)["content"])

    def complete_json(self, messages: list[dict[str, str]], **kwargs: Any) -> dict[str, Any]:
        meta = self.complete_meta(messages, json_mode=True, **kwargs)
        content = str(meta.get("content") or "")
        try:
            return parse_json_object(content)
        except EngineError as error:
            # Record *why* parsing failed.  The 2026-11-28 production failures
            # were JSON objects cut off at the generation budget: the content
            # had an opening brace but no closing one, so the old error text
            # ("did not return a JSON object") pointed at the wrong cause.
            usage = meta.get("usage") or {}
            raise EngineError(
                f"{error} | finish_reason={meta.get('finish_reason')}"
                f" completion_tokens={usage.get('completion_tokens')}"
                f" content_chars={len(content)}"
                f" truncated={meta.get('finish_reason') == 'length'}"
            ) from error

    def stream(self, messages: list[dict[str, str]], *, temperature: float = 0.6,
               max_tokens: int = 512, timeout: float = 240.0) -> Iterator[str]:
        """Yield content deltas from the OpenAI-compatible SSE stream."""
        if self.process is None or self.process.poll() is not None:
            raise EngineError("engine is not running")
        body = {"messages": messages, "temperature": temperature,
                "max_tokens": max_tokens, "stream": True}
        request = Request(
            self.url + "/v1/chat/completions",
            json.dumps(body, ensure_ascii=False).encode("utf-8"),
            {"Content-Type": "application/json; charset=utf-8"},
        )
        self.requests += 1
        with urlopen(request, timeout=timeout) as response:
            for raw in response:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    delta = json.loads(data)["choices"][0]["delta"].get("content", "")
                except (KeyError, IndexError, json.JSONDecodeError):
                    continue
                if delta:
                    yield delta

    def close(self) -> None:
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.process = None

    def status(self) -> dict[str, Any]:
        return {
            "model": str(self.model),
            "port": self.port,
            "pid": None if self.process is None else self.process.pid,
            "running": bool(self.process is not None and self.process.poll() is None),
            "uptime_s": round(time.time() - self.started_at, 1) if self.started_at else 0.0,
            "requests": self.requests,
        }

    def __enter__(self) -> "LocalCognitiveEngine":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.close()
