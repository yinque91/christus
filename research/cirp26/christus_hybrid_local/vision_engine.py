"""Local Qwen3-VL 4B vision engine (llama.cpp mtmd).

The vision engine is deliberately separate from the text engine because the
8 GB GPU cannot hold both.  Caller must stop the text engine first.
"""
from __future__ import annotations

import base64
import json
import subprocess
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

from .engine import DEFAULT_SERVER

DEFAULT_VISION_MODEL = Path(r"RESEARCH_ROOT/Christus_Models\Qwen3-VL-4B-Instruct\Qwen3VL-4B-Instruct-Q4_K_M.gguf")
DEFAULT_MMPROJ = Path(r"RESEARCH_ROOT/Christus_Models\Qwen3-VL-4B-Instruct\mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf")


def free_gpu_mb() -> int | None:
    """Best-effort free VRAM query; None when nvidia-smi is unavailable."""
    try:
        completed = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5)
        if completed.returncode != 0:
            return None
        line = (completed.stdout or "").strip().splitlines()[0]
        return int(float(line.strip()))
    except Exception:
        return None


class VisionEngine:
    def __init__(self, model: str | Path = DEFAULT_VISION_MODEL,
                 mmproj: str | Path = DEFAULT_MMPROJ,
                 server: str | Path = DEFAULT_SERVER, *,
                 context: int = 4096, n_gpu_layers: int = 99,
                 port: int = 8767, log_path: str | Path | None = None,
                 min_free_mb: int = 3200):
        self.model = Path(model)
        self.mmproj = Path(mmproj)
        self.server = Path(server)
        self.context = int(context)
        self.n_gpu_layers = int(n_gpu_layers)
        self.port = int(port)
        self.min_free_mb = int(min_free_mb)
        self.log_path = Path(log_path) if log_path else Path(
            r"USER_HOME\workspace\.tmp5\christus_vision.log")
        self.process: subprocess.Popen | None = None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self) -> "VisionEngine":
        for path in (self.model, self.mmproj, self.server):
            if not path.is_file():
                raise RuntimeError(f"missing local file: {path}")
        # Refuse to launch a second server on a port that is already serving a
        # vision model.  A duplicate would consume VRAM and leave an orphan.
        try:
            with urlopen(self.url + "/health", timeout=1) as response:
                if response.status == 200:
                    raise RuntimeError(
                        f"vision port {self.port} is already serving; refusing a second server")
        except URLError:
            pass
        free = free_gpu_mb()
        if free is not None and free < self.min_free_mb:
            raise RuntimeError(
                f"insufficient free VRAM for vision model: {free} MiB < "
                f"{self.min_free_mb} MiB required")
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.process = subprocess.Popen(
            [str(self.server), "-m", str(self.model), "--mmproj", str(self.mmproj),
             "--host", "127.0.0.1", "--port", str(self.port),
             "-c", str(self.context), "-np", "1", "-ngl", str(self.n_gpu_layers),
             "--mmproj-offload", "--reasoning", "off", "--no-webui"],
            stdout=open(self.log_path, "wb"), stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                self.close()
                raise RuntimeError(f"vision llama-server exited; see {self.log_path}")
            try:
                with urlopen(self.url + "/health", timeout=2) as response:
                    if response.status == 200:
                        return self
            except (URLError, TimeoutError, OSError):
                time.sleep(1.0)
        self.close()
        raise RuntimeError("vision llama-server health check timed out")

    def analyze(self, image_path: str | Path, prompt: str) -> dict:
        if self.process is None or self.process.poll() is not None:
            raise RuntimeError("vision engine is not running")
        raw = Path(image_path).read_bytes()
        data_url = "data:image/jpeg;base64," + base64.b64encode(raw).decode("ascii")
        body = {
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }],
            "temperature": 0.2,
            "max_tokens": 900,
            "stream": False,
            # The text engine already relies on llama.cpp's JSON mode; the VL
            # endpoint supports the same field and it materially improves
            # structured output.
            "response_format": {"type": "json_object"},
        }
        req = Request(self.url + "/v1/chat/completions",
                      json.dumps(body, ensure_ascii=False).encode("utf-8"),
                      {"Content-Type": "application/json; charset=utf-8"})
        with urlopen(req, timeout=240) as response:
            payload = json.load(response)
        return {"response": str(payload["choices"][0]["message"]["content"]),
                "model": self.model.name, "mmproj": self.mmproj.name}

    def close(self) -> None:
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
        self.process = None
