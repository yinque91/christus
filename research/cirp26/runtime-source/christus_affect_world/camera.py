"""Opt-in, local-only camera boundary.

No capture is possible without `authorized=True`. Raw frames are never written
to disk by this module: the adapter path keeps them in memory; the Windows
Camera-app fallback uses a temporary file and deletes it immediately.

This module does not classify anything. Semantics belong to vision.py, and a
missing model must return no detections rather than invented labels.
"""
from __future__ import annotations

import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class CameraUnavailable(RuntimeError):
    """No usable camera backend (e.g. cv2 missing) and no fallback allowed."""


@dataclass
class Frame:
    ts: float
    width: int
    height: int
    data: Any
    source: str
    provenance: str = "direct_observation"
    meta: dict[str, Any] = field(default_factory=dict)


class CameraSensor:
    """Read-only camera with pause/resume/close and an explicit consent gate."""

    def __init__(self, adapter: Any | None = None, screen_capture: Any | None = None):
        self._adapter = adapter
        self._screen_capture = screen_capture
        self._mode: str | None = None
        self._paused = False
        self.frames_read = 0
        self.errors = 0
        self.index = -1

    def enumerate(self, *, authorized: bool, max_index: int = 6) -> list[Any]:
        if not authorized:
            raise PermissionError("camera enumeration requires explicit user authorization")
        adapter = self._adapter
        if adapter is None:
            try:
                from wphr.sensors.camera import CameraAdapter
                adapter = CameraAdapter()
            except Exception as error:  # cv2 missing, import path missing
                raise CameraUnavailable(f"camera adapter unavailable: {error}") from error
        return list(adapter.enumerate(max_index))

    def start(self, *, authorized: bool, index: int = 0, width: int = 320,
              height: int = 240, fps: int = 15,
              allow_screen_fallback: bool = False) -> "CameraSensor":
        if not authorized:
            raise PermissionError("camera access requires explicit user authorization")
        if self._mode is not None:
            return self
        adapter = self._adapter
        if adapter is None:
            try:
                from wphr.sensors.camera import CameraAdapter
                adapter = CameraAdapter()
            except Exception as error:
                if not allow_screen_fallback:
                    raise CameraUnavailable(
                        "cv2 is not installed; install opencv-python-headless or "
                        "enable the Windows Camera-app fallback"
                    ) from error
                adapter = None
        if adapter is not None:
            try:
                opened = adapter.open(index, width=width, height=height, fps=fps,
                                      authorized=True)
            except TypeError:
                opened = adapter.open(index, authorized=True)
            except Exception as error:
                if not allow_screen_fallback:
                    raise CameraUnavailable(f"camera open failed: {error}") from error
                adapter = None
                opened = False
            if adapter is not None:
                if opened:
                    self._adapter = adapter
                    self._mode = "adapter"
                    self.index = index
                    return self
                if not allow_screen_fallback:
                    raise CameraUnavailable(f"camera {index} did not open")
                adapter = None
        if not allow_screen_fallback:
            raise CameraUnavailable("no camera backend")
        if self._screen_capture is None:
            try:
                from wphr.sensors.camera_screen import capture as screen_capture
                self._screen_capture = screen_capture
            except Exception as error:
                raise CameraUnavailable(f"screen camera fallback unavailable: {error}") from error
        self._mode = "screen"
        self.index = -1
        return self

    def read(self) -> Frame | None:
        if self._mode is None or self._paused:
            return None
        if self._mode == "adapter":
            frame = self._adapter.read()
            if frame is None:
                self.errors += 1
                return None
            self.frames_read += 1
            shape = getattr(frame, "shape", (0, 0, 0))
            return Frame(ts=time.time(), width=int(shape[1]) if len(shape) > 1 else 0,
                         height=int(shape[0]) if shape else 0, data=frame,
                         source="camera", meta={"mode": "adapter", "index": self.index})
        # Screen fallback: capture to a temp file, read it, delete it at once.
        self._ensure_screen()
        tmp = Path(tempfile.mkstemp(suffix=".png", prefix="aw01_frame_")[1])
        try:
            meta = self._screen_capture(str(tmp))
            if not isinstance(meta, dict) or not meta.get("ok"):
                self.errors += 1
                return None
            from PIL import Image
            import numpy as np
            image = Image.open(tmp).convert("RGB")
            array = np.asarray(image)
            self.frames_read += 1
            return Frame(ts=time.time(), width=image.width, height=image.height,
                         data=array, source="camera_screen",
                         meta={"mode": "screen", "capture": meta})
        except Exception:
            self.errors += 1
            return None
        finally:
            for leftover in (tmp, tmp.with_suffix(".json")):
                try:
                    leftover.unlink(missing_ok=True)
                except Exception:
                    pass

    def _ensure_screen(self) -> None:
        if self._screen_capture is None:
            from wphr.sensors.camera_screen import capture as screen_capture
            self._screen_capture = screen_capture

    def pause(self) -> None:
        self._paused = True
        if self._mode == "adapter" and hasattr(self._adapter, "pause"):
            self._adapter.pause()

    def resume(self) -> None:
        self._paused = False
        if self._mode == "adapter" and hasattr(self._adapter, "resume"):
            self._adapter.resume()

    def stop(self) -> None:
        if self._mode == "adapter" and self._adapter is not None:
            try:
                self._adapter.close()
            except Exception:
                pass
        self._mode = None

    def status(self) -> dict[str, Any]:
        return {
            "mode": self._mode,
            "paused": self._paused,
            "frames_read": self.frames_read,
            "errors": self.errors,
            "raw_frames_persisted": False,
        }
