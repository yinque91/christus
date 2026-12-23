"""On-demand local camera sensor.

This module captures real frames only.  Semantic interpretation is performed by
an optional local Qwen3-VL analyzer in the server; when no analyzer is attached
the sensor must not fabricate object labels.
"""
from __future__ import annotations

import time
import uuid
from pathlib import Path

import cv2
import numpy as np


class VisionSensor:
    def __init__(self, camera_index: int = 0, output_dir: str | Path = "state/observations"):
        self.camera_index = int(camera_index)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.enabled = False
        self.authorized_until = 0.0
        self.frames_remaining = 0
        # A persistent, user-granted standing consent allows the Subject to
        # request one frame when it decides to observe.  It is still bounded:
        # one frame per request, a minimum interval, no recording.
        self.standing_consent = False
        self.min_interval_s = 120.0
        self.max_per_hour = 6
        self.capture_times: list[float] = []
        self.last_capture = 0.0
        self.last = None
        self._last_frame = None

    def status(self) -> dict:
        now = time.time()
        return {"enabled": self.enabled, "camera_index": self.camera_index,
                "authorized_until": self.authorized_until,
                "frames_remaining": self.frames_remaining,
                "standing_consent": bool(self.standing_consent),
                "available": bool(self.enabled or self.standing_consent),
                "min_interval_s": self.min_interval_s,
                "last": self.last, "semantic_model": None,
                "note": ("raw capture only; semantic labels require the "
                         "explicit Qwen3-VL analyzer")}

    def set_standing_consent(self, enabled: bool) -> dict:
        self.standing_consent = bool(enabled)
        return self.status()

    def enable(self, *, seconds: float = 300.0, frames: int = 1) -> dict:
        self.enabled = True
        self.authorized_until = time.time() + float(seconds)
        self.frames_remaining = max(1, int(frames))
        return self.status()

    def disable(self) -> dict:
        self.enabled = False
        self.authorized_until = 0.0
        self.frames_remaining = 0
        return self.status()

    def capture(self) -> dict:
        now = time.time()
        timed = (self.enabled and now <= self.authorized_until
                 and self.frames_remaining > 0)
        standing = bool(self.standing_consent)
        if not (timed or standing):
            raise PermissionError("camera authorization expired or frame budget exhausted")
        if standing and not timed:
            if self.last_capture and now - self.last_capture < self.min_interval_s:
                raise PermissionError(
                    f"standing-consent rate limit: {self.min_interval_s:.0f}s between frames")
            recent = [t for t in self.capture_times if now - t < 3600]
            if len(recent) >= self.max_per_hour:
                raise PermissionError(
                    f"standing-consent hourly limit: {self.max_per_hour} frames/hour")
        cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
        try:
            if not cap.isOpened():
                raise RuntimeError("camera could not be opened")
            ok, frame = cap.read()
            if not ok or frame is None:
                raise RuntimeError("camera read failed")
        finally:
            cap.release()
        ts = time.time()
        name = f"obs_{time.strftime('%Y%m%d_%H%M%S', time.localtime(ts))}_{uuid.uuid4().hex[:6]}.jpg"
        path = self.output_dir / name
        ok, buffer = cv2.imencode(".jpg", frame)
        if not ok:
            raise RuntimeError("JPEG encoding failed")
        path.write_bytes(buffer.tobytes())
        if not path.is_file():
            raise RuntimeError("observation image was not persisted")
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mean_bgr = frame.mean(axis=(0, 1)).tolist()
        motion = 0.0
        if self._last_frame is not None and self._last_frame.shape == frame.shape:
            motion = float(np.mean(cv2.absdiff(gray, self._last_frame)))
        self._last_frame = gray
        if timed:
            self.frames_remaining = max(0, self.frames_remaining - 1)
            if self.frames_remaining == 0:
                self.enabled = False
                self.authorized_until = 0.0
        if standing and not timed:
            self.last_capture = ts
            self.capture_times = [t for t in self.capture_times if ts - t < 3600]
            self.capture_times.append(ts)
        data = {
            "observation_id": "obs_" + uuid.uuid4().hex[:10],
            "timestamp": ts, "path": str(path.resolve()),
            "width": int(frame.shape[1]), "height": int(frame.shape[0]),
            "mean_bgr": [round(float(x), 2) for x in mean_bgr],
            "brightness": round(float(gray.mean()), 2),
            "sharpness": round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2),
            "motion_from_previous": round(motion, 3),
            "semantic_model": None,
            "objects": [],
            "note": "raw direct observation; object semantics require the VL analyzer",
            "standing_consent": bool(standing and not timed),
        }
        self.last = data
        return data
