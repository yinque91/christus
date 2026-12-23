"""Continuous local camera/audio streams.

Streams are explicit, permission-gated, and bounded.  Selected camera keyframes can be saved locally; audio is processed into short segments and never saved raw.
"""
from __future__ import annotations

import queue
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

import numpy as np

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None
try:
    import sounddevice as sd
except Exception:  # pragma: no cover
    sd = None

from .audio import acoustic_features, asr_metadata, prepare_audio


class CameraStream:
    def __init__(self, vision_sensor, *, fps: float = 1.0,
                 max_seconds: float = 120.0, on_keyframe=None,
                 keyframe_cooldown_s: float = 15.0,
                 keyframe_dir: str | Path | None = None):
        self.sensor = vision_sensor
        self.fps = max(0.2, min(5.0, float(fps)))
        self.max_seconds = (0.0 if not max_seconds
                            else max(5.0, min(3600.0, float(max_seconds))))
        self.on_keyframe = on_keyframe
        self.keyframe_cooldown_s = max(2.0, float(keyframe_cooldown_s))
        self.keyframe_dir = Path(keyframe_dir) if keyframe_dir else Path(
            "state/observations/keyframes")
        self.keyframe_buffer: list[dict] = []
        self.keyframe_candidate: dict | None = None
        self.keyframe_candidates = 0
        self.last_keyframe_at = 0.0
        self._track_request = None
        self.tracker = None
        self.track_id = None
        self.track_label = ""
        self.track_entity_hint = ""
        self.track_status = "idle"
        self.track_history: list[dict] = []
        self.track_lost_frames = 0
        self.active = False
        self.session_id = ""
        self.started_at = 0.0
        self.frames = 0
        self.changed_frames = 0
        self.last_motion = 0.0
        self.last_frame_at = 0.0
        self.error = ""
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._frame = None
        self._prev_gray = None
        self._cap = None

    def start_tracking(self, bbox: dict, label: str = "",
                       entity_hint: str = "") -> dict:
        if not self.active:
            raise RuntimeError("camera stream is not active")
        if not all(k in bbox for k in ("x1", "y1", "x2", "y2")):
            raise ValueError("normalized bbox required")
        self._track_request = {"bbox": dict(bbox), "label": label,
                                "entity_hint": entity_hint}
        self.track_status = "requested"
        return {"status": "track_requested", "track_id": self.track_id}

    def stop_tracking(self) -> dict:
        self.tracker = None
        self.track_status = "stopped"
        self._track_request = None
        return {"status": "track_stopped", "track_id": self.track_id}

    def _update_tracker(self, frame, now: float) -> None:
        if self._track_request is not None:
            request = self._track_request
            self._track_request = None
            box = request["bbox"]
            h, w = frame.shape[:2]
            x = int(round(box["x1"] * w))
            y = int(round(box["y1"] * h))
            bw = max(2, int(round((box["x2"] - box["x1"]) * w)))
            bh = max(2, int(round((box["y2"] - box["y1"]) * h)))
            try:
                self.tracker = cv2.TrackerMIL_create()
                self.tracker.init(frame, (x, y, bw, bh))
                self.track_id = "trk_" + uuid.uuid4().hex[:10]
                self.track_label = request.get("label") or ""
                self.track_entity_hint = request.get("entity_hint") or ""
                self.track_status = "visible"
                self.track_history = []
                self.track_lost_frames = 0
            except Exception as exc:
                self.track_status = "lost"
                self.error = f"tracker init failed: {exc}"
            return
        if self.tracker is None:
            return
        try:
            ok, box = self.tracker.update(frame)
        except Exception:
            ok, box = False, None
        if ok:
            x, y, w, h = [float(v) for v in box]
            hframe, wframe = frame.shape[:2]
            record = {"timestamp": now, "frame": self.frames,
                      "bbox": [round(x / wframe, 5), round(y / hframe, 5),
                               round((x + w) / wframe, 5),
                               round((y + h) / hframe, 5)],
                      "center": [round((x + w / 2) / wframe, 5),
                                 round((y + h / 2) / hframe, 5)],
                      "visibility": ("partially_occluded" if w * h < 0.4 * wframe * hframe
                                     else "visible")}
            self.track_history = (self.track_history + [record])[-300:]
            self.track_status = record["visibility"]
            self.track_lost_frames = 0
        else:
            self.track_lost_frames += 1
            self.track_status = "lost" if self.track_lost_frames >= 5 else "unknown"
            self.error = f"tracker lost ({self.track_lost_frames})"

    def start(self) -> dict:
        if cv2 is None:
            raise RuntimeError("OpenCV is not available")
        if not getattr(self.sensor, "standing_consent", False):
            raise PermissionError("camera permission is off")
        if self.active:
            return self.status()
        cap = cv2.VideoCapture(int(getattr(self.sensor, "camera_index", 0)),
                               cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(int(getattr(self.sensor,"camera_index",0)), cv2.CAP_MSMF)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError("camera could not be opened for stream")
        self._cap = cap
        self.active = True
        self.session_id = "cam_" + uuid.uuid4().hex[:10]
        self.started_at = time.time()
        self.frames = 0
        self.changed_frames = 0
        self.error = ""
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name="christus-camera-stream")
        self._thread.start()
        return self.status()

    def _run(self) -> None:
        interval = 1.0 / self.fps
        failures = 0
        while not self._stop.is_set():
            if self.max_seconds > 0 and time.time() - self.started_at >= self.max_seconds:
                break
            ok, frame = self._cap.read()
            if not ok or frame is None:
                failures += 1
                self.error = f"camera read failed ({failures})"
                if failures >= 5:
                    # A transient USB/power event can invalidate the capture
                    # handle.  Reopen once before declaring the stream failed.
                    try:
                        self._cap.release()
                    except Exception:
                        pass
                    self._cap = cv2.VideoCapture(
                        int(getattr(self.sensor, "camera_index", 0)),
                        cv2.CAP_DSHOW)
                    failures = 0
                    if not self._cap.isOpened():
                        self.error = "camera reopen failed"
                        break
                time.sleep(0.3)
                continue
            failures = 0
            self.error = ""
            now = time.time()
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            motion = 0.0
            if self._prev_gray is not None and self._prev_gray.shape == gray.shape:
                motion = float(np.mean(cv2.absdiff(gray, self._prev_gray)))
            self._prev_gray = gray
            self._frame = frame.copy()
            self._update_tracker(frame, now)
            self.frames += 1
            self.last_motion = round(motion, 3)
            self.last_frame_at = now
            if getattr(self, "sample", None) and self.sensor.standing_consent:
                try:
                    self.sample(frame, now, self.frames, self.session_id, motion)
                except Exception as exc:
                    self.sample_error = repr(exc)
            if motion >= 1.0:
                self.changed_frames += 1
            if (motion >= 8.0
                    and now - self.last_keyframe_at >= self.keyframe_cooldown_s):
                self.last_keyframe_at = now
                self.keyframe_candidates += 1
                self.keyframe_dir.mkdir(parents=True, exist_ok=True)
                frame_id = "frame_" + uuid.uuid4().hex[:10]
                image_path = self.keyframe_dir / (
                    "kf_" + time.strftime("%Y%m%d_%H%M%S") + "_" +
                    frame_id[-6:] + ".jpg")
                try:
                    ok, buffer = cv2.imencode(".jpg", frame)
                    if ok:
                        image_path.write_bytes(buffer.tobytes())
                    else:
                        image_path = Path("")
                except Exception:
                    image_path = Path("")
                candidate = {
                    "candidate_id": "kf_" + uuid.uuid4().hex[:8],
                    "frame_id": frame_id,
                    "timestamp": now,
                    "motion": round(motion, 3),
                    "frame_at": self.last_frame_at,
                    "session_id": self.session_id,
                    "image_reference": str(image_path) if image_path else "",
                    "status": "candidate",
                    "expiry": now + 120.0,
                }
                self.keyframe_candidate = candidate
                self.keyframe_buffer = (self.keyframe_buffer + [candidate])[-20:]
                if self.on_keyframe is not None:
                    try:
                        self.on_keyframe(dict(candidate))
                    except Exception as exc:
                        self.error = f"keyframe callback failed: {exc}"
            time.sleep(interval)
        self.active = False
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def stop(self) -> dict:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3)
        self.active = False
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        return self.status()

    def snapshot(self, path: str | Path) -> dict:
        if self._frame is None:
            raise RuntimeError("no frame available")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        ok, buffer = cv2.imencode(".jpg", self._frame)
        if not ok:
            raise RuntimeError("JPEG encoding failed")
        path.write_bytes(buffer.tobytes())
        return {"path": str(path.resolve()), "width": int(self._frame.shape[1]),
                "height": int(self._frame.shape[0]),
                "frame_at": self.last_frame_at,
                "motion": self.last_motion}

    def status(self) -> dict:
        return {"active": bool(self.active), "session_id": self.session_id,
                "fps": self.fps, "max_seconds": self.max_seconds,
                "unlimited": self.max_seconds == 0,
                "frames": self.frames, "changed_frames": self.changed_frames,
                "last_motion": self.last_motion,
                "keyframe_candidate": self.keyframe_candidate,
                "keyframe_candidates": self.keyframe_candidates,
                "keyframe_buffer_size": len(self.keyframe_buffer),
                "track_id": self.track_id,
                "track_label": self.track_label,
                "track_entity_hint": self.track_entity_hint,
                "track_status": self.track_status,
                "track_history_size": len(self.track_history),
                "track_last": self.track_history[-1] if self.track_history else None,
                "last_frame_at": self.last_frame_at,
                "seconds_remaining": round(max(
                    0.0, self.max_seconds - (time.time() - self.started_at)), 1)
                if self.active else 0.0,
                "error": self.error,
                "note": "frames are memory-only; no video is stored"}


class AudioStream:
    def __init__(self, audio_sensor, on_segment: Callable[[dict], None],
                 *, max_seconds: float = 120.0, segment_max_s: float = 6.0,
                 silence_end_s: float = 0.6, threshold: float = 0.008):
        self.sensor = audio_sensor
        self.on_segment = on_segment
        self.max_seconds = (0.0 if not max_seconds
                            else max(5.0, min(3600.0, float(max_seconds))))
        self.segment_max_s = max(1.0, min(15.0, float(segment_max_s)))
        self.silence_end_s = max(0.2, min(3.0, float(silence_end_s)))
        self.threshold = float(threshold)
        self.active = False
        self.session_id = ""
        self.started_at = 0.0
        self.segments = 0
        self.segments_candidate = 0
        self.segments_rejected = 0
        self.last_rejected: dict | None = None
        self.last: dict | None = None
        self.error = ""
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._q: queue.Queue = queue.Queue(maxsize=128)

    def start(self) -> dict:
        if sd is None:
            raise RuntimeError("sounddevice is not available")
        if not getattr(self.sensor, "standing_consent", False):
            raise PermissionError("microphone permission is off")
        if self.active:
            return self.status()
        self.active = True
        self.session_id = "audstr_" + uuid.uuid4().hex[:10]
        self.started_at = time.time()
        self.segments = 0
        self.error = ""
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name="christus-audio-stream")
        self._thread.start()
        return self.status()

    def _callback(self, indata, frames, t, status) -> None:
        if status:
            self.error = str(status)
        try:
            self._q.put_nowait((time.time() - len(indata) / self._rate, indata.copy()))
        except queue.Full:
            self.error = "audio queue full; segment dropped"

    def _run(self) -> None:
        segment = []
        stream = None
        try:
            device, rate, channels, self._device_name = self.sensor.input_format()
            self._rate = rate
            stream = sd.InputStream(samplerate=rate, channels=channels, dtype="float32",
                                    blocksize=int(rate * 0.25), callback=self._callback, device=device)
            stream.start()
            started = None
            while not self._stop.is_set():
                if self.max_seconds > 0 and time.time() - self.started_at >= self.max_seconds:
                    break
                try:
                    timestamp, chunk = self._q.get(timeout=0.5)
                except queue.Empty:
                    continue
                if started is None:
                    started = timestamp
                segment.append(chunk)
                if getattr(self, "sample", None) and self.sensor.standing_consent:
                    self.sample(timestamp, acoustic_features(chunk.mean(axis=1), rate))
                if sum(map(len, segment)) >= self.segment_max_s * rate:
                    self._emit(segment, rate, started)
                    segment = []
                    started = None
            if segment and self.sensor.standing_consent:
                self._emit(segment, rate, started)
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
        finally:
            if stream is not None:
                try:
                    stream.stop()
                    stream.close()
                except Exception:
                    pass
            self.active = False

    def _emit(self, chunks: list[np.ndarray], rate: int, started: float) -> None:
        if not chunks:
            return
        audio, quality = prepare_audio(np.concatenate(chunks), rate)
        rate = 16000
        if audio.size < int(rate * 0.3):
            return
        self.segments_candidate += 1
        features = acoustic_features(audio, rate)
        asr = self.sensor.asr.transcribe(audio, rate)
        transcript = str(asr.get("transcript") or "")
        transcript_status = str(asr.get("status") or "")
        if transcript_status == "transcribed" and not transcript:
            transcript_status = "empty_transcription"
        status = ("transcribed" if transcript_status == "transcribed"
                  and transcript else "acoustic_only")
        if status != "transcribed":
            transcript = ""
        ts = started
        observation_id = "aud_" + uuid.uuid4().hex[:10]
        if asr.get("vad") == "no_detection":
            self.segments_rejected += 1
            self.last_rejected = {"timestamp": ts, "reason": "vad_no_detection", **features}
        data = {
            "audio_observation_id": observation_id,
            **asr_metadata(asr, quality, features, observation_id),
            "session_id": self.session_id,
            "timestamp": ts,
            "source_device": self._device_name,
            "segment_id": f"{self.session_id}:{self.segments + 1}",
            "duration": round(float(audio.size) / float(rate), 4),
            "transcript": transcript,
            "transcript_status": transcript_status,
            "transcript_model": asr.get("model") or "",
            "sound_events": [],
            "sound_event_status": "no_local_sound_classifier",
            "acoustic_features": features,
            "speaker_turn": None,
            "speaker_status": "not_diarized; no speaker identity",
            "confidence": float(asr.get("confidence") or 0.0) if status == "transcribed" else float(asr.get("confidence") or 0.0),
            "uncertainty": 0.25 if status == "transcribed" else 0.55,
            "evidence_reference": f"audio:{observation_id}",
            "model_version": asr.get("model") or "acoustic-only",
            "status": status,
            "reason": "continuous stream local Silero VAD",
            "raw_audio_saved": False,
            "raw_audio_retention": "not retained; only features and transcript",
            "segmenter": "silero_vad",
        }
        if not self.sensor.standing_consent:
            return
        self.segments += 1
        self.last = data
        try:
            self.on_segment(data)
        except Exception as exc:
            self.error = f"segment callback failed: {type(exc).__name__}: {exc}"

    def stop(self) -> dict:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=4)
        self.active = False
        return self.status()

    def status(self) -> dict:
        return {"active": bool(self.active), "session_id": self.session_id,
                "max_seconds": self.max_seconds,
                "unlimited": self.max_seconds == 0,
                "segments": self.segments,
                "segments_candidate": self.segments_candidate,
                "segments_rejected": self.segments_rejected,
                "last_rejected": self.last_rejected,
                "last": self.last,
                "error": self.error,
                "seconds_remaining": round(max(
                    0.0, self.max_seconds - (time.time() - self.started_at)), 1)
                if self.active else 0.0,
                "segmenter": "silero_vad",
                "note": "raw audio is not retained; no speaker identity"}
