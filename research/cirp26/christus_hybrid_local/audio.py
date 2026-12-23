"""Local microphone sensing and acoustic features.

No raw audio is retained by default.  Speech recognition is optional and only
uses a local model that is already present; this module never downloads a model
and never uploads audio.
"""
from __future__ import annotations

import importlib.util
import math
import os
import sys
import time
import uuid
from pathlib import Path

import numpy as np

try:  # optional; the platform may run without audio support
    import sounddevice as sd
except Exception:  # pragma: no cover - import guard
    sd = None


def prepare_audio(samples, rate):
    from scipy.signal import resample_poly
    channels = np.asarray(samples, dtype=np.float32).reshape(len(samples), -1)
    rms = np.sqrt(np.mean(channels ** 2, axis=0))
    peaks = np.max(np.abs(channels), axis=0)
    usable = rms >= max(float(rms.max()) * 0.25, 1e-8)
    mono = channels[:, usable].mean(axis=1) if usable.any() else channels[:, 0]
    mix = "mean_active_channels"
    if np.sqrt(np.mean(mono ** 2)) < 0.5 * rms.max():
        mono = channels[:, int(np.argmax(rms))]
        mix = "strongest_channel_phase_cancellation"
    divisor = math.gcd(int(rate), 16000)
    audio = resample_poly(mono, 16000 // divisor, int(rate) // divisor) if rate != 16000 else mono
    return np.ascontiguousarray(audio, dtype=np.float32), {
        "native_rate": rate, "input_channels": channels.shape[1],
        "channel_rms": rms.tolist(), "channel_peak": peaks.tolist(),
        "channel_clipping_ratio": np.mean(np.abs(channels) >= 0.999, axis=0).tolist(),
        "mix": mix, "software_gain": 1.0, "endpoint_gain": None}


class LocalASR:
    """A lazy local ASR adapter with explicit unavailable state."""

    def __init__(self, model_dir: str | Path | None = None):
        runtime = Path(r"RESEARCH_ROOT/Christus_Models\asr_runtime")
        if runtime.is_dir() and str(runtime) not in sys.path:
            sys.path.insert(0, str(runtime))
        self.model_dir = Path(model_dir) if model_dir else self._discover()
        self.backend = "unavailable"
        self.reason = "no local ASR model"
        self._model = None
        if self.model_dir and self.model_dir.is_dir() and any(
                (self.model_dir / name).is_file() for name in
                ("model.bin", "model.safetensors", "config.json")):
            if importlib.util.find_spec("faster_whisper") is not None:
                self.backend = "faster_whisper"
                self.reason = ""
            else:
                self.reason = "faster_whisper not installed"
        elif not self.model_dir:
            self.reason = "no local ASR model directory"

    @staticmethod
    def _discover() -> Path | None:
        candidates = [
            os.environ.get("CHRISTUS_WHISPER_MODEL", ""),
            r"RESEARCH_ROOT/Christus_Models\faster-whisper-tiny",
            r"RESEARCH_ROOT/Christus_Models\Whisper",
            r"RESEARCH_ROOT/Christus_Models\faster-whisper",
            r"RESEARCH_ROOT/Apps\VoiceStudio\models\whisper",
        ]
        for item in candidates:
            if item and Path(item).is_dir():
                return Path(item)
        return None

    def status(self) -> dict:
        return {"backend": self.backend, "model_dir": str(self.model_dir or ""),
                "available": self.backend != "unavailable",
                "reason": self.reason}

    def transcribe(self, audio: np.ndarray, sample_rate: int) -> dict:
        if self.backend != "faster_whisper":
            return {"status": "unavailable", "reason": self.reason,
                    "transcript": "", "confidence": 0.0, "model": ""}
        try:
            from faster_whisper import WhisperModel
            from faster_whisper.vad import get_speech_timestamps
            if sample_rate != 16000 or audio.ndim != 1:
                audio, _ = prepare_audio(audio, sample_rate)
            spans = get_speech_timestamps(audio, min_speech_duration_ms=160)
            if not spans:
                return {"status": "vad_no_detection", "transcript": "", "confidence": 0.0,
                        "model": str(self.model_dir), "vad": "no_detection",
                        "speech_present": None}
            # Preserve short gaps and consonant edges instead of concatenating
            # unrelated syllables. Keep original clock for later corrections.
            start=max(0,int(spans[0]["start"])-2400)
            end=min(len(audio),int(spans[-1]["end"])+2400)
            speech=audio[start:end]
            if self._model is None:
                self._model = WhisperModel(str(self.model_dir),
                                           device="cpu", compute_type="int8")
            segments, info = self._model.transcribe(
                speech, language=None, vad_filter=False, condition_on_previous_text=False)
            rows = list(segments)
            text = "".join(segment.text for segment in rows).strip()
            if not text:
                return {"status": "vad_detected_asr_empty", "vad": "detected", "transcript": "",
                        "confidence": 0.0, "no_speech_prob": None,
                        "avg_logprob": None, "model": str(self.model_dir),
                        "language": getattr(info, "language", "")}
            avg_logprob = float(np.mean([
                float(getattr(seg, "avg_logprob", -2.0))
                for seg in rows])) if rows else -2.0
            no_speech = float(np.mean([
                float(getattr(seg, "no_speech_prob", 1.0))
                for seg in rows])) if rows else 1.0
            confidence = max(0.0, min(1.0, math.exp(avg_logprob)))
            status = ("transcribed"
                      if confidence >= 0.35 and no_speech < 0.60
                      else "low_confidence")
            return {"status": status, "vad": "detected", "transcript": text,
                    "segments":[dict(start=start/16000+float(seg.start),end=start/16000+float(seg.end),
                                     logprob=float(getattr(seg,"avg_logprob",-2.0))) for seg in rows],
                    "confidence": round(confidence, 4),
                    "no_speech_prob": round(no_speech, 4),
                    "avg_logprob": round(avg_logprob, 4),
                    "model": str(self.model_dir),
                    "language": getattr(info, "language", "")}
        except Exception as exc:
            return {"status": "error", "reason": f"{type(exc).__name__}: {exc}",
                    "transcript": "", "confidence": 0.0, "model": ""}


def acoustic_features(mono: np.ndarray, sample_rate: int) -> dict:
    """Describe the waveform; these are not semantic sound labels."""
    mono = np.asarray(mono, dtype=np.float32).reshape(-1)
    if mono.size == 0:
        return {"duration_s": 0.0, "rms": 0.0, "peak": 0.0, "dbfs": -120.0,
                "silence_ratio": 1.0, "zero_crossing_rate": 0.0}
    duration = mono.size / float(sample_rate)
    rms = float(np.sqrt(np.mean(np.square(mono))))
    peak = float(np.max(np.abs(mono)))
    dbfs = float(20.0 * math.log10(max(rms, 1e-8)))
    zcr = float(np.mean(np.abs(np.diff(np.signbit(mono).astype(np.int8)))))
    silence = float(np.mean(np.abs(mono) < 0.01))
    window = np.hanning(mono.size)
    spectrum = np.abs(np.fft.rfft(mono * window))
    freqs = np.fft.rfftfreq(mono.size, 1.0 / sample_rate)
    total = float(spectrum.sum()) or 1.0
    centroid = float((freqs * spectrum).sum() / total)
    bandwidth = float(np.sqrt(((freqs - centroid) ** 2 * spectrum).sum() / total))
    dominant = float(freqs[int(np.argmax(spectrum))]) if spectrum.size else 0.0
    return {
        "duration_s": round(duration, 4),
        "rms": round(rms, 6),
        "peak": round(peak, 6),
        "dbfs": round(dbfs, 2),
        "silence_ratio": round(silence, 4),
        "zero_crossing_rate": round(zcr, 4),
        "spectral_centroid_hz": round(centroid, 2),
        "spectral_bandwidth_hz": round(bandwidth, 2),
        "dominant_frequency_hz": round(dominant, 2),
        "sample_rate": int(sample_rate),
    }


def asr_metadata(asr, quality, features, observation_id):
    return {"segments":asr.get("segments",[]),"asr_candidate": asr.get("transcript", ""), "language": asr.get("language"),
            "no_speech_prob": asr.get("no_speech_prob"), "avg_logprob": asr.get("avg_logprob"),
            "vad": asr.get("vad", "unknown"), "asr_error": asr.get("reason", ""),
            "source_reference": f"audio:{observation_id}",
            "audio_quality": {**quality, "asr_input": features}}


class AudioSensor:
    def __init__(self, *, device: int | None = None, sample_rate: int = 16000,
                 channels: int = 1, min_interval_s: float = 120.0,
                 max_per_hour: int = 6, max_session_s: float = 60.0):
        self.device = device
        self.sample_rate = int(sample_rate)
        self.channels = int(channels)
        self.min_interval_s = float(min_interval_s)
        self.max_per_hour = int(max_per_hour)
        self.max_session_s = float(max_session_s)
        self.standing_consent = False
        self.session_id = ""
        self.session_until = 0.0
        self.session_reason = ""
        self.last_capture = 0.0
        self.capture_times: list[float] = []
        self.last: dict | None = None
        self.asr = LocalASR()

    def set_standing_consent(self, enabled: bool) -> dict:
        self.standing_consent = bool(enabled)
        if not self.standing_consent:
            self.stop_session()
        return self.status()

    def start_session(self, *, seconds: float = 30.0,
                      reason: str = "subject-selected listening") -> dict:
        if not self.standing_consent:
            raise PermissionError("microphone standing consent is off")
        seconds = max(1.0, min(self.max_session_s, float(seconds)))
        self.session_id = "audses_" + uuid.uuid4().hex[:10]
        self.session_until = time.time() + seconds
        self.session_reason = str(reason)[:300]
        return self.status()

    def stop_session(self) -> dict:
        self.session_id = ""
        self.session_until = 0.0
        self.session_reason = ""
        return self.status()

    def status(self) -> dict:
        now = time.time()
        inputs = []
        if sd is not None:
            try:
                for index, item in enumerate(sd.query_devices()):
                    if int(item.get("max_input_channels") or 0) > 0:
                        inputs.append({"index": index,
                                       "name": str(item.get("name") or ""),
                                       "channels": int(item["max_input_channels"]),
                                       "sample_rate": int(item.get("default_samplerate") or 0)})
            except Exception:
                inputs = []
        return {
            "available": bool(sd is not None),
            "device_backend": "sounddevice" if sd is not None else "unavailable",
            "input_devices": inputs,
            "selected_device": self.device if self.device is not None else next(
                (item["index"] for item in inputs if item["index"] == sd.default.device[0]), None),
            "selection": "explicit" if self.device is not None else "windows_default",
            "standing_consent": bool(self.standing_consent),
            "session_active": bool(self.session_until > now),
            "session_id": self.session_id,
            "session_reason": self.session_reason,
            "session_seconds_remaining": round(max(0.0, self.session_until - now), 2),
            "min_interval_s": self.min_interval_s,
            "max_per_hour": self.max_per_hour,
            "asr": self.asr.status(),
            "last": self.last,
            "note": ("single segment per explicit session; raw audio is transient; "
                     "no upload; no speaker identity"),
        }

    def _open_and_record(self, seconds: float) -> tuple[np.ndarray, int, str]:
        if sd is None:
            raise RuntimeError("sounddevice is not available")
        device, rate, channels, name = self.input_format()
        rec = sd.rec(int(seconds * rate), samplerate=rate, channels=channels,
                     dtype="float32", device=device)
        sd.wait()
        return np.asarray(rec), rate, name

    def input_format(self):
        device = self.device if self.device is not None else sd.default.device[0]
        info = sd.query_devices(device, "input")
        return device, int(info["default_samplerate"]), min(2, int(info["max_input_channels"])), info["name"]

    def capture_segment(self, *, seconds: float = 5.0,
                        reason: str = "") -> dict:
        now = time.time()
        if not self.standing_consent:
            raise PermissionError("microphone standing consent is off")
        if self.session_until <= now:
            raise PermissionError("no active microphone session")
        if self.last_capture and now - self.last_capture < self.min_interval_s:
            raise PermissionError(
                f"microphone rate limit: {self.min_interval_s:.0f}s between segments")
        recent = [t for t in self.capture_times if now - t < 3600]
        if len(recent) >= self.max_per_hour:
            raise PermissionError(
                f"microphone hourly limit: {self.max_per_hour} segments/hour")
        seconds = max(0.5, min(10.0, float(seconds)))
        captured_at = time.time()
        audio, rate, device_name = self._open_and_record(seconds)
        audio, quality = prepare_audio(audio, rate)
        rate = 16000
        features = acoustic_features(audio, rate)
        asr = self.asr.transcribe(audio, rate)
        ts = time.time()
        observation_id = "aud_" + uuid.uuid4().hex[:10]
        transcript = str(asr.get("transcript") or "")
        transcript_status = str(asr.get("status") or "")
        if transcript_status == "transcribed" and not transcript:
            transcript_status = "empty_transcription"
        status = ("transcribed" if transcript_status == "transcribed"
                  and transcript else "acoustic_only")
        if status != "transcribed":
            transcript = ""
        data = {
            "audio_observation_id": observation_id,
            "session_id": self.session_id,
            "timestamp": captured_at,
            "source_device": device_name,
            "segment_id": f"{observation_id}:1",
            "duration": round(float(audio.size) / float(rate), 4),
            "transcript": transcript,
            "transcript_status": transcript_status,
            **asr_metadata(asr, quality, features, observation_id),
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
            "reason": str(reason)[:300],
            "raw_audio_saved": False,
            "raw_audio_retention": "not retained; only features and (if available) transcript",
        }
        self.last = data
        self.last_capture = ts
        self.capture_times = [t for t in self.capture_times if ts - t < 3600] + [ts]
        return data
