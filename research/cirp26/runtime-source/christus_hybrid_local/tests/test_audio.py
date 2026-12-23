"""Audio sensing tests that never open or record from a microphone."""
from __future__ import annotations

import numpy as np
import pytest

from christus_hybrid_local.audio import AudioSensor, acoustic_features
from christus_hybrid_local.autonomous import GoalGenerator
from christus_hybrid_local.memory import LongTermMemory
from christus_hybrid_local.unified_state import UnifiedSubjectState


def test_acoustic_features_are_measured_from_waveform():
    rate = 16000
    t = np.arange(rate, dtype=np.float32) / rate
    mono = (0.1 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    features = acoustic_features(mono, rate)
    assert features["duration_s"] == pytest.approx(1.0, abs=0.01)
    assert features["rms"] > 0.05
    assert 430 <= features["dominant_frequency_hz"] <= 450
    assert features["dbfs"] < 0


def test_multisensory_permission_grant_and_revoke(tmp_path):
    from christus_hybrid_local.appraisal import Expectation, Outcome, appraise
    from christus_hybrid_local.session import HybridSession

    class _Sensor:
        def __init__(self):
            self.standing_consent = False
            self.session_active = False

        def set_standing_consent(self, value):
            self.standing_consent = bool(value)
            return self.status()

        def status(self):
            return {"available": True, "session_active": self.session_active,
                    "standing_consent": self.standing_consent}

        def stop_session(self):
            self.session_active = False

        def start_session(self, **kwargs):
            self.session_active = True

        class _ASR:
            backend = "test"

            def status(self):
                return {"available": True, "backend": "test"}

        asr = _ASR()

    memory = LongTermMemory(tmp_path / "m.db")
    state = UnifiedSubjectState(subject_id="t", step=1)

    class _Runtime:
        language = None

    class _Log:
        pass

    class _Lang:
        pass

    session = HybridSession(_Runtime(), _Lang(), memory, _Log())
    session.unified = state
    session.audio = _Sensor()
    session.vision = _Sensor()
    granted = session.grant_multisensory_permission(
        microphone=True, camera=True, source="test")
    assert granted["microphone_permission"] is True
    assert granted["camera_permission"] is True
    assert session.audio.standing_consent is True
    assert session.vision.standing_consent is True
    revoked = session.revoke_multisensory_permission(source="test")
    assert revoked["microphone_permission"] is False
    assert session.audio.standing_consent is False
    assert session.vision.standing_consent is False
    blocked = session.start_continuous_streams(seconds=2)
    assert blocked["status"] == "sensor_blocked"

    memory = LongTermMemory(tmp_path / "m.db")
    state = UnifiedSubjectState(subject_id="t", step=1)
    state.self_state["audio_capability"] = {
        "available": True, "standing_consent": True,
        "asr": {"backend": "unavailable"}}
    goals = GoalGenerator(memory, state).candidates()
    assert any(g.kind == "listen_audio" for g in goals)
    state.self_state["audio_capability"]["standing_consent"] = False
    goals = GoalGenerator(memory, state).candidates()
    assert not any(g.kind == "listen_audio" for g in goals)

    sensor = AudioSensor()
    sensor.set_standing_consent(False)
    with pytest.raises(PermissionError, match="consent is off"):
        sensor.capture_segment(seconds=1)
    sensor.set_standing_consent(True)
    with pytest.raises(PermissionError, match="no active microphone session"):
        sensor.capture_segment(seconds=1)
    sensor.stop_session()
