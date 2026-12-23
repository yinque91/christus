"""Model lifecycle guards; no model is started in these tests."""
from __future__ import annotations

import pytest

import christus_hybrid_local.vision_engine as ve


def test_standing_consent_marks_sensor_available(tmp_path):
    pytest.importorskip("cv2")
    from christus_hybrid_local.vision import VisionSensor

    sensor = VisionSensor(0, tmp_path)
    assert sensor.status()["available"] is False
    sensor.set_standing_consent(True)
    status = sensor.status()
    assert status["available"] is True
    assert status["standing_consent"] is True
    assert status["min_interval_s"] >= 60


def test_vision_engine_refuses_insufficient_vram(monkeypatch):
    monkeypatch.setattr(ve, "free_gpu_mb", lambda: 100)
    engine = ve.VisionEngine(port=59991, min_free_mb=3200)
    with pytest.raises(RuntimeError, match="insufficient free VRAM"):
        engine.start()
    assert engine.process is None
