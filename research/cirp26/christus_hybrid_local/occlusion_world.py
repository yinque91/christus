"""Unlabeled object continuity, occlusion inference and reappearance learning.

This module is the Subject's non-linguistic world layer.  It never receives an
object name, a target id or an action hint from the experimenter.  It segments
moving appearance regions from the real camera, keeps object slots with an
explicit provenance (observed / inferred / unknown), freezes a reappearance
prediction *before* the outcome, settles it against later frames, and updates a
persistent dynamics prior from the realised errors.

The learned parameters are few and interpretable:

  * ``t_equiv``   - effective travel time (s).  The displacement of a returning
                    object is regressed on its last observed velocity:
                    ``D ~= v * t_equiv + lateral``.  ``t_equiv=0`` means "stays
                    where it vanished"; ``t_equiv=delay`` means "constant
                    velocity".  It is learned from real occlusion events.
  * ``delay``     - distribution (median, p10, p90) of the time between last
                    visibility and reappearance.
  * ``radius``    - calibrated spatial spread (p80 of residuals) used as the
                    half-width of the predicted region.

No word is needed to run any of this.  Names, when the user later supplies
them, are stored in a separate alias table and only affect retrieval.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import queue
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

SCHEMA = 1
H_BINS, S_BINS = 16, 8
DIRECTIONS = ["right", "up_right", "up", "up_left", "left",
              "down_left", "down", "down_right", "still"]
DEFAULT_T_EQUIV = 0.80
DEFAULT_DELAY = 1.00
DEFAULT_DELAY_P10 = 0.55
DEFAULT_DELAY_P90 = 1.90
DEFAULT_RADIUS = 0.16
MAX_LEARNING_EVENTS = 80


def _now() -> float:
    return time.time()


def _iso(ts: float | None) -> str:
    if not ts:
        return ""
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(ts)) + \
        f".{int((ts % 1) * 1000):03d}"


def _sha(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False,
                     separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _atomic_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def _append_jsonl(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(obj, ensure_ascii=False) + "\n")
        fh.flush()
        try:
            import os
            os.fsync(fh.fileno())
        except Exception:
            pass


def _clip(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(x)))


def _direction_key(vx: float, vy: float, min_speed: float = 0.035) -> str:
    speed = math.hypot(vx, vy)
    if speed < min_speed:
        return "still"
    ang = math.degrees(math.atan2(-vy, vx)) % 360.0
    idx = int(((ang + 22.5) % 360.0) // 45.0) % 8
    return DIRECTIONS[idx]


def _quantile(values: list[float], q: float, default: float) -> float:
    if not values:
        return default
    arr = sorted(values)
    if len(arr) == 1:
        return float(arr[0])
    pos = _clip(q, 0.0, 1.0) * (len(arr) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(arr[lo])
    frac = pos - lo
    return float(arr[lo] * (1 - frac) + arr[hi] * frac)


def appearance_hist(frame: np.ndarray, mask: np.ndarray,
                    bbox: tuple[int, int, int, int]) -> np.ndarray:
    """HSV 2-D histogram of the masked pixels inside bbox (L1 normalised)."""
    x, y, w, h = bbox
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(frame.shape[1], x + w), min(frame.shape[0], y + h)
    if x1 <= x0 or y1 <= y0:
        return np.zeros(H_BINS * S_BINS, dtype=np.float32)
    hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    sub = mask[y0:y1, x0:x1]
    hist = cv2.calcHist([hsv], [0, 1], sub, [H_BINS, S_BINS],
                        [0, 180, 0, 256])
    hist = hist.astype(np.float32).reshape(-1)
    total = float(hist.sum())
    if total > 0:
        hist /= total
    return hist


def hist_similarity(a: np.ndarray | list | None,
                    b: np.ndarray | list | None) -> float:
    if a is None or b is None:
        return 0.0
    x = np.asarray(a, dtype=np.float32)
    y = np.asarray(b, dtype=np.float32)
    if x.shape != y.shape or x.size == 0:
        return 0.0
    return float(np.minimum(x, y).sum())


def _bbox_iou(a: dict, b: dict) -> float:
    ax1, ay1, ax2, ay2 = a["x1"], a["y1"], a["x2"], a["y2"]
    bx1, by1, bx2, by2 = b["x1"], b["y1"], b["x2"], b["y2"]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    union = ((ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter)
    return float(inter / union) if union > 1e-9 else 0.0


class ReappearanceLearner:
    """Persistent, inspectable prior over occlusion outcomes.

    Only these numbers change with experience.  The whole learning path is
    ``events -> t_equiv (least squares), delay quantiles, residual radius`` and
    the next prediction reads exactly those numbers.
    """

    def __init__(self, root: Path):
        self.root = root
        self.path = root / "learner.json"
        self.frozen_path = root / "learner_frozen.json"
        self.updates_path = root / "learner_updates.jsonl"
        self.params = self._load(self.path) or self.default_params()
        self.frozen = self._load(self.frozen_path)

    @staticmethod
    def default_params() -> dict:
        now = _now()
        return {
            "schema": SCHEMA,
            "mode": "default_prior",
            "created_at": now,
            "updated_at": now,
            "n_events": 0,
            "events": [],
            "t_equiv": DEFAULT_T_EQUIV,
            "lateral": 0.0,
            "delay_median": DEFAULT_DELAY,
            "delay_p10": DEFAULT_DELAY_P10,
            "delay_p90": DEFAULT_DELAY_P90,
            "radius": DEFAULT_RADIUS,
            "radius_floor": 0.045,
            "confidence": 0.15,
            "history": [],
            "learning_enabled": True,
        }

    def _load(self, path: Path) -> dict | None:
        try:
            if path.is_file():
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
        except Exception:
            pass
        return None

    def save(self) -> None:
        _atomic_json(self.path, self.params)

    def freeze(self, label: str = "") -> dict:
        self.frozen = copy.deepcopy(self.params)
        self.frozen.update({"frozen_at": _now(), "frozen_label": label,
                            "mode": "frozen_snapshot"})
        _atomic_json(self.frozen_path, self.frozen)
        return self.frozen

    def active(self, which: str = "learned") -> dict:
        if which == "frozen" and self.frozen:
            return self.frozen
        return self.params

    def summary(self, which: str = "learned") -> dict:
        p = self.active(which)
        return {"mode": p.get("mode"), "n_events": p.get("n_events", 0),
                "t_equiv": round(float(p.get("t_equiv", DEFAULT_T_EQUIV)), 4),
                "lateral": round(float(p.get("lateral", 0.0)), 4),
                "delay_median": round(float(p.get("delay_median", DEFAULT_DELAY)), 3),
                "delay_window": [round(float(p.get("delay_p10", DEFAULT_DELAY_P10)), 3),
                                 round(float(p.get("delay_p90", DEFAULT_DELAY_P90)), 3)],
                "radius": round(float(p.get("radius", DEFAULT_RADIUS)), 4),
                "confidence": round(float(p.get("confidence", 0.15)), 3),
                "params_hash": _sha({k: p.get(k) for k in (
                    "t_equiv", "lateral", "delay_median", "delay_p10",
                    "delay_p90", "radius", "n_events")}),
                "learning_enabled": bool(p.get("learning_enabled", True))}

    def predict(self, center: list[float], velocity: list[float], *,
                scale: float = 0.10, horizon_s: float = 8.0,
                which: str = "learned") -> dict:
        """Issue a reappearance prediction from the current parameters."""
        p = self.active(which)
        p0 = np.asarray(center, dtype=np.float64)
        v = np.asarray(velocity, dtype=np.float64)
        speed = float(np.linalg.norm(v))
        t_equiv = _clip(float(p.get("t_equiv", DEFAULT_T_EQUIV)), 0.0, 6.0)
        lateral = float(p.get("lateral", 0.0))
        if speed > 1e-6:
            heading = v / speed
            perp = np.asarray([-heading[1], heading[0]])
        else:
            heading = np.zeros(2)
            perp = np.asarray([1.0, 0.0])
        point = p0 + v * t_equiv + perp * lateral
        delay = _clip(float(p.get("delay_median", DEFAULT_DELAY)), 0.15, horizon_s)
        p10 = _clip(float(p.get("delay_p10", DEFAULT_DELAY_P10)), 0.10, delay)
        p90 = _clip(float(p.get("delay_p90", DEFAULT_DELAY_P90)), delay, horizon_s)
        radius = _clip(float(p.get("radius", DEFAULT_RADIUS)), 0.035, 0.45)
        # Area must not swallow the image: cap the region at 30% of the frame.
        radius = min(radius, 0.27)
        region = {"x1": _clip(point[0] - radius, 0.0, 1.0),
                  "y1": _clip(point[1] - radius, 0.0, 1.0),
                  "x2": _clip(point[0] + radius, 0.0, 1.0),
                  "y2": _clip(point[1] + radius, 0.0, 1.0)}
        area = max(0.0, (region["x2"] - region["x1"])) * \
            max(0.0, (region["y2"] - region["y1"]))
        n = int(p.get("n_events", 0))
        confidence = _clip((n / (n + 2.5)) * math.exp(-radius / 0.22) + 0.10,
                           0.05, 0.95)
        return {
            "mode": p.get("mode", "learned"),
            "point": [round(float(point[0]), 5), round(float(point[1]), 5)],
            "region": {k: round(float(x), 5) for k, x in region.items()},
            "region_area_frac": round(float(area), 5),
            "radius": round(radius, 5),
            "delay_s": round(delay, 3),
            "time_window_s": [round(p10, 3), round(p90, 3)],
            "t_equiv_s": round(t_equiv, 3),
            "speed": round(speed, 4),
            "confidence": round(confidence, 4),
            "n_events": n,
            "params_hash": _sha({k: p.get(k) for k in (
                "t_equiv", "lateral", "delay_median", "delay_p10",
                "delay_p90", "radius")}),
        }

    def update(self, evidence: dict) -> dict:
        """Learn from one realised occlusion event.

        ``evidence`` must carry p0, p_reappear, v_last, t_last, t_reappear.
        Returns a before/after record that is also appended to disk.
        """
        if not self.params.get("learning_enabled", True):
            return {"applied": False, "reason": "learning_disabled"}
        before = self.summary("learned")
        p0 = np.asarray(evidence["last_center"], dtype=np.float64)
        pr = np.asarray(evidence["reappear_center"], dtype=np.float64)
        v = np.asarray(evidence["velocity"], dtype=np.float64)
        d = pr - p0
        speed = float(np.linalg.norm(v))
        delay = float(evidence["reappear_at"]) - float(evidence["last_seen_at"])
        if delay <= 0 or not np.all(np.isfinite(d)):
            return {"applied": False, "reason": "invalid_evidence"}
        if speed > 1e-6:
            heading = v / speed
            perp = np.asarray([-heading[1], heading[0]])
            d_par = float(np.dot(d, heading))
            d_perp = float(np.dot(d, perp))
        else:
            d_par, d_perp = 0.0, float(np.dot(d, np.asarray([1.0, 0.0])))
        events = list(self.params.get("events") or [])
        events.append({
            "event_id": evidence["event_id"],
            "last_center": [round(float(x), 5) for x in p0],
            "reappear_center": [round(float(x), 5) for x in pr],
            "velocity": [round(float(x), 5) for x in v],
            "speed": round(speed, 5),
            "d": [round(float(x), 5) for x in d],
            "d_parallel": round(d_par, 5),
            "d_lateral": round(d_perp, 5),
            "delay_s": round(delay, 3),
            "anchor_scale": round(float(evidence.get("scale") or 0.1), 4),
            "at": _now(),
        })
        events = events[-MAX_LEARNING_EVENTS:]
        n = len(events)
        # Least squares through the origin: d_parallel ~= speed * t_equiv.
        num = sum(e["d_parallel"] * e["speed"] for e in events)
        den = sum(e["speed"] * e["speed"] for e in events)
        # A pseudo-observation of the default prior keeps the first few
        # updates from over-fitting a single trial.
        prior = 1.2
        t_equiv = (num + prior * DEFAULT_T_EQUIV) / (den + prior) if (den + prior) else DEFAULT_T_EQUIV
        lateral_vals = [e["d_lateral"] for e in events]
        lateral = float(np.mean(lateral_vals)) if lateral_vals else 0.0
        delays = [e["delay_s"] for e in events]
        residuals = []
        for e in events:
            ev = np.asarray(e["velocity"]) * t_equiv
            if e["speed"] > 1e-6:
                hd = np.asarray(e["velocity"]) / e["speed"]
                pp = np.asarray([-hd[1], hd[0]])
                ev = ev + pp * lateral
            pred = np.asarray(e["last_center"]) + ev
            residuals.append(float(np.linalg.norm(
                np.asarray(e["reappear_center"]) - pred)))
        radius_data = _quantile(residuals, 0.80, DEFAULT_RADIUS) if residuals else DEFAULT_RADIUS
        radius = (radius_data * n + DEFAULT_RADIUS * 2.0) / (n + 2.0)
        radius = _clip(radius, 0.05, 0.30)
        delay_med = _quantile(delays, 0.5, DEFAULT_DELAY)
        delay_p10 = _quantile(delays, 0.10, DEFAULT_DELAY_P10)
        delay_p90 = _quantile(delays, 0.90, DEFAULT_DELAY_P90)
        delay_p90 = max(delay_p90, delay_med)
        delay_p10 = min(delay_p10, delay_med)
        history = list(self.params.get("history") or [])
        history.append({"at": _now(), "event_id": evidence["event_id"],
                        "n_events": n, "t_equiv": round(t_equiv, 4),
                        "delay_median": round(delay_med, 3)})
        self.params.update({
            "mode": "learned_from_experience",
            "updated_at": _now(),
            "n_events": n,
            "events": events,
            "t_equiv": round(float(t_equiv), 5),
            "lateral": round(float(lateral), 5),
            "delay_median": round(float(delay_med), 4),
            "delay_p10": round(float(delay_p10), 4),
            "delay_p90": round(float(delay_p90), 4),
            "radius": round(float(radius), 5),
            "confidence": round(_clip(0.15 + 0.75 * n / (n + 3.0), 0.1, 0.9), 4),
            "history": history[-100:],
        })
        self.save()
        after = self.summary("learned")
        delta = {k: round(float(after[k]) - float(before[k]), 5)
                 for k in ("t_equiv", "lateral", "delay_median", "radius")
                 if isinstance(before.get(k), (int, float))}
        record = {
            "at": _now(), "event_id": evidence["event_id"],
            "evidence": {k: evidence.get(k) for k in (
                "last_seen_at", "reappear_at", "last_center",
                "reappear_center", "velocity")},
            "before": before, "after": after, "delta": delta,
            "formula": "t_equiv = (sum(d_parallel*speed)+prior*t0)/(sum(speed^2)+prior); "
                       "delay = empirical quantiles; radius = shrunk p80 residual",
        }
        _append_jsonl(self.updates_path, record)
        return {"applied": True, **record}


class FrameBuffer:
    """Bounded sensor buffer: real capture timestamps, lag and drops."""

    def __init__(self, capacity: int = 512):
        self.capacity = int(capacity)
        self.frames = deque(maxlen=self.capacity)
        self.received = 0
        self.processed = 0
        self.dropped = 0
        self.lags: deque = deque(maxlen=600)
        self.max_lag = 0.0

    def record(self, rec: dict) -> None:
        self.received += 1
        self.frames.append(rec)

    def note_processed(self, lag: float) -> None:
        self.processed += 1
        self.lags.append(round(float(lag), 4))
        self.max_lag = max(self.max_lag, float(lag))

    def stats(self) -> dict:
        lags = list(self.lags)
        return {"buffer_size": len(self.frames), "capacity": self.capacity,
                "frames_received": self.received,
                "frames_processed": self.processed,
                "frames_dropped": self.dropped,
                "mean_lag_ms": round(1000 * float(np.mean(lags)), 1) if lags else 0.0,
                "p95_lag_ms": round(1000 * float(np.percentile(lags, 95)), 1) if lags else 0.0,
                "max_lag_ms": round(1000 * self.max_lag, 1),
                "backlog": max(0, self.received - self.processed)}


class ObjectWorldModel:
    def __init__(self, state_root: str | Path, *, sensor=None,
                 fps: float = 6.0, on_memory: Callable | None = None,
                 context_fn: Callable | None = None):
        self.root = Path(state_root) / "object_world"
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "sessions").mkdir(exist_ok=True)
        self.sensor = sensor
        self.fps = _clip(float(fps), 2.0, 12.0)
        self.on_memory = on_memory
        self.context_fn = context_fn
        self.learner = ReappearanceLearner(self.root)
        self.buffer = FrameBuffer(512)
        self.slots: dict[str, dict] = {}
        self.tentative: dict[str, dict] = {}
        self.decisions: deque = deque(maxlen=200)
        self.open_predictions: dict[str, dict] = {}
        self.gaps: list[dict] = []
        self.session: dict | None = None
        self.active = False
        self.error = ""
        self._stop = threading.Event()
        self._cap_thread: threading.Thread | None = None
        self._proc_thread: threading.Thread | None = None
        self._q: queue.Queue = queue.Queue(maxsize=8)
        self._lock = threading.RLock()
        self._cap: Any = None
        self._writer: Any = None
        self._session_dir: Path | None = None
        self._frame_seq = 0
        self._last_frame_ts = 0.0
        self._gap_open: dict | None = None
        self._bg = None
        self._prev_gray = None
        self._appearance_registry = self._load_registry()
        self._names = self._load_json(self.root / "names.json") or {}
        self._last_status_write = 0.0
        self._occlusion_tail_until = 0.0
        self.primary_slot_id = ""
        self._primary_lost_since = 0.0
        self._stats = {"occlusion_events": 0, "reappearances": 0,
                       "identity_rejected": 0, "predictions": 0,
                       "probes": 0, "learning_updates": 0}

    # ------------------------------------------------------------------ io
    def _load_json(self, path: Path) -> dict | None:
        try:
            if path.is_file():
                return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            pass
        return None

    def _load_registry(self) -> list[dict]:
        data = self._load_json(self.root / "registry.json") or {}
        return list(data.get("objects") or [])

    def _save_registry(self) -> None:
        _atomic_json(self.root / "registry.json",
                     {"updated_at": _now(), "objects": self._appearance_registry[-64:]})

    def _session_path(self, name: str) -> Path:
        assert self._session_dir is not None
        return self._session_dir / name

    def _event(self, kind: str, **fields: Any) -> dict:
        rec = {"event_id": f"wev_{uuid.uuid4().hex[:10]}", "kind": kind,
               "at": _now(), "iso": _iso(_now()),
               "session_id": (self.session or {}).get("session_id", ""),
               **fields}
        _append_jsonl(self.root / "events.jsonl", rec)
        with self._lock:
            self.decisions.append({"kind": kind, "at": rec["at"],
                                   "event_id": rec["event_id"],
                                   "summary": fields.get("summary", "")})
        return rec

    # -------------------------------------------------------------- control
    def ingest_stream(self, frame, ts, seq, stream_id):
        """Reuse camera frames, never open a second camera for this path."""
        with self._lock:
            if self.active:
                return {}
            if (self.session or {}).get("session_id") != stream_id:
                self.slots, self.tentative, self.open_predictions = {}, {}, {}
                self._prev_gray = None
                self._last_frame_ts = 0.
                self._bg = cv2.createBackgroundSubtractorMOG2(
                    history=200, varThreshold=24, detectShadows=False)
                self._warmup = 15
                self._scene_hist = np.zeros(H_BINS*S_BINS, dtype=np.float32)
                self.primary_slot_id = ""
                self._session_dir = self.root / "sessions" / stream_id
                self._session_dir.mkdir(exist_ok=True)
                self.session = dict(session_id=stream_id, started_at=ts,
                                    frame_w=frame.shape[1], frame_h=frame.shape[0],
                                    learning_allowed=bool(self.learner.params.get("learning_enabled",True)))
            self._process_frame(frame, ts, seq, time.time()-ts)
            return {k:{j:v.get(j) for j in ("center","velocity","visibility","speed")}
                    for k,v in list(self.slots.items())[-12:]}

    def start(self, *, label: str = "", seconds: float = 90.0,
              fps: float | None = None) -> dict:
        if self.active:
            return {"status": "already_active", "session": self.session}
        if self.sensor is None:
            return {"status": "no_sensor"}
        if not getattr(self.sensor, "standing_consent", False):
            return {"status": "camera_permission_off"}
        if fps:
            self.fps = _clip(float(fps), 2.0, 12.0)
        self._stop.clear()
        self._q = queue.Queue(maxsize=8)
        self.buffer = FrameBuffer(512)
        self.slots = {}
        self.tentative = {}
        self.open_predictions = {}
        self._frame_seq = 0
        self._prev_gray = None
        self._bg = cv2.createBackgroundSubtractorMOG2(
            history=200, varThreshold=24, detectShadows=False)
        self._warmup = 15
        self._scene_hist = np.zeros(H_BINS * S_BINS, dtype=np.float32)
        self.primary_slot_id = ""
        self._primary_lost_since = 0.0
        self.active = True
        self.error = ""
        stamp = time.strftime("%Y%m%d-%H%M%S")
        sid = "wses_" + uuid.uuid4().hex[:8]
        safe = "".join(c for c in (label or "session") if c.isalnum() or c in "-_")[:40]
        self._session_dir = self.root / "sessions" / f"{stamp}-{safe or 'session'}"
        (self._session_dir / "frames").mkdir(parents=True, exist_ok=True)
        self.session = {
            "session_id": sid, "label": label, "started_at": _now(),
            "started_iso": _iso(_now()), "seconds": float(seconds),
            "fps": self.fps, "dir": str(self._session_dir),
            "learning_allowed": bool(self.learner.params.get("learning_enabled", True)),
            "frame_w": 0, "frame_h": 0,
        }
        self._writer = None
        self._watchdog = threading.Thread(
            target=self._auto_stop, args=(float(seconds),), daemon=True,
            name="christus-world-watchdog")
        self._watchdog.start()
        self._cap_thread = threading.Thread(
            target=self._capture_loop, args=(float(seconds),), daemon=True,
            name="christus-world-capture")
        self._proc_thread = threading.Thread(
            target=self._process_loop, daemon=True,
            name="christus-world-process")
        self._cap_thread.start()
        self._proc_thread.start()
        self._event("session_start", summary=f"world watch started: {label}")
        # Record the real blank left by process downtime, not a fabricated one.
        try:
            last = self._load_json(self.root / "last_session.json") or {}
            last_stop = float(last.get("stopped_at") or 0)
            if last_stop and _now() - last_stop > 2.0:
                gap = {"started_at": last_stop, "started_iso": _iso(last_stop),
                       "ended_at": _now(), "ended_iso": _iso(_now()),
                       "duration_s": round(_now() - last_stop, 3),
                       "reason": "process_or_camera_offline",
                       "frames_missed_estimate": int(round(
                           (_now() - last_stop) * self.fps))}
                self.gaps.append(gap)
                _append_jsonl(self.root / "gaps.jsonl", gap)
        except Exception:
            pass
        return {"status": "started", "session": self.session,
                "learner": self.learner.summary()}

    def _auto_stop(self, seconds: float) -> None:
        deadline = _now() + max(5.0, seconds) + 1.0
        while _now() < deadline:
            time.sleep(0.5)
        if self.active:
            try:
                self.stop("duration_elapsed")
            except Exception as exc:
                self.error = f"auto_stop: {type(exc).__name__}: {exc}"

    def stop(self, reason: str = "user_stop") -> dict:
        if not self.active and self.session is None:
            return {"status": "not_active"}
        self._stop.set()
        for t in (self._cap_thread, self._proc_thread):
            if t is not None and t.is_alive():
                t.join(timeout=6.0)
        self.active = False
        if self._writer is not None:
            try:
                self._writer.release()
            except Exception:
                pass
            self._writer = None
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None
        duration = 0.0
        if self.session:
            duration = _now() - float(self.session.get("started_at") or _now())
            self.session.update({"stopped_at": _now(),
                                 "stopped_iso": _iso(_now()),
                                 "duration_s": round(duration, 2),
                                 "stop_reason": reason,
                                 "frames": self.buffer.stats(),
                                 "gaps": self.gaps[-20:]})
            _atomic_json(self._session_path("session.json"), self.session)
            _atomic_json(self.root / "last_session.json", {
                "session_id": self.session.get("session_id"),
                "label": self.session.get("label"),
                "stopped_at": self.session["stopped_at"]})
        self._close_gap("camera_stopped")
        summary = {"status": "stopped", "session": self.session,
                   "stats": dict(self._stats), "frames": self.buffer.stats(),
                   "learner": self.learner.summary()}
        self._write_world_state()
        self._event("session_stop", summary=f"world watch stopped: {reason}")
        return summary

    # ------------------------------------------------------------- capture
    def _capture_loop(self, seconds: float) -> None:
        cap = cv2.VideoCapture(int(getattr(self.sensor, "camera_index", 0)),
                               cv2.CAP_DSHOW)
        self._cap = cap
        if not cap.isOpened():
            self.error = "camera could not be opened"
            self._stop.set()
            return
        interval = 1.0 / self.fps
        started = _now()
        while not self._stop.is_set() and (_now() - started) < seconds:
            loop_at = _now()
            ok, frame = cap.read()
            ts = _now()
            if not ok or frame is None:
                self.error = "camera read failed"
                time.sleep(0.2)
                continue
            if self._gap_open is not None:
                self._close_gap("camera_recovered")
            try:
                self._q.put_nowait((frame, ts))
            except queue.Full:
                try:
                    self._q.get_nowait()
                    self.buffer.dropped += 1
                    self._q.put_nowait((frame, ts))
                except queue.Empty:
                    pass
            delay = interval - (_now() - loop_at)
            if delay > 0:
                time.sleep(delay)
        self._stop.set()

    def _close_gap(self, reason: str) -> None:
        if self._gap_open is None:
            return
        gap = self._gap_open
        gap.update({"ended_at": _now(), "ended_iso": _iso(_now()),
                    "duration_s": round(_now() - gap["started_at"], 3),
                    "reason": reason})
        self.gaps.append(gap)
        _append_jsonl(self.root / "gaps.jsonl", gap)
        self._gap_open = None

    # ---------------------------------------------------------- processing
    def _process_loop(self) -> None:
        empty = 0
        while not self._stop.is_set():
            try:
                frame, ts = self._q.get(timeout=0.4)
                empty = 0
            except queue.Empty:
                empty += 1
                if empty > 8 and not self.active:
                    break
                if empty > 40:
                    break
                continue
            t_start = _now()
            self._frame_seq += 1
            seq = self._frame_seq
            lag = max(0.0, t_start - ts)
            try:
                self._process_frame(frame, ts, seq, lag)
            except Exception as exc:
                self.error = f"{type(exc).__name__}: {exc}"
                _append_jsonl(self.root / "errors.jsonl",
                              {"at": _now(), "seq": seq,
                               "error": self.error})
            self.buffer.note_processed(lag)
            if self._writer is None:
                h, w = frame.shape[:2]
                if self.session:
                    self.session["frame_w"], self.session["frame_h"] = w, h
                self._writer = cv2.VideoWriter(
                    str(self._session_path("camera.avi")),
                    cv2.VideoWriter_fourcc(*"MJPG"), self.fps, (w, h))
            try:
                self._writer.write(frame)
            except Exception:
                pass
            if seq % 30 == 0:
                self._write_world_state()

    def _segments(self, frame: np.ndarray) -> tuple[np.ndarray, list[dict]]:
        if getattr(self, "_warmup", 0) > 0:
            self._warmup -= 1
            self._bg.apply(frame, learningRate=0.12)
            hsv0 = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            hist0 = cv2.calcHist([hsv0], [0, 1], None, [H_BINS, S_BINS],
                                 [0, 180, 0, 256]).astype(np.float32).reshape(-1)
            if hist0.sum() > 0:
                hist0 /= hist0.sum()
            self._scene_hist = hist0
            return np.zeros(frame.shape[:2], dtype=np.uint8), []
        fg = self._bg.apply(frame, learningRate=0.006)
        fg = cv2.medianBlur(fg, 5)
        kernel = np.ones((5, 5), np.uint8)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel)
        h, w = frame.shape[:2]
        n, labels, stats, cents = cv2.connectedComponentsWithStats(fg, 8)
        blobs: list[dict] = []
        for i in range(1, n):
            x, y, bw, bh, area = [int(v) for v in stats[i]]
            frac = area / float(w * h)
            if frac < 0.0012 or frac > 0.10:
                continue
            if bw < 6 or bh < 6:
                continue
            aspect = bw / float(max(1, bh))
            if aspect < 0.20 or aspect > 5.0:
                continue
            sub = (labels[y:y + bh, x:x + bw] == i).astype(np.uint8) * 255
            fill = float(sub.sum() / 255.0) / float(bw * bh)
            if fill < 0.28:
                continue
            mask = np.zeros((h, w), dtype=np.uint8)
            mask[y:y + bh, x:x + bw] = sub
            hist = appearance_hist(frame, mask, (x, y, bw, bh))
            patch = frame[y:y + bh, x:x + bw]
            hsv_patch = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
            sat_mask = cv2.resize(sub, (hsv_patch.shape[1], hsv_patch.shape[0]),
                                  interpolation=cv2.INTER_NEAREST) > 0
            mean_s = float(hsv_patch[:, :, 1][sat_mask].mean()) if sat_mask.any() else 0.0
            distinct = 1.0 - hist_similarity(hist, self._scene_hist)
            blobs.append({
                "bbox": [round(x / w, 5), round(y / h, 5),
                         round((x + bw) / w, 5), round((y + bh) / h, 5)],
                "center": [round((x + bw / 2) / w, 5),
                           round((y + bh / 2) / h, 5)],
                "area_frac": round(frac, 5),
                "aspect": round(aspect, 3),
                "fill": round(fill, 3),
                "hist": hist,
                "mean_s": round(mean_s, 1),
                "distinctiveness": round(distinct, 3),
                "mean_bgr": [round(float(v), 1) for v in patch.reshape(-1, 3).mean(axis=0)],
                "mask": mask,
                "pixel_bbox": [x, y, bw, bh],
            })
        return fg, blobs

    def _slot_similarity(self, slot: dict, blob: dict) -> float:
        best = hist_similarity(blob["hist"], slot["hist"])
        for h in (slot.get("hist_recent") or [])[-3:]:
            best = max(best, hist_similarity(blob["hist"], h))
        return best

    def _match(self, blobs: list[dict], now: float) -> tuple[dict, list[dict]]:
        """Associate blobs with slots.  Returns matched map and leftovers."""
        matched: dict[str, dict] = {}
        free = [dict(b) for b in blobs]
        with self._lock:
            slots = list(self.slots.values())
        if self.primary_slot_id:
            # The Subject attends to one object at a time: "the thing that just
            # moved".  Other moving blobs (a person, a chair) do not become
            # objects and cannot generate occlusion events.
            slots = [s for s in slots if s["slot_id"] == self.primary_slot_id]
        # 1) visible slots first (strong motion/appearance gate)
        for slot in [s for s in slots if s["visibility"] == "visible"]:
            if not free:
                break
            best, best_cost = None, 1e9
            dt = max(0.05, now - slot["last_seen_at"])
            gate = 0.20 + min(0.25, slot["speed"] * dt * 1.5)
            predicted = np.asarray(slot["center"]) + np.asarray(slot["velocity"]) * min(dt, 0.5)
            for blob in free:
                dist = float(np.linalg.norm(np.asarray(blob["center"]) - predicted))
                if dist > gate:
                    continue
                sim = self._slot_similarity(slot, blob)
                if sim < 0.32:
                    continue
                size_ratio = float(blob["area_frac"]) / max(1e-6, float(slot["area_frac"]))
                if size_ratio < 0.30 or size_ratio > 3.5:
                    continue
                cost = 0.60 * (dist / max(gate, 1e-6)) + 0.40 * (1.0 - sim)
                if cost < best_cost:
                    best, best_cost = blob, cost
            if best is not None:
                matched[slot["slot_id"]] = best
                free = [b for b in free if b is not best]
        # 2) occluded slots: appearance-led re-identification
        for slot in [s for s in slots if s["visibility"] == "occluded"]:
            if not free:
                break
            best, best_cost = None, 1e9
            pred = slot.get("prediction") or {}
            region = pred.get("region") or {}
            for blob in free:
                sim = self._slot_similarity(slot, blob)
                if sim < 0.40:
                    continue
                dist_last = float(np.linalg.norm(
                    np.asarray(blob["center"]) - np.asarray(slot["center"])))
                in_region = (region and region["x1"] <= blob["center"][0] <= region["x2"]
                             and region["y1"] <= blob["center"][1] <= region["y2"])
                # Accept either the predicted region or a plausible nearby return.
                if not in_region and dist_last > 0.35:
                    continue
                cost = 0.55 * (1.0 - sim) + 0.45 * min(1.0, dist_last / 0.5)
                if cost < best_cost:
                    best, best_cost = blob, cost
            if best is not None:
                matched[slot["slot_id"]] = best
                free = [b for b in free if b is not best]
        return matched, free

    def _new_slot(self, blob: dict, now: float, ts: float,
                  parent: dict | None = None) -> dict:
        slot_id = "obj_" + uuid.uuid4().hex[:6]
        uid = "uid_" + uuid.uuid4().hex[:8]
        slot = {
            "slot_id": slot_id, "object_uid": uid,
            "created_at": now, "last_seen_at": now, "last_seen_ts": ts,
            "first_seen_frame": self._frame_seq,
            "center": list(blob["center"]), "bbox": list(blob["bbox"]),
            "area_frac": blob["area_frac"], "hist": blob["hist"].tolist(),
            "mean_bgr": blob["mean_bgr"],
            "velocity": [0.0, 0.0], "speed": 0.0,
            "visibility": "visible", "miss_count": 0, "hit_count": 1,
            "visible_streak": 1, "hist_recent": [blob["hist"].tolist()],
            "provenance": {"position": "observed", "appearance": "observed",
                           "motion": "unknown", "identity": "unknown"},
            "identity": {"hypotheses": [], "status": "unresolved",
                         "evidence": {}},
            "observations": [{"frame": self._frame_seq, "ts": ts,
                              "center": list(blob["center"]),
                              "bbox": list(blob["bbox"]),
                              "area_frac": blob["area_frac"]}],
            "prediction": None, "prediction_id": "",
            "occlusion_event_id": "",
            "return_links": [],
            "parent_uid": (parent or {}).get("object_uid"),
        }
        self.slots[slot_id] = slot
        self._event("object_acquired",
                    summary=f"new slot {slot_id} at {blob['center']}",
                    slot_id=slot_id, object_uid=uid,
                    center=blob["center"], area_frac=blob["area_frac"])
        return slot

    def _update_slot(self, slot: dict, blob: dict, now: float, ts: float) -> None:
        dt = max(0.02, now - slot["last_seen_at"])
        prev = np.asarray(slot["center"])
        cur = np.asarray(blob["center"])
        inst_v = (cur - prev) / dt
        alpha = 0.35
        v = (1 - alpha) * np.asarray(slot["velocity"]) + alpha * inst_v
        # Bound noise from single-frame jitter.
        v = np.clip(v, -2.0, 2.0)
        slot["velocity"] = [round(float(v[0]), 5), round(float(v[1]), 5)]
        slot["speed"] = round(float(np.linalg.norm(v)), 5)
        slot["center"] = list(blob["center"])
        slot["bbox"] = list(blob["bbox"])
        slot["area_frac"] = blob["area_frac"]
        slot["hist"] = (0.8 * np.asarray(slot["hist"]) + 0.2 * blob["hist"]).tolist()
        slot["mean_bgr"] = blob["mean_bgr"]
        slot["last_seen_at"] = now
        slot["last_seen_ts"] = ts
        slot["visibility"] = "visible"
        slot["miss_count"] = 0
        if slot["slot_id"] == self.primary_slot_id:
            self._primary_lost_since = 0.0
        slot["hit_count"] = int(slot.get("hit_count", 1)) + 1
        slot["visible_streak"] = int(slot.get("visible_streak", 0)) + 1
        recent = list(slot.get("hist_recent") or [])
        recent.append(blob["hist"].tolist())
        slot["hist_recent"] = recent[-3:]
        slot["provenance"].update({"position": "observed", "appearance": "observed",
                                   "motion": "observed" if slot["speed"] > 0.02 else "unknown"})
        obs = list(slot.get("observations") or [])
        obs.append({"frame": self._frame_seq, "ts": ts,
                    "center": list(blob["center"]), "bbox": list(blob["bbox"]),
                    "area_frac": blob["area_frac"]})
        slot["observations"] = obs[-60:]

    # ------------------------------------------------------------ decisions
    def _context(self) -> dict:
        if self.context_fn is None:
            return {}
        try:
            return self.context_fn() or {}
        except Exception:
            return {}

    def _choose_action(self, prediction: dict, slot: dict, now: float) -> dict:
        """Value-of-information choice over real actions.

        Candidate actions are the ones the Subject actually has on a fixed
        camera: inspect a region now, inspect at the predicted time, request a
        fresh full observation, search a wider region, or WAIT.  Nothing here
        knows which side of an occluder any object will use.
        """
        ctx = self._context()
        affect = ctx.get("affect") or {}
        needs = ctx.get("needs") or {}
        curiosity = _clip(float(affect.get("curiosity", 0.3)), 0.0, 1.0)
        fatigue = _clip(float(affect.get("fatigue", 0.1)), 0.0, 1.0)
        stress = _clip(float(affect.get("stress_load", 0.1)), 0.0, 1.0)
        uncertainty = 1.0 - float(prediction.get("confidence", 0.2))
        area = float(prediction.get("region_area_frac", 0.2))
        p_window = _clip(0.35 + 0.5 * float(prediction.get("confidence", 0.2)), 0.2, 0.9)
        value_info = (0.5 + 0.5 * uncertainty) * (1.0 + curiosity) * \
            (1.0 + 0.35 * float(needs.get("information", 0.3)))
        cost_obs = 0.10 * (1 + 2 * fatigue) * (1 + 1.5 * stress)
        cost_new = 0.16 * (1 + 2 * fatigue)
        cost_search = 0.24 * (1 + 2 * fatigue)
        delay = float(prediction.get("delay_s", 1.0))
        candidates = [
            {"action": "WAIT", "value": 0.0, "cost": 0.0,
             "why": "no extra evidence unless later frames contradict"},
            {"action": "INSPECT_REGION", "region": prediction.get("region"),
             "at": "predicted_time", "value": value_info * p_window,
             "cost": cost_obs * (0.6 + min(1.5, area * 4)),
             "why": "sample the predicted region when the object is due"},
            {"action": "INSPECT_REGION", "region": prediction.get("region"),
             "at": "now", "value": value_info * (1.0 - p_window) * 0.9,
             "cost": cost_obs * 0.8,
             "why": "early check because the prediction can still be wrong"},
            {"action": "NEW_OBSERVATION", "region": {"x1": 0.0, "y1": 0.0,
                                                     "x2": 1.0, "y2": 1.0},
             "at": "now", "value": value_info * (1.0 - p_window) + 0.15,
             "cost": cost_new, "why": "refresh the whole scene for any evidence"},
            {"action": "REACQUIRE_SEARCH",
             "region": {"x1": max(0.0, prediction["point"][0] - 0.45),
                        "y1": max(0.0, prediction["point"][1] - 0.45),
                        "x2": min(1.0, prediction["point"][0] + 0.45),
                        "y2": min(1.0, prediction["point"][1] + 0.45)},
             "at": "now", "value": value_info * 0.6,
             "cost": cost_search, "why": "wide re-acquisition when timing is unsure"},
        ]
        for c in candidates:
            c["score"] = round(float(c["value"]) - float(c["cost"]), 5)
            c["value"] = round(float(c["value"]), 5)
            c["cost"] = round(float(c["cost"]), 5)
        due = None
        if delay <= 0.4:
            candidates = [c for c in candidates
                          if not (c["action"] == "INSPECT_REGION" and c["at"] == "predicted_time")]
        best = max(candidates, key=lambda c: c["score"])
        if best["score"] <= 0.02:
            best = {"action": "WAIT", "value": 0.0, "cost": 0.0, "score": 0.0,
                    "why": "residual information value below action cost",
                    "region": None, "at": "none"}
        if best["action"] == "INSPECT_REGION":
            due = now + (0.20 if best["at"] == "now" else max(0.15, delay - 0.25))
        elif best["action"] == "NEW_OBSERVATION":
            due = now + 0.05
        elif best["action"] == "REACQUIRE_SEARCH":
            due = now + 0.15
        return {"candidates": candidates, "chosen": best,
                "due_at": due,
                "context": {"affect": {k: round(float(v), 4) for k, v in affect.items()
                                       if isinstance(v, (int, float))},
                            "needs": {k: round(float(v), 4) for k, v in needs.items()
                                      if isinstance(v, (int, float))},
                            "uncertainty": round(uncertainty, 4),
                            "p_window": round(p_window, 4)}}

    def _issue_prediction(self, slot: dict, now: float, occluder: dict | None) -> dict:
        pred = self.learner.predict(slot["center"], slot["velocity"],
                                    scale=slot["area_frac"], which="learned")
        frozen = self.learner.predict(slot["center"], slot["velocity"],
                                      scale=slot["area_frac"], which="frozen")
        delay = float(pred["delay_s"])
        t0 = float(slot["last_seen_at"])
        pid = "pred_" + uuid.uuid4().hex[:10]
        occ_id = "oce_" + uuid.uuid4().hex[:10]
        event = {
            "prediction_id": pid, "event_id": occ_id,
            "slot_id": slot["slot_id"], "object_uid": slot["object_uid"],
            "issued_at": now, "issued_iso": _iso(now),
            "issued_monotonic": time.monotonic(),
            "last_seen_at": t0, "last_seen_iso": _iso(t0),
            "occluded_for_s_before_issue": round(now - t0, 3),
            "target": "where_and_when_the_same_object_reappears",
            "last_center": list(slot["center"]),
            "last_bbox": list(slot["bbox"]),
            "last_velocity": list(slot["velocity"]),
            "last_speed": slot["speed"],
            "last_area_frac": slot["area_frac"],
            "basis_frames": [o["frame"] for o in slot["observations"][-5:]],
            "basis_observations": slot["observations"][-5:],
            "target_time_window": [round(t0 + float(pred["time_window_s"][0]), 3),
                                   round(t0 + float(pred["time_window_s"][1]), 3)],
            "delay_s": pred["delay_s"],
            "time_window_s": pred["time_window_s"],
            "t_equiv_s": pred["t_equiv_s"],
            "radius": pred["radius"],
            "predicted_reappear_at": round(t0 + delay, 3),
            "region": pred["region"], "region_area_frac": pred["region_area_frac"],
            "predicted_point": pred["point"],
            "confidence": pred["confidence"],
            "parameters": self.learner.summary("learned"),
            "parameters_frozen": self.learner.summary("frozen"),
            "frozen_prediction": frozen,
            "occluder_evidence": occluder,
            "predictor_version": "occlusion-prior-v1",
            "status": "frozen_before_outcome",
            "learning_allowed": bool(self.session and self.session.get("learning_allowed")),
        }
        decision = self._choose_action(pred, slot, now)
        decision.update({"decision_id": "dec_" + uuid.uuid4().hex[:10],
                         "event_id": occ_id, "prediction_id": pid,
                         "slot_id": slot["slot_id"], "at": now,
                         "chosen_action": decision["chosen"]["action"],
                         "reason": decision["chosen"]["why"],
                         "executed": False, "executed_at": None,
                         "due_at": decision.get("due_at")})
        _atomic_json(self.root / "predictions" / f"{pid}.json", event)
        _append_jsonl(self.root / "predictions.jsonl", event)
        _append_jsonl(self.root / "decisions.jsonl", decision)
        with self._lock:
            slot["prediction"] = pred
            slot["prediction_id"] = pid
            slot["occlusion_event_id"] = occ_id
            slot["visibility"] = "occluded"
            slot["miss_count"] = 0
            slot["occluded_at"] = now
            slot["provenance"].update({"position": "inferred", "motion": "inferred"})
            self.open_predictions[occ_id] = {
                "event_id": occ_id, "prediction_id": pid,
                "slot_id": slot["slot_id"], "issued_at": now,
                "decision_id": decision["decision_id"], "due_at": decision.get("due_at"),
                "action": decision["chosen"]["action"],
                "region": decision["chosen"].get("region"),
                "prediction": pred, "executed": False, "probes": [],
            }
        self._stats["occlusion_events"] += 1
        self._stats["predictions"] += 1
        self._event("occlusion", summary=(
            f"{slot['slot_id']} occluded; predict reappearance at "
            f"{pred['point']} in {pred['delay_s']}s (+-{pred['radius']:.3f})"),
            slot_id=slot["slot_id"], prediction_id=pid, event_id_occlusion=occ_id,
            center=slot["center"], velocity=slot["velocity"],
            region=pred["region"], delay_s=pred["delay_s"],
            confidence=pred["confidence"], action=decision["chosen"]["action"],
            decision_id=decision["decision_id"])
        return event

    def _probe(self, pending: dict, frame: np.ndarray, ts: float, seq: int) -> dict:
        slot = self.slots.get(pending["slot_id"]) or {}
        region = pending.get("region") or {"x1": 0, "y1": 0, "x2": 1, "y2": 1}
        h, w = frame.shape[:2]
        x1 = int(_clip(region["x1"], 0, 1) * w)
        x2 = int(_clip(region["x2"], 0, 1) * w)
        y1 = int(_clip(region["y1"], 0, 1) * h)
        y2 = int(_clip(region["y2"], 0, 1) * h)
        crop = frame[max(0, y1):max(1, y2), max(0, x1):max(1, x2)]
        mask = np.full(crop.shape[:2], 255, dtype=np.uint8)
        hist = appearance_hist(crop, mask, (0, 0, crop.shape[1], crop.shape[0]))
        sim = hist_similarity(hist, slot.get("hist"))
        # Look for a detected blob of the same appearance inside the region.
        blob_hit = None
        for blob in pending.get("_blobs") or []:
            c = blob["center"]
            if region["x1"] <= c[0] <= region["x2"] and region["y1"] <= c[1] <= region["y2"]:
                s = hist_similarity(blob["hist"], slot.get("hist"))
                if s > 0.45:
                    blob_hit = {"center": c, "similarity": round(s, 3)}
                    break
        result = {
            "probe_id": "prb_" + uuid.uuid4().hex[:8],
            "decision_id": pending.get("decision_id"),
            "event_id": pending["event_id"],
            "scheduled_at": pending.get("due_at"),
            "executed_at": ts, "frame": seq,
            "latency_s": round(max(0.0, ts - float(pending.get("due_at") or ts)), 3),
            "region": region,
            "appearance_similarity": round(sim, 4),
            "detected_blob": blob_hit,
            "result": ("object_evidence_in_region" if (blob_hit or sim > 0.62)
                       else "no_object_evidence"),
            "action": pending.get("action"),
        }
        pending["probes"].append(result)
        pending["executed"] = True
        _append_jsonl(self.root / "probes.jsonl", result)
        self._stats["probes"] += 1
        return result

    def _settle(self, slot: dict, blob: dict, now: float, ts: float,
                pending: dict, probe: dict | None) -> dict:
        pred = pending["prediction"]
        pid = pending["prediction_id"]
        occ_id = pending["event_id"]
        p0 = np.asarray(slot["center"], dtype=np.float64)
        pr = np.asarray(blob["center"], dtype=np.float64)
        t0 = float(slot["last_seen_at"])
        pred_point = np.asarray(pred["point"], dtype=np.float64)
        spatial = float(np.linalg.norm(pred_point - pr))
        temporal = float(ts - (t0 + float(pred["delay_s"])))
        region = pred["region"]
        in_region = bool(region["x1"] <= pr[0] <= region["x2"]
                         and region["y1"] <= pr[1] <= region["y2"])
        window = [t0 + float(pred["time_window_s"][0]),
                  t0 + float(pred["time_window_s"][1])]
        in_window = bool(window[0] <= ts <= window[1])
        sim = self._slot_similarity(slot, blob)
        dist_last = float(np.linalg.norm(pr - p0))
        # Identity is primarily supported by appearance; the prediction only
        # shifts the probability, it cannot veto a clear appearance match.
        p_same = _clip(0.74 * sim + 0.16 * math.exp(-spatial / 0.25)
                       + 0.12 * (1.0 if in_region else 0.0), 0.0, 1.0)
        hypotheses = [
            {"hypothesis": "same_object_returned", "p": round(p_same, 4),
             "evidence": {"appearance_similarity": round(sim, 4),
                          "distance_to_prediction": round(spatial, 4),
                          "in_predicted_region": in_region}},
            {"hypothesis": "new_object_entered", "p": round(_clip(1 - sim, 0.0, 1.0) * 0.6, 4)},
            {"hypothesis": "insufficient_evidence",
             "p": round(_clip(1.0 - p_same - (1 - sim) * 0.6, 0.0, 1.0), 4)},
        ]
        same = sim >= 0.45 and p_same >= 0.52
        settlement = {
            "prediction_id": pid, "event_id": occ_id,
            "slot_id": slot["slot_id"], "object_uid": slot["object_uid"],
            "settled_at": now, "settled_iso": _iso(now),
            "outcome": "reappeared" if same else "identity_rejected",
            "reappear_at": ts, "reappear_center": [round(float(x), 5) for x in pr],
            "reappear_bbox": blob["bbox"],
            "occlusion_duration_s": round(ts - t0, 3),
            "identity": {"p_same_object": round(p_same, 4),
                         "appearance_similarity": round(sim, 4),
                         "hypotheses": hypotheses},
            "errors": {"spatial_norm": round(spatial, 5),
                       "temporal_s": round(temporal, 3),
                       "in_predicted_region": in_region,
                       "in_time_window": in_window,
                       "region_area_frac": pred["region_area_frac"],
                       "distance_from_last_seen": round(dist_last, 5)},
            "probe": probe,
            "learning_allowed": bool(self.session and self.session.get("learning_allowed")),
        }
        observed_n = len(slot.get("observations") or [])
        duration = float(ts - t0)
        pre_speed = float(slot.get("speed") or 0.0)
        quality = {
            "observed_frames": observed_n,
            "pre_occlusion_speed": round(pre_speed, 4),
            "occlusion_duration_s": round(duration, 3),
            "appearance_similarity": round(sim, 4),
            "checks": {"min_observed_frames": 5, "min_speed": 0.015,
                       "duration_range_s": [0.25, 8.0],
                       "min_appearance_similarity": 0.55,
                       "min_pre_occlusion_streak": 8,
                       "min_gap_between_updates_s": 2.5},
            "eligible": False,
        }
        quality["eligible"] = bool(
            same and observed_n >= 5 and pre_speed >= 0.015
            and 0.25 <= duration <= 8.0 and sim >= 0.55
            and int(slot.get("pre_occlusion_streak", 0)) >= 8
            and (now - float(slot.get("last_learning_at") or 0.0)) >= 2.5)
        settlement["learning_quality"] = quality
        update = {"applied": False, "reason": "identity_rejected_or_eval"}
        if same:
            self._stats["reappearances"] += 1
            if settlement["learning_allowed"] and quality["eligible"]:
                update = self.learner.update({
                    "event_id": occ_id, "last_center": slot["center"],
                    "reappear_center": [float(x) for x in pr],
                    "velocity": slot["velocity"], "last_seen_at": t0,
                    "reappear_at": ts, "scale": slot["area_frac"]})
                if update.get("applied"):
                    self._stats["learning_updates"] += 1
                    slot["last_learning_at"] = now
                    # The very next prediction is issued with the new numbers;
                    # record the immediate effect so the chain is auditable.
                    after = self.learner.predict(
                        slot["center"], slot["velocity"], which="learned")
                    settlement["prediction_effect"] = {
                        "before": pred["point"], "after": after["point"],
                        "delta": [round(float(a - b), 5) for a, b in
                                  zip(after["point"], pred["point"])],
                        "t_equiv_before": pred.get("t_equiv_s"),
                        "t_equiv_after": after.get("t_equiv_s"),
                    }
            elif settlement["learning_allowed"]:
                update = {"applied": False, "reason": "quality_gate",
                          "checks": quality}
        else:
            self._stats["identity_rejected"] += 1
            slot["visibility"] = "lost"
            slot["identity"] = {"hypotheses": hypotheses,
                                "status": "returned_object_not_accepted",
                                "evidence": settlement["identity"]}
        settlement["model_update"] = update
        _append_jsonl(self.root / "settlements.jsonl", settlement)
        _atomic_json(self.root / "predictions" / f"{pid}.settled.json", settlement)
        if same:
            slot["visibility"] = "visible"
            slot["identity"] = {"hypotheses": hypotheses, "status": "same_object_returned",
                                "evidence": settlement["identity"]}
            slot["return_links"].append({"at": now, "event_id": occ_id,
                                         "prediction_id": pid,
                                         "p_same": round(p_same, 4)})
            slot["prediction"] = None
            slot["prediction_id"] = ""
            slot["provenance"].update({"position": "observed", "identity": "inferred"})
        with self._lock:
            self.open_predictions.pop(occ_id, None)
        if same:
            self._event("reappearance", summary=(
                f"{slot['slot_id']} returned at {settlement['reappear_center']} after "
                f"{settlement['occlusion_duration_s']}s; spatial_err={spatial:.3f}"),
                slot_id=slot["slot_id"], prediction_id=pid, settlement=settlement)
        else:
            self._event("identity_rejected", summary=(
                f"returning blob not accepted as {slot['slot_id']} "
                f"(p_same={p_same:.2f}); kept as a separate object"),
                slot_id=slot["slot_id"], hypotheses=hypotheses)
        return settlement

    def _process_frame(self, frame: np.ndarray, ts: float, seq: int,
                       lag: float) -> None:
        # World state advances on *capture* time.  Processing may lag behind the
        # sensor; using wall-clock here would corrupt velocity and occlusion
        # durations whenever the Subject is busy.
        now = ts
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        motion = 0.0
        if self._prev_gray is not None and self._prev_gray.shape == gray.shape:
            motion = float(np.mean(cv2.absdiff(gray, self._prev_gray)))
        self._prev_gray = gray
        fg, blobs = self._segments(frame)
        # The camera was unavailable for a while: real gap, not a fake frame.
        if self._last_frame_ts and ts - self._last_frame_ts > 1.0:
            self._gap_open = self._gap_open or {
                "started_at": self._last_frame_ts,
                "started_iso": _iso(self._last_frame_ts),
                "detected_at": ts,
                "expected_gap_s": round(ts - self._last_frame_ts, 3),
            }
        self._last_frame_ts = ts
        matched, free = self._match(blobs, now)
        # Update matched slots.
        for slot_id, blob in matched.items():
            slot = self.slots.get(slot_id)
            if not slot:
                continue
            if slot["visibility"] == "occluded":
                pending = self.open_predictions.get(slot.get("occlusion_event_id"))
                if pending is not None:
                    probe = None
                    if pending.get("executed") and pending.get("probes"):
                        probe = pending["probes"][-1]
                    settlement = self._settle(slot, blob, now, ts, pending, probe)
                    if settlement.get("outcome") == "reappeared":
                        self._update_slot(slot, blob, now, ts)
                    else:
                        # Identity continuity is not assumed: the blob becomes
                        # its own object; the old slot stays a lost hypothesis.
                        new_slot = self._new_slot(blob, now, ts, parent=slot)
                        new_slot["return_links"].append({
                            "candidate_return_of": slot["object_uid"],
                            "p_same": settlement["identity"]["p_same_object"]})
                else:
                    self._update_slot(slot, blob, now, ts)
                continue
            self._update_slot(slot, blob, now, ts)
        # Visible slots without a match: occlusion candidates.
        for slot in list(self.slots.values()):
            if slot["visibility"] != "visible" or slot["slot_id"] in matched:
                continue
            slot["miss_count"] = int(slot.get("miss_count", 0)) + 1
            if slot["miss_count"] >= 4:
                # 0.67 s of continuous absence: a flicker of one or two frames
                # must not become a scientific "occlusion".
                if int(slot.get("visible_streak", 0)) < 6:
                    slot["visibility"] = "lost"
                    continue
                slot["pre_occlusion_streak"] = int(slot.get("visible_streak", 0))
                slot["visible_streak"] = 0
                occluder = self._occluder_evidence(slot, blobs)
                self._issue_prediction(slot, now, occluder)
                if slot["slot_id"] == self.primary_slot_id:
                    self._primary_lost_since = now
        # Occluded slots that were not matched: uncertainty grows with time.
        for slot in list(self.slots.values()):
            if slot["visibility"] != "occluded":
                continue
            age = now - float(slot.get("occluded_at") or now)
            if slot.get("prediction"):
                slot["prediction"]["age_s"] = round(age, 2)
                slot["prediction"]["confidence_now"] = round(max(
                    0.02, float(slot["prediction"]["confidence"]) * math.exp(-age / 8.0)), 4)
            pending = self.open_predictions.get(slot.get("occlusion_event_id"))
            if pending and age > 9.0 and not pending.get("_timed_out"):
                pending["_timed_out"] = True
                self._stats.setdefault("timeouts", 0)
                self._stats["timeouts"] += 1
                rec = {"prediction_id": pending["prediction_id"],
                       "event_id": pending["event_id"], "slot_id": slot["slot_id"],
                       "settled_at": now, "outcome": "no_reappearance_within_9s",
                       "probe": (pending.get("probes") or [None])[-1],
                       "errors": {"spatial_norm": None, "temporal_s": None}}
                _append_jsonl(self.root / "settlements.jsonl", rec)
                with self._lock:
                    self.open_predictions.pop(pending["event_id"], None)
                self._event("prediction_timeout",
                            summary=f"{slot['slot_id']} did not return within 9s",
                            prediction_id=pending["prediction_id"])
        # New objects: only when no primary object is being attended, and only
        # a compact, saturated, scene-distinct blob that actually moved for
        # several frames may become that primary object.
        primary = self.slots.get(self.primary_slot_id) if self.primary_slot_id else None
        if primary is not None and primary["visibility"] in ("lost", "occluded"):
            if not self._primary_lost_since:
                self._primary_lost_since = now
            if now - self._primary_lost_since > 8.0:
                self.primary_slot_id = ""
                self._primary_lost_since = 0.0
                primary = None
        if primary is not None:
            for k in list(self.tentative):
                if now - float(self.tentative[k]["last"]) > 1.2:
                    self.tentative.pop(k, None)
        else:
            for blob in free:
                key = None
                for k, cand in self.tentative.items():
                    sim = hist_similarity(blob["hist"], cand["hist"])
                    dist = float(np.linalg.norm(np.asarray(blob["center"]) -
                                                np.asarray(cand["center"])))
                    if sim > 0.5 and dist < 0.18:
                        key = k
                        break
                if key is None:
                    key = "tnt_" + uuid.uuid4().hex[:8]
                    self.tentative[key] = {"hist": blob["hist"],
                                           "center": blob["center"],
                                           "first_center": blob["center"],
                                           "hits": 1, "last": now}
                else:
                    cand = self.tentative[key]
                    cand["hits"] = int(cand["hits"]) + 1
                    cand["center"] = blob["center"]
                    cand["hist"] = (0.7 * np.asarray(cand["hist"]) + 0.3 * blob["hist"])
                    cand["last"] = now
                cand = self.tentative.get(key)
                if cand and int(cand["hits"]) >= 5:
                    travelled = float(np.linalg.norm(
                        np.asarray(blob["center"]) - np.asarray(cand["first_center"])))
                    if (blob["area_frac"] <= 0.06 and blob["mean_s"] >= 62.0
                            and blob["distinctiveness"] >= 0.50 and travelled >= 0.02):
                        self.tentative.pop(key, None)
                        slot = self._new_slot(blob, now, ts)
                        self.primary_slot_id = slot["slot_id"]
                        self._primary_lost_since = 0.0
            for k in list(self.tentative):
                if now - float(self.tentative[k]["last"]) > 1.2:
                    self.tentative.pop(k, None)
        # Execute due probes on the *current* frame (real action).
        for pending in list(self.open_predictions.values()):
            if pending.get("executed") or not pending.get("due_at"):
                continue
            if now >= float(pending["due_at"]):
                pending["_blobs"] = blobs
                self._probe(pending, frame, ts, seq)
                for rec in self.decisions:
                    if rec.get("event_id") == pending["event_id"]:
                        rec["summary"] = (rec.get("summary") or "") + " | probe executed"
                # Persist the executed decision for replay.
                _append_jsonl(self.root / "probes.jsonl", {
                    "kind": "decision_executed",
                    "decision_id": pending.get("decision_id"),
                    "event_id": pending["event_id"],
                    "action": pending.get("action"),
                    "executed_at": ts, "scheduled_at": pending.get("due_at"),
                    "latency_s": round(max(0.0, ts - float(pending["due_at"] or ts)), 3),
                })
        self.buffer.record({"seq": seq, "capture_ts": ts,
                            "processed_ts": now, "lag_s": round(lag, 4),
                            "motion": round(motion, 2),
                            "blobs": len(blobs),
                            "visible_slots": sum(1 for s in self.slots.values()
                                                 if s["visibility"] == "visible")})
        if self.slots and seq % 2 == 0:
            _append_jsonl(self._session_path("tracks.jsonl"), {
                "seq": seq, "ts": round(ts, 4), "motion": round(motion, 2),
                "slots": [{"slot_id": s["slot_id"], "vis": s["visibility"],
                           "center": s["center"], "speed": s["speed"],
                           "area": s["area_frac"]}
                          for s in self.slots.values()]})

    def _occluder_evidence(self, slot: dict, blobs: list[dict]) -> dict | None:
        """A large, differently-coloured blob over the last position is
        evidence for an occluder rather than for the object leaving the scene."""
        last = slot["bbox"]
        best = None
        for blob in blobs:
            iou = _bbox_iou({"x1": last[0], "y1": last[1], "x2": last[2], "y2": last[3]},
                            {"x1": blob["bbox"][0], "y1": blob["bbox"][1],
                             "x2": blob["bbox"][2], "y2": blob["bbox"][3]})
            sim = hist_similarity(blob["hist"], slot["hist"])
            if iou > 0.15 and sim < 0.4 and blob["area_frac"] > slot["area_frac"] * 0.8:
                best = {"bbox": blob["bbox"], "area_frac": blob["area_frac"],
                        "appearance_similarity": round(sim, 3),
                        "overlap": round(iou, 3),
                        "interpretation": "a visibly different surface now covers the last position"}
        return best

    # ------------------------------------------------------------- outputs
    def _write_world_state(self) -> None:
        observed, inferred, unknown = [], [], []
        for s in self.slots.values():
            item = {"slot_id": s["slot_id"], "object_uid": s["object_uid"],
                    "visibility": s["visibility"], "center": s["center"],
                    "bbox": s["bbox"], "velocity": s["velocity"],
                    "age_s": round(_now() - s["last_seen_at"], 2),
                    "provenance": s["provenance"]}
            if s["visibility"] == "visible":
                observed.append(item)
            elif s["visibility"] == "occluded":
                item["prediction"] = {
                    "point": (s.get("prediction") or {}).get("point"),
                    "region": (s.get("prediction") or {}).get("region"),
                    "delay_s": (s.get("prediction") or {}).get("delay_s"),
                    "confidence": (s.get("prediction") or {}).get("confidence"),
                    "confidence_now": (s.get("prediction") or {}).get("confidence_now"),
                }
                inferred.append(item)
            else:
                unknown.append(item)
        state = {
            "updated_at": _now(), "updated_iso": _iso(_now()),
            "observed": observed, "inferred": inferred, "unknown": unknown,
            "attended_slot": self._attended_slot(),
            "open_predictions": [{"event_id": p["event_id"],
                                  "prediction_id": p["prediction_id"],
                                  "action": p.get("action"),
                                  "due_at": p.get("due_at"),
                                  "executed": p.get("executed")}
                                 for p in self.open_predictions.values()],
            "learner": self.learner.summary(),
            "frames": self.buffer.stats(),
            "stats": dict(self._stats),
            "session": {k: (self.session or {}).get(k) for k in (
                "session_id", "label", "started_at", "learning_allowed")},
            "gaps": self.gaps[-5:],
        }
        _atomic_json(self.root / "world_state.json", state)
        self._last_status_write = _now()

    def _attended_slot(self) -> dict | None:
        best = None
        for s in self.slots.values():
            score = (2.0 if s["visibility"] == "visible" else 1.0) + \
                min(1.0, s["speed"] * 2) + min(1.0, s["area_frac"] * 20)
            if best is None or score > best[0]:
                best = (score, s)
        if not best:
            return None
        s = best[1]
        return {"slot_id": s["slot_id"], "object_uid": s["object_uid"],
                "visibility": s["visibility"], "center": s["center"],
                "speed": s["speed"]}

    def status(self) -> dict:
        return {
            "active": bool(self.active),
            "session": self.session,
            "frames": self.buffer.stats(),
            "stats": dict(self._stats),
            "slots": [{"slot_id": s["slot_id"], "visibility": s["visibility"],
                       "center": s["center"], "speed": s["speed"],
                       "object_uid": s["object_uid"]}
                      for s in self.slots.values()],
            "open_predictions": len(self.open_predictions),
            "learner": self.learner.summary(),
            "learner_frozen": self.learner.summary("frozen") if self.learner.frozen else None,
            "error": self.error,
            "recent_events": list(self.decisions)[-8:],
            "names": self._names,
        }

    def snapshot(self) -> dict:
        self._write_world_state()
        data = self._load_json(self.root / "world_state.json") or {}
        data["slot_detail"] = [
            {k: s.get(k) for k in ("slot_id", "object_uid", "visibility",
                                   "center", "bbox", "velocity", "speed",
                                   "area_frac", "provenance", "identity",
                                   "occlusion_event_id", "prediction_id")}
            for s in self.slots.values()]
        return data

    def mark_learning(self, allowed: bool) -> dict:
        if self.session:
            self.session["learning_allowed"] = bool(allowed)
        self.learner.params["learning_enabled"] = bool(allowed)
        self.learner.save()
        return {"learning_allowed": bool(allowed)}

    # ---------------------------------------------------------- annotation
    def annotate(self, event_id: str, *, reappear_at: float | None = None,
                 center: list[float] | None = None, note: str = "",
                 source: str = "human_annotation") -> dict:
        """Store human ground truth.  This file is never read by the learner."""
        rec = {"event_id": event_id, "reappear_at": reappear_at,
               "reappear_center": center, "note": note, "source": source,
               "annotated_at": _now(), "annotated_iso": _iso(_now())}
        _append_jsonl(self.root / "annotations.jsonl", rec)
        _append_jsonl(self.root / "events.jsonl", {
            "event_id": "ann_" + uuid.uuid4().hex[:8], "kind": "human_annotation",
            "at": _now(), "iso": _iso(_now()), "target_event": event_id,
            "reappear_at": reappear_at, "reappear_center": center, "note": note})
        return rec

    def annotations(self) -> dict[str, dict]:
        rows = self._read_all("annotations.jsonl", 2000)
        return {r["event_id"]: r for r in rows if r.get("event_id")}

    def score_with_annotations(self) -> dict:
        return self.score(self.annotations())

    # -------------------------------------------------------------- naming
    def evidence_digest(self) -> str:
        h = hashlib.sha256()
        for name in ("predictions.jsonl", "settlements.jsonl", "learner.json"):
            path = self.root / name
            if path.is_file():
                h.update(path.read_bytes())
        return h.hexdigest()

    def bind_name(self, name: str, *, slot_id: str = "") -> dict:
        digest = self.evidence_digest()
        slot_id = slot_id or ((self._attended_slot() or {}).get("slot_id") or "")
        if not slot_id:
            return {"status": "no_slot", "name": name}
        slot = self.slots.get(slot_id)
        if not slot:
            return {"status": "unknown_slot", "slot_id": slot_id}
        entry = {"name": name, "slot_id": slot_id,
                 "object_uid": slot["object_uid"],
                 "bound_at": _now(), "bound_iso": _iso(_now()),
                 "source": "user_naming", "evidence_digest_before": digest,
                 "evidence_digest_after": self.evidence_digest(),
                 "slot_center_at_binding": list(slot["center"])}
        self._names[name] = entry
        _atomic_json(self.root / "names.json", self._names)
        _append_jsonl(self.root / "naming.jsonl", entry)
        self._event("name_bound", summary=f"user named {slot_id} as [{name}]",
                    slot_id=slot_id, name=name,
                    evidence_digest=entry["evidence_digest_after"])
        return {"status": "bound", **entry,
                "evidence_unchanged": entry["evidence_digest_before"] ==
                entry["evidence_digest_after"]}

    def _read_all(self, name: str, limit: int = 2000) -> list[dict]:
        path = self.root / name
        if not path.is_file():
            return []
        rows: deque = deque(maxlen=limit)
        try:
            with path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rows.append(json.loads(line))
                    except Exception:
                        continue
        except Exception:
            pass
        return list(rows)

    def retrieve(self, query: str, limit: int = 4) -> dict:
        """Rank the Subject's own occlusion memories for a language query.

        Tokens are character bigrams plus any bound user names.  This is
        retrieval, not interpretation: the packet contains event ids, numeric
        states, predictions and errors so Qwen can only talk about evidence
        that exists.
        """
        q = (query or "").strip()
        tokens = set()
        for i in range(len(q) - 1):
            tokens.add(q[i:i + 2])
        for ch in q:
            if ch.strip():
                tokens.add(ch)
        alias_slots = {v["slot_id"] for k, v in self._names.items()
                       if k and k in q}
        if not alias_slots and any(p in q for p in ("它", "这个", "那个", "该物体")) \
                and self._names:
            latest = max(self._names.values(), key=lambda v: v.get("bound_at") or 0)
            alias_slots.add(latest["slot_id"])
        events = self._read_all("settlements.jsonl", 400)
        preds = {p["prediction_id"]: p for p in self._read_all("predictions.jsonl", 400)}
        occ = {e["event_id"]: e for e in self._read_all("events.jsonl", 400)
               if e.get("kind") == "occlusion"}
        scored = []
        for s in events:
            pred = preds.get(s.get("prediction_id")) or {}
            text = " ".join(str(x) for x in (
                s.get("event_id"), s.get("slot_id"), s.get("outcome"),
                pred.get("predicted_point"), pred.get("delay_s"),
                pred.get("region"), s.get("reappear_center"),
                "reappear", "occlusion"))
            score = sum(1 for t in tokens if t and t in text)
            if s.get("slot_id") in alias_slots:
                score += 20
            score += 0.35 * (float(s.get("settled_at") or 0)
                             / max(1.0, _now()))
            if score > 0:
                scored.append((score, s, pred))
        scored.sort(key=lambda x: x[0], reverse=True)
        packets = []
        for score, s, pred in scored[:limit]:
            packets.append({
                "event_id": s.get("event_id"),
                "prediction_id": s.get("prediction_id"),
                "slot_id": s.get("slot_id"),
                "occluded_for_s": s.get("occlusion_duration_s"),
                "predicted_region": pred.get("region"),
                "predicted_point": pred.get("predicted_point"),
                "predicted_delay_s": pred.get("delay_s"),
                "predicted_time_window": pred.get("target_time_window"),
                "confidence": pred.get("confidence"),
                "params_at_prediction": pred.get("parameters"),
                "observed_reappearance": s.get("reappear_center"),
                "observed_reappearance_at": s.get("reappear_at"),
                "spatial_error": (s.get("errors") or {}).get("spatial_norm"),
                "temporal_error_s": (s.get("errors") or {}).get("temporal_s"),
                "in_predicted_region": (s.get("errors") or {}).get("in_predicted_region"),
                "model_update": s.get("model_update", {}).get("delta")
                if isinstance(s.get("model_update"), dict) else None,
                "probe": s.get("probe"),
                "provenance": {
                    "observed": ["reappear_center", "reappear_at"],
                    "subject_prediction": ["predicted_point", "region",
                                           "delay_s", "confidence"],
                    "inferred_or_model": ["model_update"],
                },
                "source": "object_world/settlements.jsonl",
            })
        return {"query": q, "matched": len(packets),
                "events_considered": len(events),
                "names": {k: v for k, v in self._names.items() if k in q},
                "packets": packets}

    def history(self, limit: int = 30) -> dict:
        return {"events": self._read_all("events.jsonl", limit),
                "predictions": self._read_all("predictions.jsonl", limit),
                "settlements": self._read_all("settlements.jsonl", limit),
                "decisions": self._read_all("decisions.jsonl", limit),
                "learner": self.learner.summary(),
                "learner_updates": self._read_all("learner_updates.jsonl", limit)}

    # ---------------------------------------------------------- offline score
    def score(self, truth: dict[str, dict] | None = None) -> dict:
        """Compare the four predictors on settled events.

        ``truth`` maps event_id -> {"reappear_at", "reappear_center"} from
        human annotation.  Without it the Subject's own settled observations
        are used and clearly labelled as such.
        """
        truth = truth or {}
        preds = {p["prediction_id"]: p
                 for p in self._read_all("predictions.jsonl", 1000)}
        settles = self._read_all("settlements.jsonl", 1000)
        rows = []
        for s in settles:
            if s.get("outcome") != "reappeared":
                continue
            pred = preds.get(s.get("prediction_id"))
            if not pred:
                continue
            gt = truth.get(s["event_id"]) or {}
            t_truth = float(gt.get("reappear_at") or s["reappear_at"])
            c_truth = np.asarray(gt.get("reappear_center")
                                 or s["reappear_center"], dtype=float)
            p0 = np.asarray(pred["last_center"], dtype=float)
            v = np.asarray(pred["last_velocity"], dtype=float)
            t0 = float(pred["last_seen_at"])
            area = float(pred.get("last_area_frac") or 0.02)
            half = max(0.03, math.sqrt(area) * 0.75)
            frozen = pred.get("frozen_prediction") or {}
            # Predictions are stored with the key ``predicted_point``; the
            # frozen snapshot keeps the learner's own ``point`` key.
            learned = {"point": pred.get("predicted_point"),
                       "region": pred.get("region"),
                       "radius": pred.get("radius"),
                       "delay_s": pred.get("delay_s"),
                       "time_window_s": pred.get("time_window_s")}
            preds4 = {}
            preds4["stay"] = (p0, half, None)
            preds4["constant_velocity"] = (p0 + v * max(0.0, t_truth - t0), half, None)
            for name, spec in (("frozen", frozen), ("learned", learned)):
                point = np.asarray(spec.get("point") or p0, dtype=float)
                region = spec.get("region") or {}
                if region:
                    rx = (region["x2"] - region["x1"]) / 2.0
                    ry = (region["y2"] - region["y1"]) / 2.0
                    r = max(rx, ry)
                else:
                    r = float(spec.get("radius") or 0.16)
                win = spec.get("time_window_s")
                delay = float(spec.get("delay_s") or 1.0)
                preds4[name] = (point, r, {
                    "temporal_error_s": abs((t0 + delay) - t_truth),
                    "in_time_window": bool(win and
                                           t0 + float(win[0]) <= t_truth <= t0 + float(win[1])),
                })
            row = {"event_id": s["event_id"], "prediction_id": s["prediction_id"],
                   "slot_id": s.get("slot_id"), "truth_source": ("human" if gt else "subject"),
                   "occlusion_duration_s": s.get("occlusion_duration_s"), "predictors": {}}
            for name, (point, r, extra) in preds4.items():
                d = float(np.linalg.norm(point - c_truth))
                region_hit = bool(abs(float(c_truth[0]) - point[0]) <= r
                                  and abs(float(c_truth[1]) - point[1]) <= r)
                row["predictors"][name] = {
                    "point": [round(float(x), 5) for x in point],
                    "spatial_error_norm": round(d, 4),
                    "spatial_error_px_640x480": round(d * math.sqrt(640 * 480), 1),
                    "region_half_width": round(r, 4),
                    "region_area_frac": round((2 * r) ** 2, 4),
                    "region_hit": region_hit,
                    "in_time_window": (extra or {}).get("in_time_window"),
                    "temporal_error_s": (extra or {}).get("temporal_error_s"),
                }
            rows.append(row)
        # Aggregate
        names = ["stay", "constant_velocity", "frozen", "learned"]
        summary = {}
        for name in names:
            vals = [r["predictors"][name] for r in rows]
            if not vals:
                summary[name] = {"n": 0}
                continue
            summary[name] = {
                "n": len(vals),
                "mean_spatial_error": round(float(np.mean(
                    [v["spatial_error_norm"] for v in vals])), 4),
                "median_spatial_error": round(float(np.median(
                    [v["spatial_error_norm"] for v in vals])), 4),
                "mean_region_area_frac": round(float(np.mean(
                    [v["region_area_frac"] for v in vals])), 4),
                "region_coverage": round(float(np.mean(
                    [1.0 if v["region_hit"] else 0.0 for v in vals])), 3),
                "mean_temporal_error_s": (round(float(np.mean(
                    [v["temporal_error_s"] for v in vals
                     if v["temporal_error_s"] is not None])), 3)
                    if any(v["temporal_error_s"] is not None for v in vals) else None),
                "timed_predictions": sum(
                    1 for v in vals if v["temporal_error_s"] is not None),
                "abstentions": sum(1 for v in vals
                                   if v["temporal_error_s"] is None),
            }
        return {"events_scored": len(rows), "rows": rows, "summary": summary}

    # -------------------------------------------------------------- language
    def language_context(self, query: str, limit: int = 2) -> str:
        packet = self.retrieve(query, limit=limit)
        if not packet["packets"]:
            return ""
        lines = ["[object world evidence: unlabeled occlusion memory]"]
        for p in packet["packets"]:
            lines.append(json.dumps(p, ensure_ascii=False))
        lines.append("[rule] cite event_id/prediction_id; prediction fields are "
                     "the subject's own pre-outcome guesses, not observations.")
        return "\n".join(lines)
