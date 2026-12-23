"""Local HTTP server for the Christus platform (stdlib only)."""
from __future__ import annotations

import json
import mimetypes
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

from christus_platform.runtime import PlatformRuntime  # noqa: E402

STATIC = ROOT / "static"
RUNTIME: PlatformRuntime | None = None
SESSION = None
AUTONOMY = None
AUTONOMY_THREAD = None
AUTONOMY_STOP = threading.Event()
ENGINE = None
VISION = None
AUDIO = None
LAST_USER_TS = 0.0
KNOWLEDGE_STATUS = {"ok": None, "directory": os.environ.get("CHRISTUS_KNOWLEDGE_DIR")}


def _start_text_engine():
    from christus_hybrid_local.engine import DEFAULT_MODEL, LocalCognitiveEngine
    from christus_hybrid_local.language import LocalCognitiveLanguage
    engine = LocalCognitiveEngine(
        model=DEFAULT_MODEL,
        context=int(os.environ.get("CHRISTUS_QWEN_CONTEXT", "4096")),
        n_gpu_layers=int(os.environ.get("CHRISTUS_QWEN_GPU_LAYERS", "16"))).start()
    return engine, LocalCognitiveLanguage(engine, max_tokens=512)


PROCESS_STARTED_AT = time.time()


def clock_status() -> dict:
    """Record wall clock, monotonic clock, timezone and NTP state.

    Absolute ordering must not be trusted when the machine is unsynchronised;
    timeouts and in-process windows use time.monotonic().
    """
    status = {
        "wall_time": time.time(),
        "monotonic": time.monotonic(),
        "timezone": time.tzname,
        "utc_offset_s": int(datetime.now().astimezone().utcoffset().total_seconds()),
        "time_timezone_s": int(time.timezone),
        "synchronized": False,
        "source": "unknown",
        "raw": "",
        "checked_at": time.time(),
    }
    offset = status["utc_offset_s"]
    status["utc_offset"] = f"{'+' if offset >= 0 else '-'}{abs(offset)//3600:02d}:{abs(offset)%3600//60:02d}"
    try:
        completed = subprocess.run(["w32tm", "/query", "/status"],
                                   capture_output=True, timeout=8)
        text = (completed.stdout or b"").decode("gbk", errors="replace")
        status["raw"] = text[-1200:]
        status["source"] = ("local_cmos" if "Local CMOS Clock" in text
                            else "w32time")
        status["synchronized"] = (("Leap" in text and "0(" in text)
                                  or "已同步" in text)
    except Exception as exc:
        status["raw"] = f"{type(exc).__name__}: {exc}"
    return status


def _record_model_switch(sess, phase: str, **detail) -> None:
    """Keep an auditable lifecycle record without claiming success early."""
    try:
        if sess.unified is not None:
            sess.unified.self_state["model_switch"] = {
                "phase": phase, "time": time.time(),
                "monotonic": time.monotonic(), **detail}
    except Exception:
        pass


def _vision_analyze(sess, image_path: str) -> dict:
    """Run the local VL model on one frame and ALWAYS restore the text engine.

    The 8 GB GPU cannot hold both engines, so this is a real swap.  A vision
    failure used to leave the text engine closed (the restore call came after the
    failing block), which killed the Subject's language cognition.  The restore
    now happens in `finally`.
    """
    global ENGINE
    from christus_hybrid_local.vision_engine import VisionEngine, free_gpu_mb
    restore_text = ENGINE is not None
    vision_error = None
    raw = None
    vision_model = None
    vision_mmproj = None
    with sess.lock:
        _record_model_switch(sess, "preparing", free_vram_mb=free_gpu_mb())
        if ENGINE is not None:
            ENGINE.close()
            ENGINE = None
        _record_model_switch(sess, "text_engine_closed", free_vram_mb=free_gpu_mb())
        try:
            vlm = VisionEngine(log_path=ROOT / "logs" / "vision.log").start()
            _record_model_switch(sess, "vision_ready", free_vram_mb=free_gpu_mb())
            try:
                prompt = (
                    "你是视觉理解模型。只根据图像回答，不识别身份、人脸或敏感属性。"
                    "若无法确定，明确说无法确定，不要编造。只输出 JSON："
                    '{"scene":"...","environment":"...","objects":['
                    '{"label":"...","visible_attributes":["..."],'
                    '"bounding_box":{"x1":0.0,"y1":0.0,"x2":0.0,"y2":0.0},'
                    '"uncertainty":0.0}],'
                    '"spatial_relations":[{"subject":"...","relation":"...",'
                    '"object":"...","uncertainty":0.0}],'
                    '"observable_changes":[],"unknown":[],"uncertainty":0.0}'
                    " bounding_box 必须是原图归一化坐标 [0,1]；只有确实能定位时才填，"
                    "不能定位时必须填 null，不要猜测。最多报告三个清楚可见的普通物体，优先非人物；每项最多两个短属性，最多三条空间关系。使用紧凑 JSON，务必闭合。")
                raw = vlm.analyze(image_path, prompt)
                vision_model = raw.get("model")
                vision_mmproj = raw.get("mmproj")
                _record_model_switch(sess, "vision_result_saved",
                                     model=vision_model)
            finally:
                vlm.close()
                _record_model_switch(sess, "vision_closed",
                                     free_vram_mb=free_gpu_mb())
        except Exception as exc:
            vision_error = f"{type(exc).__name__}: {exc}"
        finally:
            # Never leave the Subject without a text engine.
            if restore_text:
                try:
                    text_engine, text_language = _start_text_engine()
                    ENGINE = text_engine
                    text_language.context_builder = sess.builder
                    text_language.context_mode = getattr(sess.language,"context_mode","A2")
                    text_language.world_evidence_provider = sess.world_language_context
                    sess.language = text_language
                    sess.runtime.language = text_language
                    restored_name = str(getattr(text_language, "name", ""))
                    _record_model_switch(sess, "text_engine_restored",
                                         language=restored_name,
                                         free_vram_mb=free_gpu_mb())
                    if restored_name != "local-cognitive-engine":
                        raise RuntimeError(
                            f"text engine restored with unexpected language: {restored_name}")
                except Exception as exc:
                    _record_model_switch(sess, "text_restore_failed",
                                         error=f"{type(exc).__name__}: {exc}")
                    raise RuntimeError(
                        f"vision failed ({vision_error}); text engine restore failed: "
                        f"{type(exc).__name__}: {exc}") from exc
        if vision_error:
            _record_model_switch(sess, "failed", error=vision_error)
            raise RuntimeError(f"vision model failed: {vision_error}")
    response_text = str(raw.get("response") or "")
    response_dir = ROOT / "state" / "vision_model_responses"
    response_dir.mkdir(parents=True, exist_ok=True)
    response_path = response_dir / f"vision_{int(time.time())}.json"
    response_path.write_text(json.dumps(
        {"model": vision_model, "mmproj": vision_mmproj,
         "image": str(Path(image_path).resolve()), "response": response_text,
         "pid": os.getpid(), "process_started": PROCESS_STARTED_AT},
        ensure_ascii=False), encoding="utf-8")
    parsed = None
    try:
        from christus_hybrid_local.session import _parse_model_json
        parsed = _parse_model_json(response_text)
    except Exception:
        parsed = None
    return {"response": response_text, "parsed": parsed,
            "response_file": str(response_path), "model": vision_model,
            "mmproj": vision_mmproj}


def get_session():
    """One authoritative runtime/session for user interaction and autonomy."""
    global SESSION, ENGINE, VISION, AUDIO
    if SESSION is not None:
        return SESSION
    rt = get_runtime()
    from christus_affect_world.events import ExperienceLog
    from christus_hybrid_local.memory import LongTermMemory
    from christus_hybrid_local.session import HybridSession

    language = rt.language
    engine = None
    if os.environ.get("CHRISTUS_QWEN", "1") == "1":
        try:
            from christus_hybrid_local.language import LocalCognitiveLanguage
            if os.environ.get("CHRISTUS_EXTERNAL_LLM", "0") == "1":
                from christus_hybrid_local.external_engine import ExternalLLMEngine
                engine = ExternalLLMEngine().start()
                print("unified: external local LLM attached", flush=True)
            else:
                from christus_hybrid_local.engine import DEFAULT_MODEL, LocalCognitiveEngine
                engine = LocalCognitiveEngine(
                    model=DEFAULT_MODEL, context=int(os.environ.get("CHRISTUS_QWEN_CONTEXT", "4096")),
                    n_gpu_layers=int(os.environ.get("CHRISTUS_QWEN_GPU_LAYERS", "16"))).start()
                print("unified: Qwen3.5-9B attached", flush=True)
            language = LocalCognitiveLanguage(engine, max_tokens=512)
            ENGINE = engine
        except Exception as exc:
            print(f"unified: Qwen unavailable, fallback to platform language: {exc}",
                  flush=True)
    memory = LongTermMemory(ROOT / "state" / "unified_memory.db")
    try:
        memory.quarantine_concepts(
            "你好。请用一句话说明你现在能确定什么",
            "historical fallback/refusal generated concept; not verified knowledge")
        memory.set_concept_kind("识别用户反馈中的隐含信息", "skill")
        quality = memory.migrate_knowledge_quality()
        print(f"knowledge quality migration: {quality}", flush=True)
        try:
            inference_id = memory.backfill_inference_from_use()
            print(f"knowledge inference backfill: {inference_id}", flush=True)
            incomplete = memory.mark_incomplete_inferences()
            if incomplete:
                print(f"incomplete inferences marked: {incomplete}", flush=True)
            for inference in memory.inferences(100):
                if inference.get("status") == "model_inferred" and not inference.get("subject_evaluation"):
                    evaluation = memory.evaluate_inference(inference["inference_id"])
            for inference in memory.inferences(100):
                if (inference.get("influenced_at")
                        and not inference.get("influence_status")):
                    memory.mark_review_attempt(
                        inference["inference_id"], "invalid_no_evidence")
        except Exception as exc:
            print(f"knowledge inference backfill failed: {exc}", flush=True)
    except Exception as exc:
        print(f"knowledge quarantine failed: {exc}", flush=True)
    knowledge_dir = os.environ.get("CHRISTUS_KNOWLEDGE_DIR")
    if knowledge_dir:
        KNOWLEDGE_STATUS.clear()
        KNOWLEDGE_STATUS.update(_ingest_knowledge(memory, knowledge_dir))
        print(f"knowledge ingest: {KNOWLEDGE_STATUS}", flush=True)
    log = ExperienceLog(ROOT / "state" / "unified_events.db")
    SESSION = HybridSession(rt, language, memory, log, context_mode="A2",
                            affect_mode="A2", active=None)
    from functools import partial
    from christus_platform.desktop_contact import deliver
    SESSION.contact_port = partial(deliver, rt.store)
    SESSION.state_root = ROOT / "state"
    unified_path = ROOT / "state" / "unified_subject.json"
    if unified_path.exists():
        try:
            from christus_hybrid_local.unified_state import UnifiedSubjectState
            SESSION.unified = UnifiedSubjectState.load(unified_path)
            print(f"unified: restored state at step {SESSION.unified.step}", flush=True)
        except Exception as exc:
            raise RuntimeError("Refusing to replace unreadable unified state") from exc
        if SESSION.unified.subject_id != rt.public_state()["subject_id"]:
            raise RuntimeError("Checkpoint and unified state identify different subjects")
    if SESSION.unified is not None:
        SESSION.unified.step = rt.adapter.subject.clock.step
        from christus_hybrid_local.prospection import relationships
        relationships(SESSION)
        from christus_hybrid_local.prospection import evidence
        memory.transition_evidence = lambda query: evidence(SESSION.unified, query)
    if SESSION.unified is not None and not SESSION.unified.self_state.get("long_term_directions"):
        SESSION.unified.self_state["long_term_directions"] = [
            "认识物理世界", "理解语言", "理解人类", "理解自己",
            "研究情绪", "研究社会化", "持续学习", "世界与语言共同演化",
        ]
        SESSION.unified.self_state["long_term_direction_source"] = "user_reported"
    if SESSION.unified is not None:
        try:
            SESSION.init_self_development()
            SESSION.unified.save(ROOT / "state" / "unified_subject.json")
        except Exception as exc:
            print(f"self-development init failed: {exc}", flush=True)
    try:
        if SESSION.unified is not None:
            vu = SESSION.unified.self_state.get("last_vision_understanding")
            if vu:
                visual = memory.ingest_visual_understanding(vu)
                print(f"visual object ingest: {visual}", flush=True)
                orphaned = memory.quarantine_orphan_visual_links()
                if orphaned:
                    print(f"visual orphan links quarantined: {orphaned}", flush=True)
            application = SESSION.unified.self_state.get("last_application") or {}
            inference_id = application.get("inference_id")
            if inference_id:
                record = next((i for i in memory.inferences(100)
                               if i["inference_id"] == inference_id), None)
                if record and record.get("status") == "incomplete":
                    application["status"] = "unresolved_incomplete"
                    application["audit_status"] = "context_overflow_or_truncated_output"
                    SESSION.unified.self_state["last_application"] = application
                    SESSION.unified.save(ROOT / "state" / "unified_subject.json")
    except Exception as exc:
        print(f"visual object ingest failed: {exc}", flush=True)
    if VISION is None:
        try:
            from christus_hybrid_local.vision import VisionSensor
            VISION = VisionSensor(0, ROOT / "state" / "observations")
            SESSION.vision = VISION
            if SESSION.unified is not None:
                captures = SESSION.unified.self_state.get("standing_capture_times", [])
                VISION.capture_times = [t for t in captures if time.time() - t < 3600]
                if VISION.capture_times:
                    VISION.last_capture = max(VISION.capture_times)
        except Exception as exc:
            print(f"vision unavailable: {exc}", flush=True)
    if VISION is not None:
        # The Subject's own visual goal uses the same real capture + local VL
        # model path as the manual endpoint; no simulated images.
        SESSION.vision_analyzer = lambda path: _vision_analyze(SESSION, path)
        # Traceability: every visual row records which process/code observed it.
        try:
            newest = max((p.stat().st_mtime for p in
                          (ROOT.parent / "christus_hybrid_local").glob("*.py")),
                         default=0.0)
        except Exception:
            newest = 0.0
        SESSION.process_identity = {"pid": os.getpid(),
                                    "started_at": PROCESS_STARTED_AT,
                                    "code_mtime": newest}
        try:
            resolved = SESSION.memory.reconcile_visual_gaps()
            if resolved:
                print(f"vision: reconciled {resolved} visual gap(s) with stored links",
                      flush=True)
        except Exception as exc:
            print(f"visual gap reconcile failed: {exc}", flush=True)
        try:
            quarantined = SESSION.memory.quarantine_engine_failure_concepts()
            if quarantined:
                print(f"concepts: quarantined {quarantined} engine-failure summary(ies)",
                      flush=True)
        except Exception as exc:
            print(f"concept quarantine failed: {exc}", flush=True)
        try:
            capped = SESSION.memory.cap_model_hypothesis_inferences()
            if capped:
                print(f"inferences: capped {capped} model hypothesis(es) at theory_only",
                      flush=True)
        except Exception as exc:
            print(f"inference cap failed: {exc}", flush=True)
        try:
            basis = SESSION.memory.backfill_support_basis()
            if any(basis.values()):
                print(f"evidence: backfilled support_basis {basis}", flush=True)
        except Exception as exc:
            print(f"support_basis backfill failed: {exc}", flush=True)
        try:
            legacy = SESSION.memory.audit_legacy_applications()
            if any(legacy.values()):
                print(f"applications: corrected legacy credits {legacy}", flush=True)
        except Exception as exc:
            print(f"legacy application audit failed: {exc}", flush=True)
        try:
            boundaries = SESSION.memory.backfill_application_boundaries()
            if boundaries:
                print(f"applications: derived {boundaries} boundary condition(s)",
                      flush=True)
        except Exception as exc:
            print(f"application boundary backfill failed: {exc}", flush=True)
        try:
            migrated = SESSION.normalize_source_yield()
            if migrated:
                print(f"source_yield: migrated {migrated} legacy claim_sections field(s)",
                      flush=True)
        except Exception as exc:
            print(f"source_yield migration failed: {exc}", flush=True)
        try:
            seeded = SESSION.normalize_plan_lifecycle()
            if seeded:
                print(f"research plans: seeded {seeded} deferred lifecycle gate(s)",
                      flush=True)
        except Exception as exc:
            print(f"research plan lifecycle migration failed: {exc}", flush=True)
        try:
            invalid = SESSION.normalize_inference_acceptance()
            if invalid:
                print(f"inferences: downgraded {invalid} evidence-less acceptance(s)",
                      flush=True)
        except Exception as exc:
            print(f"inference acceptance normalization failed: {exc}", flush=True)
        try:
            social_fixed = SESSION.normalize_social_records()
            if social_fixed:
                print(f"social records: marked {social_fixed} encoding placeholder(s)",
                      flush=True)
        except Exception as exc:
            print(f"social record normalization failed: {exc}", flush=True)
        try:
            from christus_hybrid_local.autonomous import ensure_intent_fields
            if SESSION.unified is not None:
                pending = SESSION.unified.self_state.get("pending_learning_questions")
                normalized = ensure_intent_fields(
                    pending, ROOT / "state" / "learning_decisions.jsonl")
                if normalized:
                    SESSION.unified.self_state["pending_learning_questions"] = normalized
                    SESSION.unified.save(ROOT / "state" / "unified_subject.json")
                    print(f"intents: restored {len(normalized)} pending intent(s)",
                          flush=True)
        except Exception as exc:
            print(f"intent restore failed: {exc}", flush=True)
        # Authorization lives in the unified state; a restarted process must
        # re-arm the sensor or every capture fails with PermissionError.
        try:
            if SESSION.unified is not None:
                standing = bool(SESSION.unified.self_state.get(
                    "vision_standing_consent"))
                VISION.set_standing_consent(standing)
                if standing:
                    print("vision: restored standing consent", flush=True)
                until = float(SESSION.unified.self_state.get(
                    "vision_authorized_until") or 0.0)
                frames = int(SESSION.unified.self_state.get(
                    "vision_frames_remaining") or 0)
                # An expired grant must NOT be revived by a restart.
                if until > time.time() and frames > 0:
                    VISION.enable(seconds=until - time.time(), frames=frames)
                    print(f"vision: restored authorization for {frames} frame(s)",
                          flush=True)
                elif until or frames:
                    SESSION.unified.self_state["vision_authorized_until"] = 0
                    SESSION.unified.self_state["vision_frames_remaining"] = 0
                    print("vision: expired authorization cleared on restart",
                          flush=True)
        except Exception as exc:
            print(f"vision restore failed: {exc}", flush=True)
        try:
            if SESSION.unified is not None:
                until = float(SESSION.unified.self_state.get(
                    "vision_authorized_until") or 0.0)
                frames = int(SESSION.unified.self_state.get(
                    "vision_frames_remaining") or 0)
                authorized = ((until > time.time() and frames > 0)
                              or bool(SESSION.unified.self_state.get(
                                  "vision_standing_consent")))
                capability = dict(SESSION.unified.self_state.get(
                    "visual_capability") or {})
                capability.update({
                    "camera_authorized": authorized,
                    "standing_consent": bool(SESSION.unified.self_state.get(
                        "vision_standing_consent")),
                    "frames_remaining": frames,
                    "status": ("authorized_standing"
                               if SESSION.unified.self_state.get(
                                   "vision_standing_consent")
                               else "authorized" if authorized
                               else "blocked_awaiting_authorization"),
                    "note": ("no capture is attempted without explicit "
                             "time-limited authorization or standing consent"),
                    "time": time.time(),
                })
                SESSION.unified.self_state["visual_capability"] = capability
        except Exception as exc:
            print(f"vision capability record failed: {exc}", flush=True)
        try:
            from christus_hybrid_local.audio import AudioSensor
            if AUDIO is None:
                AUDIO = AudioSensor()
            SESSION.audio = AUDIO
            if SESSION.unified is not None:
                consent = bool(SESSION.unified.self_state.get(
                    "audio_standing_consent"))
                AUDIO.set_standing_consent(consent)
                SESSION.unified.self_state["audio_capability"] = {
                    "available": bool(AUDIO.status().get("available")),
                    "standing_consent": consent,
                    "session_active": False,
                    "asr": AUDIO.asr.status(),
                    "note": ("no session is resumed after restart; a new explicit "
                             "listen request is required"),
                    "time": time.time(),
                }
                print(f"audio: available={AUDIO.status().get('available')} "
                      f"consent={consent} asr={AUDIO.asr.backend}", flush=True)
        except Exception as exc:
            print(f"audio sensor unavailable: {exc}", flush=True)
        try:
            if SESSION.unified is not None:
                SESSION.unified.self_state["clock_status"] = clock_status()
        except Exception as exc:
            print(f"clock status record failed: {exc}", flush=True)
    if AUDIO is None:
        try:
            from christus_hybrid_local.audio import AudioSensor
            AUDIO = AudioSensor()
            SESSION.audio = AUDIO
            if SESSION.unified is not None:
                consent = bool(SESSION.unified.self_state.get(
                    "audio_standing_consent"))
                AUDIO.set_standing_consent(consent)
                SESSION.unified.self_state["audio_capability"] = {
                    "available": bool(AUDIO.status().get("available")),
                    "standing_consent": consent,
                    "session_active": False,
                    "asr": AUDIO.asr.status(),
                    "note": "no session is resumed after restart",
                    "time": time.time(),
                }
        except Exception as exc:
            print(f"audio sensor unavailable: {exc}", flush=True)
    if SESSION.unified is not None:
        try:
            perm = dict(SESSION.unified.self_state.get(
                "multisensory_permission") or {})
            perm.setdefault("microphone_permission", False)
            perm.setdefault("camera_permission", False)
            perm["microphone_active"] = False
            perm["camera_active"] = False
            perm["multimodal_active"] = False
            perm["active_session_id"] = ""
            if VISION is not None:
                VISION.set_standing_consent(bool(perm.get("camera_permission")))
            if AUDIO is not None:
                AUDIO.set_standing_consent(bool(perm.get("microphone_permission")))
            SESSION.unified.self_state["vision_standing_consent"] = bool(
                perm.get("camera_permission"))
            SESSION.unified.self_state["audio_standing_consent"] = bool(
                perm.get("microphone_permission"))
            SESSION.unified.self_state["multisensory_permission"] = perm
            print(f"multisensory: mic={perm.get('microphone_permission')} "
                  f"camera={perm.get('camera_permission')} active=false",
                  flush=True)
            timeline_added = SESSION.normalize_sensor_timeline()
            if timeline_added:
                print(f"sensor timeline: backfilled {timeline_added} event(s)",
                      flush=True)
        except Exception as exc:
            print(f"multisensory restore failed: {exc}", flush=True)
    try:
        if SESSION.ensure_world_model() is not None:
            print("object world: attached (unlabeled slots + occlusion prior)",
                  flush=True)
    except Exception as exc:
        print(f"object world unavailable: {type(exc).__name__}: {exc}", flush=True)
    from christus_hybrid_local.long02 import init
    init(SESSION)
    return SESSION

def _ingest_knowledge(memory, directory: str | None) -> dict:
    if not directory:
        return {"ok": False, "error": "CHRISTUS_KNOWLEDGE_DIR not set",
                "directory": None}
    try:
        from christus_hybrid_local.knowledge_sources import ingest_directory
        return ingest_directory(memory, directory)
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}",
                "directory": directory}


def start_autonomy():
    global AUTONOMY, AUTONOMY_THREAD
    if AUTONOMY_THREAD is not None:
        return
    sess = get_session()
    from christus_hybrid_local.autonomous import AutonomousLoop
    interval = float(os.environ.get("CHRISTUS_AUTONOMY_INTERVAL", "15"))
    AUTONOMY = AutonomousLoop(
        sess.runtime, sess, sess.log,
        state_path=ROOT / "state" / "unified_subject.json",
        pause_file=ROOT / "state" / "autonomy.pause",
        max_steps=0,
        interval_s=interval,
        max_qwen_calls=int(os.environ.get("CHRISTUS_AUTONOMY_QWEN_WINDOW", "6")) if ENGINE else 0,
        qwen_window_s=float(os.environ.get("CHRISTUS_AUTONOMY_WINDOW_S", "3600")),
        user_present_fn=lambda: False,
        retry_cooldown_s=float(os.environ.get("CHRISTUS_AUTONOMY_COOLDOWN_S", "900")),
    )

    def runner():
        last_scan = time.time()
        while not AUTONOMY_STOP.is_set():
            # The pause file used to be written by /api/autonomy but never read
            # by the server loop, so "paused" was decorative.
            if (AUTONOMY is not None and AUTONOMY.paused()):
                AUTONOMY_STOP.wait(interval)
                continue
            record = None
            try:
                # Memory is one SQLite connection shared by the chat and
                # autonomy threads; run the whole step under the session lock so
                # their cursors cannot interleave.
                step_session = get_session()
                started = time.time()
                with step_session.lock:
                    record = AUTONOMY.step()
                    if record and not record.get("action"):
                        record["action"] = (record.get("goal") or {}).get("kind")
                    if step_session.runtime.adapter.subject.clock.step != (step_session.runtime.last_checkpoint or {}).get("step"):
                        step_session.runtime.checkpoint()
                    if step_session.unified is not None:
                        step_session.unified.save(ROOT / "state" / "unified_subject.json")
                try:
                    with (ROOT / "logs" / "autonomy_steps.jsonl").open(
                            "a", encoding="utf-8") as fh:
                        fh.write(json.dumps({
                            "started": started, "finished": time.time(),
                            "action": record.get("action"),
                            "reason": record.get("reason"),
                            "goal": (record.get("goal") or {}).get("text"),
                            "kind": (record.get("goal") or {}).get("kind"),
                            "status": record.get("status"),
                            "wait_s": record.get("wait_s"),
                            "proactive": bool(record.get("_proactive")),
                        }, ensure_ascii=False) + "\n")
                except Exception:
                    pass
            except Exception as exc:
                print(f"autonomy step failed: {type(exc).__name__}: {exc}", flush=True)
                try:
                    (ROOT / "logs" / "autonomy.log").open("a", encoding="utf-8").write(
                        f"{time.time()} {type(exc).__name__}: {exc}\n")
                except Exception:
                    pass
                time.sleep(2.0)
            wait = interval
            if isinstance(record, dict) and record.get("wait_s"):
                # Re-check at least once a minute while blocked, instead of
                # writing a WAIT row every interval.
                wait = min(60.0, max(interval, float(record["wait_s"])))
            now = time.time()
            if now - last_scan > 300.0:
                last_scan = now
                with sess.lock:
                    status = _ingest_knowledge(sess.memory,
                                           os.environ.get("CHRISTUS_KNOWLEDGE_DIR"))
                KNOWLEDGE_STATUS.clear()
                KNOWLEDGE_STATUS.update(status)
            AUTONOMY_STOP.wait(wait)

    AUTONOMY_THREAD = threading.Thread(target=runner, name="christus-autonomy", daemon=True)
    AUTONOMY_THREAD.start()


def get_runtime():
    global RUNTIME
    if RUNTIME is None:
        RUNTIME = PlatformRuntime()
    return RUNTIME


def json_response(handler, code, payload):
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    handler.send_response(code)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def _iter_frames(frame):
    while frame is not None:
        yield frame
        frame = frame.f_back


class Handler(BaseHTTPRequestHandler):
    server_version = "ChristusPlatform/1.0"

    def log_message(self, fmt, *args):
        line = "%s - %s\n" % (self.address_string(), fmt % args)
        try:
            (ROOT / "logs" / "server.log").open("a", encoding="utf-8").write(line)
        except Exception:
            pass
        if os.environ.get("CHRISTUS_VERBOSE"):
            sys.stderr.write(line)

    def _read_json(self):
        n = int(self.headers.get("Content-Length", "0") or 0)
        raw = self.rfile.read(n) if n else b"{}"
        return json.loads(raw.decode("utf-8") or "{}")

    def _serve_static(self, path: str):
        rel = "index.html" if path in ("", "/") else path.lstrip("/")
        target = (STATIC / rel).resolve()
        if not str(target).startswith(str(STATIC.resolve())) or not target.is_file():
            json_response(self, 404, {"error": "not found"})
            return
        data = target.read_bytes()
        ctype = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
        self.send_response(200)
        self.send_header("Content-Type", ctype + ("; charset=utf-8" if ctype.startswith("text") else ""))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        try:
            u = urlparse(self.path)
            q = parse_qs(u.query)
            if u.path.startswith("/api/"):
                rt = get_runtime()
                if u.path == "/api/screen-watch" and hasattr(rt,"screen_watch"):
                    with rt.lock:
                        watch=rt.screen_watch
                        return json_response(self,200,dict(**watch.settings(),curiosity=rt.adapter.subject.affect_values()["curiosity"],paused=rt.paused,last=watch.latest(),error=watch.error))
                if u.path == "/api/timeline":
                    sess = get_session()
                    with sess.lock:
                        events = [dict(row) for row in sess.log._db.execute(
                            "SELECT ts, event_id AS id, provenance AS source, action AS detail "
                            "FROM events ORDER BY rowid DESC LIMIT 40")]
                        for event in events:
                            event["kind"] = "experience"
                        for row in sess.memory._db.execute(
                                "SELECT ts, decision_id, reason FROM learning_decisions "
                                "ORDER BY rowid DESC LIMIT 40"):
                            events.append(dict(ts=row[0], id=row[1], source="subject",
                                               kind="decision", detail=row[2]))
                        for row in rt.store.conn.execute(
                                "SELECT created_at, id, role, source FROM messages "
                                "ORDER BY id DESC LIMIT 40"):
                            events.append(dict(ts=row[0], id="message:" + str(row[1]),
                                               source=row[3], kind="dialogue", detail=row[2]))
                        for event in sess.unified.self_state.get("sensor_timeline", [])[-40:]:
                            events.append(dict(ts=event["timestamp"], id=event.get("event_id"),
                                               source=event.get("source"), kind=event.get("kind"),
                                               detail=event.get("observation_id")))
                        events.sort(key=lambda item: item["ts"], reverse=True)
                        return json_response(self, 200, {"subject_id": sess.unified.subject_id,
                                                         "events": events[:40]})
                if u.path == "/api/health":
                    return json_response(self, 200, {"ok": True, "service": "christus", "pid": os.getpid(),
                                                     "time": time.time()})
                if u.path.startswith("/api/world/"):
                    sess = get_session()
                    if u.path == "/api/world/status":
                        return json_response(self, 200, sess.world_status())
                    if u.path == "/api/world/snapshot":
                        return json_response(self, 200, sess.world_snapshot())
                    if u.path == "/api/world/history":
                        limit = int((q.get("limit") or ["40"])[0])
                        return json_response(self, 200, sess.world_history(limit))
                    if u.path == "/api/world/score":
                        world = sess.ensure_world_model()
                        return json_response(self, 200, world.score_with_annotations()
                                             if world else {"status": "not_attached"})
                    if u.path == "/api/world/retrieve":
                        world = sess.ensure_world_model()
                        query = str((q.get("q") or [""])[0])
                        return json_response(self, 200, world.retrieve(query)
                                             if world else {"status": "not_attached"})
                    if u.path == "/api/world/learner":
                        world = sess.ensure_world_model()
                        return json_response(self, 200, {
                            "learned": world.learner.summary("learned"),
                            "frozen": (world.learner.summary("frozen")
                                       if world.learner.frozen else None),
                            "updates": world._read_all("learner_updates.jsonl", 50)}
                            if world else {"status": "not_attached"})
                    return json_response(self, 404, {"error": "unknown world endpoint"})
                if u.path == "/api/state":
                    try:
                        payload = rt._state_snapshot()
                    except Exception:
                        payload = rt.public_state()
                    sess = get_session()
                    try:
                        if sess.unified is not None:
                            payload["unified_subject"] = sess.unified.to_dict()
                            payload["proactive_outbox"] = (
                                sess.unified.self_state.get("proactive_outbox") or [])
                            payload["proactive_unread"] = int(
                                sess.unified.self_state.get("proactive_unread") or 0)
                    except Exception as exc:
                        payload["unified_error"] = f"{type(exc).__name__}: {exc}"
                    payload["autonomy"] = {
                        "running": AUTONOMY_THREAD is not None,
                        "thread_alive": bool(AUTONOMY_THREAD and AUTONOMY_THREAD.is_alive()),
                        "history_len": len(AUTONOMY.history) if AUTONOMY else 0,
                        "paused": bool(AUTONOMY and AUTONOMY.paused()),
                        "qwen_calls": (AUTONOMY.qwen_calls if AUTONOMY else 0),
                        "qwen_calls_window": (AUTONOMY.qwen_calls_window if AUTONOMY else 0),
                        "last_action": (AUTONOMY.history[-1].get("action")
                                        if AUTONOMY and AUTONOMY.history else None),
                        "last_reason": (AUTONOMY.history[-1].get("reason")
                                        if AUTONOMY and AUTONOMY.history else None),
                        "last_wait": ((AUTONOMY.history[-1].get("wait"))
                                      if AUTONOMY and AUTONOMY.history else None),
                    }
                    return json_response(self, 200, payload)
                if u.path == "/api/proactive":
                    sess = get_session()
                    outbox = []
                    unread = 0
                    if sess.unified is not None:
                        outbox = list(sess.unified.self_state.get("proactive_outbox") or [])
                        unread = int(sess.unified.self_state.get("proactive_unread") or 0)
                    return json_response(self, 200, {"messages": outbox[-20:],
                                                     "unread": unread})
                if u.path == "/api/threads":
                    names = {t.ident: t.name for t in threading.enumerate()}
                    frames = sys._current_frames()
                    result = {}
                    for ident, frame in frames.items():
                        result[str(names.get(ident, ident))] = [
                            f"{f.f_code.co_filename}:{f.f_lineno} {f.f_code.co_name}"
                            for f in _iter_frames(frame)]
                    return json_response(self, 200, result)
                if u.path == "/api/sensors/status":
                    sess = get_session()
                    perm = dict(sess.unified.self_state.get(
                        "multisensory_permission") or {}) if sess.unified else {}
                    cam_stream = getattr(sess, "camera_stream", None)
                    aud_stream = getattr(sess, "audio_stream", None)
                    cam_active = bool(cam_stream and cam_stream.active)
                    mic_active = bool(aud_stream and aud_stream.active)
                    if sess.unified is not None:
                        perm["camera_active"] = cam_active
                        perm["microphone_active"] = mic_active
                        perm["multimodal_active"] = cam_active and mic_active
                        sess.unified.self_state["multisensory_permission"] = perm
                    return json_response(self, 200, {
                        "permission": perm,
                        "permission_granted": bool(
                            perm.get("microphone_permission")
                            or perm.get("camera_permission")),
                        "sensor_available": {
                            "microphone": bool(getattr(sess, "audio", None)
                                               and sess.audio.status().get("available")),
                            "camera": bool(getattr(sess, "vision", None)),
                        },
                        "sensor_active": {
                            "microphone": mic_active,
                            "camera": cam_active,
                        },
                        "audio": (sess.audio.status() if getattr(sess, "audio", None)
                                  else None),
                        "camera_stream": (cam_stream.status()
                                          if cam_stream else None),
                        "audio_stream": (aud_stream.status()
                                         if aud_stream else None),
                        "timeline_size": len((sess.unified.self_state.get(
                            "sensor_timeline") or []) if sess.unified else []),
                        "timeline": (sess.timeline_stats()
                                     if sess.unified is not None else {}),
                        "experience_bundles": (
                            sess.build_experience_bundles()
                            if sess.unified is not None else []),
                    })
                if u.path == "/api/audio/status":
                    sess = get_session()
                    audio = getattr(sess, "audio", None)
                    if audio is None:
                        return json_response(self, 200, {
                            "available": False, "error": "audio unavailable"})
                    payload = audio.status()
                    payload["capability"] = (sess.unified.self_state.get(
                        "audio_capability") if sess.unified is not None else None)
                    return json_response(self, 200, payload)
                if u.path == "/api/vision/status":
                    sess = get_session()
                    if sess.vision is None:
                        return json_response(self, 200, {"enabled": False,
                                                         "error": "vision unavailable"})
                    payload = sess.vision.status()
                    payload["retention_days"] = int(os.environ.get(
                        "CHRISTUS_VISION_RETENTION_DAYS", "0"))
                    payload["retention_note"] = ("0 = keep existing images; no automatic "
                                                 "deletion of history")
                    payload["process"] = getattr(sess, "process_identity", {})
                    understanding = (sess.unified.self_state.get("last_vision_understanding")
                                     if sess.unified is not None else None)
                    if understanding:
                        payload["understanding"] = understanding
                        payload["semantic_model"] = understanding.get("model")
                    return json_response(self, 200, payload)
                if u.path == "/api/vision/objects":
                    sess = get_session()
                    return json_response(self, 200, {
                        "objects": sess.memory.visual_objects(),
                        "relations": sess.memory.visual_relations(),
                        "links": sess.memory.visual_concept_links(),
                    })
                if u.path == "/api/sessions":
                    return json_response(self, 200, {"sessions": rt.sessions(
                        q.get("user_id", ["local-user"])[0])})
                if u.path == "/api/history":
                    sid = q.get("session_id", [""])[0]
                    return json_response(self, 200, {"messages": rt.history(sid)})
                if u.path == "/api/learning":
                    return json_response(self, 200, {"events": rt.learning()})
                if u.path == "/api/knowledge":
                    return json_response(self, 200, {"items": rt.knowledge_list()})
                if u.path == "/api/unified-knowledge":
                    sess = get_session()
                    return json_response(self, 200, {
                        "concepts": sess.memory.concepts(),
                        "gaps": sess.memory.knowledge_gaps(),
                        "documents": sess.memory.documents(),
                        "ingest": KNOWLEDGE_STATUS,
                    })
                if u.path == "/api/autonomy/decisions":
                    sess = get_session()
                    return json_response(self, 200, {"decisions": sess.memory.decisions(20)})
                if u.path == "/api/knowledge/revisions":
                    sess = get_session()
                    return json_response(self, 200, {"revisions": sess.memory.knowledge_revisions(20)})
                if u.path == "/api/knowledge/inferences":
                    sess = get_session()
                    return json_response(self, 200, {"inferences": sess.memory.inferences(20)})
                if u.path == "/api/settings":
                    return json_response(self, 200, {
                        "language": rt.language.name,
                        "external_bridge_configured": rt.external_language.enabled,
                        "internet": "Wikipedia/DuckDuckGo public endpoints",
                        "port": int(os.environ.get("CHRISTUS_PORT", "8765")),
                    })
                return json_response(self, 404, {"error": "unknown endpoint"})
            return self._serve_static(u.path)
        except Exception as exc:
            json_response(self, 500, {"error": f"{type(exc).__name__}: {exc}",
                                      "trace": traceback.format_exc()})

    def do_POST(self):
        try:
            u = urlparse(self.path)
            body = self._read_json()
            rt = get_runtime()
            if u.path == "/api/screen-watch" and hasattr(rt,"screen_watch"):
                host=self.headers.get("Host","")
                if (self.client_address[0]!="127.0.0.1" or host.split(":")[0] not in ("127.0.0.1","localhost")
                    or self.headers.get("Origin",f"http://{host}")!=f"http://{host}"
                    or self.headers.get_content_type()!="application/json"):
                    return json_response(self,403,{"error":"local request required"})
                rt.screen_watch.configure(body.get("enabled"),body.get("threshold"))
                return json_response(self,200,{"ok":True})
            if u.path == "/api/autonomy/step":
                if AUTONOMY is None:
                    return json_response(self, 409, {"error": "autonomy not running"})
                sess = get_session()
                with sess.lock:
                    record = AUTONOMY.step()
                    proactive = sess.maybe_proactive(record)
                    if sess.unified is not None:
                        sess.unified.save(ROOT / "state" / "unified_subject.json")
                return json_response(self, 200, {"record": record,
                                                 "proactive": proactive})
            if u.path == "/api/proactive/read":
                sess = get_session()
                with sess.lock:
                    if sess.unified is not None:
                        outbox = list(sess.unified.self_state.get("proactive_outbox") or [])
                        for item in outbox:
                            item["read"] = True
                        sess.unified.self_state["proactive_outbox"] = outbox
                        sess.unified.self_state["proactive_unread"] = 0
                        sess.unified.save(ROOT / "state" / "unified_subject.json")
                return json_response(self, 200, {"ok": True})
            if u.path == "/api/proactive/activate":
                sess = get_session()
                mid = str(body.get("message_id") or "")
                with sess.lock:
                    msg = next((m for m in (sess.unified.self_state.get("proactive_outbox") or [])
                                if m.get("message_id") == mid), None) if sess.unified else None
                    if msg is None:
                        return json_response(self, 404, {"error": "message not found"})
                    sess.unified.self_state["active_initiative"] = {
                        "message_id": msg.get("message_id"),
                        "experience_id": msg.get("experience_id"),
                        "goal_id": msg.get("goal_id"),
                        "kind": msg.get("goal_kind"),
                        "text": msg.get("text"),
                        "why": msg.get("goal_kind"),
                        "evidence": msg.get("evidence") or {},
                        "unresolved": [],
                        "time": msg.get("time"),
                    }
                    sess.unified.save(ROOT / "state" / "unified_subject.json")
                return json_response(self, 200, {"ok": True, "message_id": mid})
            if u.path == "/api/initiative/chat":
                sess = get_session()
                mid = str(body.get("message_id") or "")
                cid = str(body.get("conversation_id") or "")
                text = str(body.get("text") or "").strip()
                if not mid or not text:
                    return json_response(self, 400, {"error": "message_id/text required"})
                with sess.lock:
                    msg = next((m for m in (sess.unified.self_state.get("proactive_outbox") or [])
                                if m.get("message_id") == mid), None) if sess.unified else None
                    if msg is None:
                        return json_response(self, 404, {"error": "message not found"})
                    out = sess.initiative_turn(msg, text, cid or ("conv_" + mid))
                    sess.runtime.checkpoint()
                    sess.unified.save(ROOT / "state" / "unified_subject.json")
                return json_response(self, 200, out)
            if u.path == "/api/chat":
                return json_response(self, 200, self._subject_turn(body))
            if u.path == "/api/experiences/correct":
                sess = get_session()
                return json_response(self, 200, sess.correct_experience_predictor())
            if u.path == "/api/experiences/relations/predict":
                sess = get_session()
                return json_response(self, 200, sess.predict_event_relation())
            if u.path == "/api/experiences/relations":
                sess = get_session()
                bundles = list(sess.unified.self_state.get("experience_bundles") or [])
                return json_response(self, 200, {
                    "bundles": len(bundles),
                    "relations": [r for b in bundles
                                  for r in (b.get("event_relations") or [])],
                })
            if u.path == "/api/experiences/predict":
                sess = get_session()
                return json_response(self, 200, sess.experience_prediction())
            if u.path == "/api/experiences/investigate":
                sess = get_session()
                return json_response(self, 200, sess.investigate_experience(
                    str(body.get("problem_id") or "")))
            if u.path == "/api/experiences/persist":
                if self.client_address[0] != "127.0.0.1":
                    return json_response(self, 403, {"error": "local experience memory only"})
                sess = get_session()
                result = sess.persist_experience_bundles()
                if sess.unified is not None:
                    sess.unified.save(ROOT / "state" / "unified_subject.json")
                return json_response(self, 200, result)
            if u.path == "/api/experiences":
                sess = get_session()
                return json_response(self, 200, {
                    "experiences": sess.memory.sensor_experiences(50),
                    "problems": (sess.unified.self_state.get("experience_problems")
                                 if sess.unified else [])})
            if u.path == "/api/self/resources":
                sess = get_session()
                core = getattr(sess, "self_development", None)
                if core is None:
                    return json_response(self, 503, {"error": "core not initialized"})
                return json_response(self, 200, core.resource_inventory())
            if u.path == "/api/self/development/temporal":
                sess = get_session()
                core = getattr(sess, "self_development", None)
                if core is None:
                    return json_response(self, 503, {"error": "core not initialized"})
                result = core.run_temporal_cycle()
                if sess.unified is not None:
                    sess.unified.save(ROOT / "state" / "unified_subject.json")
                return json_response(self, 200, result)
            if u.path == "/api/self/development/reject":
                sess = get_session()
                core = getattr(sess, "self_development", None)
                if core is None:
                    return json_response(self, 503, {"error": "core not initialized"})
                result = core.reject_capability(
                    str(body.get("capability") or ""),
                    str(body.get("reason") or "ungrounded implementation"))
                if sess.unified is not None:
                    sess.unified.save(ROOT / "state" / "unified_subject.json")
                return json_response(self, 200, result)
            if u.path == "/api/self/development/open":
                sess = get_session()
                core = getattr(sess, "self_development", None)
                if core is None:
                    return json_response(self, 503, {"error": "core not initialized"})
                result = core.run_open_design()
                if sess.unified is not None:
                    sess.unified.save(ROOT / "state" / "unified_subject.json")
                return json_response(self, 200, result)
            if u.path == "/api/self/development/experience":
                sess = get_session()
                core = getattr(sess, "self_development", None)
                if core is None:
                    return json_response(self, 503, {"error": "core not initialized"})
                result = core.run_experience_cycle()
                if sess.unified is not None:
                    sess.unified.save(ROOT / "state" / "unified_subject.json")
                return json_response(self, 200, result)
            if u.path == "/api/self/development/validate_active":
                sess = get_session()
                core = getattr(sess, "self_development", None)
                if core is None:
                    return json_response(self, 503, {"error": "core not initialized"})
                tests = body.get("tests") or [
                    {"input": "盖在人身上", "expected": "覆盖在人身上"},
                    {"input": "覆盖在人身上", "expected": "覆盖在人身上"},
                    {"input": "盖着被子", "expected": "覆盖/被子"},
                    {"input": "白色外套", "expected": "白色外套"},
                    {"input": "蓝色和白色", "expected": "蓝色和白色"},
                    {"input": "黑色短发", "expected": "黑色短发"},
                ]
                result = core.validate_active(tests)
                if sess.unified is not None:
                    sess.unified.save(ROOT / "state" / "unified_subject.json")
                return json_response(self, 200, result)
            if u.path == "/api/self/development/status":
                sess = get_session()
                core = getattr(sess, "self_development", None)
                return json_response(self, 200, {
                    "capabilities": core.list_capabilities() if core else [],
                    "need": (sess.unified.self_state.get("capability_need")
                              if sess.unified else None),
                    "proposal": (sess.unified.self_state.get("development_proposal")
                                  if sess.unified else None),
                    "last": (sess.unified.self_state.get("last_development")
                              if sess.unified else None)})
            if u.path == "/api/self/development/assess":
                sess = get_session()
                core = getattr(sess, "self_development", None)
                if core is None:
                    return json_response(self, 503, {"error": "core not initialized"})
                need = core.assess_need()
                return json_response(self, 200, {"need": need,
                                                 "proposal": core.propose(need)})
            if u.path == "/api/self/development/run":
                sess = get_session()
                core = getattr(sess, "self_development", None)
                if core is None:
                    return json_response(self, 503, {"error": "core not initialized"})
                need = sess.unified.self_state.get("capability_need") or core.assess_need()
                result = core.run_cycle(need)
                if sess.unified is not None:
                    sess.unified.save(ROOT / "state" / "unified_subject.json")
                return json_response(self, 200, {"result": result,
                                                 "capabilities": core.list_capabilities()})
            if u.path == "/api/visual/track/record":
                if self.client_address[0] != "127.0.0.1":
                    return json_response(self, 403, {"error": "local tracking validation only"})
                sess = get_session()
                return json_response(self, 200, sess.record_object_track())
            if u.path == "/api/visual/track":
                if self.client_address[0] != "127.0.0.1":
                    return json_response(self, 403, {"error": "local tracking validation only"})
                sess = get_session()
                bbox = sess.memory.clean_bbox(body.get("bbox"))
                if bbox is None:
                    return json_response(self, 400, {"error": "normalized bbox required"})
                result = sess.start_object_tracking(
                    bbox, label=str(body.get("label") or ""),
                    entity_hint=str(body.get("entity_hint") or ""))
                return json_response(self, 200, result)
            if u.path == "/api/questions/investigate":
                sess = get_session()
                result = sess.investigate_question(
                    str(body.get("question_id") or ""))
                if sess.unified is not None:
                    sess.unified.save(ROOT / "state" / "unified_subject.json")
                return json_response(self, 200, result)
            if u.path == "/api/questions/identity":
                sess = get_session()
                result = sess.record_face_identity_evidence(
                    str(body.get("question_id") or ""),
                    str(body.get("source_observation") or ""),
                    str(body.get("target_observation") or ""),
                    float(body.get("cosine") or 0.0),
                    float(body.get("source_det") or 0.0),
                    float(body.get("target_det") or 0.0))
                if sess.unified is not None:
                    sess.unified.save(ROOT / "state" / "unified_subject.json")
                return json_response(self, 200, result)
            if u.path == "/api/questions/settle_predictions":
                sess = get_session()
                result = sess.settle_pending_question_predictions()
                if sess.unified is not None:
                    sess.unified.save(ROOT / "state" / "unified_subject.json")
                return json_response(self, 200, {"settled": result})
            if u.path == "/api/questions/consume":
                sess = get_session()
                result = sess.consume_question_evidence(
                    str(body.get("question_id") or ""),
                    force=bool(body.get("force")))
                if sess.unified is not None:
                    sess.unified.save(ROOT / "state" / "unified_subject.json")
                return json_response(self, 200, result)
            if u.path == "/api/questions/evaluate":
                sess = get_session()
                result = sess.evaluate_question_evidence(
                    str(body.get("question_id") or ""),
                    dict(body.get("analysis") or {}))
                if sess.unified is not None:
                    sess.unified.save(ROOT / "state" / "unified_subject.json")
                return json_response(self, 200, result)
            if u.path == "/api/questions/observe":
                sess = get_session()
                result = sess.observe_for_question(
                    str(body.get("question_id") or ""))
                if sess.unified is not None:
                    sess.unified.save(ROOT / "state" / "unified_subject.json")
                return json_response(self, 200, result)
            if u.path == "/api/questions":
                sess = get_session()
                questions = sess.form_questions()
                sess.unified.save(ROOT / "state" / "unified_subject.json")
                return json_response(self, 200, {
                    "questions": questions,
                    "error_classes": sess.classify_prediction_errors(),
                })
            if u.path == "/api/world/state":
                sess = get_session()
                result = sess.update_world_state()
                sess.unified.save(ROOT / "state" / "unified_subject.json")
                return json_response(self, 200, {
                    **result,
                    "world_state": sess.unified.world_state,
                })
            if u.path == "/api/visual/entity_continuity":
                sess = get_session()
                candidates = sess.entity_continuity_candidates()
                sess.unified.save(ROOT / "state" / "unified_subject.json")
                return json_response(self, 200, {
                    "candidates": candidates,
                    "status": "candidate_only",
                    "note": "no identity merge; same_identity remains unknown",
                })
            if u.path == "/api/visual/identity":
                if self.client_address[0] != "127.0.0.1":
                    return json_response(self, 403, {"error": "local identity validation only"})
                sess = get_session()
                result = sess.memory.visual_identity_assessment(
                    str(body.get("source_observation") or ""),
                    str(body.get("target_observation") or ""),
                    str(body.get("label") or ""))
                return json_response(self, 200, {"result": result,
                                                 "links": sess.memory.visual_identity_links(5)})
            if u.path == "/api/research/acquire_gap":
                if self.client_address[0] != "127.0.0.1":
                    return json_response(self, 403, {"error": "local research validation only"})
                sess = get_session()
                gap_id = str(body.get("gap_id") or "")
                gap = next((g for g in sess.memory.knowledge_gaps()
                            if str(g.get("gap_id")) == gap_id), None)
                if gap is None:
                    return json_response(self, 404, {"error": "open gap not found"})
                with sess.lock:
                    existing_obs = str(body.get("observation_id") or "")
                    if existing_obs:
                        acquisition = {"observation": {
                            "observation_id": existing_obs}, "source": "vision"}
                    else:
                        acquisition = sess.visual_observe(
                            analyze=True, goal_id="research:" + gap_id,
                            target_concept=str(gap.get("concept") or ""))
                    linked = sess.link_gap_acquisition(gap_id, acquisition)
                spec = sess.memory.observation_gap(gap)
                if spec is None:
                    return json_response(self, 409, {
                        "error": "gap has no retrievable evidence after acquisition",
                        "acquisition": acquisition})
                from christus_hybrid_local.autonomous import (
                    LearningGoal, research_plan_for)
                goal = LearningGoal(
                    "gap:" + gap_id, "knowledge_gap",
                    str(gap.get("concept") or ""), str(gap.get("question") or ""),
                    0.85, 0.75, 0.25, False,
                    "target-directed acquisition validation",
                    {"gap_id": gap_id, "grounded": True,
                     "evidence_signature": spec.get("evidence_signature"),
                     "target_entity": spec.get("target_entity"),
                     "expected_information_gain": 0.6,
                     "routes": spec.get("possible_research_actions") or []})
                plan = research_plan_for(goal)
                with sess.lock:
                    result = sess.memory.evaluate_observation_gap(
                        gap_id, plan, "acquisition_validation_" + str(int(time.time())))
                updated = sess.memory.gap_for(str(gap.get("concept") or ""),
                                              include_resolved=True)
                return json_response(self, 200, {
                    "gap_id": gap_id, "acquisition": acquisition,
                    "linked": linked, "result": result,
                    "research": (json.loads(updated.get("research_json") or "{}")
                                 if updated else {}),
                    "gap": updated})
            if u.path == "/api/research/evaluate_gap":
                if self.client_address[0] != "127.0.0.1":
                    return json_response(self, 403, {"error": "local research validation only"})
                sess = get_session()
                gap_id = str(body.get("gap_id") or "")
                gap = next((g for g in sess.memory.knowledge_gaps()
                            if str(g.get("gap_id")) == gap_id), None)
                if gap is None:
                    return json_response(self, 404, {"error": "open gap not found"})
                spec = sess.memory.observation_gap(gap)
                if not spec:
                    return json_response(self, 409, {
                        "error": "gap has no retrievable observation evidence"})
                from christus_hybrid_local.autonomous import (
                    LearningGoal, research_plan_for)
                goal = LearningGoal(
                    "gap:" + gap_id, "knowledge_gap",
                    str(gap.get("concept") or ""), str(gap.get("question") or ""),
                    0.85, 0.75, 0.25, False,
                    "manual closed-loop validation over stored evidence",
                    {"gap_id": gap_id, "grounded": True,
                     "evidence_signature": spec.get("evidence_signature"),
                     "target_entity": spec.get("target_entity"),
                     "expected_information_gain": 0.6,
                     "routes": spec.get("possible_research_actions") or []})
                plan = research_plan_for(goal)
                result = sess.memory.evaluate_observation_gap(
                    gap_id, plan, "manual_validation_" + str(int(time.time())))
                updated = sess.memory.gap_for(str(gap.get("concept") or ""),
                                              include_resolved=True)
                return json_response(self, 200, {
                    "gap_id": gap_id, "result": result,
                    "research": (json.loads(updated.get("research_json") or "{}")
                                 if updated else {}),
                    "gap": updated})
            if u.path == "/api/sensors/analyze_keyframe":
                if self.client_address[0] != "127.0.0.1":
                    return json_response(self, 403, {"error": "local sensor control only"})
                sess = get_session()
                result = sess.visual_analyze_keyframe()
                if sess.unified is not None:
                    sess.unified.save(ROOT / "state" / "unified_subject.json")
                return json_response(self, 200, result)
            if u.path == "/api/sensors/snapshot":
                if self.client_address[0] != "127.0.0.1":
                    return json_response(self, 403, {"error": "local sensor control only"})
                sess = get_session()
                stream = getattr(sess, "camera_stream", None)
                if stream is None or not stream.active:
                    return json_response(self, 409, {"error": "camera stream is not active"})
                path = ROOT / "state" / "observations" / (
                    "stream_" + time.strftime("%Y%m%d_%H%M%S") + "_" +
                    os.urandom(3).hex() + ".jpg")
                try:
                    info = stream.snapshot(path)
                except Exception as exc:
                    return json_response(self, 500, {
                        "error": f"{type(exc).__name__}: {exc}"})
                return json_response(self, 200, info)
            if u.path in ("/api/sensors/permissions", "/api/sensors/session"):
                if self.client_address[0] != "127.0.0.1":
                    return json_response(self, 403, {"error": "local sensor control only"})
                sess = get_session()
                if u.path == "/api/sensors/permissions":
                    if bool(body.get("grant")):
                        result = sess.grant_multisensory_permission(
                            microphone=bool(body.get("microphone", True)),
                            camera=bool(body.get("camera", True)),
                            source=str(body.get("source") or "user_explicit"))
                    else:
                        result = sess.revoke_multisensory_permission(
                            source=str(body.get("source") or "user_explicit"))
                    if sess.unified is not None:
                        sess.unified.save(ROOT / "state" / "unified_subject.json")
                    return json_response(self, 200, result)
                action = str(body.get("action") or "start")
                if action == "stop":
                    result = sess.stop_continuous_streams()
                else:
                    seconds_raw = body.get("seconds")
                    seconds = (30.0 if seconds_raw is None
                               else float(seconds_raw))
                    result = sess.start_continuous_streams(
                        seconds=seconds,
                        camera=bool(body.get("camera", True)),
                        microphone=bool(body.get("microphone", True)),
                        reason=str(body.get("reason") or
                                   "subject-selected multisensory stream"))
                if sess.unified is not None:
                    sess.unified.save(ROOT / "state" / "unified_subject.json")
                return json_response(self, 200, result)
            if u.path in ("/api/audio/consent", "/api/audio/listen",
                          "/api/audio/stop"):
                if self.client_address[0] != "127.0.0.1":
                    return json_response(self, 403, {"error": "local microphone control only"})
                sess = get_session()
                audio = getattr(sess, "audio", None)
                if audio is None:
                    return json_response(self, 503, {"error": "audio unavailable"})
                if u.path == "/api/audio/consent":
                    enabled = bool(body.get("standing_consent"))
                    result = audio.set_standing_consent(enabled)
                    if enabled:
                        result = audio.start_session(
                            seconds=float(body.get("session_seconds") or 30),
                            reason=str(body.get("reason") or "user enabled microphone"))
                    if sess.unified is not None:
                        sess.unified.self_state["audio_standing_consent"] = enabled
                        sess.unified.self_state["audio_standing_consent_at"] = time.time()
                        sess.unified.self_state["audio_capability"] = {
                            "available": bool(result.get("available")),
                            "standing_consent": enabled,
                            "session_active": bool(result.get("session_active")),
                            "asr": result.get("asr"),
                            "note": "single segment per explicit session; raw audio transient",
                            "time": time.time(),
                        }
                        sess.unified.save(ROOT / "state" / "unified_subject.json")
                    return json_response(self, 200, result)
                if u.path == "/api/audio/stop":
                    result = audio.stop_session()
                    if sess.unified is not None:
                        sess.unified.self_state["audio_capability"] = {
                            "available": bool(result.get("available")),
                            "standing_consent": bool(audio.standing_consent),
                            "session_active": False,
                            "asr": audio.asr.status(),
                            "time": time.time(),
                        }
                        sess.unified.save(ROOT / "state" / "unified_subject.json")
                    return json_response(self, 200, result)
                if not audio.standing_consent:
                    return json_response(self, 403, {
                        "status": "audio_blocked",
                        "reason": "microphone standing consent is off"})
                result = sess.audio_observe(
                    seconds=float(body.get("seconds") or 5),
                    reason=str(body.get("reason") or "explicit listen request"))
                if sess.unified is not None:
                    sess.unified.save(ROOT / "state" / "unified_subject.json")
                return json_response(self, 200, result)
            if u.path == "/api/self/revision":
                if self.client_address[0] != "127.0.0.1":
                    return json_response(self, 403, {"error": "local self revision only"})
                sess = get_session()
                result = sess.record_self_model_revision(
                    reason=str(body.get("reason") or "evidence-based revision"),
                    evidence=list(body.get("evidence") or []),
                    limitation_add=str(body.get("limitation_add") or ""),
                    capability_add=str(body.get("capability_add") or ""))
                if sess.unified is not None:
                    sess.unified.save(ROOT / "state" / "unified_subject.json")
                return json_response(self, 200, result)
            if u.path == "/api/social/creator":
                if self.client_address[0] != "127.0.0.1":
                    return json_response(self, 403, {"error": "local social record only"})
                sess = get_session()
                result = sess.record_creator_relationship(
                    statement=str(body.get("statement") or
                                  "她看到的人是它的创造者"),
                    speaker=str(body.get("speaker") or "使用者"),
                    entity_id=str(body.get("entity_id") or
                                  "ent_ed6cd4bf76d7"),
                    observation_id=str(body.get("observation_id") or
                                       "obs_27d1ec9b0f"))
                if sess.unified is not None:
                    sess.unified.save(ROOT / "state" / "unified_subject.json")
                return json_response(self, 200, result)
            if u.path in ("/api/vision/enable", "/api/vision/disable", "/api/vision/capture",
                          "/api/vision/analyze", "/api/vision/consent"):
                if self.client_address[0] != "127.0.0.1":
                    return json_response(self, 403, {"error": "local camera control only"})
                sess = get_session()
                if sess.vision is None:
                    return json_response(self, 503, {"error": "vision unavailable"})
                if u.path == "/api/vision/consent":
                    enabled = bool(body.get("standing_consent"))
                    result = sess.vision.set_standing_consent(enabled)
                    if sess.unified is not None:
                        sess.unified.self_state["vision_standing_consent"] = enabled
                        sess.unified.self_state["vision_standing_consent_source"] = (
                            "user_explicit" if enabled else "user_revoked")
                        sess.unified.self_state["vision_standing_consent_at"] = time.time()
                        sess.unified.self_state["visual_capability"] = {
                            "camera_authorized": enabled,
                            "standing_consent": enabled,
                            "frames_remaining": int(getattr(sess.vision, "frames_remaining", 0)),
                            "status": ("authorized_standing" if enabled
                                       else "blocked_awaiting_authorization"),
                            "note": ("standing consent: single frames, rate-limited; "
                                     "no recording"),
                            "time": time.time(),
                        }
                        sess.unified.save(ROOT / "state" / "unified_subject.json")
                    return json_response(self, 200, result)
                if u.path == "/api/vision/enable":
                    result = sess.vision.enable()
                    if sess.unified is not None:
                        sess.unified.self_state["vision_authorized_until"] = result["authorized_until"]
                        sess.unified.self_state["vision_frames_remaining"] = result["frames_remaining"]
                        sess.unified.save(ROOT / "state" / "unified_subject.json")
                    return json_response(self, 200, result)
                if u.path == "/api/vision/disable":
                    result = sess.vision.disable()
                    if sess.unified is not None:
                        sess.unified.self_state["vision_authorized_until"] = 0
                        sess.unified.self_state["vision_frames_remaining"] = 0
                        sess.unified.save(ROOT / "state" / "unified_subject.json")
                    return json_response(self, 200, result)
                if u.path == "/api/vision/capture":
                    with sess.lock:
                        observed = sess.observe()
                        if observed["status"] != "directly_observed":
                            code = 403 if observed.get("error_type") == "PermissionError" else 503
                            return json_response(self, code, observed)
                        sess.unified.save(ROOT / "state" / "unified_subject.json")
                        return json_response(self, 200, observed["observation"])
                # One-shot deployment acceptance: analyze the already saved image,
                # never re-collect the camera for this test.
                if u.path == "/api/vision/analyze":
                    image_path = str(body.get("image_path") or
                                     (sess.unified.self_state.get("last_observation") or {}).get("path", ""))
                    image = Path(image_path)
                    if not image.is_file() or not str(image.resolve()).startswith(
                            str((ROOT / "state" / "observations").resolve())):
                        return json_response(self, 400, {"error": "observation image required"})
                    if AUTONOMY is not None:
                        AUTONOMY.pause_file = ROOT / "state" / "autonomy.pause"
                        AUTONOMY.pause_file.write_text("vision", encoding="utf-8")
                    try:
                        with sess.lock:
                            if ENGINE is not None:
                                ENGINE.close()
                            from christus_hybrid_local.vision_engine import VisionEngine
                            vlm = VisionEngine().start()
                            try:
                                prompt = (
                                    "你是视觉理解模型。只根据图像回答，不识别身份、人脸或敏感属性。"
                                    "若无法确定，明确说无法确定，不要编造。"
                                    "只输出 JSON："
                                    '{"scene":"...","environment":"...","objects":['
                                    '{"label":"...","visible_attributes":["..."],'
                                    '"bounding_box":null,"uncertainty":0.0}],'
                                    '"spatial_relations":[{"subject":"...","relation":"...",'
                                    '"object":"...","uncertainty":0.0}],'
                                    '"observable_changes":[],"unknown":[],"uncertainty":0.0}')
                                raw = vlm.analyze(image, prompt)
                            finally:
                                vlm.close()
                            text_engine, text_language = _start_text_engine()
                            globals()["ENGINE"] = text_engine
                            sess.language = text_language
                            sess.runtime.language = text_language
                    finally:
                        if AUTONOMY is not None:
                            AUTONOMY.pause_file.unlink(missing_ok=True)
                    response_text = raw.get("response", "")
                    response_dir = ROOT / "state" / "vision_model_responses"
                    response_dir.mkdir(parents=True, exist_ok=True)
                    response_path = response_dir / f"vision_{int(time.time())}.json"
                    response_path.write_text(json.dumps(
                        {"model": raw.get("model"), "mmproj": raw.get("mmproj"),
                         "image": str(image.resolve()), "response": response_text},
                        ensure_ascii=False), encoding="utf-8")
                    parsed = None
                    try:
                        import re as _re
                        match = _re.search(r"\{.*\}", response_text, _re.S)
                        parsed = json.loads(match.group(0)) if match else None
                    except Exception:
                        parsed = None
                    memory_id = sess.memory.add(
                        f"[vision model] image={image.name}; {response_text[:3000]}",
                        kind="semantic", source="model", status="model_inferred",
                        confidence=0.5, importance=0.65, subject_key="视觉观察")
                    if sess.unified is not None:
                        sess.record_sensor_event(
                            "vision", "stream_keyframe_analysis",
                            {"timestamp": time.time(),
                             "uncertainty": 0.5 if parsed else 0.8},
                            observation_id=image.stem)
                    structured_id = None
                    if parsed is not None:
                        structured_id = sess.memory.add(
                            "[vision structured] " + json.dumps(parsed, ensure_ascii=False)[:3000],
                            kind="semantic", source="model", status="model_inferred",
                            confidence=0.45, importance=0.65, subject_key="视觉观察",
                            evidence_ids=[memory_id])
                    if sess.unified is not None:
                        sess.unified.self_state["last_vision_understanding"] = {
                            "observation_id": (sess.unified.self_state.get("last_observation") or {}).get("observation_id"),
                            "image": str(image.resolve()), "response_file": str(response_path),
                            "memory_id": memory_id, "structured_memory_id": structured_id,
                            "parsed": parsed,
                            "model": raw.get("model"), "mmproj": raw.get("mmproj"),
                            "status": "model_inferred", "time": time.time(),
                        }
                        sess.unified.save(ROOT / "state" / "unified_subject.json")
                    return json_response(self, 200, {
                        "response": response_text, "parsed": parsed,
                        "image": str(image.resolve()), "memory_id": memory_id,
                        "response_file": str(response_path),
                    })
                # unreachable: capture handled above
                if u.path == "/api/vision/capture":
                    return json_response(self, 500, {"error": "capture path error"})
            if u.path.startswith("/api/world/"):
                sess = get_session()
                world = sess.ensure_world_model()
                if world is None:
                    return json_response(self, 503, {"error": "world model unavailable"})
                if u.path == "/api/world/start":
                    if body.get("learning") is not None:
                        world.mark_learning(bool(body.get("learning")))
                    result = sess.world_start(
                        label=str(body.get("label") or ""),
                        seconds=float(body.get("seconds") or 15.0),
                        fps=float(body.get("fps") or 6.0))
                    if sess.unified is not None:
                        sess.unified.save(ROOT / "state" / "unified_subject.json")
                    return json_response(self, 200, result)
                if u.path == "/api/world/stop":
                    result = sess.world_stop(str(body.get("reason") or "user_stop"))
                    if sess.unified is not None:
                        sess.unified.save(ROOT / "state" / "unified_subject.json")
                    return json_response(self, 200, result)
                if u.path == "/api/world/freeze":
                    frozen = world.learner.freeze(str(body.get("label") or ""))
                    return json_response(self, 200, world.learner.summary("frozen"))
                if u.path == "/api/world/learning":
                    return json_response(self, 200, world.mark_learning(
                        bool(body.get("allowed", True))))
                if u.path == "/api/world/name":
                    result = world.bind_name(
                        str(body.get("name") or ""),
                        slot_id=str(body.get("slot_id") or ""))
                    return json_response(self, 200, result)
                if u.path == "/api/world/annotate":
                    center = body.get("center")
                    result = world.annotate(
                        str(body.get("event_id") or ""),
                        reappear_at=(float(body["reappear_at"])
                                     if body.get("reappear_at") is not None else None),
                        center=([float(x) for x in center] if center else None),
                        note=str(body.get("note") or ""))
                    return json_response(self, 200, result)
                if u.path == "/api/world/consolidate":
                    with sess.lock:
                        result = sess.world_consolidate()
                        if sess.unified is not None:
                            sess.unified.save(ROOT / "state" / "unified_subject.json")
                    return json_response(self, 200, result)
                return json_response(self, 404, {"error": "unknown world endpoint"})
            if u.path == "/api/autonomy":
                if AUTONOMY is None:
                    start_autonomy()
                if body.get("paused") is not None:
                    p = bool(body.get("paused"))
                    if AUTONOMY:
                        if p:
                            AUTONOMY.pause_file = ROOT / "state" / "autonomy.pause"
                            AUTONOMY.pause_file.write_text("paused", encoding="utf-8")
                        else:
                            AUTONOMY.pause_file.unlink(missing_ok=True)
                    return json_response(self, 200, {"paused": p})
                return json_response(self, 200, {"running": AUTONOMY_THREAD is not None})
            if u.path == "/api/chat/stream":
                return self._stream_chat(body, rt)
            if u.path == "/api/checkpoint":
                sess = get_session()
                with sess.lock:
                    ck = rt.checkpoint()
                    sess.unified.save(ROOT / "state" / "unified_subject.json")
                    return json_response(self, 200, {"checkpoint": ck})
            if u.path == "/api/pause":
                return json_response(self, 200, {"paused": rt.pause(bool(body.get("paused", True)))})
            if u.path == "/api/backup":
                dest = ROOT / "backups" / time.strftime("backup-%Y%m%d-%H%M%S")
                dest.mkdir(parents=True, exist_ok=True)
                for name in ("platform.db", "runtime_state.json"):
                    src = ROOT / "state" / name
                    if src.exists():
                        shutil.copy2(src, dest / name)
                subj = ROOT / "state" / "subject"
                if subj.exists():
                    shutil.copytree(subj, dest / "subject", dirs_exist_ok=True)
                return json_response(self, 200, {"backup": str(dest)})
            return json_response(self, 404, {"error": "unknown endpoint"})
        except Exception as exc:
            json_response(self, 500, {"error": f"{type(exc).__name__}: {exc}",
                                      "trace": traceback.format_exc()})

    def _subject_turn(self, body):
        global LAST_USER_TS
        LAST_USER_TS = time.time()
        sess = get_session()
        with sess.lock:
            sid = sess.runtime.store.ensure_session(body.get("session_id"),
                                                   str(body.get("user_id") or "local-user"))
            sess.dialogue_session = sid
            out = sess.turn(str(body.get("text", "")), sid)
            sess.unified.step = sess.runtime.adapter.subject.clock.step
            sess.runtime.checkpoint()
            sess.unified.save(ROOT / "state" / "unified_subject.json")
            out.update(session_id=sid, unified_subject=sess.unified.to_dict())
            out.setdefault("citations", [])
            out.setdefault("state", sess.runtime.public_state())
            return out

    def _stream_chat(self, body, rt):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            out = self._subject_turn(body)
            reply = out["reply"]
            # Chunk after the real Subject turn; this is a transport stream, not
            # a second generation pass.
            for i in range(0, len(reply), 18):
                chunk = reply[i:i + 18]
                self.wfile.write(("data: " + json.dumps(
                    {"delta": chunk, "session_id": out["session_id"]},
                    ensure_ascii=False) + "\n\n").encode("utf-8"))
                self.wfile.flush()
                time.sleep(0.01)
            self.wfile.write(("data: " + json.dumps(
                {"done": True, "session_id": out["session_id"],
                 "source": out["source"], "citations": out["citations"],
                 "state": out["state"]}, ensure_ascii=False) + "\n\n").encode("utf-8"))
            self.wfile.flush()
        except Exception as exc:
            self.wfile.write(("data: " + json.dumps(
                {"error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False) + "\n\n").encode("utf-8"))


def main():
    # Lock the production state even when a caller chooses a different port.
    import msvcrt
    lease = (ROOT / "state" / "runtime.lock").open("a+b")
    lease.seek(0)
    msvcrt.locking(lease.fileno(), msvcrt.LK_NBLCK, 1)
    port = int(os.environ.get("CHRISTUS_PORT", "8765"))
    host = os.environ.get("CHRISTUS_HOST", "127.0.0.1")
    ThreadingHTTPServer.daemon_threads = False
    server = ThreadingHTTPServer((host, port), Handler)
    rt = get_runtime()
    get_session()
    agent = None
    if "--autonomy" in sys.argv or os.environ.get("CHRISTUS_AUTONOMY", "0") == "1":
        start_autonomy()
    if "--local-agent" in sys.argv:
        from christus_hybrid_local.local_agent import LocalAgent
        agent = LocalAgent(rt)
        from christus_hybrid_local.screen_watch import ScreenWatch
        rt.screen_watch=ScreenWatch(rt)
        rt.screen_watch.thread.start()
        agent.thread.start()
    (ROOT / "state" / "server.pid").write_text(str(os.getpid()), encoding="utf-8")
    print(f"CHRISTUS platform: http://{host}:{port}")
    print(f"language={rt.language.name} subject={rt.public_state().get('subject_id')}")
    try:
        server.timeout = 0.5
        stop = ROOT / "state" / ("stop-" + str(os.getpid()))
        while not stop.exists():
            server.handle_request()
        stop.unlink()
    except KeyboardInterrupt:
        pass
    finally:
        AUTONOMY_STOP.set()
        server.server_close()
        if AUTONOMY_THREAD is not None:
            AUTONOMY_THREAD.join()
        try:
            if SESSION is not None and SESSION.unified is not None:
                SESSION.unified.save(ROOT / "state" / "unified_subject.json")
        except Exception:
            pass
        if agent is not None:
            rt.screen_watch.stop.set()
            rt.screen_watch.thread.join()
            agent.stop.set()
            agent.thread.join()
        if SESSION is not None:
            SESSION.stop_continuous_streams()
            SESSION.unified.save(ROOT / "state" / "unified_subject.json")
        if ENGINE is not None:
            try:
                ENGINE.close()
            except Exception:
                pass
        rt.close()


if __name__ == "__main__":
    main()
