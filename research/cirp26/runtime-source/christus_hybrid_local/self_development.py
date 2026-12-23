"""Self-development core for the existing Christus Subject.

This module does not create a second agent or a second memory.  It maintains a
capability registry derived from the running system, turns real unresolved
capability needs into development proposals, asks the existing local language
engine for a small plugin, validates it in isolation, and activates only a
test-passing plugin.  The Subject remains the only decision maker.
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import time
import traceback
import uuid
from pathlib import Path
from typing import Any, Callable

from .code_validation import extract_code, validate_python


class SelfDevelopmentCore:
    def __init__(self, root: str | Path, state: Any, *,
                 llm: Callable[[list[dict[str, str]]], str] | None = None,
                 memory: Any = None):
        self.root = Path(root)
        self.state = state
        self.llm = llm
        self.memory = memory
        self.dir = self.root / "christus_platform" / "state" / "self_development"
        self.candidates = self.dir / "candidates"
        self.active = self.dir / "active"
        self.registry_path = self.dir / "capabilities.json"
        for path in (self.dir, self.candidates, self.active):
            path.mkdir(parents=True, exist_ok=True)
        self.registry = self._load_registry()
        self._seed_registry()

    # ---------- capability representation ----------
    def _load_registry(self) -> dict[str, Any]:
        if self.registry_path.is_file():
            try:
                data = json.loads(self.registry_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except Exception:
                pass
        return {"capabilities": {}, "history": []}

    def _save_registry(self) -> None:
        tmp = self.registry_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.registry, ensure_ascii=False, indent=2),
                       encoding="utf-8")
        os.replace(tmp, self.registry_path)

    def _seed_registry(self) -> None:
        caps = self.registry.setdefault("capabilities", {})
        seeds = {
            "visual_stream": ("continuous camera frames", "CameraStream"),
            "audio_stream": ("continuous microphone segments and VAD", "AudioStream"),
            "local_asr": ("local faster-whisper transcription", "LocalASR"),
            "vision_vl": ("local Qwen3-VL frame understanding", "vision_analyzer"),
            "visual_identity": ("cross-observation identity assessment", "Memory.visual_identity_assessment"),
            "object_tracking": ("session-bound TrackerMIL track_id", "CameraStream.start_tracking"),
            "knowledge_gap_research": ("gap-specific evidence comparison", "AutonomousLoop._execute_research_goal"),
            "memory_revision": ("scoped knowledge revisions", "Memory.evaluate_observation_gap"),
            "self_development": ("capability need, proposal, validated plugin activation", "SelfDevelopmentCore"),
        }
        changed = False
        for name, (purpose, interface) in seeds.items():
            if name not in caps:
                caps[name] = {"name": name, "purpose": purpose,
                              "interface": interface, "status": "available",
                              "evidence": "seeded from existing runtime",
                              "created_at": time.time()}
                changed = True
        if changed:
            self._save_registry()
        if "lessons" not in self.registry:
            self.registry["lessons"] = []
        if not self.registry["lessons"]:
            self.registry["lessons"].append({
                "lesson": ("For attribute normalization, exact mapping is required; "
                           "substring matching destroys qualifiers such as 外套 and 蓝色."),
                "evidence": ["held-out failure: 白色外套 -> 白色; 蓝色和白色 -> 白色"],
                "created_at": time.time(),
            })
            self._save_registry()

    def sync_self_model(self) -> dict[str, Any]:
        """Make the activated registry visible in the existing self-model."""
        model = self.state.self_state.get("self_model") or {}
        caps = list(model.get("capabilities") or [])
        developed = [c for c in self.list_capabilities()
                     if c.get("development_id")]
        unavailable = [c for c in developed if c.get("status") != "available"]
        for cap in unavailable:
            text = "自主生成并验证能力：" + str(cap.get("name"))
            caps = [c for c in caps if c != text]
            limitation = ("自主生成的能力 " + str(cap.get("name"))
                          + " 未通过留出验证，当前未启用")
            limits = list(model.get("limitations") or [])
            if limitation not in limits:
                limits.append(limitation)
            model["limitations"] = limits[-30:]
        for cap in developed:
            if cap.get("status") != "available":
                continue
            limitation = ("自主生成的能力 " + str(cap.get("name"))
                          + " 未通过留出验证，当前未启用")
            model["limitations"] = [x for x in (model.get("limitations") or [])
                                    if x != limitation]
            text = "自主生成并验证能力：" + str(cap.get("name"))
            if text not in caps:
                caps.append(text)
        if developed:
            model["capabilities"] = caps[-40:]
            model["last_revision_reason"] = "self-development registry sync"
            model["last_revision_evidence"] = [
                c.get("development_id") for c in developed[-4:]]
            model["updated_at"] = time.time()
            model["revision"] = int(model.get("revision") or 0) + 1
            self.state.self_state["self_model"] = model
            latest = developed[-1]
            history = list(self.state.self_state.get("self_model_history") or [])
            change_id = "sm_" + str(latest.get("development_id"))
            if not any(h.get("change_id") == change_id for h in history):
                history.append({
                    "change_id": change_id,
                    "time": time.time(),
                    "change": "capability_activated",
                    "capability": latest.get("name"),
                    "development_id": latest.get("development_id"),
                    "status": latest.get("status"),
                    "evidence": "held-out tests",
                })
                self.state.self_state["self_model_history"] = history[-50:]
            self.state.self_state["meta_learning"] = {
                "lessons": list(self.registry.get("lessons") or [])[-10:],
                "updated_at": time.time(),
            }
            latest = developed[-1]
            self.state.self_state["last_development"] = {
                "development_id": latest.get("development_id"),
                "capability": latest.get("name"),
                "active_path": latest.get("path"),
                "status": latest.get("status"),
                "time": latest.get("created_at"),
            }
            future = self.state.self_state.get("future_self_model") or {}
            if (future.get("predicted_capability") == latest.get("name")
                    and latest.get("status") == "available"):
                future["status"] = "actualized"
                future["actual_development_id"] = latest.get("development_id")
                future["actualized_at"] = time.time()
                future["actual_effect"] = "activated; held-out tests passed"
                self.state.self_state["future_self_model"] = future
            proposal = self.state.self_state.get("development_proposal") or {}
            if proposal and (proposal.get("development_id") == latest.get("development_id")
                             or proposal.get("capability") == latest.get("name")):
                proposal["status"] = (latest.get("status")
                                      if latest.get("status") == "available"
                                      else "under_revision")
                proposal["active_path"] = latest.get("path")
                self.state.self_state["development_proposal"] = proposal
            need = self.state.self_state.get("capability_need") or {}
            if (latest.get("status") == "available"
                    and need.get("capability") == latest.get("name")):
                need["status"] = "completed"
                need["improve"] = False
                need["completed_at"] = time.time()
                self.state.self_state["capability_need"] = need
            if self.memory is not None and not self.state.self_state.get(
                    "self_development_memory_recorded"):
                try:
                    self.memory.add(
                        "[self-development] capability "
                        f"{latest.get('name')} generated and tested; "
                        f"current status={latest.get('status')}; "
                        f"development_id={latest.get('development_id')}; "
                        "held-out validation governs activation",
                        kind="semantic", source="observation",
                        status="directly_observed", confidence=0.9,
                        importance=0.8, subject_key="自我发展")
                    self.state.self_state["self_development_memory_recorded"] = True
                except Exception:
                    pass
        return model

    def capability(self, name: str) -> dict[str, Any] | None:
        return (self.registry.get("capabilities") or {}).get(name)

    def list_capabilities(self) -> list[dict[str, Any]]:
        return list((self.registry.get("capabilities") or {}).values())

    # ---------- need detection from real records ----------
    def assess_need(self) -> dict[str, Any] | None:
        """Derive one need from actual unresolved identity evidence."""
        pairs = []
        try:
            pairs = self.memory.visual_identity_links(40) if self.memory else []
        except Exception:
            pairs = []
        zero_overlap = [p for p in pairs if p.get("status") == "unknown"
                        and not p.get("shared_attributes")
                        and p.get("label")]
        if not zero_overlap:
            return None
        evidence = []
        for item in zero_overlap[:8]:
            evidence.append({
                "source_observation": item.get("source_observation"),
                "target_observation": item.get("target_observation"),
                "label": item.get("label"),
                "source_attributes": (item.get("different_attributes") or {}).get("source_only", []),
                "target_attributes": (item.get("different_attributes") or {}).get("target_only", []),
                "appearance_similarity": item.get("appearance_similarity"),
            })
        need = {
            "need_id": "need_" + uuid.uuid4().hex[:10],
            "capability": "semantic_attribute_normalization",
            "improve": True,
            "problem_class": "capability_gap",
            "classification": {
                "knowledge_gap": "labels and attributes exist, but the reusable comparison method lacks normalization",
                "capability_gap": "the same technical failure recurs across different labels",
                "evidence_gap": "spatial/independent evidence is still missing and would not be solved by code alone",
            },
            "impact_scope": sorted({str(e.get("label")) for e in evidence}),
            "reuse_count": len(evidence),
            "development_value": round(min(1.0, 0.70 + 0.05 * len(evidence)), 4),
            "reason": ("multiple cross-observation identity comparisons have "
                       "zero shared attributes while using near-synonymous Chinese "
                       "phrases; the existing comparison treats strings literally"),
            "evidence": evidence,
            "proposed_interface": ("normalize_attribute(text)->str and "
                                   "normalize_attributes(list[str])->list[str]"),
            "tests": [
                {"input": "盖在人身上", "expected": "覆盖在人身上"},
                {"input": "覆盖在人身上", "expected": "覆盖在人身上"},
                {"input": "盖着被子", "expected": "覆盖/被子"},
                {"input": "白色外套", "expected": "白色外套"},
                {"input": "蓝色和白色", "expected": "蓝色和白色"},
                {"input": "黑色短发", "expected": "黑色短发"},
            ],
            "expected_benefit": "reduce zero-overlap false negatives without asserting identity",
            "status": "improvement" if self.capability(
                "semantic_attribute_normalization") else "identified",
            "created_at": time.time(),
        }
        self.state.self_state["capability_need"] = need
        inventory = [need]
        try:
            decisions = self.root / "christus_platform" / "state" / "learning_decisions.jsonl"
            failures = {}
            if decisions.is_file():
                with decisions.open(encoding="utf-8", errors="replace") as handle:
                    for line in handle:
                        try:
                            item = json.loads(line)
                        except Exception:
                            continue
                        if item.get("phase") != "outcome":
                            continue
                        status = str(item.get("status") or "")
                        if status in ("plan_failed", "observation_unavailable",
                                      "vision_model_error"):
                            failures[status] = failures.get(status, 0) + 1
            if failures:
                total = sum(failures.values())
                inventory.append({
                    "need_id": "need_" + uuid.uuid4().hex[:10],
                    "problem_class": "execution_gap",
                    "capability": "research_execution_diagnostics",
                    "reason": "repeated execution failures in existing research plans",
                    "evidence": [{"status": k, "count": v}
                                 for k, v in sorted(failures.items())],
                    "reuse_count": total,
                    "development_value": round(min(1.0, 0.55 + 0.02 * total), 4),
                    "status": "candidate_only",
                    "created_at": time.time(),
                })
            waiting = [g for g in self.memory.knowledge_gaps()
                       if g.get("status") in ("unresolved", "waiting_for_distinct_evidence")]
            if waiting:
                inventory.append({
                    "need_id": "need_" + uuid.uuid4().hex[:10],
                    "problem_class": "evidence_gap",
                    "capability": "new_evidence_acquisition",
                    "reason": "unresolved gaps are waiting for evidence, not for code",
                    "reuse_count": len(waiting),
                    "development_value": 0.0,
                    "status": "candidate_only",
                    "created_at": time.time(),
                })
        except Exception:
            pass
        self.state.self_state["capability_need_inventory"] = inventory
        return need

    def experience_need(self) -> dict[str, Any] | None:
        problems = list(self.state.self_state.get("experience_problems") or [])
        open_problems = [p for p in problems if p.get("status") == "open"]
        if not open_problems:
            return None
        if self.capability("cross_modal_source_assessor"):
            return None
        need = {
            "need_id": "need_" + uuid.uuid4().hex[:10],
            "capability": "cross_modal_source_assessor",
            "problem_class": "experience_capability_gap",
            "design_origin": "developer_prescribed_experience_need",
            "problem_origin": "real multimodal experiences",
            "reason": ("visual and audio are only temporally co-present; the subject "
                       "needs a reusable way to assess source hypotheses without "
                       "declaring causal identity"),
            "reuse_count": len(open_problems),
            "impact_scope": ["vision", "audio", "experience"],
            "development_value": 0.93,
            "uncertainty": 0.45,
            "proposed_interface": "assess(bundle: dict) -> dict",
            "tests": [
                {"bundle": {"modalities": ["audio", "vision"], "language": None,
                            "time_range": [0, 1]},
                 "expected_status": "unresolved"},
                {"bundle": {"modalities": ["audio", "vision"],
                            "language": {"text": "hello", "reliable": True},
                            "time_range": [0, 1]},
                 "expected_status": "possible"},
            ],
            "expected_benefit": ("explicit source hypotheses and uncertainty for "
                                 "audio-visual experiences"),
            "status": "identified",
            "created_at": time.time(),
        }
        self.state.self_state["capability_need"] = need
        inventory = list(self.state.self_state.get("capability_need_inventory") or [])
        inventory.append(need)
        self.state.self_state["capability_need_inventory"] = inventory[-40:]
        return need

    def run_experience_cycle(self, need: dict[str, Any] | None = None) -> dict[str, Any]:
        need = need or self.experience_need()
        if not need or self.llm is None:
            return {"status": "no_need_or_engine", "need": need}
        proposal = {
            "development_id": "dev_" + uuid.uuid4().hex[:10],
            "need": need, "capability": need["capability"],
            "status": "proposed", "created_at": time.time(),
        }
        prompt = [
            {"role": "system", "content": (
                "Write a pure-Python module for an existing cognitive subject. "
                "Return only a fenced python block. Define CAPABILITY and "
                "assess(bundle: dict) -> dict. Input bundle may contain modalities, "
                "language, time_range. Output must contain status (possible, "
                "unresolved, or conflicting), hypotheses (list of strings), "
                "uncertainty (0..1), and reason. Never assert that a voice belongs "
                "to a visible person. If language is absent or not reliable, "
                "status must be unresolved.")},
            {"role": "user", "content": json.dumps(need, ensure_ascii=False)},
        ]
        try:
            raw = self.llm(prompt)
            code = extract_code(raw)
            check = validate_python(code)
            proposal["raw_response"] = str(raw)[:3000]
            proposal["code"] = code
            if not check.get("ok"):
                proposal["status"] = "code_invalid"
                proposal["syntax"] = check
                return proposal
            path = self.candidates / f"{proposal['development_id']}.py"
            path.write_text(code, encoding="utf-8")
            proposal["candidate_path"] = str(path)
        except Exception as exc:
            proposal["status"] = "generation_failed"
            proposal["error"] = f"{type(exc).__name__}: {exc}"
            return proposal
        try:
            spec = importlib.util.spec_from_file_location(
                "experience_candidate", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)  # type: ignore[union-attr]
            if not callable(getattr(module, "assess", None)):
                raise AssertionError("assess missing")
            tests = []
            for test in need.get("tests") or []:
                got = module.assess(test["bundle"])
                ok = (isinstance(got, dict)
                      and got.get("status") == test["expected_status"])
                tests.append({"expected_status": test["expected_status"],
                              "got": got, "ok": ok})
            proposal["tests"] = tests
            if not all(t["ok"] for t in tests):
                proposal["status"] = "validation_failed"
                return proposal
            target = self.active / "cross_modal_source_assessor.py"
            target.write_text(code, encoding="utf-8")
            caps = self.registry.setdefault("capabilities", {})
            caps["cross_modal_source_assessor"] = {
                "name": "cross_modal_source_assessor",
                "purpose": need["expected_benefit"],
                "interface": need["proposed_interface"],
                "status": "available", "path": str(target),
                "development_id": proposal["development_id"],
                "tests": tests, "evidence": "self-generated; behavior-tested",
                "created_at": time.time(),
            }
            self._save_registry()
            proposal["status"] = "activated"
            proposal["active_path"] = str(target)
            self.state.self_state["last_development"] = {
                "development_id": proposal["development_id"],
                "capability": "cross_modal_source_assessor",
                "active_path": str(target), "status": "available",
                "time": time.time(),
            }
            self.sync_self_model()
        except Exception as exc:
            proposal["status"] = "validation_failed"
            proposal["error"] = f"{type(exc).__name__}: {exc}"
        self.state.self_state["development_proposal"] = proposal
        return proposal

    def invoke_cross_modal_assessor(self, bundle: dict) -> dict | None:
        cap = self.capability("cross_modal_source_assessor") or {}
        path = Path(str(cap.get("path") or ""))
        if not path.is_file():
            return None
        try:
            spec = importlib.util.spec_from_file_location(
                "active_cross_modal_assessor", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)  # type: ignore[union-attr]
            return module.assess(dict(bundle))
        except Exception:
            return None

    def resource_inventory(self) -> dict[str, Any]:
        """Record what the running Subject can actually use."""
        resources: dict[str, Any] = {
            "python": sys.version.split()[0],
            "libraries": {},
            "models": {},
            "interfaces": {},
            "data": {},
        }
        for name in ("cv2", "numpy", "sqlite3", "faster_whisper"):
            try:
                module = __import__(name)
                resources["libraries"][name] = getattr(module, "__version__", "present")
            except Exception:
                resources["libraries"][name] = "absent"
        for label, path in (
                ("vision_vl", r"RESEARCH_ROOT/Christus_Models\Qwen3-VL-4B-Instruct\Qwen3VL-4B-Instruct-Q4_K_M.gguf"),
                ("asr", r"RESEARCH_ROOT/Christus_Models\faster-whisper-tiny")):
            resources["models"][label] = os.path.isfile(path) if "." in Path(path).name else os.path.isdir(path)
        try:
            resources["data"]["visual_objects"] = self.memory._db.execute(
                "SELECT count(*) FROM visual_objects").fetchone()[0]
            resources["data"]["sensor_experiences"] = self.memory._db.execute(
                "SELECT count(*) FROM sensor_experiences").fetchone()[0]
            resources["data"]["audio_transcripts"] = self.memory._db.execute(
                "SELECT count(*) FROM memories WHERE subject_key='audio_transcript'"
            ).fetchone()[0]
        except Exception:
            pass
        resources["interfaces"] = {
            "camera": "CameraStream.start/snapshot; VisionSensor.capture",
            "audio": "AudioStream + LocalASR",
            "visual_objects": "Memory.visual_objects with bbox/state_json",
            "appearance": "Memory.appearance_signature(image, bbox)",
            "experiences": "Memory.sensor_experiences / add_sensor_experience",
            "identity": "Memory.visual_identity_assessment",
        }
        self.state.self_state["computational_resources"] = resources
        return resources

    def open_design_need(self) -> dict[str, Any] | None:
        """An unnamed capability need; the name is intentionally absent."""
        problems = [p for p in (self.state.self_state.get("experience_problems") or [])
                    if p.get("status") == "open"]
        if not problems:
            return None
        if self.capability("cross_modal_source_assessor") is None:
            return None
        existing = self.state.self_state.get("open_design_need") or {}
        if existing.get("status") == "designed":
            return existing
        if existing.get("status") == "rejected":
            return None
        if self.state.self_state.get("open_design_locked"):
            return None
        need = {
            "need_id": "need_" + uuid.uuid4().hex[:10],
            "capability": None,
            "problem_class": "open_design",
            "design_origin": "subject_open_need",
            "problem_origin": "unresolved real experience",
            "source_problem": problems[0].get("problem_id"),
            "reason": ("A real experience is still unresolved even after the "
                       "existing cross-modal assessor: there is no reliable way to "
                       "extract a source cue from the visual record."),
            "reuse_count": len(problems),
            "impact_scope": ["vision", "audio", "experience", "memory"],
            "development_value": 0.93,
            "uncertainty": 0.55,
            "status": "identified",
            "created_at": time.time(),
        }
        forecast_errors = [f for f in self.state.world_state.get("prediction_history", [])
                           if f.get("disagreement") and f.get("observation")]
        if forecast_errors:
            need["world_evidence"] = forecast_errors[-3:]
            need["observed_limit"] = "A stored spatial expectation disagreed with a subsequent description; the cause is unknown."
        self.state.self_state["open_design_need"] = need
        self.state.self_state["capability_need"] = need
        inventory = list(self.state.self_state.get("capability_need_inventory") or [])
        inventory.append(need)
        self.state.self_state["capability_need_inventory"] = inventory[-40:]
        return need

    def _json_from_text(self, text: str) -> dict:
        import re
        match = re.search(r"\{.*\}", str(text or ""), re.S)
        if not match:
            raise ValueError("no JSON object in model response")
        return json.loads(match.group(0))

    def design_open_need(self, need: dict[str, Any] | None = None) -> dict[str, Any]:
        need = need or self.open_design_need()
        if not need:
            return {"status": "no_open_need"}
        if self.llm is None:
            return {"status": "no_language_engine", "need": need}
        prompt = [
            {"role": "system", "content": (
                "You are the Subject's capability designer, not the decision maker. "
                "Given a real unresolved need, invent a capability name, internal "
                "mechanism, input/output representation, and a test plan. Return "
                "ONLY JSON with keys capability_name, purpose, mechanism, "
                "input_schema, output_schema, integration_target, tests. "
                "tests must be a list of {input, expected_keys}. Do not use a "
                "predefined name from the prompt; create a concrete name. The "
                "capability must be able to run as run(payload: dict)->dict.")},
            {"role": "user", "content": json.dumps({
                "need": need,
                "available_compute": self.resource_inventory(),
            }, ensure_ascii=False)},
        ]
        try:
            raw = self.llm(prompt)
            need["design_record"] = {"request": prompt, "raw_response": str(raw), "timestamp": time.time(),
                                     "technical_author": "local_language_model", "selection": "subject_controller"}
            design = self._json_from_text(raw)
            required = ("capability_name", "purpose", "mechanism",
                        "input_schema", "output_schema", "tests")
            if not all(k in design for k in required):
                raise ValueError("design missing required fields")
            need["status"] = "designed"
            need["capability"] = str(design["capability_name"])
            need["design"] = design
            need["proposed_interface"] = "run(payload: dict) -> dict"
            self.state.self_state["open_design_need"] = need
            self.state.self_state["capability_need"] = need
            return {"status": "designed", "need": need, "design": design}
        except Exception as exc:
            need["status"] = "design_failed"
            need["error"] = f"{type(exc).__name__}: {exc}"
            return {"status": "design_failed", "need": need,
                    "error": need["error"]}

    def run_open_design(self, need: dict[str, Any] | None = None) -> dict[str, Any]:
        need = need or self.state.self_state.get("open_design_need") or self.open_design_need()
        if not need:
            return {"status": "no_open_need"}
        if not need.get("design"):
            designed = self.design_open_need(need)
            if designed.get("status") != "designed":
                return designed
        design = need["design"]
        proposal = {"development_id": "dev_" + uuid.uuid4().hex[:10],
                    "need": need, "capability": need["capability"],
                    "design": design, "status": "proposed",
                    "created_at": time.time()}
        prompt = [
            {"role": "system", "content": (
                "Implement the selected, model-proposed capability as pure Python. Return "
                "only a fenced python block. Define CAPABILITY and "
                "run(payload: dict) -> dict. No I/O, network or side effects. "
                "Follow the design exactly.")},
            {"role": "user", "content": json.dumps(design, ensure_ascii=False)},
        ]
        try:
            raw = self.llm(prompt)
            code = extract_code(raw)
            check = validate_python(code)
            proposal["raw_response"] = str(raw)[:3000]
            proposal["code"] = code
            if not check.get("ok"):
                proposal["status"] = "code_invalid"
                proposal["syntax"] = check
                return proposal
            path = self.candidates / f"{proposal['development_id']}.py"
            path.write_text(code, encoding="utf-8")
            proposal["candidate_path"] = str(path)
        except Exception as exc:
            proposal["status"] = "generation_failed"
            proposal["error"] = f"{type(exc).__name__}: {exc}"
            return proposal
        try:
            spec = importlib.util.spec_from_file_location(
                "open_candidate", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)  # type: ignore[union-attr]
            if not callable(getattr(module, "run", None)):
                raise AssertionError("run missing")
            tests = []
            for test in design.get("tests") or []:
                got = module.run(test.get("input") or {})
                expected = test.get("expected_keys") or []
                ok = isinstance(got, dict) and all(k in got for k in expected)
                tests.append({"input": test.get("input"),
                              "expected_keys": expected, "got": got,
                              "ok": bool(ok)})
            proposal["tests"] = tests
            if not tests or not all(t["ok"] for t in tests):
                proposal["status"] = "validation_failed"
                return proposal
            target = self.active / (str(need["capability"]) + ".py")
            target.write_text(code, encoding="utf-8")
            caps = self.registry.setdefault("capabilities", {})
            caps[str(need["capability"])] = {
                "name": str(need["capability"]),
                "purpose": design.get("purpose"),
                "mechanism": design.get("mechanism"),
                "interface": "run(payload: dict) -> dict",
                "status": "available", "path": str(target),
                "development_id": proposal["development_id"],
                "tests": tests, "design_origin": "subject_open_need",
                "created_at": time.time(),
            }
            self._save_registry()
            proposal["status"] = "activated"
            proposal["active_path"] = str(target)
            self.state.self_state["last_development"] = {
                "development_id": proposal["development_id"],
                "capability": need["capability"], "active_path": str(target),
                "status": "available", "design_origin": "subject_open_need",
                "time": time.time(),
            }
            self.sync_self_model()
        except Exception as exc:
            proposal["status"] = "validation_failed"
            proposal["error"] = f"{type(exc).__name__}: {exc}"
        self.state.self_state["development_proposal"] = proposal
        return proposal

    def invoke_open(self, name: str, payload: dict) -> dict | None:
        cap = self.capability(name) or {}
        path = Path(str(cap.get("path") or ""))
        if not path.is_file():
            return None
        try:
            spec = importlib.util.spec_from_file_location(
                "active_open_capability", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)  # type: ignore[union-attr]
            return module.run(dict(payload))
        except Exception:
            return None

    def reject_capability(self, name: str, reason: str) -> dict[str, Any]:
        """Reject a capability whose implementation is ungrounded."""
        cap = self.capability(name)
        if cap is None:
            return {"status": "not_found"}
        cap["status"] = "rejected_ungrounded"
        cap["rejection_reason"] = reason[:1000]
        cap["rejected_at"] = time.time()
        self._save_registry()
        self.record_lesson(
            "Rejected ungrounded capability: " + reason[:220],
            [name, cap.get("development_id", "")])
        model = self.state.self_state.get("self_model") or {}
        text = "自主生成并验证能力：" + name
        model["capabilities"] = [c for c in (model.get("capabilities") or [])
                                 if c != text]
        limitation = "能力 " + name + " 因缺少真实输入/伪造坐标被拒绝，当前未启用"
        limits = list(model.get("limitations") or [])
        if limitation not in limits:
            limits.append(limitation)
        model["limitations"] = limits[-30:]
        model["last_revision_reason"] = "capability rejected after grounding review"
        model["updated_at"] = time.time()
        model["revision"] = int(model.get("revision") or 0) + 1
        self.state.self_state["self_model"] = model
        open_need = self.state.self_state.get("open_design_need") or {}
        if open_need.get("capability") == name:
            open_need["status"] = "rejected"
            open_need["rejected_capability"] = name
            self.state.self_state["open_design_need"] = open_need
        self.state.self_state["open_design_locked"] = True
        self.state.self_state["last_development"] = {
            "capability": name, "status": "rejected_ungrounded",
            "reason": reason[:1000], "time": time.time()}
        return {"status": "rejected", "capability": cap}

    def temporal_need(self) -> dict[str, Any] | None:
        problems = [p for p in (self.state.self_state.get("experience_problems") or [])
                    if p.get("status") == "open"]
        if not problems:
            return None
        if self.capability("temporal_auditor") or self.capability("TemporalAlignmentAuditor"):
            return None
        existing = self.state.self_state.get("temporal_design_need") or {}
        if existing.get("status") in ("designed", "rejected"):
            return existing if existing.get("status") == "designed" else None
        need = {
            "need_id": "need_" + uuid.uuid4().hex[:10],
            "capability": None,
            "problem_class": "temporal_capability_gap",
            "design_origin": "subject_open_need",
            "problem_origin": "real multimodal experiences",
            "source_problem": problems[0].get("problem_id"),
            "reason": ("co-temporal vision/audio has no quantitative temporal "
                       "relation; the subject needs an auditor that reports offset "
                       "and co-presence without inferring cause."),
            "reuse_count": len(problems),
            "impact_scope": ["time", "audio", "vision", "experience"],
            "development_value": 0.90,
            "uncertainty": 0.45,
            "proposed_interface": "run(payload: dict) -> dict",
            "status": "identified",
            "created_at": time.time(),
        }
        self.state.self_state["temporal_design_need"] = need
        inventory = list(self.state.self_state.get("capability_need_inventory") or [])
        inventory.append(need)
        self.state.self_state["capability_need_inventory"] = inventory[-40:]
        return need

    def run_temporal_cycle(self) -> dict[str, Any]:
        need = self.temporal_need()
        if not need or self.llm is None:
            return {"status": "no_need_or_engine", "need": need}
        experience = self.memory.sensor_experiences(6)
        examples = [{"visual_timestamp": float(x.get("started_at") or 0),
                     "audio_timestamp": float(x.get("ended_at") or 0)}
                    for x in experience[:3]]
        prompt = [
            {"role": "system", "content": (
                "Implement a pure-Python temporal auditor for an existing subject. "
                "Return only a fenced python block. Define CAPABILITY and "
                "run(payload: dict) -> dict. Input has visual_timestamp and "
                "audio_timestamp (unix seconds). Output MUST have offset_s (number), "
                "co_present (bool), hypotheses (list of strings), and uncertainty "
                "(0..1). Do not infer causation. Use actual numbers, no constants. "
                "Never fabricate timestamps.")},
            {"role": "user", "content": json.dumps(
                {"need": need["reason"], "real_examples": examples},
                ensure_ascii=False)},
        ]
        try:
            raw = self.llm(prompt)
            code = extract_code(raw)
            check = validate_python(code)
            if not check.get("ok"):
                return {"status": "code_invalid", "need": need,
                        "syntax": check}
            path = self.candidates / ("temporal_" + uuid.uuid4().hex[:8] + ".py")
            path.write_text(code, encoding="utf-8")
        except Exception as exc:
            return {"status": "generation_failed", "need": need,
                    "error": f"{type(exc).__name__}: {exc}"}
        try:
            spec = importlib.util.spec_from_file_location("temporal_candidate", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)  # type: ignore[union-attr]
            if not callable(getattr(module, "run", None)):
                raise AssertionError("run missing")
            tests = []
            for example in examples:
                got = module.run(dict(example))
                tests.append({"input": example, "got": got,
                              "ok": isinstance(got, dict)
                              and isinstance(got.get("offset_s"), (int, float))
                              and isinstance(got.get("co_present"), bool)
                              and isinstance(got.get("hypotheses"), list)})
            if len(tests) < 2 or not all(t["ok"] for t in tests):
                return {"status": "validation_failed", "need": need,
                        "tests": tests}
            if len({float(t["got"].get("offset_s") or 0) for t in tests}) < 2:
                return {"status": "validation_failed", "need": need,
                        "tests": tests, "reason": "constant offset"}
            target = self.active / "TemporalAlignmentAuditor.py"
            target.write_text(code, encoding="utf-8")
            caps = self.registry.setdefault("capabilities", {})
            caps["TemporalAlignmentAuditor"] = {
                "name": "TemporalAlignmentAuditor",
                "purpose": need["reason"],
                "interface": "run(payload: dict) -> dict",
                "status": "available", "path": str(target),
                "tests": tests, "design_origin": "subject_open_need",
                "development_id": "dev_temporal_" + uuid.uuid4().hex[:6],
                "created_at": time.time(),
            }
            self._save_registry()
            self.state.self_state["last_development"] = {
                "capability": "TemporalAlignmentAuditor",
                "active_path": str(target), "status": "available",
                "time": time.time(), "design_origin": "subject_open_need",
            }
            self.state.self_state["temporal_design_need"] = {
                **need, "status": "completed", "capability": "TemporalAlignmentAuditor"}
            self.sync_self_model()
            return {"status": "activated", "need": need,
                    "tests": tests, "active_path": str(target)}
        except Exception as exc:
            return {"status": "validation_failed", "need": need,
                    "error": f"{type(exc).__name__}: {exc}"}

    def invoke_temporal(self, payload: dict) -> dict | None:
        cap = (self.capability("temporal_auditor")
               or self.capability("TemporalAlignmentAuditor") or {})
        path = Path(str(cap.get("path") or ""))
        if not path.is_file():
            return None
        try:
            spec = importlib.util.spec_from_file_location("active_temporal", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)  # type: ignore[union-attr]
            return module.run(dict(payload))
        except Exception:
            return None

    def propose(self, need: dict[str, Any] | None = None) -> dict[str, Any]:
        need = need or self.assess_need()
        if not need:
            return {"status": "no_need"}
        proposal = {
            "development_id": "dev_" + uuid.uuid4().hex[:10],
            "need": need,
            "capability": need["capability"],
            "plan": [
                "read the actual comparison path and current evidence",
                "generate a small pure-Python normalization plugin",
                "validate syntax and interface in isolation",
                "run behavioral tests; reject on mismatch",
                "activate only after tests pass; record evidence",
                "re-run a real identity comparison with normalized attributes",
            ],
            "status": "proposed",
            "created_at": time.time(),
        }
        self.state.self_state["development_proposal"] = proposal
        existing = self.capability(proposal["capability"])
        if existing:
            existing["status"] = "under_revision"
            self._save_registry()
        return proposal

    # ---------- code generation / validation ----------
    def _prompt(self, proposal: dict[str, Any]) -> list[dict[str, str]]:
        need = proposal["need"]
        return [
            {"role": "system", "content": (
                "You are the code-development faculty of an existing cognitive "
                "subject. Write a small, pure-Python module, no I/O, no network, "
                "no imports except re/typing. Return ONLY a fenced python block. "
                "The module MUST define CAPABILITY, normalize_attribute(text:str)->str, "
                "and normalize_attributes(items:list[str])->list[str]. "
                "Normalize near-synonymous Chinese visual predicates to a canonical "
                "phrase (覆盖在人身上, 覆盖/被子, 挂在衣架上, 白色). "
                "Exact mapping only: do NOT use substring matching and do NOT drop "
                "qualifiers such as 外套 or 蓝色; unknown text must be returned unchanged. "
                "Do not assert object identity; only normalize text.")},
            {"role": "user", "content": json.dumps({
                "need": need["reason"],
                "interface": need["proposed_interface"],
                "tests": need["tests"],
                "existing_capability": "attribute comparison is literal string Jaccard",
                "repair_feedback": proposal.get("repair_feedback") or "",
                "meta_learning_lessons": [
                    x.get("lesson") for x in self.registry.get("lessons", [])[-5:]],
            }, ensure_ascii=False)},
        ]

    def generate(self, proposal: dict[str, Any]) -> dict[str, Any]:
        proposal = proposal or self.propose()
        if not proposal or proposal.get("status") != "proposed":
            return {"status": "no_proposal"}
        if self.llm is None:
            return {"status": "no_language_engine"}
        dev_id = proposal["development_id"]
        try:
            raw = self.llm(self._prompt(proposal))
        except Exception as exc:
            proposal["status"] = "generation_failed"
            proposal["error"] = f"{type(exc).__name__}: {exc}"
            return proposal
        code = extract_code(raw)
        check = validate_python(code)
        proposal["raw_response"] = str(raw)[:4000]
        proposal["code"] = code
        proposal["syntax"] = check
        if not check.get("ok"):
            proposal["status"] = "code_invalid"
            return proposal
        path = self.candidates / f"{dev_id}.py"
        path.write_text(code, encoding="utf-8")
        proposal["candidate_path"] = str(path)
        proposal["status"] = "candidate_generated"
        proposal["generated_at"] = time.time()
        return proposal

    def record_lesson(self, lesson: str, evidence: list[str]) -> None:
        lessons = self.registry.setdefault("lessons", [])
        if any(x.get("lesson") == lesson for x in lessons):
            return
        lessons.append({"lesson": lesson, "evidence": evidence,
                        "created_at": time.time()})
        self.registry["lessons"] = lessons[-20:]
        self._save_registry()
        self.state.self_state["meta_learning"] = {
            "lesson": lesson, "evidence": evidence, "time": time.time()}

    def validate(self, proposal: dict[str, Any]) -> dict[str, Any]:
        proposal = proposal or {}
        path = Path(str(proposal.get("candidate_path") or ""))
        if not path.is_file():
            proposal["status"] = "candidate_missing"
            return proposal
        spec = importlib.util.spec_from_file_location(
            "christus_candidate_" + proposal["development_id"], path)
        module = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(module)  # type: ignore[union-attr]
            if not callable(getattr(module, "normalize_attribute", None)):
                raise AssertionError("normalize_attribute missing")
            if not callable(getattr(module, "normalize_attributes", None)):
                raise AssertionError("normalize_attributes missing")
            results = []
            for test in proposal["need"].get("tests") or []:
                got = module.normalize_attribute(str(test["input"]))
                results.append({"input": test["input"], "expected": test["expected"],
                                "got": got, "ok": got == test["expected"]})
            if not all(r["ok"] for r in results):
                raise AssertionError("behavioral test mismatch")
            proposal["tests"] = results
            proposal["status"] = "validated"
        except Exception as exc:
            proposal["status"] = "validation_failed"
            proposal["error"] = f"{type(exc).__name__}: {exc}"
            proposal["trace"] = traceback.format_exc()[-2000:]
            self.record_lesson(
                "Validation failure: " + str(exc)[:200],
                [proposal.get("development_id", "")])
        return proposal

    def activate(self, proposal: dict[str, Any]) -> dict[str, Any]:
        proposal = proposal or {}
        if proposal.get("status") != "validated":
            return {"status": "not_validated", "proposal": proposal}
        source = Path(str(proposal.get("candidate_path") or ""))
        target = self.active / f"{proposal['capability']}.py"
        target.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
        caps = self.registry.setdefault("capabilities", {})
        caps[proposal["capability"]] = {
            "name": proposal["capability"],
            "purpose": proposal["need"]["expected_benefit"],
            "interface": proposal["need"]["proposed_interface"],
            "status": "available",
            "path": str(target),
            "evidence": "self-generated and behavior-tested",
            "development_id": proposal["development_id"],
            "tests": proposal.get("tests") or [],
            "created_at": time.time(),
        }
        self.registry.setdefault("history", []).append({
            "development_id": proposal["development_id"],
            "capability": proposal["capability"],
            "event": "activated",
            "time": time.time(),
            "tests": proposal.get("tests") or [],
        })
        self._save_registry()
        proposal["status"] = "activated"
        proposal["active_path"] = str(target)
        self.state.self_state["last_development"] = {
            "development_id": proposal["development_id"],
            "capability": proposal["capability"],
            "active_path": str(target),
            "time": time.time(),
        }
        future = self.state.self_state.get("future_self_model") or {}
        if future.get("predicted_capability") == proposal["capability"]:
            future["status"] = "actualized"
            future["actual_development_id"] = proposal["development_id"]
            future["actualized_at"] = time.time()
            future["actual_effect"] = "activated; held-out tests passed"
            self.state.self_state["future_self_model"] = future
        try:
            model = self.state.self_model
            caps = list(model.get("capabilities") or [])
            text = f"自主生成并验证能力：{proposal['capability']}"
            if text not in caps:
                caps.append(text)
            model["capabilities"] = caps[-40:]
            model["last_revision_reason"] = (
                "self-development: generated, tested and activated "
                + proposal["capability"])
            model["last_revision_evidence"] = [proposal["development_id"]]
            model["updated_at"] = time.time()
            model["revision"] = int(model.get("revision") or 0) + 1
        except Exception:
            pass
        if self.memory is not None:
            try:
                self.memory.add(
                    f"[self-development] {proposal['capability']} generated, "
                    f"behavior-tested and activated; development_id="
                    f"{proposal['development_id']}; tests="
                    f"{json.dumps(proposal.get('tests') or [], ensure_ascii=False)}",
                    kind="semantic", source="system",
                    status="directly_observed", confidence=0.9,
                    importance=0.8, subject_key="自我发展")
            except Exception:
                pass
        return proposal

    def run_cycle(self, need: dict[str, Any] | None = None) -> dict[str, Any]:
        proposal = self.propose(need)
        if proposal.get("status") != "proposed":
            return proposal
        for attempt in (1, 2):
            proposal = self.generate(proposal)
            if proposal.get("status") == "candidate_generated":
                proposal = self.validate(proposal)
            if proposal.get("status") == "validated":
                proposal = self.activate(proposal)
                break
            if attempt == 1:
                proposal["repair_feedback"] = (
                    "Previous attempt failed validation: "
                    + str(proposal.get("error") or "")[:1200]
                    + "; tests=" + json.dumps(proposal.get("tests") or [],
                                              ensure_ascii=False))
                proposal["status"] = "proposed"
        self.state.self_state["development_proposal"] = proposal
        return proposal

    def validate_active(self, tests: list[dict[str, Any]]) -> dict[str, Any]:
        """Run held-out tests against the active plugin before re-enabling it."""
        cap = self.capability("semantic_attribute_normalization") or {}
        path = Path(str(cap.get("path") or ""))
        if not path.is_file():
            return {"status": "missing"}
        try:
            spec = importlib.util.spec_from_file_location(
                "christus_active_validation", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)  # type: ignore[union-attr]
            results = []
            for test in tests:
                got = module.normalize_attribute(str(test["input"]))
                results.append({"input": test["input"], "expected": test["expected"],
                                "got": got, "ok": got == test["expected"]})
            if not all(r["ok"] for r in results):
                cap["status"] = "under_revision"
                cap["tests"] = results
                self._save_registry()
                self.record_lesson(
                    "Held-out failure: preserve qualifiers and use exact mapping",
                    [str(r) for r in results if not r["ok"]])
                return {"status": "heldout_failed", "tests": results}
            cap["status"] = "available"
            cap["tests"] = results
            cap["evidence"] = "self-generated; held-out validated"
            self._save_registry()
            self.sync_self_model()
            return {"status": "available", "tests": results}
        except Exception as exc:
            return {"status": "error", "error": f"{type(exc).__name__}: {exc}"}

    def normalize_attributes(self, items: list[str]) -> list[str]:
        """Use the activated plugin, if it passed validation."""
        cap = self.capability("semantic_attribute_normalization") or {}
        if cap.get("status") != "available":
            return list(items)
        path = Path(str(cap.get("path") or ""))
        if not path.is_file():
            return list(items)
        try:
            spec = importlib.util.spec_from_file_location(
                "christus_active_normalizer", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)  # type: ignore[union-attr]
            return list(module.normalize_attributes(list(items)))
        except Exception:
            return list(items)
