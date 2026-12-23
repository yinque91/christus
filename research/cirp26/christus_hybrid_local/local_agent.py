"""Autonomous observations for the platform's existing Subject instance."""
import ctypes
import json
import logging
import os
import shutil
import threading
import time
from pathlib import Path

from .engine import LocalCognitiveEngine
from .goals import GoalSelector
from .state import SubjectState
from qwen_learning.teacher import model_slot

ROOT = Path(__file__).resolve().parents[1]
LOG = logging.getLogger(__name__)


def desktop():
    user32 = ctypes.windll.user32
    return {"display_width": user32.GetSystemMetrics(0),
            "display_height": user32.GetSystemMetrics(1),
            "monitor_count": user32.GetSystemMetrics(80)}


def training():
    data = json.loads((ROOT/"qwen_learning/continuous-status.json").read_text(encoding="utf8"))
    return {"recorded_at":data["updated"], "recorded_phase":data["phase"],
            "last_completed":next(iter(data["rounds"][-1:]),None)}


def reports():
    names = sorted(p.name for p in ROOT.glob("CHRISTUS_*REPORT.md") if p.is_file())
    return {"report_count":len(names),"examples":names[:5]}


def disk():
    total, _, free = shutil.disk_usage(ROOT)
    return {"volume":ROOT.anchor,"bytes_total":total,"bytes_free":free}


class LocalAgent:
    def __init__(self, runtime):
        self.runtime = runtime
        self.stop = threading.Event()
        self.goals = GoalSelector()
        self.tools = {"desktop":desktop,"disk":disk,"training":training,"reports":reports}
        self.tools["notebook"] = self.note
        self.thread = threading.Thread(target=self.loop, name="christus-local-agent", daemon=True)

    def recent(self):
        rows = self.runtime.store.conn.execute(
            "SELECT content FROM learning WHERE kind='local-agent' ORDER BY id DESC LIMIT 8")
        return [json.loads(r[0]) for r in rows]

    def note(self):
        state = self.runtime.public_state()
        directory = ROOT/"christus_platform/state/agent-notes"
        directory.mkdir(exist_ok=True)
        path = directory/f"observation-{state['step']}.md"
        lines = [f"# Christus 观察记录 · 第 {state['step']} 步", ""]
        for row in reversed(self.recent()[:3]):
            lines.append(f"- {row['tool']} · {json.dumps(row.get('observation'),ensure_ascii=False)}")
        tmp = path.with_suffix(".tmp")
        tmp.write_text("\n".join(lines)+"\n",encoding="utf-8")
        os.replace(tmp,path)
        return {"file":path.relative_to(ROOT).as_posix(),"entries":len(lines)-2}

    def tick(self):
        rt = self.runtime
        with rt.lock:
            if rt.paused:
                return
            before = rt.public_state()
            recent = self.recent()
            previous = [r["tool"] for r in recent]
            uncertainty = 1/(1+len(set(previous)))
            goal = self.goals.select(state=before,candidate_goals=[],memories=recent,
                                     uncertainty=uncertainty)
            if goal.selected == "REST":
                rt.store.add_learning(None,"local-agent",{"tool":"rest","goal":"REST",
                    "subject":before["subject_id"],"step":before["step"]})
                return
            # Prefer a relevant instrument; rotate away from recently used ones.
            preferred = {"OBSERVE":"desktop","RECALL":"training","LEARN":"training",
                         "EXPLORE":"reports","REFLECT":"notebook"}.get(goal.selected,"desktop")
            tool = max(self.tools,key=lambda t: (2 if t==preferred else 0) -
                       sum(8-i for i,used in enumerate(previous) if t==used))
            evidence = self.tools[tool]()
            text = json.dumps({"tool":tool,"observation":evidence},ensure_ascii=False)
            from preprocessing.text_features import encode
            row = rt.adapter.step_turn({"speaker":"local-tool","text":text,
                                        "intent":"inform","emotion":"no emotion"},encode(text,""))
            after = rt._state_snapshot(row)
            receipt = {"subject":after["subject_id"],"step_before":before["step"],
                       "step":after["step"],"goal":goal.selected,"goal_scores":goal.scores,
                       "tool":tool,"time":time.time(),"observation":evidence,
                       "affect_before":before["affect"],"affect_after":after["affect"]}
            rt.store.add_learning(None,"local-agent",receipt)
            rt.checkpoint()
        context = SubjectState.from_runtime(after,observation=text,goal=goal.selected)
        # Qwen reads the Subject's observation and recent experiences. Its text
        # is never interpreted as a command or promoted to a sensor reading.
        messages = [{"role":"system","content":"你是 Christus 的附属语言实验。根据主体提供的观测、情绪状态和最近经历，用中文简短写出 interpretation 和一个待验证的 question。只返回这两个 JSON 字符串字段。"},
                    {"role":"user","content":json.dumps({"state":context.to_context(),
                     "recent":[{"tool":r["tool"],"observation":r.get("observation")} for r in recent[:2]]},
                     ensure_ascii=False)}]
        try:
            with model_slot(), LocalCognitiveEngine(n_gpu_layers=20,context=3072) as engine:
                raw = engine.complete_json(messages,max_tokens=190,temperature=0.2)
                if not all(isinstance(raw.get(k),str) for k in ("interpretation","question")):
                    raise ValueError("missing interpretation or question")
                experiment = {k:raw[k][:900] for k in ("interpretation","question")}
        except Exception as exc:
            experiment = {"error":str(exc)}
        with rt.lock:
            rt.store.add_learning(None,"qwen-local-experiment",dict(experiment,
                observed_step=after["step"],subject=after["subject_id"],tool=tool,
                provenance="model_inference"))

    def loop(self):
        while not self.stop.is_set():
            try:
                self.tick()
            except Exception:
                LOG.exception("Local agent tick failed")
            self.stop.wait(300)
