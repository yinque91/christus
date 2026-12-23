"""Prepare one desktop action from live Subject state and journal verified feedback."""
import argparse
import json
import re
import time
import uuid
from pathlib import Path
from urllib.request import urlopen

from christus_platform.store import PlatformStore
from .engine import LocalCognitiveEngine
from qwen_learning.teacher import model_slot

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT/"christus_platform/state"
RUNS = STATE/"desktop-rounds"


def prepare(store, observation, cross_app=False):
    with urlopen("http://127.0.0.1:8765/api/state",timeout=8) as response:
        state=json.load(response)
    if state["paused"]:
        raise RuntimeError("Subject paused")
    windows=json.loads(observation.read_text(encoding="utf8"))
    affect=state["affect"]
    recent=[json.loads(r[0]).get("app") for r in store.conn.execute(
        "SELECT content FROM learning WHERE kind='desktop-observation' ORDER BY id DESC LIMIT 8")]
    candidates=[]
    for w in windows:
        app_key=w.get("app_key",w["title"])
        controls=re.findall(r"^\s*(\d+) button \([^)]*\) ([^\n]+)",w["tree"],re.M)
        if w.get("editor_affordance")=="new_blank_tab":
            novelty=1/(1+recent.count(app_key))
            gain=1.0
            score=(0.25+affect["curiosity"])*gain+0.18*novelty-0.05*affect["risk_sensitivity"]
            candidates.append(dict(app=app_key,window_id=w["id"],label="在新标签写入本次观察时间",
                kind="timestamp_note",score=round(score,5),gain=gain,novelty=novelty))
        for tab in w.get("navigation",[]):
            if tab["selected"] or not re.search(r"\) "+re.escape(tab["label"])+r"(?:\s*$)",w["tree"],re.M):
                continue
            visits=sum(1 for row in store.conn.execute(
                "SELECT content FROM learning WHERE kind='desktop-observation'")
                if (prev:=json.loads(row[0])).get("success") and prev.get("app")==w["title"]
                and prev.get("chosen",{}).get("label")==tab["label"])
            novelty=1/(1+visits+recent.count(app_key))
            gain=1.0 if visits==0 else 0.5
            score=(0.25+affect["curiosity"])*gain+0.18*novelty-0.05*affect["risk_sensitivity"]
            candidates.append(dict(app=w["title"],window_id=w["id"],label=tab["label"],
                kind="inspect_page",score=round(score,5),gain=gain,novelty=novelty,visits=visits))
        for index,label in controls:
            label=label.split(" ID:")[0].strip()
            # Only reversible window navigation and refreshing a displayed list.
            expand=label in {"最大化","Maximize"}
            refresh=label in {"刷新","刷新节点","Refresh"}
            if not (expand or refresh):
                continue
            detail=min(1,len(controls)/12)
            gain=detail if expand else 0.65
            novelty=1/(1+recent.count(w["title"]))
            score=(0.25+affect["curiosity"])*gain+0.18*novelty
            score-=affect["risk_sensitivity"]*(0.08 if expand else 0.35)
            candidates.append(dict(app=w["title"],window_id=w["id"],label=label,index=int(index),
                kind="expand" if expand else "refresh",score=round(score,5),controls=len(controls),
                width=w["width"],height=w["height"],gain=gain,novelty=novelty))
    if not candidates:
        raise ValueError("No suitable visible controls; no desktop input issued")
    if cross_app and len({c["app"] for c in candidates})<2:
        raise ValueError("Cross-app trial requires executable alternatives in two applications")
    chosen=max(candidates,key=lambda c:c["score"])
    task=(f"打开{chosen['app']}的“{chosen['label']}”页，找出首页没有的栏目"
          if chosen["kind"]=="inspect_page" else
          f"在{chosen['app']}中使用“{chosen['label']}”，再用 Tab 探查键盘焦点")
    run=dict(id=uuid.uuid4().hex,subject=state["subject_id"],step=state["step"],
             affect=affect,candidates=candidates,chosen=chosen,task=task,app=chosen["app"],
             created=time.time(),status="planned")
    if chosen["kind"]=="timestamp_note":
        run["task"]="在新的空白标签记录本轮观察时间，保留原标签"
    RUNS.mkdir(exist_ok=True)
    (RUNS/(run["id"]+".json")).write_text(json.dumps(run,ensure_ascii=False,indent=2),encoding="utf8")
    store.add_learning(None,"desktop-plan",run)
    return run


def finish(store,path):
    run=json.loads(path.read_text(encoding="utf8"))
    if run["status"]!="planned":
        raise ValueError("Round is not pending")
    evidence=json.loads(path.with_suffix(".screen.json").read_text(encoding="utf8"))
    if evidence["id"]!=run["id"] or evidence["app"]!=run["app"]:
        raise ValueError("Observation belongs to another round")
    run["screen"]=evidence
    if "chosen" in run:
        target=run["chosen"]
        if evidence["window_id"]!=target["window_id"]:
            raise ValueError("Window changed")
        if target["kind"]=="timestamp_note":
            run["success"]=bool(evidence["new_blank_tab_observed"] and evidence["visible_timestamp"])
        elif target["kind"]=="inspect_page":
            run["success"]=evidence["active_page"]==target["label"] and bool(evidence["new_headings"])
        else:
            run["success"]=bool(evidence["click_effect_observed"] and evidence["focus_changed"])
    else:
        run["success"]=evidence["display"]==str(run["expected"])
    run["status"]="observed"
    store.add_learning(None,"desktop-observation",run)
    path.write_text(json.dumps(run,ensure_ascii=False,indent=2),encoding="utf8")
    with model_slot(), LocalCognitiveEngine(n_gpu_layers=20) as engine:
        caption=engine.complete_json([{"role":"system","content":"仅用一句中文描述窗口观测。只返回含 caption 字符串的 JSON，不提议任何操作。"},
            {"role":"user","content":json.dumps(evidence,ensure_ascii=False)}],max_tokens=110)
    run["qwen_caption"]=caption["caption"]
    store.add_learning(None,"desktop-caption",dict(id=run["id"],caption=caption["caption"],provenance="model_inference"))
    path.write_text(json.dumps(run,ensure_ascii=False,indent=2),encoding="utf8")
    return run


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--finish",type=Path)
    p.add_argument("--observation",type=Path,default=RUNS/"window-sample.json")
    p.add_argument("--cross-app",action="store_true")
    args=p.parse_args()
    store=PlatformStore(STATE/"platform.db")
    try:
        print(json.dumps(finish(store,args.finish) if args.finish else prepare(store,args.observation,args.cross_app),ensure_ascii=False))
    finally:
        store.close()
