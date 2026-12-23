"""Online forecasts in UnifiedSubjectState. No language or external reward."""
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np


def bank(state):
    return state.self_state.setdefault("prospection_v1", {})


def log(session, kind, **details):
    root = getattr(session, "state_root", None)
    if root:
        path = Path(root) / "prospection.jsonl"
        if path.exists() and path.stat().st_size >= 64*1024*1024:
            import gzip, shutil
            archive = path.with_name(f"prospection-{time.time_ns()}.jsonl")
            path.rename(archive)
            with archive.open("rb") as src, gzip.open(str(archive)+".gz","wb",compresslevel=1) as dst:
                shutil.copyfileobj(src,dst)
            archive.unlink()
        with path.open("a", encoding="utf8") as f:
            f.write(json.dumps(dict(time=time.time(), subject=session.unified.subject_id,
                                    step=session.unified.step, event=kind, **details),
                               ensure_ascii=False, allow_nan=False) + "\n")


def sense(session, modality, timestamp, features):
    """Synthesize numeric one-step predictors. Score only forecasts made earlier."""
    b = bank(session.unified)
    d = b.setdefault("senses", {}).setdefault(modality, {})
    last = d.get("time", 0)
    if timestamp <= last:
        return
    if timestamp-last > 15:
        d.pop("pending", None)
        d["rows"] = []
    d.update(time=timestamp, count=d.get("count", 0)+1, features=features)
    rows = d["rows"] = (d.get("rows", []) + [features])[-64:]
    scores = d.setdefault("scores", {})
    for p in d.get("pending", []):
        y = features[p["target"]]
        e = abs(y-p["estimate"])
        base = abs(y-rows[-2][p["target"]])
        stats = scores.setdefault(p["name"], dict(n=0, error=0., baseline=0.))
        stats.update(n=stats["n"]+1, error=stats["error"]+e, baseline=stats["baseline"]+base)
        p.update(error=e, persistence_error=base)
    tested = d.get("pending", [])
    if tested:
        d["surprise"] = float(np.mean([p["error"] for p in tested]))
    from .forecast01 import predict
    settlements,projection=predict(d,timestamp,features)
    if modality=="vision" and getattr(session,"state_root",None):
        from .induction02 import update
        reports,use=update(d.setdefault("induction02v2",{}),timestamp,features,projection)
        for k,v in use.items():
            projection[k]=v
            d["ensemble"][k]["forecast"]=v
        log(session,"induction02",captured=timestamp,changes=reports,applied=use,issued=projection)
    if modality=="vision" and settlements:
        d["surprise"]=float(np.mean([v["error"] for v in settlements.values()]))
        # Appraise a realized sensory prediction once, without attributing it
        # to the last action. Keep action residuals and sensor residuals distinct.
        for key,v in settlements.items():
            errs=d["ensemble"][key].setdefault("observed_errors",[])
            prior=float(np.median(errs)) if errs else None
            errs[:]=(errs+[v["error"]])[-24:]
            v["prior_median"]=prior
        if hasattr(session.unified,"affect_state"):
            peak=max(settlements,key=lambda k:settlements[k]["error"])
            item=settlements[peak]
            if item["error"]>0:
                b["sensory_pending"]=dict(key=peak,time=timestamp,**item)
    if tested:
        # Allocate one high-resolution readout. Replay holds candidate data fixed.
        def surprise(p):
            if modality=="vision" and p["target"] in settlements:
                return settlements[p["target"]]["error"]
            return p["error"] if p["active"] else p["persistence_error"]
        def residual(p):
            return surprise(p)-d.get("slow",{}).get(p["target"],0.)
        # Normalize by recent deviations. The adaptation coefficient is the
        # current fast/slow balance, not a label assigned to the event.
        fast = d.get("surprise",0.)
        tonic = d.get("tonic",fast)
        d["tonic"] = .96*tonic+.04*fast
        balance = 2*tonic/(fast+tonic+1e-10)
        focus = max(tested,key=lambda p: surprise(p)-balance*d.get("slow",{}).get(p["target"],0.))
        bare = max(tested,key=lambda p:p["persistence_error"])
        unmodulated = max(tested,key=surprise)
        d["attention"] = dict(selected=focus["target"], persistence=bare["target"],
                              no_adaptation=unmodulated["target"], fixed_balance=max(tested,key=residual)["target"],
                              balance=balance, time=timestamp)
        for p in tested:
            key = p["target"]
            slow = d.setdefault("slow",{})
            slow[key] = .96*slow.get(key,0.)+.04*surprise(p)
        d["attended"] = (d.get("attended",[])+[dict(time=timestamp,
                          key=focus["target"],value=features[focus["target"]],
                          error=surprise(focus))])[-32:]
    pending = []
    if len(rows) >= 8:
        keys = sorted(features)
        data = np.array([[r[k] for k in keys] for r in rows])
        # Select inputs by lagged covariance on past samples, fit a ridge readout.
        x = data[:-1]
        dx = x-x.mean(0)
        for i, key in enumerate(keys):
            y = data[1:, i]
            corr = abs(dx.T @ (y-y.mean())) / (np.linalg.norm(dx, axis=0)+1e-8)
            cols = np.sort(np.argsort(-corr)[:2])
            X = dx[:, cols]
            w = np.linalg.solve(X.T @ X + np.eye(len(cols))*1e-5, X.T @ (y-y.mean()))
            intercept = float(y.mean() - x.mean(0)[cols] @ w)
            inputs = [keys[j] for j in cols]
            name = "+".join(inputs)+"→"+key
            stats = scores.get(name, {})
            validated = stats.get("n", 0)>=3 and stats["error"]<stats["baseline"]
            pending.append(dict(name=name, inputs=inputs, weights=w.tolist(), bias=intercept,
                                target=key, estimate=float(np.clip(data[-1, cols]@w+intercept,0,1)),
                                active=validated))
    d["pending"] = pending
    d["projection"] = {p["target"]:p["estimate"] for p in pending if p["active"]}
    if modality=="vision":
        d["projection"]=projection
    d["settled01"]=settlements
    other = b["senses"].get("audio" if modality=="vision" else "vision", {})
    delta = timestamp-other.get("time", 0)
    if abs(delta)<=2:
        b["cooccurrence"] = dict(time=timestamp, source=modality, lag=delta,
                                 attribution="temporal_only")
    if tested:
        # Select a second, more detailed readout of the attended time series.
        k = focus["target"]
        trace = np.array([r[k] for r in rows])
        d["detail"] = dict(feature=k, variation=float(np.abs(np.diff(trace)).mean()),
                           turning_points=int(np.sum(np.diff(np.sign(np.diff(trace)))!=0)))
    log(session, "sample", modality=modality, captured=timestamp, features=features,
        calibrated=settlements, tested=tested, forecast=pending, attention=d.get("attention"), detail=d.get("detail"))


def context(state, now=None):
    now = time.time() if now is None else now
    b = bank(state)
    x = {**state.need_state.deficits(), **state.affect_state.to_dict()}
    for k,v in enumerate(getattr(state,"_cirp10",())):
        x["cirp."+str(k)]=float(v)
    for source, d in b.get("senses", {}).items():
        age = max(0., now-d["time"])
        for key,v in d["features"].items():
            x[source+".observed."+key]=v/(1+age/30)
        for key, v in {**d["features"], **d.get("projection", {})}.items():
            x[source+"."+key] = v/(1+age/30)
        x[source+".error"] = d.get("surprise",0)/(1+age/30)
    for key,v in state.self_state.get("self_model",{}).get("calibration",{}).items():
        x["calibration."+key]=min(v["mae"])
    for key,v in b.get("spatial_context",{}).items():
        x["object."+key] = v
    for k,v in enumerate(b.get("core", [])):
        x["core."+str(k)] = v
    for name,d in b.get("senses",{}).items():
        if d.get("attended"):
            r = d["attended"][-1]
            if d.get("detail"):
                x[name+".detail"] = d["detail"]["variation"]
            x[name+".attention."+r["key"]] = r["value"]/(1+max(0,now-r["time"])/30)
    for kind,link in getattr(state,"world_state",{}).get("concept_links02",{}).items():
        x["review."+kind+"."+link["axis"]]=link["typical"]
    for k,v in state.self_state.get("practice_signal03",{}).items():
        x["table.residual."+k]=v
    real=getattr(state,"world_state",{}).get("physical04",{})
    for key,value in real.get("signals",{}).items():
        x["physical."+key]=value
    continuity=state.self_state.get("self_model",{}).get("continuity08",{})
    for name,estimate in continuity.get("models",{}).items():
        x["self08."+name]=estimate["residual"]
    x["interaction"] = b.get("reciprocity", .5)
    x["mismatch"] = b.get("fast", 0)-b.get("slow", 0)
    for k,v in state.world_state.get("openworld01",{}).get("signals",{}).items():
        x["web."+k]=v
    return x


def imagine(state, goals, *, history=True, affect=True, now=None):
    from .closure import rank
    return rank(state,goals,context(state,now),history=history,affect=affect)


def finish(session, plan, status, started, decision):
    state = session.unified
    b = bank(state)
    f = plan["selected"]
    actual = state.need_state.deficits()
    delta = {k:v-plan["before"][k] for k,v in actual.items()}
    error = {k:v-f["next"][k] for k,v in actual.items()}
    surprise = max(map(abs,error.values()))
    for key, rate in (("fast",.5),("slow",.04)):
        b[key] = b.get(key,0)*(1-rate)+surprise*rate
    row = dict(id=decision, kind=f["kind"], before=plan["before"], delta=delta,
               status=status, duration=time.monotonic()-started, error=error)
    from .closure import evaluate_transition
    if "web_experience" in plan:row["web_experience"]=plan["web_experience"]
    if "discovery" in plan:row["discovery"]=plan["discovery"]
    if "physical04" in plan:row["physical04"]=plan["physical04"]
    if "practice03" in plan:row["practice03"]=plan["practice03"]
    row["transition"] = evaluate_transition(state,plan,actual,row["duration"],decision,status)
    row["recall"] = plan.get("recall",[])
    row["attention"] = plan.get("attention",[])
    b["episodes"] = (b.get("episodes", [])+[row])[-96:]
    b["last"] = dict(selected=f, outcome=row)
    model = state.self_state.setdefault("self_model", {})
    model["predictors"] = {m:[p for p in d.get("pending",[]) if p["active"]]
                           for m,d in b.get("senses",{}).items()}
    model["last_transition"] = dict(kind=f["kind"],actual=actual,expected=f["next"],
                                    status=status,source=decision,delta=delta)
    model["observed_limits"] = state.self_state.get("capability_failures",{})
    b["count"] = b.get("count",0)+1
    # Retain rejected futures as hypotheses only, never as observed transitions.
    b["untried"] = [p for p in plan["alternatives"] if p["id"]!=f["id"]][:16]
    adapter = getattr(session.runtime,"adapter",None)
    if hasattr(adapter,"integrate"):
        signals = {k:v for k,v in context(state).items() if not k.startswith("core.")}
        signals.update({"residual."+k:v for k,v in error.items()})
        signals["action."+f["kind"]] = 1.
        signals["outcome."+status] = 1.
        h = adapter.integrate(state,f["kind"],signals)
        b["core"] = [float(z.mean()) for z in np.array_split(h,min(len(h),8))]
        state.step = adapter.subject.clock.step
        row["core_hash"] = hashlib.sha256(h.tobytes()).hexdigest()
    if hasattr(session.memory, "add") and getattr(session,"state_root",None):
        importance = (1+sum(surprise>max(map(abs,r["error"].values()))
                            for r in b["episodes"][:-1]))/len(b["episodes"])
        shift = max(abs(v-row["transition"]["before"][k])
                    for k,v in row["transition"]["after"].items())
        importance += (1-importance)*shift
        row["importance"] = importance
        row["memory_id"] = session.memory.add(
            f"自主经历 {decision}，行动 {f['kind']}，结果 {status}，需求变化 {json.dumps(delta)}",
            kind="episodic",source="observation",status="directly_observed",
            importance=importance,subject_key="自主行动结果",evidence_ids=[decision])
    row["occurred"]=time.time()
    log(session,"actual", row=row, observed=actual)
    from .long02 import commit
    commit(session,row)
    return row



def relationships(session):
    """Response history is distinct from corroboration of reported claims."""
    state = session.unified
    b = bank(state)
    conv = state.self_state.get("initiative_conversations", {})
    responded = {v.get("message_id") for v in conv.values() if v.get("turn")}
    events = [v for v in state.self_state.get("proactive_outbox",[]) if v.get("message_id")]
    responded.update(v["message_id"] for v in state.self_state.get("social_open_loops",[])
                     if v.get("message_id") and v.get("user_feedback"))
    sent = {v["message_id"] for v in events}
    sent.update(v["message_id"] for v in state.self_state.get("social_open_loops",[]) if v.get("message_id"))
    sent.update(v["message_id"] for v in conv.values() if v.get("message_id"))
    # Missing feedback is censored. Only record positive interaction evidence.
    from .long02 import social
    social(state)
    b["reciprocity"] = (1+len(sent & responded))/(2+len(sent))
    model = dict(outbox=len(sent), linked_replies=sorted(sent & responded),
                 unseen_or_pending=sorted(sent-responded), channel="local UI",
                 probability=b["reciprocity"], source="historical_message_ids")
    if model != b.get("dialogue"):
        b["dialogue"] = model
        log(session,"relationship", **model)

def evidence(state, query):
    """Expose actual decisions separately from unexecuted alternatives."""
    if getattr(state,"world_state",{}).get("physical04",{}).get("episodes") and any(k in query for k in ("真实桌面","摄像头","真人纠错","共同观察")):
        m=state.world_state["physical04"]
        last=m["episodes"][-1]
        return dict(claim=json.dumps(dict(actor=last["actor"],identity="unverified",
            observation=last.get("comparison"),words=[v["word"] for v in m.get("teaching",[])][-5:],
            origin="local_observation"),ensure_ascii=False),reference=last["uid"],source="perception_grounded")
    revision=state.world_state.get("synthesis08",{}).get("last")
    if revision and any(k in query for k in ("反例","反驳","修正认识","假设边界")):
        return dict(claim=json.dumps(revision,ensure_ascii=False),reference=revision["uid"],source="subject_inferred")
    study=state.world_state.get("self_discovery",{})
    if study.get("latest") and any(k in query for k in ("新关系","自主发现","自主实验","研究问题")):
        z=dict(study["latest"])
        z["human_annotations"]=[study["language"][k] for k in z["concepts"] if k in study["language"]]
        return dict(claim=json.dumps(z,ensure_ascii=False),reference=z["source_id"],source="subject_inferred")
    if state.world_state.get("practice03",{}).get("last") and any(k in query for k in ("实践","轨道","接触","容纳","阻挡")):
        from .ground03 import expression
        return expression(state)
    if not any(k in query for k in ("经历","选择","决策","预测","自主","改变自己","预体验")):
        return None
    b = bank(state)
    rows = b.get("episodes",[])
    if not rows:
        return None
    recent = rows[-1]
    diff = b.get("contrast")
    claim = (f"已有{b.get('count',len(rows))}次行动记录。最近执行{recent['kind']}，"
             f"记录结果{recent['status']}。")
    if diff:
        claim += (f"决策{diff['id'][:8]}中实际选择{diff['chosen']}，同一批候选移除经历后"
                  f"模拟选择{diff['baseline']}。后者未执行。不能由此推断主观体验。")
    return dict(claim=claim,reference=recent["id"],contrast=diff)
