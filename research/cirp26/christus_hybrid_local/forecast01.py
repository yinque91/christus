"""Forecast only on capture time. Rolling robust alternatives to unbounded extrapolation."""
import math
import numpy as np


def predict(sensor, timestamp, features):
    state = sensor.setdefault("ensemble",{})
    last = state.get("time")
    dt = timestamp-last if last else None
    gap = not dt or dt<=0 or dt>2
    if gap:
        state.clear()
    state["time"] = timestamp
    settled = {}
    for key,y in features.items():
        item=state.setdefault(key,{})
        history=item.setdefault("history",[])
        losses=item.setdefault("losses",[])
        prev=item.get("candidate")
        if prev:
            errors=[abs(y-v) for v in prev]
            losses.append(errors)
            losses[:]=losses[-24:]
            settled[key]=dict(actual=y,baseline=errors[0],error=abs(y-item["forecast"]),
                              forecast=item["forecast"],interval=item["interval"])
        history.append(y)
        history[:]=history[-8:]
        p=float(np.median(history[-3:]))
        extrap=2*y-history[-2] if len(history)>1 else y
        candidates=[y,p,(p+y)/2,max(0.,min(1.,extrap))]
        if len(losses)>2:
            mean=np.mean(losses,axis=0)
            # A persistence prior, updated only with past absolute errors.
            rel=np.divide(mean[0],mean+1e-10)
            w=np.maximum(0.,rel-1)
            w[0]=1.
            w=w/w.sum()
            pred=float(w@candidates)
            interval=float(np.quantile(np.asarray(losses)[:,0],.9))
        else:
            pred=y
            interval=None
        item.update(forecast=pred,candidate=candidates,interval=interval)
    return settled,{k:state[k]["forecast"] for k in features}


def spatial(world,ts,tracks):
    """Issue one-step position priors. Occluded and lost slots are censored."""
    out=[]
    for key,slot in tracks.items():
        r=world.setdefault(key,{})
        if slot["visibility"]!="visible":
            if r.get("visible"):
                r["gap"]=ts
            r["visible"]=False
            continue
        point=np.array(slot["center"],float)
        old=r.get("t")
        dt=ts-old if old else 0
        if r.get("visible") and 0<dt<=2:
            move=point-np.asarray(r["point"])
            est=np.asarray(r["expected"])
            offset=est-np.asarray(r["point"])
            denom=float(np.linalg.norm(move)*np.linalg.norm(offset))
            angle=math.degrees(math.acos(float(np.clip(move@offset/denom,-1,1)))) if denom>1e-10 else None
            error=float(np.linalg.norm(point-est))
            base=float(np.linalg.norm(move))
            out.append(dict(id=key,ts=ts,dt=dt,actual=point.tolist(),expected=r["expected"],
                            error=error,persistence=base,direction_deg=angle,
                            interval90=r.get("radius"),previous_ts=old))
            past=(r.get("errors",[])+[error])[-20:]
            r["errors"]=past
            r["radius"]=float(np.quantile(past,.9))
            # Update displacement gain from actually realized motion.
            v=move/dt
            last_v=np.asarray(r.get("velocity",[0.,0.]))
            r["cross"]=.85*r.get("cross",0)+float(v@last_v)
            r["power"]=.85*r.get("power",0)+float(last_v@last_v)
            gain=float(np.clip(r["cross"]/(r["power"]+1e-6),0,1))
            interval=.7*r.get("interval",dt)+.3*dt
            # Score the full velocity alternative before trusting motion.
            # A jump after tracker jitter must not create a confident extrapolation.
            naive=np.asarray(r.get("naive",r["point"]))
            residual=float(np.linalg.norm(point-naive))
            scores=(r.get("scores",[])+[base-residual])[-12:]
            r["scores"]=scores
            if sum(scores)<=0 or base>r["radius"]:
                gain=0.
            r["naive"]=np.clip(point+v*interval,0,1).tolist()
            out[-1].update(velocity_error=residual,gain_next=gain)
            r.update(velocity=v.tolist(),interval=interval,gain=gain,
                     expected=np.clip(point+v*interval*gain,0,1).tolist())
        else:
            r.clear()
            r.update(expected=point.tolist(),velocity=[0.,0.],gain=0.)
        r.update(t=ts,point=point.tolist(),visible=True)
    for key in list(world):
        if key not in tracks or ts-world[key].get("t",ts)>30:
            del world[key]
    return out


def observe_tracks(session,ts,tracks):
    from .prospection import bank,log
    state=session.unified
    b=bank(state)
    from .spatial02 import step
    forecasts,rows=step(state.world_state.setdefault("motion02",{}),ts,tracks)
    # Keep the experimental head visible, but deploy persistence until its
    # cumulative out-of-sample loss is beaten in this stream.
    scores=state.world_state.setdefault("position_losses02",dict(hold=0.,adaptive=0.,n=0))
    for result in rows:
        scores["n"]+=1
        for key in ("hold","adaptive"):
            scores[key]+=result["error"][key]
    winner="adaptive" if scores["adaptive"]<scores["hold"] else "hold"
    for item in forecasts:
        item["selected"]=winner
        item["forecast"]=item["predictions"][winner]
    if forecasts:log(session,"position02",issued=forecasts)
    b["spatial_context"]={"predicted_x":float(np.mean([r["forecast"][0] for r in forecasts])) if forecasts else 0.,
                          "predicted_y":float(np.mean([r["forecast"][1] for r in forecasts])) if forecasts else 0.,
                          "visible":sum(s["visibility"]=="visible" for s in tracks.values())/12,
                           "position_error":max((r["error"]["adaptive"] for r in rows),default=0.)}
    state.self_state["stream_tracks"]=dict(time=ts,tracks=tracks)
    if rows:
        log(session,"track_forecast",captured=ts,settlements=rows)
    return rows


def calibrate(session,goal):
    """Use the current feature's actual residual series as a memory of model limits."""
    from .prospection import bank
    d=bank(session.unified)["senses"][goal.topic]
    key=goal.signals["feature"]
    loss=d["ensemble"][key]["losses"]
    if not loss:
        return dict(status="no_pairs")
    actual=np.asarray(loss)
    item=dict(key=key,n=len(loss),mae=actual.mean(0).tolist(),source_time=d["time"],source_count=d["count"],
              best=int(np.argmin(actual.mean(0))),modality=goal.topic)
    registry=session.unified.self_state.setdefault("self_model",{}).setdefault("calibration",{})
    registry[goal.topic+"."+key]=item
    mid=session.memory.add(str(item),kind="episodic",source="observation",
        status="directly_observed",subject_key="预测误差校准",importance=.5)
    return dict(status="calibrated",memory_id=mid,calibration=item)



def calibration_due(sensor,key,past,now):
    """Revisit a measured channel on supported model reversal, not every frame."""
    if not 0<=now-sensor["time"]<=15:
        return False
    losses=np.asarray(sensor["ensemble"][key]["losses"])
    if len(losses)<3:
        return False
    if not past:
        return True
    if (past["source_time"]==sensor["time"] or
        sensor["count"]-past.get("source_count",0)<len(losses)):
        return False
    winner=int(np.argmin(losses.mean(0)))
    gain=losses[:,past["best"]]-losses[:,winner]
    # Descriptive uncertainty heuristic, not a significance test.
    return bool(gain.mean()>gain.std(ddof=1)/np.sqrt(len(gain)))
