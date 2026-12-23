"""Outcome-conditioned recall, forecasts and frozen-input interventions."""
from __future__ import annotations
import hashlib
import json
import math
from collections import defaultdict

from .appraisal import appraise, Expectation, Outcome


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False,
                                     separators=(",",":")).encode()).hexdigest()


def rank(state, goals, x, *, history=True, affect=True, donor=None, exclude=None, block=None, encoding="normal"):
    """Read-only planning. Affect changes cue precision, never specifies an action."""
    from .prospection import bank
    b = bank(state)
    needs = state.need_state.deficits()
    mood = state.affect_state.to_dict()
    x = dict(x)
    if donor is not None:
        x.update({k:donor["before"][k] for k in mood})
    if not affect:
        x = {k:v for k,v in x.items() if k not in mood and k!="mismatch"}
    rows = [r for r in b.get("episodes",[]) if r["id"]!=exclude] if history else []
    from .long02 import recall
    rows,weights,rel=recall(state,rows,needs,exclude,block,encoding) if history else ([],{},{})
    # Context-dependent pattern completion. Estimate channel precision from
    # local dispersion, shrinking toward global variance with one prior sample.
    keys = [k for k in x if k not in mood and k!="mismatch"]
    n = len(rows)
    def moments(values):
        avg = sum(values)/max(1,len(values))
        return avg, sum((v-avg)**2 for v in values)/max(1,len(values))
    def dist(r, ks, weights):
        return sum(weights[k]*(x[k]-r["before"].get(k,0))**2 for k in ks)/max(1,len(ks))
    scale = {k:1/(.0001+moments([r["before"].get(k,0) for r in rows])[1]) for k in x}
    cues = [k for k in mood if k in x]
    affinity = [1/(1+dist(r,cues,scale)) for r in rows]
    affinity=[v*weights.get(r["id"],1.) for r,v in zip(rows,affinity)]
    precision = {}
    for k in keys:
        vals = [r["before"].get(k,0) for r in rows]
        center,var = moments(vals)
        local = (var+sum(w*(v-center)**2 for v,w in zip(vals,affinity)))/(1+sum(affinity))
        precision[k] = 1/(.0001+local)
    attention = sorted(keys,key=lambda k:-precision[k]*(x[k]-moments(
        [r["before"].get(k,0) for r in rows])[0])**2)
    attended = attention[:max(1,math.ceil(len(keys)**.5))]
    by_kind = defaultdict(list)
    for r,w in zip(rows,affinity):
        by_kind[r["kind"]].append((w/(1+dist(r,attended,precision)),r))
    forecasts = []
    for g in goals:
        near = sorted(by_kind[g.kind],key=lambda z:-z[0])[:6]
        mass = sum(w for w,_ in near)
        def change(k):
            total = 0.
            for weight,r in near:
                v = r["delta"][k]
                if any(t in r["status"] for t in ("failed","blocked","unavailable","error")):
                    v = max(0,v)
                total += weight*v
            # A no-change prior prevents a lone example cancelling its own weight.
            effect=rel.get(g.kind)
            if effect:
                # Empirical action prior survives retrieval blocking.
                prior=effect["mean"][k]
                confidence=effect["mass"]/(effect["mass"]+1+effect["conflicts"])
                return (total+confidence*prior)/(1+mass)
            return total/(1+mass)
        delta = {k:change(k) for k in needs}
        def advance(v):
            return {k:max(0.,min(1.,p+delta[k])) for k,p in v.items()}
        step = advance(needs)
        prior = next((z for z in b.get("untried",[]) if z["id"]==g.goal_id),None) if history else None
        revision = max(abs(step[k]-prior["next"][k]) for k in needs) if prior else 0.
        forecasts.append(dict(id=g.goal_id,kind=g.kind,next=step,repeat=advance(step),
                              support=[r["id"] for _,r in near],weights=[w for w,_ in near],
                              uncertainty=1/(1+mass),revision=revision))
    if goals and all(g.signals.get("continuous08") for g in goals):
        from .continuity import project
        project(state,goals,forecasts,needs,history)
    from .goals import GoalSelector
    i = GoalSelector.select_projected(goals, forecasts, needs)
    return goals[i],dict(before=x,axes=sorted(needs,key=needs.get,reverse=True),
                         selected=forecasts[i],relations=rel,alternatives=forecasts,attention=attended,
                         recall=[r["id"] for _,r in sorted(
                             [z for group in by_kind.values() for z in group],key=lambda z:-z[0])[:6]])


def evaluate_transition(state, plan, actual, duration, uid, status):
    before = state.affect_state.to_dict()
    f = plan["selected"]
    # Separate estimated need changes from their realized changes. Choose the
    # largest residual axis for appraisal; keep the full vector in the trace.
    k = max(actual,key=lambda key:abs(actual[key]-f["next"][key]))
    expected, observed = 1-f["next"][k],1-actual[k]
    gain = max(0,plan["before"][k]-actual[k])
    certainty = 1-f["uncertainty"]
    change = plan["before"][k]-actual[k]
    exp = Expectation(uid,expected,certainty,plan["before"][k],certainty)
    outcome = Outcome(uid,observed,change>=0,duration/(1+duration),gain,0.,certainty,
                      abs(expected-observed))
    a = appraise(exp,outcome,actual,history_similarity=certainty)
    # Equal values are neutral, including failed work with no observed progress.
    a.goal_congruence = change
    a.vector[2] = change
    state.affect_state.update(a,decay=.10)
    record = dict(id=uid,axis=k,expected=expected,actual=observed,status=status,
                  before=before,after=state.affect_state.to_dict(),appraisal=a.to_dict())
    state.appraisal_history = (state.appraisal_history+[dict(event_id=uid,goal=f["id"],
        observation=status,appraisal=a.to_dict(),time=outcome.occurred_at)])[-50:]
    return record


def appraise_sensory(session,now):
    from .prospection import bank,log
    state=session.unified
    item=bank(state).pop("sensory_pending",None)
    if not item or not 0<=now-item["time"]<=15:
        return
    uid="vision:"+str(item["time"])
    exp=Expectation(uid,item["forecast"],0.,0.,0.)
    outcome=Outcome(uid,item["actual"],False,0.,0.,0.,0.,item["error"])
    a=appraise(exp,outcome,state.need_state.deficits())
    a.goal_congruence=a.vector[2]=0.
    # No goal, social, fatigue or relief update for exogenous observation.
    mood=state.affect_state
    before=mood.to_dict()
    mood.update(a,dt=0,decay=0)
    log(session,"sensory_appraisal",reading=item,appraisal=a.to_dict(),before=before,after=mood.to_dict())


def controls(state,goals,plan,now):
    """Fixed opportunity set, one direct retrieval exclusion per condition."""
    from .prospection import bank,context
    rows = bank(state)["episodes"]
    x = context(state,now)
    needs = state.need_state.deficits()
    kinds = {g.kind for g in goals}
    def proximity(r):
        return sum((r["before"][k]-v)**2 for k,v in needs.items())
    usable = [r for r in rows if r["kind"] in kinds]
    if not usable:
        return None
    target = min(usable,key=proximity)
    unrelated = [r for r in rows if r["kind"]!=target["kind"]]
    if not unrelated:
        return None
    other = max(unrelated,key=proximity)
    donor = min(unrelated,key=proximity)
    def brief(p):
        f = p["selected"]
        return dict(action=f["kind"],goal=f["id"],prediction=f["next"],support=f["support"],
                    attention=p["attention"],recall=p["recall"],uncertainty=f["uncertainty"])
    result = dict(A=brief(plan))
    for name,kw in (("B",dict(affect=False)),("C",dict(donor=donor)),
                    ("T",dict(exclude=target["id"])),("U",dict(exclude=other["id"]))):
        _,p = rank(state,goals,x,**kw)
        result[name]=brief(p)
        result[name]["same_action_prediction"] = next(f["next"] for f in p["alternatives"]
                                                      if f["id"]==result["A"]["goal"])
    return dict(timestamp=now,conditions=result,target=target["id"],unrelated=other["id"],
                donor=donor["id"],episode_ids=[r["id"] for r in rows],state_digest=digest([x,rows]),
                candidates=digest([g.to_dict() for g in goals]),candidate_count=len(goals))

