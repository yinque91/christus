"""Hypothesis challenge on public measurements. No simulator access."""
from .discover_sd import plan,design_pair,features,traverse,motor_space,signature
from .meta07 import reliability
import numpy as np
import math

def sign(delta,tol):
    return int(delta>tol)-int(delta< -tol)

def attach(u,sd,lineage):
    assert u.step==2019 and "self_discovery" not in u.world_state
    assert u.subject_id==lineage["Meta07"]["subject"]==lineage["SelfDiscovery05"]["subject"]
    assert len(sd["rows"])==448 and len(sd["experiments"])==72
    # Keep both histories on their original clocks. Imported rows are evidence, not extra time.
    meta=u.world_state["meta07"]
    old=[r for r in meta["evidence"] if r["implied"] is not None]
    prior=(1+sum(r["counterexample"] for r in old))/(2+len(old))
    u.world_state["self_discovery"]=sd
    u.world_state["synthesis08"]=dict(lineage=lineage,imported=448,source_steps=[1190,1637],
        analog_prior=prior,analog_ids=meta["exceptions"].copy(),prior_support=len(old),
        records=[],relations={},adoption07=meta["adoption"],legacy_model=meta["model"])
    u.self_state.setdefault("self_model",{})["origins08"]=dict(primary="Meta07",parallel="SelfDiscovery05",
        shared=236,observed_elsewhere=448,first_new_step=2020)

def pair(u,obs,limits,model,rows,experiments):
    m=u.world_state["self_discovery"]
    base=plan(u,obs,m,model,rows)
    return design_pair(base,limits,m,model,rows,experiments)

def projected(model,obs,force):
    x=features(np.array([[force]+obs]))[0][0]
    leaves=[traverse(t,x,i) for i,t in enumerate(model["full"])]
    return dict(u=force,leaves=leaves,full=[l["mean"] for l in leaves],
        motor=[traverse(t,x[:1],i)["mean"] for i,t in enumerate(model["motor"])],
        context=[traverse(t,x[1:],i)["mean"] for i,t in enumerate(model["context"])])

def candidates(model,obs,limits,rows,first):
    # Intervention X is repeated at two values of Z, in both cases keeping other sensors equal.
    focal=first["field"]
    a,b=first["forces"]
    edits=[]
    for j,(lo,hi) in limits.items():
        if j==focal:continue
        for value in np.quantile([r["obs"][j] for r in rows],[.08,.92]):
            v=float(np.clip(value,lo,hi))
            if abs(v-obs[j])>1e-7:edits.append((j,v))
    if focal!=-1:
        edits.extend((-1,f) for f in motor_space(rows) if abs(f-a)>1e-7)
    proposals=[]
    for field,v in dict.fromkeys(edits):
        left,right=[z.copy() for z in first["between"]]
        if field>=0:left[field]=right[field]=v
        la,lb=(a,b) if field>=0 else (v,v)
        p,q=projected(model,left,la),projected(model,right,lb)
        axis=first["question"]
        delta=[q[key][axis]-p[key][axis] for key in ("full","motor","context")]
        proposals.append(dict(field=field,value=v,obs=left,second=right,options=[p,q],delta=delta))
    return proposals

def belief(m,history,first,c,tol,scale):
    i=first["question"]
    before=sign(first["observed"],tol)
    group=[r for r in history if r["axis"]==i and r["initial"]==before]
    local=[r for r in group if r["change"]==c["field"] and r["focal"]==first["field"]][-24:]
    # Meta07 transfer is a weak prior about failure of generalisation, never a physical label.
    analog=1-m["analog_prior"]
    p=(2*analog+sum(r["truth"] for r in group))/(2+len(group))
    context=(2*p+sum(r["truth"] for r in local))/(2+len(local))
    vote=int(sign(c["delta"][0],tol)==before)
    measured=[r for r in history if r["vote"]==vote][-32:]
    conditional=(1+2*vote+sum(r["truth"] for r in measured))/(4+len(measured))
    methods=dict(persist=analog,conditional=conditional,context=context,uninformed=.5)
    weights,scores=reliability(history,keys=list(methods),prior_weights=[1.,2.,1.,1.])
    probability=sum(weights[k]*methods[k] for k in methods)
    conflicts=[r["uid"] for r in group if not r["truth"]]
    relevant=[r["uid"] for r in local if not r["truth"]]
    # Disagreement between general and conditional hypotheses, then novelty of this contrast.
    contrast=abs(c["delta"][0]-first["observed"])/scale
    novelty=1/math.sqrt(1+len(local))
    priority=(float(1-probability),float(contrast*novelty))
    return dict(probability=float(probability),methods=methods,weights=weights,scores=scores,
        vote=vote,initial=before,refuting_classes=[x for x in [-1,0,1] if x!=before],
        group_refs=[r["uid"] for r in group],exceptions=conflicts,matched_exceptions=relevant,
        support=[r["uid"] for r in local],priority=priority)

def challenge(u,model,history,first,opts):
    m=u.world_state["synthesis08"]
    axis=first["question"]
    scale=model["scales"][axis]
    tol=.05*scale
    no_ex=[r for r in history if r["truth"]]
    actual=[belief(m,history,first,c,tol,scale) for c in opts]
    masked=[belief(m,no_ex,first,c,tol,scale) for c in opts]
    def rank(v):return max(range(len(opts)),key=lambda i:v[i]["priority"])
    index=rank(actual)
    c=opts[index]
    b=actual[index]
    record=dict(**b,axis=axis,focal=first["field"],change=c["field"],setting=c["value"],
        observed=first["observed"],predicted=c["delta"][0],tolerance=tol,
        premise=first["source_id"],first_control=first["contrast_with"],
        masked=masked[index]["probability"],masked_choice=rank(masked),choice=index,
        analog_ids=m["analog_ids"],history_size=len(history),method_sources=[r["uid"] for r in history[-32:]],
        candidates=[dict(field=d["field"],value=d["value"],delta=d["delta"],p=v["probability"],
                    priority=v["priority"]) for d,v in zip(opts,actual)])
    q=dict(pair=[0,1],axis=axis,field=first["field"],settings=first["settings"],sources=b["support"],
        alternatives=[],priority=[0,1,2,3],divergence=float(np.ptp(c["delta"])),hypotheses=c["delta"],
        tension=1-b["probability"],duration=0,risk=0,lost=0)
    return dict(obs=c["obs"],second=c["second"],options=c["options"],question=q,scope08=record)

def settle(u,claim,change):
    m=u.world_state["synthesis08"]
    outcome=sign(change["observed"],claim["tolerance"])
    truth=int(outcome==claim["initial"])
    uid=change["source_id"]
    key=signature([claim["axis"],claim["focal"],claim["initial"]])[:14]
    bucket=m["relations"].setdefault(key,dict(axis=claim["axis"],focal=claim["focal"],initial=claim["initial"],
        cases=[],exceptions=[],moderators={}))
    bucket["cases"].append(uid)
    if not truth:bucket["exceptions"].append(uid)
    branch=bucket["moderators"].setdefault(str(claim["change"]),dict(support=[],conflict=[]))
    branch["support" if truth else "conflict"].append(uid)
    row=dict(**claim,uid=uid,control=change["contrast_with"],actual=change["observed"],observed_class=outcome,
             truth=truth,relation=key,source="two_paired_interventions")
    m["records"].append(row)
    last=dict(uid=uid,axis=row["axis"],focal=row["focal"],moderator=row["change"],relation=key,
              before=claim["observed"],after=change["observed"],p_retains=claim["probability"],
              refuted=not truth,known_exceptions=len(bucket["exceptions"]),scope="tentative",
              origin="simulator_interventions")
    m["last"]=last
    u.self_state["self_model"]["synthesis08"]=dict(last=last,
        unresolved=[k for k,v in m["relations"].items() if v["exceptions"]],limits=["resettable_world","one_context_edit"])
    return row
