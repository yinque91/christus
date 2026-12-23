"""Bounded autonomous actuator mode. One subject, one decision, one committed outcome."""
from pathlib import Path
import time,json,math,statistics,copy,hashlib
import numpy as np
from .table03 import ACTIONS,cues
from .prospection import imagine,finish,log
from .proposal import ActionArbitrator
from .appraisal import appraise,Expectation,Outcome

def write(root,data):
    with (root/"practice03.jsonl").open("a",encoding="utf8") as f:
        print(json.dumps(data,ensure_ascii=False,allow_nan=False),file=f,flush=True)

def channels(rows,affect=True,terms=None,motifs=None):
    if not rows:return np.ones(9)
    x=np.array([r["cue"] for r in rows])
    y=np.array([r["out"] for r in rows])
    if motifs:
        for k,ids in motifs.items():
            if "&" in k:
                y=np.column_stack([y,[int(r["uid"] in ids) for r in rows]])
    if terms:
        # Lexical co-memberships are cues; words never provide numerical outcomes.
        labels=[terms.get(r['uid']) for r in rows]
        for word in sorted(set(filter(None,labels))):
            y=np.column_stack([y,[int(w==word) for w in labels]])
    w=np.array([1+r["shift"] if affect else 1 for r in rows])
    x=x-np.average(x,0,weights=w)
    y=y-np.average(y,0,weights=w)
    cross=(x*w[:,None]).T@y
    norm=np.sqrt(((x*x*w[:,None]).sum(0)[:,None])*((y*y*w[:,None]).sum(0)[None,:]))
    return 1+np.sum((cross/(norm+1e-9))**2,axis=1)

def predict(rows,obs,act,mood,weights):
    x=cues(obs,act)
    if not rows:return dict(y=[0.]*5,ids=[],distance=1.,risk=0.,lost=0.,cpu=0.,uncertainty=1.,cue=x)
    mat=np.array([r["cue"] for r in rows])
    scale=np.maximum(np.std(mat,axis=0),[.4,.1,.06,.03,.1,.04,.02,.04,.4])
    dist=np.mean(((mat-x)/scale)**2*weights,axis=1)
    if mood is not None:
        dist+=np.array([sum((v-r["mood"][k])**2 for k,v in mood.items()) for r in rows])
    ids=np.argsort(dist,kind="stable")[:5]
    near=[rows[i] for i in ids]
    w=1/(.01+dist[ids])
    if mood is not None:w*=np.array([1+r["shift"] for r in near])
    y=np.array([r["out"] for r in near])
    pred=np.average(y,axis=0,weights=w)
    var=float(np.mean(np.average((y-pred)**2,axis=0,weights=w)))
    return dict(y=pred.tolist(),ids=[r["uid"] for r in near],distance=float(dist[ids[0]]),
       risk=float(np.average([r["risk"] for r in near],weights=w)),
       lost=float(np.average([r["lost"] for r in near],weights=w)),
       cpu=float(np.average([r["cpu"] for r in near],weights=w)),
       uncertainty=float(dist[ids[0]]/(1+dist[ids[0]])+var),cue=x)

def policy(rows,obs,mood,needs,terms=None,motifs=None):
    w=channels(rows,mood is not None,terms,motifs)
    ps=[predict(rows,obs,a,mood,w) for a in ACTIONS]
    # Pareto comparisons, never a scalar reward. Estimate uncertainty, cost,
    # risk of losing sight and safe alternatives lost from observed cases.
    vectors=[(-p['uncertainty'],p['risk'],p['lost'],p['cpu']) for p in ps]
    front=[j for j,v in enumerate(vectors) if not any(all(a<=b for a,b in zip(u,v)) and u!=v for u in vectors)]
    axes=[needs['epistemic'],(mood or {}).get("risk_sensitivity",0)*needs["coherence"],
          needs["goal"],needs["resource"]]
    order=sorted(range(4),key=lambda i:-axes[i])
    ranking=sorted(range(len(ps)),key=lambda i:(i not in front,)+tuple(vectors[i][j] for j in order)+(abs(ACTIONS[i]),))
    winner=ranking[0]
    return dict(choice=winner,ranking=ranking,plans=ps,attention=np.argsort(-w).tolist(),weights=w.tolist(),front=front,priority=order)

def structure(rows):
    # Discover overlapping event motifs in observed changes, not object names.
    groups={}
    for r in rows:
        y=r["out"]
        features=[str(i)+("+" if a>0 else "-") for i,a in enumerate(y) if abs(a)>1e-7]
        for i,f in enumerate(features):
            for key in [f]+[f+"&"+b for b in features[i+1:]]:
                groups.setdefault(key,[]).append(r["uid"])
    return {k:v for k,v in groups.items() if len(v)>=2}

def open_options(obj):
    return [a for a in ACTIONS if obj.r<obj.x+a/10<1-obj.r]

def execute(loop,table,index,root,terms):
    from .autonomous import LearningGoal
    s=loop.session
    u=s.unified
    memory=u.world_state.setdefault("practice03",dict(rows=[],idle=[],motifs={},cursor=0))
    assert memory["cursor"]==index
    train=index<48 or index>=72
    rows=memory["rows"]
    t0=time.perf_counter_ns()
    c0=time.process_time_ns()
    obs=table.visible()
    mood=u.affect_state.to_dict()
    needs=u.need_state.deficits()
    uid=loop._decision_id
    arms={"A":policy(rows,obs,mood,needs),"M":policy(rows,obs,None,needs),
          "passive":policy(memory["idle"],obs,mood,needs)}
    if index>=72:
        from .ground03 import cues as taught
        labels=dict(memory.get("weak_labels",{}))
        labels.update(taught(u))
        if getattr(loop,"matched04",False):labels={}
        arms["previous"]=arms["A"]
        arms["A"]=policy(rows,obs,mood,needs,labels,memory["motifs"])
        arms["M"]=policy(rows,obs,None,needs,labels,memory["motifs"])
    inquiry=getattr(loop,'inquiry05',None)
    if inquiry is not None:arms['A']=inquiry.select(obs)
    A=arms["A"]
    j=A["choice"]
    selected=A["plans"][j]
    target=selected["ids"][0] if selected["ids"] else None
    arms["T"]=policy([r for r in rows if r["uid"]!=target],obs,mood,needs)
    if index>=72:
        reduced=[r for r in rows if r["uid"]!=target]
        arms["T"]=policy(reduced,obs,mood,needs,labels,structure(reduced))
    for key,labels in terms.items():
        if labels:arms[key]=policy(rows,obs,mood,needs,labels)
    a=ACTIONS[j]
    goals=[LearningGoal(f"rail:{index}:{i}","table_action",obs["id"],"",0,
             v["uncertainty"],v["cpu"],False,"uncertain transition",{"impulse":ACTIONS[i],"front_order":A["ranking"].index(i)})
             for i,v in enumerate(A["plans"])]
    # Delegate actuator tie-breaking to the ordinary projected-goal selector.
    # All have the same need-transition model; retain the selected Pareto policy.
    g,plan=imagine(u,goals,now=time.time())
    assert g.goal_id==goals[j].goal_id
    gate=getattr(s,"arbitrator",None) or ActionArbitrator()
    if not gate.evaluate(["table_action"],permissions={"table_action"})[0].allowed:
        raise PermissionError("local table not available")
    pre=dict(index=index,uid=uid,subject=u.subject_id,step=u.step,time=time.time(),event="internal_simulation",
             observation=obs,before=vars(table).copy(),needs=needs,mood=mood,arms=arms,target=target,
             selected=j,impulse=a,goal=g.goal_id,need_prediction=plan["selected"],train=train,
             sources=["perception_grounded","subject_inferred"])
    write(root,pre)
    log(s,"forecast",decision=uid,without_history=None,without_affect=None,**plan)
    idle=copy.deepcopy(table)
    assert vars(idle)==pre["before"]
    prior=open_options(table)
    start=time.monotonic()
    started=time.perf_counter_ns()
    trajectory,y=table.run(a)
    elapsed=time.perf_counter_ns()-started
    cpu=(time.process_time_ns()-c0)/1e9
    wall=(time.perf_counter_ns()-t0)/1e9
    idle_path,y0=idle.run(0.)
    error=[v-p for v,p in zip(y,selected["y"])]
    lost=list(set(prior)-set(open_options(table)))
    risk=float(not trajectory[-1]["visible"])
    # Passive, time-only copy; the same dt and relaxation in both conditions.
    neutral=copy.deepcopy(u.need_state)
    neutral.update(dt=0,relax=0)
    u.need_state.update(resource_cost=wall/max(1,loop.interval_s),dt=0,relax=0)
    # No reward for being in any specific world state.
    axis=int(np.argmax(np.abs(error)))
    exp=Expectation(uid,selected["y"][axis],0.,0.,0.)
    event=Outcome(uid,y[axis],False,0.,0.,0.,0.,min(1.,abs(error[axis])))
    evaluation=appraise(exp,event,u.need_state.deficits())
    evaluation.goal_congruence=evaluation.vector[2]=0.
    u.affect_state.update(evaluation,dt=0,decay=.1)
    u.self_state["practice_signal03"]={str(i):v for i,v in enumerate(error)}
    plan["practice03"]=dict(index=index,output=y,expected=selected["y"],error=error,actuator=a,domain="local_table")
    if inquiry is not None:plan['practice03']['inquiry05']=inquiry.revise(uid,obs,a,y)
    result=finish(s,plan,"local_transition",start,uid)
    after=u.affect_state.to_dict()
    shift=math.dist(list(mood.values()),[after[k] for k in mood])
    row=dict(uid=uid,cue=selected["cue"],out=y,mood=mood,shift=shift,risk=risk,lost=len(lost),cpu=cpu,
             observation=obs,source="action_grounded",action=a)
    if train:
        rows.append(row)
        memory["idle"].append(dict(row,cue=cues(obs,0),out=y0,action=0.,source="perception_grounded",
            risk=float(not idle_path[-1]["visible"]),lost=len(set(prior)-set(open_options(idle))),shift=0.,cpu=0.))
        memory["motifs"]=structure(rows)
    memory["cursor"]+=1
    if index>=72:
        memory.setdefault("object_events",{}).setdefault(obs["id"],[]).append(dict(
            uid=uid,action=a,out=y,context=obs,step=u.step,peer=obs["peer"]))
    memory["last"]=dict(row,post=table.visible(),residual=error)
    self_model=u.self_state.setdefault("self_model",{}).setdefault("practice03",dict(n=0,mae=[],choices=[]))
    self_model["n"]+=1
    self_model["mae"].append(statistics.mean(map(abs,error)))
    self_model["choices"].append(a)
    self_model.update(last=uid,priority=A["priority"],unresolved_axis=axis,
       trend=statistics.mean(self_model["mae"][-6:])-statistics.mean(self_model["mae"][:-6] or self_model["mae"]))
    write(root,dict(index=index,event="local_environment_action",time=time.time(),uid=uid,step=u.step,
        path=trajectory,after=vars(table),out=y,drift=y0,idle_path=idle_path,idle_after=vars(idle),
        net=[p-q for p,q in zip(y,y0)],wall_s=wall,cpu_s=cpu,actuator_ns=elapsed,risk=risk,
        lost=lost,options_before=prior,options_after=open_options(table),not_taken=[x for x in ACTIONS if x!=a],
        social_cost=None,uncertainty=selected["uncertainty"],needs=u.need_state.deficits(),idle_needs=neutral.deficits(),
        mood=after,shift=shift,appraisal=evaluation.to_dict(),error=error,memory_id=result["memory_id"],
        core=result["core_hash"],motifs=list(memory["motifs"]),trend=self_model["trend"],source="action_grounded"))
    return dict(status="local_transition",goal=g.to_dict(),step=u.step)



def discovery_step(loop,apparatus,root,model,rows,turn,stage,index):
    from .autonomous import LearningGoal
    from .discover_sd import plan as propose,signature,bank
    s=loop.session
    u=s.unified
    mem=u.world_state["self_discovery"]
    uid=loop._decision_id
    obs=apparatus.sense()
    start=time.monotonic()
    cpu=time.process_time()
    if turn==0:
        experiment=None if getattr(loop,"challenge08",None) is not None else propose(u,obs,mem,model,rows)
        if getattr(loop,"challenge08",None) is not None:
            experiment=loop.challenge08
        elif stage>=3:
            from .discover_sd import design_pair
            past=mem.setdefault("experiments",[])
            experiment=design_pair(experiment,apparatus.controls(),mem,model,rows,past[:32] if stage==4 else past)
        loop.current_sd=experiment
    else:experiment=loop.current_sd
    if turn and stage>=3:
        field=experiment["question"]["field"]
        if field>=0:apparatus.set_instrument(field,experiment["second"][field])
        obs=apparatus.sense()
        assert obs==experiment["second"]
    else:assert obs==experiment["obs"]
    question=experiment["question"]
    options=experiment["options"]
    proposals=[question]+question["alternatives"] if not turn else [question]
    goals=[]
    for i,h in enumerate(proposals):
        j=h["pair"][turn]
        opt=options[j]
        evidence={k:h[k] for k in ("pair","axis","tension","duration","risk","lost","hypotheses")}
        evidence["priority"]=question["priority"]
        goals.append(LearningGoal(f"study:{index}:{turn}:{i}","table_action",f"y{h['axis']}", "",
            0,h["divergence"],0,False,"discriminate empirical explanations",
            dict(impulse=opt["u"],experiment=evidence)))
    g,plan=imagine(u,goals,now=time.time())
    assert g.goal_id==goals[0].goal_id
    gate=getattr(s,"arbitrator",None) or ActionArbitrator()
    if not gate.evaluate(["table_action"],permissions={"table_action"})[0].allowed:
        raise PermissionError("local table not available")
    chosen=options[question["pair"][turn]]
    a=chosen["u"]
    record=dict(uid=uid,step=u.step,index=index,turn=turn,stage=stage,goal=g.to_dict(),action=a,
        experiment=experiment if not turn else None,expected=chosen,source="subject_inferred",
        attention=plan["attention"],retrieved=plan["recall"],time=time.time(),event="prediction",stamp=time.perf_counter_ns())
    write(root,record)
    log(s,"forecast",decision=uid,without_history=None,without_affect=None,**plan)
    before=u.affect_state.to_dict()
    old_options=open_options(apparatus)
    fired=time.perf_counter_ns()
    path,y=apparatus.operate(a)
    wall=time.monotonic()-start
    used=time.process_time()-cpu
    risk=float(not path[-1]["visible"])
    lost=len(set(old_options)-set(open_options(apparatus)))
    errors=np.subtract(y,chosen["full"])
    issue=question["axis"]
    unexpected=int(abs(errors).argmax())
    u.need_state.update(resource_cost=wall/max(1,loop.interval_s),dt=0,relax=0)
    exp=Expectation(uid,chosen["full"][unexpected],0,0,0)
    actual=Outcome(uid,y[unexpected],False,wall,0.,0.,0.,min(1.,abs(errors[unexpected])))
    evaluation=appraise(exp,actual,u.need_state.deficits())
    evaluation.goal_congruence=evaluation.vector[2]=0.
    u.affect_state.update(evaluation,dt=0,decay=.1)
    u.self_state["practice_signal03"]={str(i):float(v) for i,v in enumerate(errors)}
    ids=[v["id"] for v in chosen["leaves"]]
    row=dict(uid=uid,obs=obs,u=a,y=y,error=errors.tolist(),mood=before,core=bank(u).get("core",[]),
             cpu=used,wall=wall,risk=risk,lost=lost,social=None,invoked=ids,axis=issue,source="simulator_observation" if a==0 else "simulator_intervention")
    plan["discovery"]=dict(action=a,issue=issue,prediction=chosen["full"],observation=y,concepts=ids,
           unexpected=unexpected,source=row["source"],index=index,turn=turn)
    if "scope08" in experiment:
        plan["discovery"]["scope08"]=experiment["scope08"]
    result=finish(s,plan,"local_transition",start,uid)
    row.update(step=u.step,memory_id=result["memory_id"],after=u.affect_state.to_dict())
    mem["rows"].append(row)
    for leaf in chosen["leaves"]:
        key=leaf["id"]
        saved=mem["concepts"].setdefault(key,dict(definition=leaf,origin="subject_inferred",experiences=[]))
        saved["experiences"].append(uid)
        saved["last_error"]=float(errors[leaf["axis"]])
    change=None
    if turn:
        first=mem["rows"][-2]
        delta=y[issue]-first["y"][issue]
        change=dict(source_id=uid,contrast_with=first["uid"],question=issue,forces=[first["u"],a],
                    forecasts=question["hypotheses"],observed=delta,
                    miss=[abs(v-delta) for v in question["hypotheses"]],source="simulated_paired_intervention",
                    concepts=ids,certainty="provisional")
        if stage>=3:
            change.update(field=question["field"],settings=question["settings"],tested=question["sources"],
                          between=[first["obs"],obs],index=index)
            mem["experiments"].append(change)
        mem["latest"]=change
    u.self_state.setdefault("self_model",{})["discovery"]=dict(last=uid,unexplained=unexpected,
           prediction_error=errors.tolist(),issue=issue,change=change,limits=["partial_observation","local_simulation"])
    write(root,dict(uid=uid,step=u.step,index=index,stage=stage,turn=turn,event="outcome",time=time.time(),
        stamp=time.perf_counter_ns(),fired=fired,trajectory=path,row=row,comparison=change,
        appraisal=evaluation.to_dict(),core=result["core_hash"],need=u.need_state.deficits()))
    return dict(status="local_transition",step=u.step)

