"""Learner has no world handle. Indices identify instrument channels, never tasks."""
import hashlib,math,json,time
import numpy as np
from .table03 import ACTIONS
from .prospection import bank

def signature(v):
    return hashlib.sha256(json.dumps(v,sort_keys=True,allow_nan=False).encode()).hexdigest()

def features(x):
    keys=["u"]+["s"+str(i) for i in range(x.shape[1]-1)]
    cols=list(x.T)
    for i in range(1,x.shape[1]):
        for j in range(1,i):
            cols.append(x[:,i]-x[:,j])
            keys.append("s%d-s%d"%(i-1,j-1))
    return np.array(cols).T,keys

def grow(x,y,keys,ids,depth,minimum):
    avg=float(y.mean())
    out=dict(n=len(y),mean=avg,var=float(y.var()),witness=[ids[int(np.argmin(abs(y-avg)))]] if len(y) else [])
    if depth<=0 or out["var"]<1e-10 or len(y)<minimum*2:return out
    # Search data-dependent cuts, caching no true environment parameters.
    order=np.argsort(x,axis=0,kind="stable")
    v=np.take_along_axis(x,order,0)
    centered=(y-avg)[order].cumsum(0)[:-1]
    n=np.arange(1,len(y))[:,None]
    valid=(v[:-1]<v[1:])&(n>=minimum)&(len(y)-n>=minimum)
    gain=np.where(valid,centered**2*len(y)/(n*(len(y)-n)),0)
    i,j=np.unravel_index(gain.argmax(),gain.shape)
    if gain[i,j]<=1e-10:return out
    limit=float((v[i,j]+v[i+1,j])/2)
    keep=x[:,j]<=limit
    out.update(col=int(j),term=keys[j],cut=limit,explained=float(gain[i,j]),
               left=grow(x[keep],y[keep],keys,ids[keep],depth-1,minimum),
               right=grow(x[~keep],y[~keep],keys,ids[~keep],depth-1,minimum))
    return out

def concept(axis,path):
    return "r"+signature([axis,path])[:12]

def traverse(t,x,axis,depth=8):
    path=[]
    while "col" in t and len(path)<depth:
        left=bool(x[t["col"]]<=t["cut"])
        path.append([t["term"],"<=" if left else ">",t["cut"]])
        t=t["left" if left else "right"]
    return dict(id=concept(axis,path),axis=axis,path=path,mean=t["mean"],n=t["n"],variance=t["var"],examples=t["witness"])

def fit(rows):
    if not rows:return None
    raw=np.array([[r["u"]]+r["obs"] for r in rows])
    y=np.array([r["y"] for r in rows])
    ids=np.array([r["uid"] for r in rows])
    x,keys=features(raw)
    model={}
    for name,xx,kk,depth in [("full",x,keys,4),("context",x[:,1:],keys[1:],3),("motor",x[:,:1],keys[:1],2)]:
        model[name]=[grow(xx,z,kk,ids,depth,max(2,int(len(z)**.5/2))) for z in y.T]
    model.update(n=len(rows),scales=np.maximum(.02,y.std(0)).tolist())
    return model

def example(m):
    candidates=[]
    def visit(axis,node,path,ancestor):
        if "col" not in node:
            if len(path)>=2:
                candidates.append(dict(id=concept(axis,path),axis=axis,path=path,n=node["n"],mean=node["mean"],
                    examples=node["witness"],rank=node["n"]*(node["mean"]-ancestor)**2))
            return
        for op,side in [("<=","left"),(">","right")]:
            child=node[side]
            visit(axis,child,path+[[node["term"],op,node["cut"]]],ancestor if path else child["mean"])
    for i,t in enumerate(m["full"]):visit(i,t,[],None)
    return max(candidates,key=lambda c:c["rank"]) if candidates else None

def forecast(model,obs,actions,base):
    x,_=features(np.array([[a]+obs for a in actions]))
    options=[]
    for j,a in enumerate(actions):
        if model:
            leaves=[traverse(t,x[j],i) for i,t in enumerate(model["full"])]
            mean=[l["mean"] for l in leaves]
            shallow=[traverse(t,x[j],i,1)["mean"] for i,t in enumerate(model["full"])]
            context=[traverse(t,x[j,1:],i)["mean"] for i,t in enumerate(model["context"])]
            motor=[traverse(t,x[j,:1],i)["mean"] for i,t in enumerate(model["motor"])]
        else:
            leaves=[]
            mean=shallow=context=motor=base[j]
        options.append(dict(u=a,full=mean,shallow=shallow,context=context,motor=motor,leaves=leaves,base=base[j]))
    return options

def motor_space(rows):
    anchors=sorted(set([0.]+list(ACTIONS)))
    # Bisect least-sampled motor intervals. No actuator-to-emotion mapping.
    counts=[sum(a<=r["u"]<=b for r in rows) for a,b in zip(anchors,anchors[1:])]
    gaps=sorted(range(len(counts)),key=lambda i:(counts[i],anchors[i]-anchors[i+1]))
    return anchors+[(anchors[i]+anchors[i+1])/2 for i in gaps[:2]]

def choose(options,rows,model,mood,needs,core,shallow=False,language=None):
    f=np.array([p["shallow" if shallow else "full"] for p in options])
    motor=np.array([p["motor"] for p in options])
    ctx=np.array([p["context"] for p in options])
    scale=np.array(model["scales"]) if model else np.ones(f.shape[1])
    # Retrieve by internal affinity. Residual and uncertainty create pressure on competing questions.
    def similarity(r):
        return 1/(1+sum((v-r["mood"][k])**2 for k,v in mood.items())+
                 sum((v-w)**2 for v,w in zip(core,r["core"])))
    weights=[similarity(r) for r in rows]
    gaps=np.ones(f.shape[1])
    if rows:
        gaps=np.average([np.abs(r["error"]) for r in rows],0,weights=weights)/scale
    recalled=sorted(range(len(rows)),key=lambda i:-weights[i])[:6]
    questions=[]
    for j,o in enumerate(options):
        related=[i for i,r in enumerate(rows) if r["u"]==o["u"]]
        w=[weights[i] for i in related]
        costs={key:float(np.average([rows[i][key] for i in related],weights=w)) if w else None
               for key in ("wall","cpu","lost","risk")}
        o["cost"]=dict(**costs,social=None,observations=len(related))
        for k in range(j):
            delta=np.stack([f[j]-f[k],motor[j]-motor[k],ctx[j]-ctx[k]])
            conflict=np.ptp(delta,axis=0)/scale
            novel=1/math.sqrt(1+len(related))+1/math.sqrt(1+options[k]["cost"]["observations"])
            tension=conflict*(1+gaps)+novel*(1+gaps)
            if language and not shallow:
                for leaf in o["leaves"]:
                    if leaf["id"] in language:tension[leaf["axis"]]*=1+1/(1+leaf["n"])
            axis=int(tension.argmax())
            questions.append(dict(pair=[k,j],axis=axis,divergence=float(conflict[axis]),
                hypotheses=delta[:,axis].tolist(),tension=float(tension[axis]),novel=novel,
                risk=max(costs["risk"] or 0,options[k]["cost"]["risk"] or 0),
                lost=max(costs["lost"] or 0,options[k]["cost"]["lost"] or 0),
                duration=sum(v["cost"]["wall"] or 0 for v in (options[k],o))))
    axes=[needs["epistemic"],needs["resource"],needs["coherence"]*(1+mood.get("risk_sensitivity",0)),needs["goal"]]
    priority=sorted(range(4),key=lambda i:-axes[i])
    def key(q):
        v=[-q["tension"],q["duration"],q["risk"],q["lost"]]
        return tuple(v[i] for i in priority)
    questions.sort(key=key)
    q=questions[0]
    return dict(**q,priority=priority,unresolved=gaps.tolist(),recall=[rows[i]["uid"] for i in recalled],
                alternatives=questions[1:])

def plan(u,obs,mem,model,rows):
    from .practice03 import predict,channels
    legacy=u.world_state["practice03"]["rows"]
    visible=dict(zip(["x","peer","r","width","opening","depth","shape","screen","velocity"],obs))
    mood=u.affect_state.to_dict()
    core=bank(u).get("core",[])
    needs=u.need_state.deficits()
    actions=motor_space(rows)
    w=channels(legacy)
    base=[predict(legacy,visible,a,mood,w)["y"]+[0.]*3 for a in actions]
    choices=forecast(model,obs,actions,base)
    def alt(affect,deep):
        return choose([dict(p) for p in choices],rows,model,affect,needs,core,deep,mem["language"])
    flat=alt(mood,True)
    neutral=alt({},False)
    q=choose(choices,rows,model,mood,needs,core,False,mem["language"])
    flat.pop("alternatives")
    neutral.pop("alternatives")
    return dict(obs=obs,options=choices,question=q,flat=flat,neutral=neutral,mood=mood,needs=needs,
                core=core,model_size=len(rows),source="subject_inferred")

def design_pair(proposal,limits,mem,model,rows,experience):
    # Search for a one-coordinate intervention in the current empirical response surface.
    x=proposal["obs"]
    original=proposal["options"]
    actions=[o["u"] for o in original]
    candidates=[]
    for i,op in enumerate(original):
        for j in range(i):
            candidates.append((-1,original[j],op,x))
    for field,(lo,hi) in limits.items():
        samples=[r["obs"][field] for r in rows]
        for v in sorted(set(float(np.clip(t,lo,hi)) for t in np.quantile(samples,[.05,.95]))):
            if abs(v-x[field])<1e-8:continue
            z=x.copy()
            z[field]=v
            # A counterfactual is built from editable sensor coordinates, never by running the apparatus.
            comparisons=forecast(model,z,actions,[o["base"] for o in original])
            for a,b in zip(original,comparisons):
                b["cost"]=a["cost"]
                b.pop("base")
                candidates.append((field,a,b,z))
    # Do not treat sub-resolution timing variation as a reliable preference.
    clocks=np.array([r["wall"] for r in rows])
    resolution=max(float(np.std(clocks)),1e-6)
    q0=proposal["question"]
    scale=np.array(model["scales"])
    support={}
    for r in experience:
        support.setdefault((r["field"],r["question"]),[]).append(r)
    def select(key,question,affect):
        hypotheses=[]
        gaps=np.array(question["unresolved"])
        for n,(field,a,b,z) in enumerate(candidates):
            delta=np.array([np.subtract(b[k],a[k]) for k in [key,"motor","context"]])
            diff=np.ptp(delta,axis=0)/scale
            counts=np.array([len(support.get((field,i),[])) for i in range(len(scale))])
            novel=1/np.sqrt(1+counts)
            tension=diff*novel*(1+gaps)
            # Only an actual teaching turn can add a linguistic retrieval cue.
            if mem["language"]:
                from .ground03 import lexical_attention
                focus=lexical_attention(mem,b["leaves"],z,b["u"])
                for k in focus:tension[k]*=1+1/(1+b["leaves"][k]["n"])
            axis=int(tension.argmax())
            refs=support.get((field,axis),[])
            old=[r["source_id"] for r in refs]
            costs=[v["cost"] for v in (a,b)]
            duration=sum(c["wall"] or 0 for c in costs)
            risk=max(c["risk"] or 0 for c in costs)
            lost=max(c["lost"] or 0 for c in costs)
            duration_bound=math.floor(duration/(2*resolution))
            hypotheses.append(dict(n=n,axis=axis,field=field,divergence=float(diff[axis]),tension=float(tension[axis]),
              hypotheses=delta[:,axis].tolist(),duration=duration_bound,seconds=duration,risk=risk,lost=lost,
              priority=question["priority"],sources=old,expected_control=a["u"],expected_probe=b["u"],
              settings=[a["u"],b["u"]] if field<0 else [x[field],z[field]]))
        def sortkey(h):
            v=[-h["tension"],h["duration"],h["risk"],h["lost"]]
            return tuple(v[i] for i in h["priority"])
        hypotheses.sort(key=sortkey)
        return hypotheses
    chosen=select("full",q0,True)
    flat=select("shallow",proposal["flat"],True)[0]
    neutral=select("full",proposal["neutral"],False)[0]
    opts=[]
    for q in chosen[:8]:
        field,a,b,z=candidates[q["n"]]
        q["pair"]=[len(opts),len(opts)+1]
        opts.extend([a,b])
    top=chosen[0]
    return dict(proposal,options=opts,question=dict(**top,alternatives=chosen[1:8],recall=q0["recall"],
         unresolved=q0["unresolved"]),flat=flat,neutral=neutral,second=candidates[top["n"]][3],
         resolution=resolution,available=len(chosen),limits=limits)

