"""Bounded hypotheses, evidence provenance, prospective refutation and method comparison."""
import numpy as np
from .discovery06 import public,ensemble,train,QUERIES,ACTIONS
from .revision06 import Transfer
from .inquiry05 import record

def induce(mem):
    rows=mem["transfer"]
    loss=np.array([np.subtract(r["original"],r["truth"])**2 for r in rows])
    axis=2+int(loss[:,2:].mean(0).argmax())
    rules=[]
    for i in range(2,5):
        v=np.array([r["truth"] for r in mem["receipts"]])[:,:,i]
        rising=int((np.diff(v,axis=1)>0).any(1).sum())
        falling=int((np.diff(v,axis=1)<0).any(1).sum())
        rules.append(dict(axis=i,rising=rising,falling=falling,direction=(1 if rising>falling else -1) if min(rising,falling)==0 and rising!=falling else 0))
    return dict(axis=axis,loss=loss.mean(0).tolist(),rules=rules,direction=rules[axis-2]["direction"],
        sources=[r["uid"] for r in mem["receipts"]],audit=[r["uid"] for r in rows])

def implication(direction,z,f,q):
    if not direction or q==f:return None
    if (q-f)*direction>0 and z==1:return 1
    if (q-f)*direction<0 and z==0:return 0
    return None

def geometry(o,mask):
    return [v for i,v in enumerate(public(o)) if i not in mask]

def resolve(m,j,y,q,soft,history):
    axis=m["axis"]
    bit=implication(m["direction"],y[axis],ACTIONS[j],QUERIES[q])
    if bit is None:return soft,None,[]
    evidence=[v for v in history if v["implied"]==bit]
    recent=evidence[-24:]
    failures=[v["uid"] for v in recent if v["truth"]!=bit]
    # Only observations carrying the same directional implication are exchangeable here.
    exception=(.5+len(failures))/(2+min(64,len(m["sources"]))+len(recent))
    if failures:exception=(.5+len(failures))/(2+len(recent))
    return float(abs(bit-exception)),bit,failures

def learn(m,designs,trainset,cal):
    mask=[]
    excluded=set()
    for field,index in [("screen",5),("width",7),("aperture",2)]:
        count=np.array([v[field] for v in designs]).sum(0)
        if count[m["axis"]]==0:
            mask.append(index)
            excluded.update(np.flatnonzero(count).tolist())
    m.update(mask=mask,keep=[i for i in range(5) if i not in excluded])
    def tensors(rows):
        x=np.array([geometry(v["obs"],mask) for v in rows])
        p=np.array([v["probes"] for v in rows])
        target=np.array([v["answers"] for v in rows])[:,:,m["axis"]]
        return x,p,target
    x,p,y=tensors(trainset)
    a,b,c=tensors(cal)
    m["prior"]=train(x,y,1707,24)
    m["conditional"]=[]
    risk=[]
    for j in range(4):
        f=train(np.c_[x,p[:,j,m["keep"]]],y,1710+j,32)
        m["conditional"].append(f)
        soft=ensemble(f,np.c_[a,b[:,j,m["keep"]]]).mean(1)
        forecasts=np.array([[resolve(m,j,z[j],q,soft[i,q],[])[0] for q in range(len(QUERIES))] for i,z in enumerate(b)])
        risk.append((forecasts-c)**2)
    losses=np.stack(risk,axis=1).reshape(len(a),-1)
    m["risk"]=train(a[::2],(losses[::2]+losses[1::2])/2,1720,32)
    m["global"]=losses.mean(0).reshape(4,-1).tolist()
    return m

def reliability(history, keys=None, prior_weights=None):
    # Compare only out-of-sample commitments from this subject, before the current outcome.
    recent=history[-32:]
    keys=keys or ["ordered","conditional","prior","inherited"]
    scores=np.array([sum((r["methods"][key]-r["truth"])**2 for r in recent) for key in keys])
    weights=np.exp(-2*(scores-scores.min()))*np.array(prior_weights if prior_weights is not None else [4.,2.,1.,1.])
    return dict(zip(keys,(weights/weights.sum()).tolist())),dict(zip(keys,scores.tolist()))

class Monitor(Transfer):
    def __init__(self,old,oldmem,m,obs,root,history,mood):
        super().__init__(old,oldmem["bank"],obs,root,oldmem["receipts"]+oldmem["live_feedback"],mood)
        self.legacy=self.d
        self.design=oldmem["repair"]
        self.meta=m
        self.past=history
        self.weights,self.scores=reliability(history)
        self.geo=np.array([geometry(obs,m["mask"])])
        self.belief=ensemble(m["prior"],self.geo).mean(1)[0]
        self.q=max([i for i,v in enumerate(QUERIES) if v>0],key=lambda i:self.belief[i]*(1-self.belief[i]))
        self.force=QUERIES[self.q]
        losses=ensemble(m["risk"],self.geo).mean(1).reshape(4,-1)[:,self.q]
        pooled=np.array(m["global"])[:,self.q]
        expected=(losses+pooled)/2
        for j in range(4):
            seen=[v for v in history if v["j"]==j and v["q"]==self.q][-16:]
            expected[j]=(expected[j]*12+sum((v["probability"]-v["truth"])**2 for v in seen))/(12+len(seen))
        order=np.argsort(expected,kind="stable").tolist()
        self.j=order[0]
        self.d=dict(axis=m["axis"],q=self.q,order=order,prior=self.belief.tolist(),expected_brier=expected.tolist(),
                    weights=self.weights,scores=self.scores,history=[r["uid"] for r in history[-32:]])
    def select(self,obs):
        return dict(super().select(obs),priority=["estimated_brier"])
    def forecast(self,j,y):
        m=self.meta
        i=m["axis"]
        raw=self.revision(j,y)
        point=raw["revised"][i]
        original=raw["original"][i]
        inherited=(1-m["mix"])*original+m["mix"]*point
        z=np.array(y)[m["keep"]]
        soft=float(ensemble(m["conditional"][j],np.c_[self.geo,z[None,:]]).mean(1)[0,self.q])
        ordered,bit,failures=resolve(m,j,y,self.q,soft,self.past)
        methods=dict(ordered=ordered,conditional=soft,prior=float(self.belief[self.q]),inherited=inherited,
                     raw=original,hard=point)
        probability=sum(methods[k]*w for k,w in self.weights.items())
        claim=int(probability>=.5)
        return dict(methods=methods,probability=probability,claim=claim,confidence=max(probability,1-probability),
            implied=bit,refutes_claim=1-claim,refutes_order=None if bit is None else 1-bit,
            exceptions=failures,reason="directional_constraint" if bit is not None else "measured_conditional",
            probe_force=ACTIONS[j],query_force=self.force,axis=i,j=j,q=self.q)
    def revise(self,uid,obs,a,y):
        assert self.obs==obs and a==ACTIONS[self.j]
        self.packet=dict(uid=uid,observation=obs,probe=y,**self.forecast(self.j,y))
        record(self.root,"events",phase="belief",**self.packet)
        return self.packet
    def close(self,u,y):
        p=self.packet
        truth=y[p["axis"]]
        errors={k:(v-truth)**2 for k,v in p["methods"].items()}
        receipt=dict(**p,truth=truth,actual=y,loss=(truth-p["probability"])**2,losses=errors,
                     refuted=truth==p["refutes_claim"],counterexample=truth==p["refutes_order"],
                     method_context=self.d)
        mem=u.world_state["meta07"]
        mem["evidence"].append(receipt)
        weights,scores=reliability(mem["evidence"])
        if receipt["counterexample"]:mem["exceptions"].append(p["uid"])
        u.self_state["self_model"]["meta07"]=dict(last=p["uid"],scores=scores,next_weights=weights,
            unresolved=max(scores,key=scores.get),exceptions=len(mem["exceptions"]),last_miss=truth-p["probability"])
        return receipt
