"""Predictive contrasts. Learner has access to public features and recorded responses only."""
import numpy as np
from .inquiry05 import bounded,record,prior
from .table03 import ACTIONS
QUERIES=(-.81,-.29,.26,.53,.84,1.16)

def public(o):
    return [o["x"],o["peer"]-o["x"],o["opening"]-2*o["r"],o["r"],o["depth"],
            o["screen"]-o["x"],o["velocity"],o["width"]]

def train(x,y,seed,n=16):
    rng=np.random.default_rng(seed)
    def split(a,b,depth):
        if len(a)<10 or depth>=12:return b.mean(0).tolist()
        j=rng.integers(a.shape[1],size=32)
        z=a[:,j]
        t=z.min(0)+rng.uniform(.08,.92,len(j))*np.ptp(z,axis=0)
        l=z<t
        size=l.sum(0)
        good=(size>=3)&(size<=len(a)-3)
        if not good.any():return b.mean(0).tolist()
        s=l.T@(b-b.mean(0))
        gain=(s*s).sum(1)/np.maximum(1,size*(len(a)-size))
        k=int(np.argmax(np.where(good,gain,-1)))
        m=l[:,k]
        return dict(j=int(j[k]),t=float(t[k]),left=split(a[m],b[m],depth+1),right=split(a[~m],b[~m],depth+1))
    return [split(x,y,0) for _ in range(n)]

def ensemble(f,x):
    def leaf(t,v):
        while isinstance(t,dict):t=t["left"] if v[t["j"]]<t["t"] else t["right"]
        return t
    return np.array([[leaf(t,v) for t in f] for v in x])

def project(x):
    # Generate a dictionary of interactions without names for objects or hidden parameters.
    return np.column_stack([x]+[x[:,i]*x[:,j] for i in range(x.shape[1]) for j in range(i+1)])
def contrast(x):
    return x[::2]-x[1::2]

def discover(x,y):
    a=project(x)
    scale=a.std(0)+1e-6
    z=contrast(a/scale)
    # Fit coordinates that predict between-variant response differences across other forces.
    _,s,v=np.linalg.svd(contrast(y),full_matrices=False)
    coef=np.linalg.solve(z.T@z+3*np.eye(z.shape[1]),z.T@contrast(y)@v[:3].T)/scale[:,None]
    return dict(coef=coef.tolist(),directions=v[:3].tolist(),spectrum=s.tolist())

def encode(x,design,rank):
    if rank==0:return x
    z=project(x)@np.array(design["coef"])[:,:abs(rank)]
    return np.c_[x if rank>0 else x[:,:8],z]

def fit(data,affect):
    (x,p,y),(vx,vp,vy),(cx,cp,cy)=data
    base=train(x,y,1)
    reg=[]
    for j in range(4):
        a=np.c_[x,p[:,j]]
        d=discover(a,y)
        candidates={}
        for rank in [0,1,3,-1,-3]:
            f=train(encode(a,d,rank),y,20+j)
            pred=ensemble(f,encode(np.c_[vx,vp[:,j]],d,rank)).mean(1)
            candidates[str(rank)]=dict(mae=float(abs(pred-vy).mean()),forest=f)
        chosen=min(candidates,key=lambda k:candidates[k]["mae"])
        reg.append(dict(design=d,chosen=int(chosen),scores={k:v["mae"] for k,v in candidates.items()},
                        raw=candidates["0"]["forest"],forest=candidates[chosen]["forest"]))
    m=dict(base=base,reg=reg,affect=affect)
    e=abs(ensemble(base,cx).mean(1)-cy)
    errors=[e]
    for j in range(4):
        pred=estimate(m,cx,j,cp[:,j])
        errors.append(e-abs(pred-cy))
    # A layout contributes two hidden variants. Only public differences guide planning.
    a=np.hstack(errors)
    m["gaps"]=train(cx[::2],(a[::2]+a[1::2])/2,67,32)
    m["global"]=a.mean(0).tolist()
    return m

def estimate(m,x,j,y,raw=False):
    r=m["reg"][j]
    z=encode(np.c_[x,y],r["design"],0 if raw else r["chosen"])
    return ensemble(r["raw" if raw else "forest"],z).mean(1)

def decide(m,x,mood,receipts=(),global_only=False):
    v=ensemble(m["gaps"],x)[0].reshape(-1,5,len(QUERIES),5)
    a=v.mean(0) if not global_only else np.array(m["global"]).reshape(v.shape[1:])
    spread=v.std(0)
    # Feedback is local to the question and action; no control branches are admitted.
    for h in receipts:
        i,j=h["q"],h["j"]
        a[0,i]+=(np.abs(h["miss_before"])-a[0,i])*.12
        a[j+1,i]+=(h["gain"]-a[j+1,i])*.12
    risk=(mood or {}).get("risk_sensitivity",0)
    need=a[0].mean(1)
    q=int(need.argmax())
    issue=int(a[0,q].argmax())
    benefit=(a[1:,q]-risk*spread[1:,q]/np.sqrt(len(v))).mean(1)
    order=np.argsort(-benefit,kind="stable").tolist()
    return dict(q=q,axis=issue,order=order,expected=benefit.tolist(),gap=a[0].tolist(),gain=a[1:,q].tolist())

class Research:
    def __init__(self,m,bank,obs,root,history=(),mood=None):
        self.m,self.obs,self.root=m,obs,root
        self.x=np.array([public(obs)])
        self.d=decide(m,self.x,mood or m["affect"],history)
        self.q=self.d["q"]
        self.j=self.d["order"][0]
        self.old,_=prior(bank,obs,QUERIES[self.q])
        self.before=ensemble(m["base"],self.x).mean(1).reshape(-1,5)
        self.history=history
    def select(self,obs):
        assert obs==self.obs
        return dict(self.old,choice=self.j,ranking=self.d["order"],front=[self.j],
                    priority=["measured_error_reduction"],question=self.d)
    def infer(self,j,y,raw=False):
        return estimate(self.m,self.x,j,np.array([y]),raw).reshape(-1,5)
    def revise(self,uid,obs,a,y):
        assert obs==self.obs and a==ACTIONS[self.j]
        result=self.infer(self.j,y)
        self.packet=dict(uid=uid,j=self.j,q=self.q,axis=self.d["axis"],probe=y,posterior=result.tolist())
        record(self.root,"events",phase="update",**self.packet)
        return self.packet
    def settle(self,u,truth):
        pred=np.array(self.packet["posterior"])
        before=truth-self.before
        miss=truth-pred
        receipt=dict(**self.packet,truth=truth.tolist(),miss_before=before[self.q].tolist(),
                     gain=(abs(before[self.q])-abs(miss[self.q])).tolist())
        u.world_state["discovery06"]["receipts"].append(receipt)
        u.self_state["self_model"]["discovery06"]=dict(last=receipt["uid"],issue=self.d["axis"],
             q=QUERIES[self.q],unresolved=int(abs(miss[self.q]).argmax()),miss=miss[self.q].tolist())
        return receipt
