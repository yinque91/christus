"""Select measurements for predicted error reduction on a different transition."""
import json,time,copy
import numpy as np
from .practice03 import predict,policy,structure
from .table03 import ACTIONS,cues

def record(root,file,**data):
    with (root/(file+".jsonl")).open("a",encoding="utf8") as f:
        print(json.dumps(dict(ns=time.perf_counter_ns(),**data),allow_nan=False),file=f)

def bounded(y):
    return np.clip(y,[-1,-1,0,0,0],1)

def fit(x,y):
    return np.linalg.solve(x.T@x+np.diag([.015]*5+[1e-8]),x.T@y)

def calibrate(samples):
    base=np.array([v["prior"] for v in samples])
    target=np.array([v["truth"] for v in samples])
    residual=target-base
    model=[]
    for j in range(len(ACTIONS)):
        x=np.array([v["errors"][j]+[1.] for v in samples])
        cv=[]
        for i in range(len(samples)):
            use=np.arange(len(samples))!=i
            cv.append(bounded(base[i]+x[i]@fit(x[use],residual[use])))
        gains=np.abs(residual)-np.abs(target-cv)
        model.append(dict(matrix=fit(x,residual).tolist(),cv=gains.tolist()))
    return dict(models=model,features=[v["features"] for v in samples],ids=[v["id"] for v in samples],
                gaps=np.abs(residual).tolist())

def prior(bank,obs,q):
    old=policy(bank["rows"],obs,bank["mood"],bank["needs"],motifs=bank["motifs"])
    return old,predict(bank["rows"],obs,q,bank["mood"],np.array(old["weights"]))

def snapshot(u):
    rows=copy.deepcopy(u.world_state["practice03"]["rows"])
    return dict(rows=rows,motifs=structure(rows),mood=u.affect_state.to_dict(),needs=u.need_state.deficits())

def features(obs,q):
    return cues(obs,q)[:-1]

def diagnose(model,obs,q,history):
    x=np.array(model["features"])
    d=((x-features(obs,q))/np.maximum(x.std(0),.001))**2
    w=np.exp(-d.mean(1))
    w=w/w.sum()
    gap=w@model["gaps"]
    estimates=[]
    for j,m in enumerate(model["models"]):
        g=np.array(m["cv"])
        mean=w@g
        se=np.sqrt((w**2)@((g-mean)**2))
        past=[v for v in history if v["j"]==j]
        # A shrinking reliability estimate based only on our executed trials.
        value=(mean-se)*12
        for v in past:value+=v["gain"]
        value/=12+len(past)
        estimates.append(dict(mean=mean.tolist(),se=se.tolist(),value=value.tolist(),feedback=len(past)))
    return dict(q=q,gap=gap.tolist(),estimates=estimates,
        neighbors=[model["ids"][i] for i in np.argsort(-w)[:5]])

def correct(model,diagnosis,j,expected,observed,base):
    delta=np.r_[np.subtract(observed,expected),1.]@model["models"][j]["matrix"]
    mask=np.array(diagnosis["estimates"][j]["value"])>0
    return bounded(base+delta*mask).tolist()

class Inquiry:
    def __init__(self,bank,model,root,obs,questions,history):
        self.root,self.obs,self.model=root,obs,model
        self.options=[diagnose(model,obs,q,history) for q in questions]
        self.info=max(self.options,key=lambda d:max(max(e["value"]) for e in d["estimates"]))
        self.q=self.info["q"]
        self.old,self.base=prior(bank,obs,self.q)
        self.active=copy.deepcopy(self.old)
        values=np.array([e["value"] for e in self.info["estimates"]])
        self.axis=int(values.max(0).argmax())
        if values.max()>0:
            order=sorted(self.old["ranking"],key=lambda j:(-values[j,self.axis],-values[j].clip(0).sum()))
            self.active.update(choice=order[0],ranking=order,front=[j for j in order if values[j,self.axis]>0],
                               priority=["reducible_error","total_positive","inherited_tie"])
        else:
            self.axis=int(np.argmax(self.info["gap"]))
        self.active.update(issue=self.axis,expected_changes=values.tolist())
    def select(self,obs):
        assert obs==self.obs
        return self.active
    def infer(self,j,y):
        return correct(self.model,self.info,j,self.old["plans"][j]["y"],y,self.base["y"])
    def revise(self,uid,obs,a,y):
        j=ACTIONS.index(a)
        assert obs==self.obs and self.active["choice"]==j
        self.packet=dict(uid=uid,j=j,y=y,q=self.q,axis=self.axis,prior=self.base["y"],posterior=self.infer(j,y))
        record(self.root,"events",phase="revision",**self.packet)
        return self.packet
    def settle(self,u,truth):
        p=self.packet
        gain=np.abs(np.subtract(truth,p["prior"]))-np.abs(np.subtract(truth,p["posterior"]))
        receipt=dict(**p,gain=gain.tolist(),evaluator=truth,source="reset_query_after_commit")
        u.world_state["inquiry05"]["feedback"].append(receipt)
        u.self_state["self_model"]["inquiry05"]=dict(last=p["uid"],miss=np.subtract(truth,p["posterior"]).tolist(),
            unresolved=int(np.argmax(abs(np.subtract(truth,p["posterior"])))),gain=float(gain.mean()))
        return receipt
