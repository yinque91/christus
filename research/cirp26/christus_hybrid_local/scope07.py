"""Sequential comparison of context partitions; no environment label, position or shadow outcome."""
import math
from .meta07 import Monitor
from .inquiry05 import record

def fields(r):
    p=r["methods"]["conditional"]
    return dict(action=r["j"],question=r["q"],measurement=int(r["probe"][r["axis"]]),
                direction=int(r["probe_force"]<r["query_force"]),claim=int(p>=.5),
                confidence=int(abs(p-.5)*5))

# Use a common vocabulary, enumerate conjunctions, give complex hypotheses a shorter prior mass.
def vocabulary():
    from itertools import combinations
    keys=["action","question","measurement","direction","claim","confidence"]
    return [c for n in (0,1,2) for c in combinations(keys,n)]+[("action","question","measurement")]

class Scope:
    def __init__(self,history):
        self.groups=vocabulary()
        self.data=[]
        self.losses=[]
        for v in history:self.observe(v)
    def candidates(self,r):
        f=fields(r)
        p=r["methods"]["conditional"]
        # Each branch estimates the residual risk of the side currently favoured.
        vals={"measurement":p}
        selected={}
        for window in (32,128):
            recent=self.data[-window:]
            for group in self.groups:
                key=str(window)+"/"+",".join(group)
                match=[h for h in recent if all(h[0][k]==f[k] for k in group)]
                # Beta shrinkage toward the current probability of being mistaken.
                risk=(3*min(p,1-p)+sum(h[1] for h in match))/(3+len(match))
                vals[key]=1-risk if f["claim"] else risk
                selected[key]=match
        return vals,selected
    def observe(self,r):
        vals,_=self.candidates(r)
        self.losses.append({k:(v-r["truth"])**2 for k,v in vals.items()})
        self.data.append((fields(r),int(fields(r)["claim"]!=r["truth"]),r["uid"]))
    def infer(self,r):
        vals,match=self.candidates(r)
        logw={}
        for k in vals:
            score=sum(h[k] for h in self.losses[-48:])
            penalty=0 if k=="measurement" else math.log(len(vals)-1)
            logw[k]=-3*score-penalty
        hi=max(logw.values())
        w={k:math.exp(v-hi) for k,v in logw.items()}
        total=sum(w.values())
        order=sorted(w,key=w.get,reverse=True)
        estimate=sum(w[k]*vals[k] for k in w)/total
        key=next(k for k in order if k!="measurement")
        return dict(probability=estimate,features=fields(r),context=key,context_weight=w[key]/total,
            context_forecast=vals[key],raw_weight=w["measurement"]/total,
            support=[h[2] for h in match[key]],errors=[h[2] for h in match[key] if h[1]],
            weights={k:w[k]/total for k in order},forecasts=vals)

class Scoped(Monitor):
    def revise(self,uid,obs,a,y):
        from .table03 import ACTIONS
        assert obs==self.obs and a==ACTIONS[self.j]
        old=self.forecast(self.j,y)
        self.packet=dict(uid=uid,observation=obs,probe=y,**old)
        proposal=self.scope.infer(self.packet)
        p=proposal["probability"] if self.use else old["methods"]["conditional"]
        self.current=dict(uid=uid,proposal=proposal,probability=p,confidence=max(p,1-p),
                          claim=int(p>=.5),refuted_by=int(p<.5),predecessor=old["probability"],
                          query=self.force,probe=y,prior=old["methods"]["prior"],axis=old["axis"])
        record(self.root,"events",phase="scope",before=self.packet,current=self.current)
        return self.current
