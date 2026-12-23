"""Online numeric hypotheses. Discover lagged predictors from errors; reversible selection."""
import numpy as np
def update(model,ts,x,baseline=None):
    if ts-model.get("t",ts)>2:model.clear()
    model["t"]=ts
    history=model.setdefault("history",[])
    proposals=model.setdefault("proposals",{})
    report=[]
    use={}
    history.append(x)
    history[:]=history[-40:]
    if len(history)<14:return report,use
    keys=sorted(x)
    data=np.array([[r[k] for k in keys] for r in history])
    for i,k in enumerate(keys):
        p=proposals.get(k)
        if p:
            e=abs(x[k]-p["forecast"])
            b=min(abs(x[k]-history[-2][k]),abs(x[k]-p.get("base",history[-2][k])))
            p["gains"].append(b-e)
            p["gains"]=p["gains"][-12:]
            g=np.array(p["gains"])
            if len(g)>=8:
                if g.mean()<=0:
                    report.append(dict(event="retire",reason="no out-of-sample gain",design=p))
                    del proposals[k]
                    p=None
                elif not p["active"] and g.mean()>g.std()/np.sqrt(len(g)):
                    p["active"]=True
                    report.append(dict(event="adopt",design=p))
        if p is None:
            # Search a small compositional family on previous differences.
            # Output = current channel plus slope * lagged difference of another.
            trials=[]
            for lag in (1,2,3):
                y=np.diff(data[:,i])[lag:]
                if not np.any(y):continue
                for j,name in enumerate(keys):
                    dx=np.diff(data[:,j])[:-lag]
                    if dx@dx<1e-12:continue
                    slope=float(dx@y/(dx@dx+1e-9))
                    trials.append((float(np.abs(y-dx*slope).mean()),name,lag,slope))
            if not trials:continue
            loss,name,lag,slope=min(trials)
            p=proposals[k]=dict(created=ts,input=name,lag=lag,slope=slope,target=k,fit=loss,gains=[],active=False)
            report.append(dict(event="propose",design=p))
        j=p["input"]
        lag=p["lag"]
        p["forecast"]=float(np.clip(x[k]+p["slope"]*(history[-lag][j]-history[-lag-1][j]),0,1))
        p["base"]=(baseline or x)[k]
        if p["active"]:use[k]=p["forecast"]
    return report,use
