"""Single-step observed-coordinate forecasts. Never interpolate across missing IDs."""
import math
import numpy as np
from .forecast01 import spatial

def step(world,t,tracks):
    old=world.setdefault("v1",{})
    bank=world.setdefault("motion",{})
    issued=[]
    settled=[]
    spatial(old,t,tracks)
    for key in list(bank):
        if key not in tracks or tracks[key]["visibility"]!="visible" or not 0<t-bank[key]["time"]<=2:
            del bank[key]
    for key,obj in tracks.items():
        if obj["visibility"]!="visible":continue
        point=np.asarray(obj["center"],float)
        m=bank.setdefault(key,{})
        velocity=np.zeros(2)
        new=point
        if m:
            last=np.array(m["point"])
            dt=t-m["time"]
            move=point-last
            error={}
            angle={}
            for name,y in m["next"].items():
                offset=np.array(y)-last
                denom=np.linalg.norm(offset)*np.linalg.norm(move)
                error[name]=float(np.linalg.norm(point-y))
                angle[name]=math.degrees(math.acos(float(np.clip(move@offset/denom,-1,1)))) if denom>1e-10 else None
            settled.append(dict(id=key,issued=m["time"],observed=t,actual=point.tolist(),error=error,angle=angle,dt=dt))
            v=move/dt
            intervals=m["intervals"]=(m.get("intervals",[])+[dt])[-8:]
            horizon=float(np.median(intervals))
            velocity=v*horizon
            prev=np.array(m.get("v",[0.,0.]))
            # Stationary prior. Estimate signed lag-one correlation, limiting
            # extrapolation to the smaller of consecutive observed speeds.
            vv=float(prev@prev+v@v)
            rho=2*float(prev@v)/(vv+1e-12)
            gains=m["gains"]=(m.get("gains",[])+[rho])[-6:]
            speed=min(1.,float(np.linalg.norm(prev)/(np.linalg.norm(v)+1e-12)))
            # Out-of-sample guard against tracker jumps. Extrapolate only
            # after two aligned observations. Stop promptly on reversals.
            if rho<=0 or len(gains)<2:
                new=point
            else:
                prior=m.get("orientation",[])
                projection=min(rho, max(0.,sum(prior)/(1+len(prior))))
                if len(gains)>=3 and min(gains[-3:])>.8:projection=rho
                new=np.clip(point+projection*velocity*speed,0,1)
            m["orientation"]=(m.get("orientation",[])+[rho])[-4:]
            m["v"]=v.tolist()
        pred=dict(hold=point.tolist(),cv=np.clip(point+velocity,0,1).tolist(),original=old[key]["expected"],adaptive=new.tolist())
        m.update(time=t,point=point.tolist(),next=pred)
        issued.append(dict(id=key,time=t,point=point.tolist(),predictions=pred))
    return issued,settled
