"""Camera-only evidence. A track is a point, never a verified object identity."""
from pathlib import Path
import hashlib,math,time,json
import cv2
import numpy as np

def regions(image):
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    p=cv2.goodFeaturesToTrack(gray,120,.02,14,blockSize=7)
    return gray,([] if p is None else p[:,0,:].tolist())

def measure(frames,out):
    prior=None
    tracks={}
    serial=0
    events=[]
    with out.open('x',encoding='utf8') as f:
        for row in frames:
            path=Path(row['raw'])
            assert hashlib.sha256(path.read_bytes()).hexdigest()==row['sha']
            img=np.load(path,allow_pickle=False)
            gray,corners=regions(img)
            h,w=gray.shape
            extent=np.array([w,h])
            t=row['time']
            valid={}
            errors=[]
            if prior is not None and tracks and 0<t-last<=2:
                pts=np.array([v['xy'] for v in tracks.values()],np.float32).reshape(-1,1,2)
                fw,ok,phot=cv2.calcOpticalFlowPyrLK(prior,gray,pts,None)
                bw,back,_=cv2.calcOpticalFlowPyrLK(gray,prior,fw,None)
                for i,(key,v) in enumerate(tracks.items()):
                    y=fw[i,0]
                    fb=float(np.linalg.norm(bw[i,0]-pts[i,0]))
                    if not (ok[i,0] and back[i,0] and fb<=1 and phot[i,0]<=20 and (y>=0).all() and (y<extent).all()):continue
                    diff=y-np.array(v['xy'])
                    valid[key]=dict(xy=y.tolist(),age=v['age']+1,forecast=(y+.5*diff).tolist())
                    errors.append(dict(key=key,fb=fb,previous=last,hold=float(np.linalg.norm(diff/extent)),
                        forecast=float(np.linalg.norm((y-np.array(v['forecast']))/extent)),dx=float(diff[0]),dy=float(diff[1])))
            rejected=len(tracks)-len(valid)
            for x in corners:
                if len(valid)>=80:break
                if any(math.dist(x,v['xy'])<14 for v in valid.values()):continue
                serial+=1
                valid[str(serial)]=dict(xy=x,age=1,forecast=x)
            tracks=valid
            prior=gray
            last=t
            common=np.median([[v['dx'],v['dy']] for v in errors],axis=0) if errors else np.zeros(2)
            record=dict(event='environment_observation',time=t,sha=row['sha'],tracks=tracks,settled=errors,
                rejected=rejected,global_shift=common.tolist(),width=w,height=h)
            print(json.dumps(record),file=f,flush=True)
            events.append(record)
    return events

def region_model(events):
    # Spatial cues for joint attention. No forced ID reassignment on reacquisition.
    tiles={}
    for e in events:
        for key,v in e['tracks'].items():
            x,y=v['xy']
            tile=str(int(3*x/e['width']))+','+str(int(3*y/e['height']))
            z=tiles.setdefault(tile,dict(count=0,residual=[],survival=[]))
            z["count"]+=1
            z["survival"].append(int(v["age"]>1))
            err=next((r for r in e['settled'] if r['key']==key),None)
            if err:
                z["residual"].append(math.dist([err['dx'],err['dy']],e["global_shift"]))
    return {k:dict(n=v['count'],continuity=float(np.mean(v['survival'])),
        residual_px=float(np.mean(v['residual'])) if v['residual'] else None) for k,v in tiles.items()}

def request(state,available):
    """Choose a region for inspection; operation is never performed by this function."""
    m=state.world_state["physical04"]
    choices=[]
    for k,v in m["regions"].items():
        if v["residual_px"] is None:continue
        earlier=[e for e in m.get("episodes",[]) if e.get("tile")==k]
        choices.append((v['residual_px']/math.sqrt(1+len(earlier)),1-v["continuity"],k))
    if not choices:return None
    k=max(choices)[-1]
    return dict(event="subject_initiated_request" if available else "internal_simulation",
        tile=k,time=time.time(),status="awaiting_confirmation" if available else "deferred_unavailable",
        uncertainty=choices,operation="small_lateral_move",source="subject_inferred",
        hypotheses=["moved_target","camera_motion","other_actor_or_lighting","wrong_match","no_change"])

def attribute(pre,after,noise,execution):
    d=math.dist(pre,after)
    return dict(displacement=d,noise=noise,above_drift=d>noise,
        actor="human_executed_action" if execution else "environment_observation",
        interpretation="consistent_with_reported_move" if execution and d>noise else "unresolved",
        alternatives=["scene_drift","different_object","camera_motion","annotation_error"],identity="unverified")

