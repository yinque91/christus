"""Evidence-bound physical observations. Capture and annotations are deliberately separate."""
from pathlib import Path
import numpy as np
import cv2,time,hashlib,json,uuid,statistics
from .physical04 import request,attribute,regions
from .prospection import imagine,log,finish
from .autonomous import LearningGoal
from .proposal import ActionArbitrator
from .matched04 import record

def focus(m,condition):
    weights={k:v["residual_px"]/np.sqrt(v["n"]) for k,v in m["regions"].items() if v["residual_px"] is not None}
    if condition!="A":
        history={}
        for h in m.get("teaching",[]):
            if h["kind"]=="correction" and condition=="B":continue
            history[h["anchor"]]=h
        groups={}
        for v in history.values():
            groups.setdefault(v["word"],[]).append(v)
        for group in groups.values():
            # Named examples define a within-word appearance dispersion.
            features=np.array([v["feature"] for v in group])
            mu=np.mean(features,axis=0)
            for v in group:
                k=v["tile"]
                weights[k]=weights.get(k,0.)+float(np.linalg.norm(np.asarray(v["feature"])-mu))+1/(1+len(group))
    return sorted(weights,key=lambda k:-weights[k])

def predict_move(m,center,feature,condition):
    history=[e for e in m.get("episodes",[]) if e.get("actor")=="human_executed_action" and e.get("after")]
    labels={}
    for t in m.get("teaching",[]):
        if condition!="A" and (condition!="B" or t["kind"]!="correction"):
            labels[t["anchor"]]=t["word"]
    def sim(e):
        return 1/(1+float(np.linalg.norm(np.array(e["feature"])-feature)))
    # Prototype membership can influence the next prediction only via previously observed displacement.
    near=sorted(history,key=sim,reverse=True)[:6]
    word=next((labels[x["uid"]] for x in near if x["uid"] in labels),None)
    if not near:return dict(position=center,word=None,support=[],uncertain=True)
    offsets=[np.array(e["after"])-e["before"] for e in near]
    w=[sim(e)*(1+int(word is not None and labels.get(e["uid"])==word)) for e in near]
    return dict(position=np.clip(center+np.average(offsets,axis=0,weights=w),0,1).tolist(),
                support=[e["uid"] for e in near],word=word,uncertain=True)

def settle(s,m,event):
    u=s.unified
    uid=event["uid"]
    goal=LearningGoal("inspect:"+uid,"physical_audit","camera","",0,0,0,False,"compare physical observations")
    _,plan=imagine(u,[goal])
    log(s,"forecast",decision=uid,without_history=None,without_affect=None,**plan)
    plan["physical04"]=event
    # Do not charge a human's motor act to the subject.
    t=time.monotonic()
    m.setdefault("episodes",[]).append(event)
    model=u.self_state.setdefault("self_model",{}).setdefault("physical04",{})
    model.update(last=uid,actor=event["actor"],human_moves=sum(x["actor"]=="human_executed_action" for x in m["episodes"]),
       identity="unverified",requests=sum(bool(x.get("issued")) for x in m["episodes"]),has_actuator=False)
    return finish(s,plan,"observation_compared",t,uid)

def capture(s,folder,count,phase):
    from .streams import CameraStream
    from .vision import VisionSensor
    p=s.unified.self_state["multisensory_permission"]
    if not p.get("camera_permission") or p.get("consent_revoked_at"):raise PermissionError("camera permission unavailable")
    if not ActionArbitrator().evaluate(["observe"])[0].allowed:raise PermissionError("observe")
    sensor=VisionSensor(0,folder)
    sensor.set_standing_consent(True)
    frames=[]
    def save(frame,t,seq,sid,motion):
        if len(frames)>=count:return
        path=folder/(phase+str(seq)+".npy")
        np.save(path,frame,allow_pickle=False)
        record(folder/"events.jsonl",dict(event="environment_observation",phase=phase,seq=seq,
            raw=str(path),sha=hashlib.sha256(path.read_bytes()).hexdigest(),time=t))
        frames.append(frame.copy())
    camera=CameraStream(sensor,fps=4,max_seconds=count/4+5,keyframe_dir=folder/"unused")
    camera.sample=save
    camera.last_keyframe_at=time.time()+120
    try:
        camera.start()
        deadline=time.monotonic()+count/4+4
        while len(frames)<count and time.monotonic()<deadline:time.sleep(.05)
    finally:camera.stop()
    if len(frames)<count:raise RuntimeError("incomplete stream, raw observations retained")
    return frames

def select(image):
    import tkinter as tk
    from PIL import Image,ImageTk
    ui=tk.Tk()
    ui.title("CHRISTUS | 拖动框选 · 回车确认 · Esc 跳过")
    H,W=image.shape[:2]
    photo=ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(image,cv2.COLOR_BGR2RGB)))
    cv=tk.Canvas(ui,width=W,height=H,highlightthickness=0)
    cv.pack()
    cv.create_image(0,0,image=photo,anchor="nw")
    box=cv.create_rectangle(0,0,0,0,outline="#21f2c5",width=2)
    start=[]
    picked=[]
    def down(e):
        start[:]=[e.x,e.y]
        cv.coords(box,e.x,e.y,e.x,e.y)
    def drag(e):
        if start:cv.coords(box,*start,max(0,min(W,e.x)),max(0,min(H,e.y)))
    def accept(e):
        picked.extend(map(int,cv.coords(box)))
        ui.destroy()
    cv.bind("<ButtonPress-1>",down)
    cv.bind("<B1-Motion>",drag)
    ui.bind("<Return>",accept)
    ui.bind("<Escape>",lambda e:ui.destroy())
    ui.mainloop()
    if not picked:return None
    x,y,a,b=picked
    x,y,w,h=min(a,x),min(b,y),abs(a-x),abs(b-y)
    if min(w,h)<6:return None
    height,width=image.shape[:2]
    region=image[y:y+h,x:x+w]
    return [(x+w/2)/width,(y+h/2)/height],(region.mean((0,1))/255).tolist()+[w/width,h/height],(x,y,w,h)

def projected(box,reference):
    x,y,w,h=box
    a,b,c,d=reference
    overlap=max(0,min(x+w,a+c)-max(x,a))*max(0,min(y+h,b+d)-max(y,b))
    return dict(overlap_fraction=overlap/(w*h),center_delta=[x+w/2-a-c/2,y+h/2-b-d/2],
                depth=None,contact=None,containment=None,source="image_projection_only")

def guided(s,root):
    m=s.unified.world_state["physical04"]
    if input("仅桌面入镜。保存约 15 秒原图至本地。输入 YES 同意并开始，其他输入取消。").strip()!="YES":return
    uid=uuid.uuid4().hex
    folder=root/uid
    folder.mkdir(parents=True)
    f=folder/"events.jsonl"
    base=capture(s,folder,16,"idle")
    q=request(s.unified,True)
    if not q:return
    orders={k:focus(m,k) for k in "ABC"}
    if m.get("teaching") and orders["C"]:q["tile"]=orders["C"][0]
    q["attention"]=orders
    col,row=map(int,q["tile"].split(","))
    print(f"请框选画面第 {row+1} 行第 {col+1} 列附近可安全移动的轻小物体。没有合适物体请按 ESC。")
    picked=select(base[-1])
    if not picked:return
    center,feature,(x,y,w,h)=picked
    print("可选框选一个固定参照物，例如空杯。没有请按 ESC。")
    reference=select(base[-1])
    tile=f"{int(3*center[0])},{int(3*center[1])}"
    # Match the initial appearance through a static control interval.
    H,W=base[-1].shape[:2]
    template=cv2.cvtColor(base[-1][y:y+h,x:x+w],cv2.COLOR_BGR2GRAY)
    offsets=[]
    for frame in base:
        _,_,_,loc=cv2.minMaxLoc(cv2.matchTemplate(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY),template,cv2.TM_SQDIFF_NORMED))
        offsets.append(float(np.hypot((loc[0]-x)/W,(loc[1]-y)/H)))
    predictions={k:predict_move(m,center,feature,k) for k in "ABC"}
    record(f,dict(event="internal_simulation",predictions=predictions,center=center,drift=offsets))
    record(f,q)
    e=dict(uid=uid,tile=tile,issued=True,before=center,feature=feature,actor="environment_observation",
           predictions=predictions,request=q,source="perception_grounded",files=str(folder))
    print("主体请求把框选物体在桌面横向轻移少许，再保持静止。请勿移动热、尖锐、易碎或装液体的物品。")
    if input("输入 YES 确认。其他输入拒绝，不执行动作。").strip()!="YES":
        e["decision"]="declined"
    else:
        record(f,dict(event="confirmed",uid=uid))
        print("现在可以移动，约 11 秒内完成。")
        frames=capture(s,folder,44,"move")
        did=input("实际完成了操作吗？输入 YES 确认已执行，其他输入不归因。").strip()=="YES"
        if did:
            e["actor"]="human_executed_action"
            record(f,dict(event=e["actor"],evidence="self_report",uid=uid))
        print("请框选结束时的同一物体。身份不确定请按 ESC。")
        other=select(frames[-1])
        if other:
            e.update(after=other[0],comparison=attribute(center,other[0],max(offsets),did),
                     errors={k:float(np.linalg.norm(np.array(v["position"])-other[0])) for k,v in predictions.items()})
        if reference and other:
            e["projection"]=dict(before=projected(picked[2],reference[2]),after=projected(other[2],reference[2]),
                assumption="stationary reference and camera; projection is not physical containment")
        print("暂定词汇",predictions["C"]["word"])
        word=input("自愿命名或更正，留空跳过。").strip()
        if word:
            item=dict(kind="correction" if predictions["C"]["word"] and word!=predictions["C"]["word"] else "name",
                word=word,previous=predictions["C"]["word"],anchor=uid,tile=tile,feature=feature,source="human_taught",time=time.time())
            m.setdefault("teaching",[]).append(item)
            record(f,item)
            e["teaching"]=item
    if "errors" in e:
        m["signals"]["last_registration_error"]=e["errors"]["C"]
    record(f,e)
    settle(s,m,e)

