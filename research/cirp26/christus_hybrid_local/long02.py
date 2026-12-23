"""Persistent factual ledger and reversible, cue-weighted action/outcome relations."""
import sqlite3,json,time,math,statistics
from pathlib import Path
from collections import defaultdict

def ledger(state):
    if hasattr(state,"_frozen02"):
        return state._frozen02
    if not hasattr(state,"_ledger02"):
        return None
    with sqlite3.connect(state._ledger02) as db:
        return [json.loads(x[0]) for x in db.execute("select data from observed order by seq")]

def init(session):
    root=Path(session.state_root)
    state=session.unified
    state._ledger02=str(root/"long02.db")
    with sqlite3.connect(state._ledger02) as db:
        db.execute("create table if not exists observed(seq integer primary key, uid text unique, kind text, stamp real, data text)")
        db.execute("create index if not exists kind_stamp on observed(kind,stamp)")
        for path in sorted(root.glob("prospection-*.jsonl.gz"))+[root/"prospection.jsonl"]:
            if not path.exists():continue
            import gzip
            with (gzip.open if path.suffix==".gz" else open)(path,'rb') as f:
                for line in f:
                    if b'"actual"' not in line:continue
                    x=json.loads(line)
                    if x.get("event")=="actual" and x["subject"]==state.subject_id and x["step"]<=state.step:
                        store(db,x["row"],x["row"].get("occurred",x["time"]),x["step"])
    publish(state)
    social(state)

def store(db,r,stamp,step):
    item=dict(r,occurred=stamp,step=step,origin="prospection.actual",source_id=r.get("memory_id") or r["id"])
    db.execute("insert or ignore into observed(uid,kind,stamp,data) values(?,?,?,?)",(r["id"],r["kind"],stamp,json.dumps(item)))

def commit(session,row):
    s=session.unified
    if not hasattr(s,"_ledger02"):return
    with sqlite3.connect(s._ledger02) as db:
        store(db,row,row["occurred"],s.step)
    publish(s)

def intensity(row):
    t=row.get("transition")
    if not t:return None
    return math.dist(list(t["before"].values()),[t["after"][k] for k in t["before"]])

def strength(rows,encoding):
    levels=[intensity(r) for r in rows]
    valid=[v for v in levels if v is not None]
    med=statistics.median(valid) if valid else 0.
    if encoding=="donor" and valid:
        other=iter(valid[1:]+valid[:1])
        levels=[next(other) if v is not None else v for v in levels]
    return {r["id"]:1.+(v/(med+v+1e-12) if v is not None and encoding!="off" else 0.) for r,v in zip(rows,levels)}

def relations(rows,weights):
    out={}
    for r in rows:
        z=out.setdefault(r["kind"],dict(n=0,mass=0.,mean={},conflicts=0,error=0.,versions=0))
        w=weights[r["id"]]
        conflict=False
        for k,d in r["delta"].items():
            # Keep raw changes in the ledger; failed plans cannot claim
            # spontaneous deficit recovery as an achieved benefit.
            if any(word in r["status"] for word in ("failed","blocked","unavailable","error")):
                d=max(0.,d)
            v=z["mean"].get(k,0.)
            if v*d<0:
                conflict=True
            z["mean"][k]=v+(d-v)*w/(z["mass"]+w)
        z["mass"]+=w
        z["n"]+=1
        z["conflicts"]+=int(conflict)
        z["error"]+=(max(map(abs,r["error"].values()))-z["error"])*w/z["mass"]
        z["last"]=r["id"]
        z["versions"]+=1
    return out

def publish(state):
    rows=ledger(state)
    rel=relations(rows,strength(rows,"normal"))
    state.world_state["action_effect02"]=rel
    sm=state.self_state.setdefault("self_model",{})
    sm["long02"]=dict(n=len(rows),last=rows[-1]["id"] if rows else None,
        limits={k:dict(error=v["error"],disagreement=v["conflicts"]/v["n"]) for k,v in rel.items()})

def recall(state,short,needs,exclude,block,encoding):
    rows=ledger(state)
    if rows is None:return short,{},{}
    rows=[r for r in rows if r["id"]!=exclude]
    weights=strength(rows,encoding)
    rel=relations(rows,weights)
    # Reopen remote traces with needs similar to the current state, per action.
    by=defaultdict(list)
    for r in rows:
        if r["id"]==block:continue
        by[r["kind"]].append(r)
    pool={r["id"]:r for r in short if r["id"]!=block}
    for group in by.values():
        for r in sorted(group,key=lambda r:sum((r["before"][k]-v)**2 for k,v in needs.items())/weights[r["id"]])[:6]:
            pool[r["id"]]=r
    return list(pool.values()),weights,rel

def open_questions(state):
    checked=state.self_state.get("reviewed02",{})
    for kind,r in state.world_state.get("action_effect02",{}).items():
        if kind=="reconcile" or not r["conflicts"] or checked.get(kind)==r["last"]:continue
        yield kind,r

def reconcile(state,goal):
    rows=[r for r in ledger(state) if r["kind"]==goal.topic]
    axis=max(rows[-1]["delta"],key=lambda k:statistics.pvariance(r["delta"][k] for r in rows))
    xs=[r["delta"][axis] for r in rows]
    result=dict(source=[r["id"] for r in rows],axis=axis,mean=statistics.mean(xs),
                typical=statistics.median(xs),range=[min(xs),max(xs)],tentative=True)
    state.self_state.setdefault("reviewed02",{})[goal.topic]=rows[-1]["id"]
    state.world_state.setdefault("concept_links02",{})[goal.topic]=result
    return dict(status="evidence_compared",result=result)



def social(state):
    # Conversations can contain multiple snapshots of a single exchange.
    grouped=defaultdict(list)
    for v in state.self_state.get("initiative_conversations",{}).values():
        if v.get("message_id") and v.get("turn"):
            grouped[v["message_id"]].append(v)
    links={}
    for mid,entries in grouped.items():
        entries.sort(key=lambda x:x.get("updated_at",0))
        links[mid]=dict(experience=entries[-1].get("experience_id"),
            versions=[dict(turns=e["turn"],observed_at=e.get("updated_at")) for e in entries],
            reliability=None,person=None,channel="local")
    state.self_state["joint_history02"]=links
    return links
