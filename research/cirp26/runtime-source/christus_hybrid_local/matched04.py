"""Paired trajectory experiment. Only A advances the authoritative session."""
from pathlib import Path
import random,math,hashlib,time,copy,json,statistics
import numpy as np
from .table03 import Table,ACTIONS,cues
from .practice03 import policy,structure,open_options
from .appraisal import appraise,Expectation,Outcome
from .closure import evaluate_transition

SEED=114004
def digest(obj):
    return hashlib.sha256(json.dumps(obj,ensure_ascii=False,sort_keys=True,allow_nan=False).encode()).hexdigest()

def record(path,data):
    with path.open("a",encoding="utf8") as f:
        print(json.dumps(dict(stamp=time.time(),**data),ensure_ascii=False,allow_nan=False),file=f,flush=True)

def scene(i,test=False):
    base=SEED+(10000 if test else 0)
    modes=list(range(6))
    random.Random(base+i//6).shuffle(modes)
    k=modes[i%6]
    rnd=random.Random(base*100+i)
    x=rnd.uniform(.12,.21)
    gap=rnd.uniform(.11,.34) if test else rnd.uniform(.15,.30)
    return Table(("probe" if test else "learn")+str(i),x,x+gap,
        rnd.uniform(.019,.056) if test else rnd.uniform(.024,.048),rnd.uniform(.05,.12),
        ([0.,.12,.077] if test else [0.,.14,.065])[k//2],rnd.uniform(.13,.19),
        k%2==0,rnd.uniform(.6,2.),(5+i%3 if test else i%3),
        x+rnd.uniform(.07,.38),rnd.uniform(-.02,.04))

def episode(pre,post):
    assert pre["uid"]==post["uid"] and pre["time"]<=post["time"]
    return dict(uid=pre["uid"],cue=cues(pre["observation"],pre["impulse"]),out=post["out"],
        mood=pre["mood"],shift=post["shift"],risk=post["risk"],lost=len(post["lost"]),
        cpu=post["cpu_s"],observation=pre["observation"],source="action_grounded",action=pre["impulse"])

def make_observer(pre,post):
    # B has no action-selection call; reconstruct a separate record from external data.
    packet=dict(observation=pre["observation"],action=pre["impulse"],path=post["path"],out=post["out"])
    received=json.loads(json.dumps(packet))
    assert digest(received)==digest(packet)
    b=episode(dict(pre,observation=received["observation"],impulse=received["action"]),
              dict(post,out=received["out"]))
    b["source"]="perception_grounded"
    return b,received

def random_control(table,chosen,uid,snapshot,prior,root,i):
    """Isolated counterfactual state. It cannot write any subject records."""
    t=time.perf_counter()
    cpu=time.process_time()
    from .prospection import imagine
    from .autonomous import LearningGoal
    obs=table.visible()
    mood=snapshot.affect_state.to_dict()
    needs=snapshot.need_state.deficits()
    p=policy(prior,obs,mood,needs,motifs=structure(prior))["plans"][chosen]
    impulse=ACTIONS[chosen]
    goal=LearningGoal("random:"+str(i),"table_action",obs["id"],"",0,p["uncertainty"],p["cpu"],False,"random control")
    _,plan=imagine(snapshot,[goal])
    pre=dict(index=i,uid=uid,before=vars(table).copy(),observation=obs,impulse=impulse,mood=mood,
             needs=needs,prediction=p,time=time.time(),domain="counterfactual_random")
    record(root/"random.jsonl",pre)
    before=open_options(table)
    start=time.perf_counter_ns()
    path,y=table.run(impulse)
    duration=time.perf_counter_ns()-start
    wall=time.perf_counter()-t
    used=time.process_time()-cpu
    snapshot.need_state.update(resource_cost=wall/15,dt=0,relax=0)
    errors=[a-b for a,b in zip(y,p["y"])]
    k=int(np.argmax(np.abs(errors)))
    a=appraise(Expectation(uid,p["y"][k],0,0,0),Outcome(uid,y[k],False,0,0,0,0,min(1.,abs(errors[k]))),snapshot.need_state.deficits())
    a.goal_congruence=a.vector[2]=0.
    snapshot.affect_state.update(a,dt=0,decay=.1)
    delta={k:v-needs[k] for k,v in snapshot.need_state.deficits().items()}
    tr=evaluate_transition(snapshot,plan,snapshot.need_state.deficits(),duration/1e9,uid,"local_transition")
    transition=dict(id=uid,kind="table_action",before=plan["before"],status="local_transition",delta=delta,
       error={k:v-plan["selected"]["next"][k] for k,v in snapshot.need_state.deficits().items()},transition=tr)
    snapshot._frozen02.append(transition)
    short=snapshot.self_state["prospection_v1"]
    short["episodes"]=(short["episodes"]+[transition])[-96:]
    snapshot.self_state["practice_signal03"]={str(k):v for k,v in enumerate(errors)}
    after=snapshot.affect_state.to_dict()
    post=dict(index=i,uid=uid,time=time.time(),path=path,out=y,after=vars(table).copy(),cpu_s=used,wall_s=wall,
       actuator_ns=duration,lost=list(set(before)-set(open_options(table))),risk=float(not path[-1]["visible"]),
       error=errors,mood=after,needs=snapshot.need_state.deficits(),shift=math.dist(list(mood.values()),[after[a] for a in mood]))
    record(root/"random.jsonl",post)
    return episode(pre,post)

def train(loop,root):
    s=loop.session
    u=s.unified
    m=u.world_state["practice03"]
    assert u.step==1140 and m["cursor"]==84 and len(m["rows"])==60
    original=copy.deepcopy(m["rows"])
    observer=copy.deepcopy(original)
    control=copy.deepcopy(original)
    snapshot=copy.deepcopy(u)
    # Do not let later factual transitions leak into the random control.
    from .long02 import ledger
    snapshot._frozen02=ledger(u)
    choices=random.Random(SEED+2)
    loop.matched04=True
    for i in range(48):
        ta=scene(i)
        tc=copy.deepcopy(ta)
        j=choices.randrange(len(ACTIONS))
        with s.lock:
            loop.table03=(ta,84+i,root,{})
            result=loop.step()
            assert result['status']=="local_transition"
            pre,post=map(json.loads,(root/"practice03.jsonl").read_bytes().splitlines()[-2:])
            assert pre["before"]==vars(tc)
            b,packet=make_observer(pre,post)
            assert all(b[k]==m["rows"][-1][k] for k in b if k!="source")
            observer.append(b)
            record(root/"observer.jsonl",dict(index=i,uid=b["uid"],packet=packet,hash=digest(packet),learned=b))
            control.append(random_control(tc,j,"random-"+str(i),snapshot,control,root,i))
            if (i+1)%6==0:
                s.runtime.checkpoint()
                u.save(Path(s.state_root)/"unified_subject.json")
                print("block",i+1,u.step,len(m["rows"]),flush=True)
    return dict(A=m["rows"],B=observer,C=control,initial=original)

def probe(u,banks,root):
    needs=u.need_state.deficits()
    mood=u.affect_state.to_dict()
    frozen=digest(banks)
    (root/"banks.json").write_text(json.dumps(banks,ensure_ascii=False),"utf8")
    policies={k:structure(v) for k,v in banks.items()}
    indices=list(range(4))*21
    random.Random(SEED+5).shuffle(indices)
    for i,j in enumerate(indices):
        t=scene(i,True)
        obs=t.visible()
        arms={k:policy(v,obs,mood,needs,motifs=policies[k]) for k,v in banks.items()}
        arms["without_motifs"]=policy(banks["A"],obs,mood,needs)
        arms["without_affect"]=policy(banks["A"],obs,None,needs,motifs=policies["A"])
        record(root/"test.jsonl",dict(event="internal_simulation",index=i,bank=frozen,obs=obs,j=j,
            action=ACTIONS[j],arms=arms,needs=needs,mood=mood))
        before=vars(t).copy()
        options=open_options(t)
        idle=copy.deepcopy(t)
        path,y=t.run(ACTIONS[j])
        path0,y0=idle.run(0.)
        record(root/"test.jsonl",dict(event="heldout_test_intervention",index=i,before=before,path=path,
            out=y,idle=y0,idle_path=path0,net=[v-w for v,w in zip(y,y0)],risk=int(not path[-1]['visible']),
            lost=list(set(options)-set(open_options(t))),idle_lost=list(set(options)-set(open_options(idle)))))
    assert frozen==digest(banks)
    print("frozen",frozen,flush=True)

