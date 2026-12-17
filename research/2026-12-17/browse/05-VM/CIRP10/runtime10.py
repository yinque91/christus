from branch import *
from offline10 import *
from christus_hybrid_local.autonomous import AutonomousLoop
from christus_hybrid_local.proposal import ActionArbitrator
from christus_hybrid_local.prospection import bank
from migrate10 import sha
import importlib.util,traceback,msvcrt,ctypes,shutil,struct
SPEC=importlib.util.spec_from_file_location('isolated_eye',ROOT.parent/'Sight07/eye.py')
eye=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(eye)
protocol=json.loads((ROOT/'protocol10.json').read_bytes())
def emit(p,**row):
 with p.open('a',encoding='utf8') as f:
  f.write(json.dumps(dict(time=time.time(),**row),ensure_ascii=False,allow_nan=False)+'\n')
  f.flush();os.fsync(f.fileno())
def state_file(p,d):
 q=p.with_suffix('.tmp');q.write_text(json.dumps(d,indent=1,ensure_ascii=False),'utf8');q.replace(p)
def lock():
 f=open(ROOT/'live/cirp10.lock','a+b');msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
 return f
def baseline():return Cortex.restore(data/'offline.npz')
def resume(s):
 sm=s.unified.self_state['self_model'].get('cirp10')
 if not sm:return baseline()
 path=ROOT/sm['path']
 assert sha(path)==sm['sha'] and sm['step']==s.unified.step
 return Cortex.restore(path)
def vm(folder):
 guest=eye.Eye(folder,visible=False)
 assert guest.proc.args[guest.proc.args.index('-nic')+1]=='none'
 return guest
def act(env,a):
 k,x,y=map(int,a)
 if not k:time.sleep(.36);return
 if not (1<=k<=4 and 0<x<1280 and 0<y<761):raise PermissionError(a)
 env.act(('','click','wheel','up','park')[k],x,y)
def save_wire(b,p):
 ps=b.net.packets()
 ps.extend([Packet(b.net.t,V,M,1,0,b.eye.labels.reshape(5,8)),Packet(b.net.t,V,A,2,0,np.c_[b.eye.ids,b.eye.loc,b.eye.speed,b.eye.occ]),Packet(b.net.t,C,K,3,0,b.eye.graph),Packet(b.net.t,C,M,4,0,b.eye.pairs),Packet(b.net.t,K,W,5,0,b.net.history),Packet(b.net.t,C,L,6,0,np.flatnonzero(b.eye.counts))])
 with p.open('xb') as f:
  for m in ps:
   raw=m.encode();f.write(struct.pack('<I',len(raw)));f.write(raw)
class Control:
 def __init__(self,env,folder,b,role='active',seed=0):
  self.env=env;self.folder=folder;self.b=b;self.role=role;self.rng=np.random.default_rng(seed)
  self.folder.mkdir(exist_ok=True,parents=True);self.index=0;self.records=[]
 def step(self,loop=None):
  folder=self.folder;env=self.env;b=self.b;self.index+=1;start=time.monotonic();cpu=time.process_time()
  if shutil.disk_usage(ROOT).free<4*1024**3:raise OSError('disk guard')
  key='%04d'%self.index;uid=loop._decision_id if loop else uuid.uuid4().hex
  if loop:
   s=loop.session;u=s.unified
   if self.role=='monitor':b.core=np.array(bank(u)['core'])
  src=env.shot();pic=pixels(src);pre=folder/(key+'.before.npz');b.dump(pre)
  opts=targets(pic);b.prepare(pic);ix,scores,preds=b.select(opts)
  if self.role=='random':ix=int(self.rng.integers(len(opts)))
  if loop:
   u._cirp10=b.context
   goals=[LearningGoal(uid+'-'+str(i),'visual_interact' if a[0] else 'WAIT',str(i),'',0,float(scores[i]),0,False,'CIRP10',dict(cirp10=True,action=a)) for i,a in enumerate(opts)]
   winner,plan=imagine(u,goals)
   assert goals[ix] is winner
   if not ActionArbitrator().evaluate([winner.kind],permissions={'visual_interact','wait'})[0].allowed:raise PermissionError(winner.kind)
  a=opts[ix];packet=folder/(key+'.cirp');save_wire(b,packet)
  path=lambda p:p.relative_to(ROOT).as_posix()
  decision=dict(role=self.role,id=uid,index=self.index,image=path(src),sha=sha(src),state=path(pre),parameters=sha(pre),options=opts,
                choice=ix,scores=scores.tolist(),predicted=preds[ix].tolist(),retrieval=b.retrieved,token=b.symbol,
                packets=path(packet),wire=sha(packet),core_step=u.step if loop else None)
  emit(folder/'events.jsonl',event='decision',**decision)
  t=time.monotonic();act(env,a);dst=env.shot();after=pixels(dst);cost=time.monotonic()-t
  change=float(np.mean(abs(after-pic)));effort=time.process_time()-cpu
  loss=b.learn(a,after,cost,effort)
  post=folder/(key+'.after.npz');b.dump(post)
  result=dict(id=uid,index=self.index,after=path(dst),sha=sha(dst),mae=loss,change=change,
      seconds=cost,cpu=effort,model=path(post),parameters=sha(post),step=u.step if loop else None)
  if loop and a[0]:
   plan['discovery']=dict(cirp10=True,decision=decision,actual=dict(change=change,mae=loss,seconds=cost,after=path(dst)))
   row=finish(s,plan,'screen_changed' if change else 'no_visible_change',start,uid)
   u.self_state['self_model']['cirp10']=dict(path=path(post),sha=sha(post),step=u.step,previous=uid,
                   concept=b.symbol,activity=b.net.count.tolist(),forecast_error=loss)
   ck=save(s)
   result.update(step=u.step,checkpoint=ck,core=row['core_hash'])
  elif loop:
   # A real observation while waiting can update sensory state, never credit an action.
   u.self_state['self_model']['cirp10']=dict(path=path(post),sha=sha(post),step=u.step,previous=uid)
   u.save(STATE/'unified_subject.json')
  result.update(elapsed=time.monotonic()-start,total_cpu=time.process_time()-cpu)
  emit(folder/'events.jsonl',event='result',**result)
  self.records.append((decision,result));print(self.role,key,a,round(change,6),result['step'],flush=True)
  return result
def attach(s,c):
 loop=AutonomousLoop(s.runtime,s,None,state_path=STATE/'unified_subject.json',max_qwen_calls=0)
 loop.cirp10=c;return loop
def paired():
 base=ROOT/'runs'/'trial';base.mkdir(parents=True,exist_ok=False)
 guard=lock();s=restore();env=None
 try:
  assert s.unified.step==4493
  env=vm(base)
  for i,seed in enumerate(protocol['pairs']):
   for role in (['active','random'] if i%2==0 else ['random','active']):
    env.act('web','sample',seed)
    c=Control(env,base/(str(seed)+role),baseline(),role,seed)
    # All matched control probes use an identical frozen copy of the inherited core.
    loop=attach(s,c) if role=='active' and i==0 else None
    for _ in range(protocol['steps']):
     if (ROOT/'STOP').exists():raise InterruptedError()
     while (ROOT/'PAUSE').exists():
      if (ROOT/'STOP').exists():raise InterruptedError()
      time.sleep(1)
     if loop:loop.step()
     else:c.step()
  env.act('idle','sample',8713)
  c=Control(env,base/'layout',baseline(),'transfer')
  for _ in range(5):c.step()
 except BaseException:
  emit(base/'failure.jsonl',error=traceback.format_exc());raise
 finally:
  if env:env.close()
  s.runtime.adapter.close();guard.close()
if __name__=='__main__':paired()
