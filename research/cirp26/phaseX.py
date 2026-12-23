from evaluate9 import *
from blind9 import match,features
from selfX import Model,initModels,feed
X=root/'phaseX';X.mkdir(exist_ok=True)
def starting(n,i,parent,t=108):
 return reload9((out/f'{n}-{i}-{t}.zip').read_bytes(),parent)
def world(s,t,domain=None):
 k=(t//23)%4 if domain is None else domain
 lab=Bench(pairid(0),k,s*10000+t);pair=lab.sample()
 if 46<=t<69:lab.outcome=lab.outcome[[0,3,4,1,2]]
 if 92<=t<115:
  # visible cue permutation independent of physical motion
  args=list(lab.args);tone=args[2];args[2]=tone+82 if tone<180 else tone-82
  pair[pair==tone]=args[2];lab.args=tuple(args)
 if 138<=t<161:
  # one-step response latency is handled by the caller
  pass
 return lab,pair
def fresh(s):
 for j in range(12):
  w,pair=world(s,800+j,2+j%2)
  yield pair,np.array([sight(w.apply(a))[:2]-sight(pair[1])[:2] for a in range(5)])
def signals(p,pair):
 o=p.observe(pair);b,x,v,opts,d,a,s=o
 return o,(x,b.reg.project(),d['pred'])
def advance(p,o,a,frame,t):
 b,x,v,opts,h,_,_=o
 y=sight(frame)[:2]-x[:2]
 p.bank.revise(h,a,y);p.bank.encode(x,v,a,y,'event')
 b.learn(opts[a],frame/255.,3. if 115<=t<138 else 1.,float(np.linalg.norm(y)))
 corestep(p.c,b)
 return y
def prep(logs,s):
 groups=[initModels(r) for r in logs]
 pool=Model()
 for j in range(len(logs[0])):
  for r in logs:feed(pool,r[j])
 return groups,pool
def same(v):return [copy.deepcopy(x) for x in v]
def simulate(parent,n,s,N=184):
 d,_=load9(n);logs=[r['log'] for r in d['data']]
 ps=[starting(n,i,parent) for i in range(3)]
 assert all(not np.shares_memory(ps[0].bank.loss,q.bank.loss) for q in ps[1:])
 ms,pool=prep(logs,s);frozen=same([z[0] for z in ms]);g=np.random.default_rng(s)
 shuffle=[Model() for _ in ps]
 for i,r in enumerate(logs):
  for j in g.permutation(len(r)):feed(shuffle[i],r[j])
 log=[[] for _ in ps];snap=[];old=[None]*3;last=[0]*3
 for t in range(N):
  lab,pair=world(s,t);entries=[]
  for i,p in enumerate(ps):
   o,args=signals(p,pair);x,reg,pred=args;a=o[5]
   own,env,plain=ms[i];donor=ms[(i+1)%3][0]
   f=[m.predict(*args) for m in (own,env,pool,donor,shuffle[i],own,frozen[i],plain)]
   estimates=np.stack([z[0] for z in f]);estimates[5]=own.total/own.n
   before=p.bank.infer(x,o[2])['pred'][a] if old[i] is None else old[i].infer(x,o[2])['pred'][a]
   old[i]=copy.copy(p.bank);old[i].loss=p.bank.loss.copy()
   for key in ['x','y','act','drift']:setattr(old[i],key,getattr(p.bank,key).copy())
   b=p.b
   r=dict(x=x,reg=reg,pred=pred,a=a,score=o[4]['score'],recall=b.retrieved,support=o[6],att=b.attention,core=b.core.copy(),est=estimates,pre=before,res=f[0][1],top=int(np.argmax(o[4]['weight'])))
   applied=last[i] if 138<=t<161 else a;last[i]=a
   y=advance(p,o,a,lab.apply(applied),t)
   e0=np.mean((before-y)**2);e1=np.mean((pred[a]-y)**2)
   gain=[e0/(1+e0)-e1/(1+e1),int(e0>e1+1e-12)]
   r.update(y=y,gain=gain,applied=applied,post=b.reg.project(),error=e1)
   entries.append((r,f));log[i].append(r)
  for i,(r,f) in enumerate(entries):
   for m,j in zip(ms[i],(0,1,7)):
    target=m.update(f[j],r['a'],r['y'],r['pred'],r['gain'])
   r['target']=target
   feed(pool,r)
   # permute the accumulated feature-target associations, using past targets only
   prev=logs[i]+log[i][:-1];item=prev[g.integers(len(prev))]
   shuffle[i].update(f[4],item['a'],np.array(item['y']),np.array(item['pred']),item.get('gain',[0,0]))
  if t in (0,45,91,N-1):snap.append(copy.deepcopy([[vars(m) for m in l] for l in ms]))
 cases=list(fresh(s));times={};probes=[]
 for j in (0,24,72,72+N):
  if j==0:obs=[probe9(starting(n,i,parent,36),cases) for i in range(3)]
  elif j==24:
   obs=[]
   for i in range(3):
    q=starting(n,i,parent,36)
    for t in range(36,60):assert record(q,n,t,i)['a']==logs[i][t]['a']
    obs.append(probe9(q,cases))
  elif j==72:obs=[probe9(starting(n,i,parent),cases) for i in range(3)]
  else:obs=[probe9(q,cases) for q in ps]
  probes.append(obs);times[str(j)]={}
  for key in ('bias','actions','reg','mean','att','recall'):
   def value(r):
    if key=='att':return vec(r,'att').mean(0)
    if key=='recall':return np.array([len(set(vec(r,'recall')))])
    return features(r)[key]
   x=np.array([value(z['probes'][0]) for z in d['data']]);y=np.array([value(v) for v in obs])
   times[str(j)][key]=match(x,y)
 return dict(n=n,seed=s,log=log,snap=snap,times=times,probes=probes,llm=len(blocked)),ps,ms
def writeX(folder,n,d,states):
 assert not blocked
 with gzip.open(folder/f'{n}.gz','xb',compresslevel=1) as f:f.write(encode(d))
 for i,p in enumerate(states):
  with (folder/f'{n}-{i}.zip').open('xb') as f:f.write(checkpoint(p))
 put(folder/f'{n}.json',dict(files={k.name:sha(k) for k in folder.glob(f'{n}*')},stamp=sha(root/'PROTOCOL_X.json'),time=time.time(),mem=mem(),llm=len(blocked)))
def readX(folder,n):
 idx=read(folder/f'{n}.json')
 assert not idx['llm'] and idx['stamp']==sha(root/'PROTOCOL_X.json')
 for k,h in idx['files'].items():assert sha(folder/k)==h
 with gzip.open(folder/f'{n}.gz') as f:return json.load(f)
def control():
 check()
 while (root/'PAUSEX').exists():time.sleep(2);check()
 if sum(k.stat().st_size for k in X.rglob('*') if k.is_file())>600*1024**2:raise SystemExit('quota')
def run(folder,fn):
 lock=(root/'X.lock').open('a+b');msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
 cfg=read('PROTOCOL_X.json')
 for k,h in cfg['hash'].items():assert sha(root/k)==h,k
 parent=origin()
 for n,s in zip(cfg['parents'],cfg['seeds']):
  control()
  if (folder/f'{n}.json').exists():readX(folder,n);continue
  start=time.time()
  try:
   d,ps=fn(parent,n,s)[:2]
   writeX(folder,n,d,ps);print(n,round(time.time()-start,2),flush=True)
  except Exception:
   (folder/f'{n}.{time.time_ns()}.failure').write_text(traceback.format_exc());raise
if __name__=='__main__':
 if 'pilot' in sys.argv:
  p=origin();t=time.time()
  d,ps,m=simulate(p,161000,170001,12)
  put('pilotX.json',dict(time=time.time()-t,elapsedSteps=12,example=d['log'][0][0],bytes=len(encode(d))))
 else:run(X,simulate)

