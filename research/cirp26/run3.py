from stress import *
from clone3 import SRC,digest3,read3
from inquiry3 import Search,sense
from scenes3 import make,result
from formation import menu,corestep,sight
from io import BytesIO

def recover3(seed,base):
 name,h=read3(ROOT/'heritage3.json')['seeds'][str(seed)]
 path=SRC/'paired2'/name;assert digest3(path)==h
 with zipfile.ZipFile(path) as z:p=recover(z,base)
 assert len(p.bank.ids)==48 and p.c.step_index==4597
 return p
def budget(folder):
 check()
 if (ROOT/'STOP3').exists():raise SystemExit('STOP3')
 while (ROOT/'PAUSE3').exists():
  check()
  if (ROOT/'STOP3').exists():raise SystemExit('STOP3')
  time.sleep(1)
 if sum(f.stat().st_size for f in folder.iterdir())>1300*1024**2:raise SystemExit('storage limit')
def array(z,k,**d):
 buf=BytesIO();np.savez(buf,**d);z.writestr(k+'.npz',buf.getvalue())
def project(b,features):
 # Use the inherited attention and effector covariance to resolve tied designs.
 u=features[:,0]/96;v=features[:,1]/60
 region=np.minimum(39,(v*5).astype(int)*8+(u*8).astype(int))
 motor=np.tile(np.eye(5),(len(u),1));xy=np.repeat(np.c_[u,v],5,0);xy[::5]=0
 a=np.c_[motor,xy]
 gain=b.attention[region][:,None]
 return np.einsum('ij,jk,ik->i',a,b.world.cov[49:56,49:56],a).reshape(-1,5)*gain
def apply3(p,s,pair,x,a,post,blind=False):
 b=p.b;frozen=s.arm=='H';prior=b.params()
 b.prepare(pair[1]/255.,learn=not frozen)
 movement=sight(post)[:2]-x[:2]
 note=s.feedback(x,a,movement)
 u=copy.deepcopy(b) if frozen else b
 u.learn(menu(x)[a],post/255.,1.,float(np.linalg.norm(movement)))
 if frozen:
  for name in ['body','pred','error','cycle','effort','cost']:setattr(b,name,getattr(u,name))
  assert b.params()==prior
 corestep(p.c,b)
 return note
def holdout(s,x):
 _,_,p,spread,_,pred=s.view(x)
 return np.c_[p,spread,(pred[:,1:]-pred[:,:1]).reshape(len(x),8)]
def episode(z,seed,k,initial,cfg):
 n=cfg['steps'];m=cfg['slate'];size=cfg['probes']
 tr=make(seed,k,1302 if n>3 else 919,n*m)
 dev=make(seed,k,2301 if n>3 else 928,size)
 unseen=[make(seed,k,3551 if n>3 else 937,size,shape) for shape in (1,2,3)]
 val=[dev,*unseen]
 x=sense(tr[0]).reshape(n,m,-1);xt=sense(np.concatenate([w[0] for w in val]))
 array(z,k+'/input',pairs=tr[0],cost=tr[1],features=x,tests=np.concatenate([w[0] for w in val]),test_features=xt)
 forced=[];times={}
 for arm in cfg['arms']:
  p=copy.deepcopy(initial);b=p.b
  s=Search(p,arm,x[0]);path=k+'/'+arm;mem=arm=='G'
  if mem:b.off=(M,)
  rng=np.random.default_rng([seed,ord(k),997])
  test=[];timing=time.process_time()
  logs=[];arrays={};top=[];posteriors=[]
  for t in range(n):
   # Independent readout, no learning and no feedback to proposal generation.
   test.append(holdout(s,xt[:size]))
   offers=tr[1][t*m:(t+1)*m];support=project(b,x[t])
   proposed=s.select(x[t],offers,rng.integers(5*m),support)
   decision=forced[t] if arm in 'CHI' else proposed['choice']
   if arm=='A':forced.append(decision)
   j,a=divmod(decision,5);ix=m*t+j
   top.append(int(s.mass.argmax()));posteriors.append(s.mass.copy())
   # Before the engine returns the selected consequence, freeze all numeric decisions.
   before=b.params()
   for name,v in dict(support=support,**proposed).items():arrays.setdefault(name,[]).append(np.copy(v))
   arrays.setdefault('chosen',[]).append(decision)
   # Only the evaluator knows how to render the unseen outcome.
   after=result(tr,ix,a)
   note=apply3(p,s,tr[0][ix],x[t,j],a,after)
   for name,v in dict(after=after,wire=b.net.wire,latent_state=b.net.z,core=p.c.h,core_c=p.c.c,
    attention=b.attention,recall=b.retrieved,reg=b.reg.project(),**note).items():arrays.setdefault(name,[]).append(np.copy(v))
   logs.append([before,b.params(),len(blocked)])
  final=holdout(s,xt)
  times[arm]=time.process_time()-timing
  array(z,path+'/trace',**arrays,weights=posteriors,top=top,dev=test,final=final,terms=s.terms,cut=s.cut,
     old=s.old,templates=s.templates,key=s.key,offset=s.offset,last=s.mass,hit=s.hit,total=s.total)
  store(z,path+'/hashes',logs)
  if arm=='A':snapshot(z,path+'/end',p.b,p.c);store(z,path+'/history',s.events)
 # No truth file is available to the actor. Separate scored twins.
 array(z,k+'/truth',effects=np.concatenate([q[2] for q in val]),latent=np.concatenate([q[3] for q in val]),
       actions=tr[2],physical=tr[3],motion=tr[5])
 store(z,k+'/cpu',times)
def launch(pilot):
 folder=ROOT/('smoke3' if pilot else 'formal3');folder.mkdir(exist_ok=True)
 lockfile=(ROOT/'phase3.lock').open('a+b');msvcrt.locking(lockfile.fileno(),msvcrt.LK_NBLCK,1)
 assert ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1),0x4000)
 if pilot:cfg=dict(steps=3,arms='ABCDEFGHI',probes=3,slate=4,seeds=[96021],kinds='S')
 else:
  from lock3 import validate
  validate();cfg=read(ROOT/'design3.json')
 base=parents()
 for seed in cfg['seeds']:
  budget(folder);idx=folder/f'{seed}.json'
  if idx.exists():
   d=read(idx);assert digest3(folder/d['file'])==d['sha'] and d['seal']==digest3(ROOT/'seal3.json');continue
  initial=recover3(seed,base);start=time.time();dest=folder/f'{seed}-{time.time_ns()}.zip'
  try:
   with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
    for k in cfg['kinds']:
     budget(folder)
     episode(z,seed,k,initial,cfg)
   assert not blocked
   write(idx,dict(seed=seed,started=start,seconds=time.time()-start,file=dest.name,sha=digest3(dest),size=dest.stat().st_size,
     memory=mem(),llm=len(blocked),seal=None if pilot else digest3(ROOT/'seal3.json')))
   print(seed,dest.stat().st_size,round(time.time()-start,2),flush=True)
  except Exception:
   dest.with_suffix('.error').write_text(traceback.format_exc(),'utf8');raise
if __name__=='__main__':launch('--smoke' in sys.argv)


