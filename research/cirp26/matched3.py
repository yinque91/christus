"""New post-registration motor-yoked contrast. Uses no probe truth in the actor."""
from run3 import *
from lock3 import validate
from statistics import mean
from analyze3 import awin
def tie(seed,orig,z,condition):
 n=16;tr=make(seed,condition,55100,n*4);features=sense(tr[0]).reshape(n,4,10)
 tests=[make(seed,condition,55101,12,k) for k in (1,2,3)]
 inputs=np.concatenate([t[0] for t in tests]);unseen=sense(inputs)
 energy=np.repeat(tr[1][::4,None],4,1)
 array(z,condition+'/input',pairs=tr[0],energy=energy,tests=inputs,features=features,unseen=unseen)
 rnd=np.random.default_rng([seed,ord(condition),9852])
 r={};motors=[];queries=[]
 for arm in 'AXP':
  p=copy.deepcopy(orig);s=Search(p,'A',features[0]);prior=copy.deepcopy(s);records=[];start=time.process_time()
  for j in range(n):
   x=features[j];sup=project(p.b,x)
   cur=s.select(x,energy[j],0,sup);initial=prior.select(x,energy[j],0,sup)
   slot,command=divmod(cur['choice'],5);blind=int(rnd.integers(4))
   if arm=='A':motors.append(command);queries.append(slot)
   else:
    command=motors[j]
    if arm=='X':slot=blind
    else:slot=int(np.lexsort((sup[:,command],initial['scores'][:,command]))[-1])
   ix=j*4+slot
   row=dict(weights=s.mass.copy(),ix=ix,command=command,offer=cur['scores'],prior=initial['scores'],
        current=cur['pred'],support=sup,old_conflict=cur['spread'],prior_wire=p.b.net.wire.copy(),params=p.b.params())
   after=result(tr,ix,command);note=apply3(p,s,tr[0][ix],x[slot],command,after)
   records.append(dict(**row,post=after,change=note['KL'],vote=note['vote'],out=p.b.params()))
  out=holdout(s,unseen);seconds=time.process_time()-start
  array(z,condition+'/'+arm,**{k:np.array([v[k] for v in records]) for k in records[0]},final=out,last=s.mass)
  truth=np.concatenate([t[2][:,1:] for t in tests])
  r[arm]=dict(error=float(np.mean(np.sum((out[:,2:].reshape(-1,4,2)-truth)**2,axis=2))),cpu=seconds,
      cost=float(sum(energy[j,0,a] for j,a in enumerate(motors))),different=sum(m['ix']%4!=queries[j] for j,m in enumerate(records)))
 array(z,condition+'/truth',truth=truth,latent=tr[3])
 return r
def main():
 validate();folder=ROOT/'matched3';folder.mkdir(exist_ok=True)
 f=(folder/'single.lock').open('a+b');msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
 ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1),0x4000)
 if not (folder/'plan.json').exists():
  write(folder/'plan.json',dict(start=time.time(),sha=digest3(Path(__file__)),parent=digest3(ROOT/'seal3.json'),scope='Exploratory follow-up only. Fresh A-F streams and heldout draws, equal commands in identical order, cost equal across all slots, same calculations. A selects, X random context, P selects context from initial belief (learning still enabled). Compare endpoint RMS and sign counts only.'))
 assert read(folder/'plan.json')['sha']==digest3(Path(__file__))
 state=parents();data=[]
 for seed in read(ROOT/'design3.json')['seeds']:
  budget(folder);done=folder/f'{seed}.json'
  if not done.exists():
   base=recover3(seed,state);path=folder/f'{seed}-{time.time_ns()}.zip'
   with zipfile.ZipFile(path,'x',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
    scores={k:tie(seed,base,z,k) for k in 'ABCDEF'}
   assert not blocked
   write(done,dict(path=path.name,sha=digest3(path),scores=scores,llm=len(blocked)))
  row=read(done);assert digest3(folder/row['path'])==row['sha']
  for v in row['scores'].values():assert len(set(q['cost'] for q in v.values()))==1
  data.append(row['scores'])
 ind={a:[mean(v[a]['error'] for v in rec.values())**.5 for rec in data] for a in 'AXP'}
 rows=[d for rec in data for d in rec.values()]
 res=dict(means={a:mean(ind[a]) for a in ind},tests={a:awin([v-w for v,w in zip(ind['A'],ind[a])]) for a in 'XP'},
    changes={a:sum(row[a]['different'] for row in rows) for a in ind},cost=mean(row['A']['cost'] for row in rows),
    cpu={a:mean(row[a]['cpu'] for row in rows) for a in ind})
 print(res);write(folder/'summary.json',res)
if __name__=='__main__':main()

