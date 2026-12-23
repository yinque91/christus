"""Independent secondary falsification probe. Same frozen mechanism, fresh scenes."""
from run7 import *
from revision7.scenes import render
from revision7.revise import menus
from analyze7 import stat,sign
def trial(n):
 g=np.random.default_rng([n,9892]);m=old(n);x,c,y,z=render(n,'A',240,1234)
 x1,c1,y1,z1=render(n,'C',240,1235)
 mask=(np.arange(240)>=80)&(g.random(240)<.25)
 x[mask]=x1[mask];y[mask]=y1[mask]
 # Motor identities are assigned independently of conflict.
 labels=np.where(mask[:,None],np.array(z1),np.array(z));flags=(labels[:,0]!=labels[:,1]).reshape(48,5)
 x=x.reshape(48,5,-1);y=y[np.arange(240),np.arange(240)%5].reshape(48,5,2)
 paths={};rnd=g.random((48,5));tests=[probe(n,k,m,6543) for k in 'AC']
 for policy in ('full','random','count'):
  q=Rival(m);last=0;tr=[];first=None
  for i in range(48):
   h=np.column_stack([x[i],np.eye(5),np.tile(np.eye(5)[last],(5,1))])
   d=q.candidates(m.predict(h),h);scores=d['score'] if policy=='full' else -q.visits if policy=='count' else rnd[i]
   a=int(np.lexsort((rnd[i],scores))[-1]);obs=y[i,a]
   successful=i>=16 and max(u['mse'] for u in tr[-3:])<4 and d['w'][0]>.75
   if successful and first is None:first=[i,copy.deepcopy(q.snapshot()),q.cells.copy()]
   tr.append(dict(a=a,p=d['result'],scores=scores.copy(),w=d['w'],actual=obs,mse=loss(d['result'][a],obs),pre=bool(successful)))
   q.feedback(d,a,obs,str(i));last=a
  paths[policy]=dict(log=tr,first=first,test=[evaluate(q,e) for e in tests])
 return dict(x=x,y=y,flags=flags,rnd=rnd,paths=paths)
def summary(d):
 out={}
 for k,v in d['paths'].items():
  r=v['log'];idx=np.flatnonzero([a['pre'] for a in r])
  flags=np.array(d['flags']);chosen=np.array([flags[j,a['a']] and a['a']!=0 for j,a in enumerate(r)])
  chance=flags[:,1:].sum(1)/5
  out[k]=dict(hit=chosen[16:].mean(),chance=chance[16:].mean(),pre=len(idx),seen=chosen[idx].sum(),lift=(chosen[idx]-chance[idx]).sum(),old=v['test'][0]['mse'],conflict=v['test'][1]['mse'])
 return out
if __name__=='__main__':
 file='boundary_protocol7.json'
 if 'freeze' in sys.argv:
  freeze7(file,['boundary7.py','revision7/learner.py','revision7/scenes.py','revision7/revise.py','PROTOCOL_VII.json'],dict(seeds=list(range(143008,143040)),type='Post hoc new independently seeded held diagnostic after primary results, 16 ordinary+32 mixed opportunities. Each motor gets an independently rendered preview, 25% drawn from uncorrelated domain in mixed period. Only evaluator observes violation. Positive if old mass>.75 and last 3 mse<4 followed by nonzero action inducing contradiction. Compare observed minus random chance summed per seed incl zero eligibility. Also whole-window vs count. Descriptive only.'))
 else:
  cfg=verify7(file);runset('boundary',cfg['seeds'],trial,file)
  r=[summary(fetch('boundary',n)) for n in cfg['seeds']]
  z=dict(summary=stat(r),rows=r,lift=sign([a['full']['lift'] for a in r]),count=sign([a['full']['hit']-a['count']['hit'] for a in r]))
  put('BOUNDARY_VII.json',z);print(z['summary']['full'],z['lift'],z['count'])

