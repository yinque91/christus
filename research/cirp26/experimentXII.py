from transferXI import *
from quietXII import Offline
DX=root/'phaseXII';DX.mkdir(exist_ok=True)
def hist(b):
 samples=b['training']+[[r['u'],r['loss']] for r in b['arms']['full']['rows']]
 u,l=map(np.array,zip(*samples))
 assert u.shape==(220,24) and l.shape==(220,3)
 return u,l
def restored(n,i,parent,d):
 p=reload9((D11/f'{n}-{i}.zip').read_bytes(),parent)
 b=d['branches'][i]['arms']['full']
 r=restoreRouter(b['router']);m=recover(b['predictor'],0)
 assert r.n==220 and len(p.bank.ids)==472 and p.c.step_index==5037
 return p,m,r
def silent(u,l,r,budget,local=True,fixed=None):
 a=Offline(u,l,r.W);log=[];states=[a.W.copy()]
 for k in range(budget):
  q=a.tick(local,None if fixed is None else fixed[k])
  log.append(q);states.append(a.W.copy())
 return states,log,a.x
def summarize(s):
 states,log,_=s
 ix=[v['index'] for v in log];moves=np.linalg.norm(np.diff(states,axis=0),axis=(1,2))
 active=moves>1e-10
 ids=[i for i,b in zip(ix,active) if b]
 return dict(offers=sum(i>=0 for i in ix),writes=int(sum(active)),wait=ix.count(-1),distinct=len(set(ids)),net=np.linalg.norm(states[-1]-states[0]),resumed=sum(b and not a for a,b in zip(active,active[1:])),returns=sum(b in ids[:i] and ids[i]!=b for i,b in enumerate(ids[1:])),maxstep=moves.max())
if __name__=='__main__':
 p=origin();sample=[];d=get11(161000)
 for i,b in enumerate(d['branches']):
  q,m,r=restored(161000,i,p,d);u,l=hist(b)
  v=silent(u[:184],l[:184],restoreRouter(b['initial']),24)
  sample.append(summarize(v))
 print(sample);put('pilotXII.json',sample)

