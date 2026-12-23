from evaluate import *
from math import comb
def stats(x):
 x=np.array(x);n=len(x);pos=int(sum(x>1e-12));neg=int(sum(x< -1e-12));m=pos+neg
 p=min(1,4*sum(comb(m,i) for i in range(min(pos,neg)+1))/2**m)
 avg=x.mean();sd=x.std(ddof=1);d=(2.04 if n==32 else 2.131)*sd/np.sqrt(n)
 return dict(avg=avg,sd=sd,ci=[avg-d,avg+d],wins=pos,losses=neg,p2=p,dz=avg/sd if sd else 0,raw=x)
def split(x):
 return (x[:,0,...,0]+x[:,1,...,1])/2,(x[:,0,...,1]+x[:,1,...,0])/2
def report():
 scores=[];bodies=[];actions=[];foreign=[]
 for k in range(32):
  p=R/f'probe{k:02}'
  with np.load(p/'score.npz') as z:scores.append(dict(z))
  with np.load(p/'behavior.npz') as z:bodies.append(z['b']);actions.append(z['a'])
  with np.load(p/'other.npz') as z:foreign.append([[z[f'y{s}_{t}'] for s in signs] for t in times[1:]])
 q={m:np.stack([o[m] for o in scores]) for m in scores[0]}
 out={'power':sum(comb(32,i)*.8**i*.2**(32-i) for i in range(23,33))}
 for name,x in q.items():
  if name=='baseline':continue
  # n,train,subject,metric,domain,test
  a,b=split(x);a=a.mean(1);b=b.mean(1)
  base=q['baseline'].mean((1,4))
  r=dict(match=a.mean((0,2)),mismatch=b.mean((0,2)),base=base.mean((0,2)),byDomain=(b-a).mean(0),byDirection=np.stack([x[:,1,...,0]-x[:,0,...,0],x[:,0,...,1]-x[:,1,...,1]]).mean((1,2,4)),delta=stats((b-a)[:,0].mean(1)),sensory=stats((b-a)[:,1].mean(1)),overFrozen=stats((base-a)[:,0].mean(1)))
  if name in ['1536','1920']:
   i=['1536','1920'].index(name);fa,fb=split(np.array(foreign)[:,i])
   own=(fa.mean(1)-a)[:,0].mean(1);r['personal']=stats((own[:16]+own[16:])/2)
   r['foreignMatch']=fa.mean((0,1,3))
   r['foreignMismatch']=fb.mean((0,1,3))
  out[name]=r
 b=np.array(bodies);a=np.array(actions)
 out['behavior']={}
 for name,x in [('energy',b[...,4].mean((4,5))),('displacement',np.linalg.norm(b[:,:,:,:,-1,:,:2]-b[:,:,:,:,0,:,:2],axis=-1).mean(4)),('speed',np.linalg.norm(b[...,2:4],axis=-1).mean((4,5)))]:
  u,v=split(x);out['behavior'][name]=dict(match=u.mean(),mismatch=v.mean(),difference=stats((u-v).mean(1)))
 for name,x in [('velocity',b[...,2:4]),('action',a)]:
  out['behavior'][name]=np.sqrt(np.mean((x[:,0]-x[:,1])**2))
 return out
if __name__=='__main__':
 out=report();p=P/'results.json'
 if not p.exists():dump(p,out)
 else:assert read(p)==json.loads(json.dumps(out,default=lambda x:x.tolist()))
 for m in out:
  if 'delta' in out[m] if isinstance(out[m],dict) else False:
   print(m,out[m]['match'],out[m]['base'],{k:v for k,v in out[m]['delta'].items() if k!='raw'})
