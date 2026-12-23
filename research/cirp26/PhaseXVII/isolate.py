from analysis17 import *
def calc():
 c=Development([0]).core;post=c.post*200
 a=[];b=[];scores=[]
 def diff(w,e):
  t=[np.bincount((post+i).ravel(),minlength=40000) for i in e]
  return (w[1]-w[0]).mean(0),(t[1]-t[0])/3
 for k in range(32):
  w,e=map(np.array,zip(*[resident(k,s,1536) for s in signs]))
  a.append(diff(w,e))
  with np.load(R/'equal'/f'{k}.npz') as z:
   b.append(diff(z['W'],z['E']));scores.append(z['scores'])
 m,n=split(np.stack(scores)[:,:,:,0]);delta=stats((n-m).mean((1,2)))
 r=dict(delta=delta,domains=(n-m).mean((0,1)))
 rng=np.random.default_rng(241788)
 # Permute direction jointly across each train/test pair, recomputing leave-world-out margins.
 signs0=rng.choice([-1.,1.],(10000,32))
 for j,label in enumerate(['weight','edge']):
  A=np.stack([i[j] for i in a]);B=np.stack([i[j] for i in b])
  mat=B@A.T;np.fill_diagonal(mat,0)
  positive=int((mat.sum(1)>1e-10).sum())
  sim=((signs0@mat.T)*signs0>1e-10).sum(1)
  r[label]=dict(positive=positive,permP=float((1+sum(sim>=positive))/10001))
 return r
if __name__=='__main__':
 r=calc();p=P/'isolated.json'
 if not p.exists():dump(p,r)
 else:assert read(p)==json.loads(json.dumps(r,default=lambda x:x.tolist()))
 print(r['edge'],r['weight'],r['domains'],{a:b for a,b in r['delta'].items() if a!='raw'})
