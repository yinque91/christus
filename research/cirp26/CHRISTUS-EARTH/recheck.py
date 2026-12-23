from assessment import summary
from base import *
def audit(name):
 root=DATA/name;orig=np.where(heritage()['mask']);initial=set(200*orig[0]+orig[1])
 err=[];vals={};kept=added=0;div=[]
 for k in range(32):
  p=root/str(k);out=read(p/'paired.json');y=[]
  for j in range(1,5):
   with np.load(p/f'world{j}.npz') as z:y.append(z['z'][:,:3,:52])
  for mode,row in out.items():
   with np.load(p/(mode+'.npz')) as f:
    H=f['testH'];scores=[]
    for i in range(3):
     X=np.column_stack([np.ones(79),H[0,:-1,i]])
     u=np.linalg.solve(X@X.T+.1*np.eye(79),y[0][1:,i])
     scores.append([np.mean((np.column_stack([np.ones(79),H[j,:-1,i]])@X.T@u-y[j][1:,i])**2) for j in range(1,4)])
     if mode=='innovation':
      a=set(200*orig[0]+f['begin'][i])-initial;b=set(200*orig[0]+f['pre'][i])-initial
      assert len(a&b)==row['kept'][i]
      kept+=len(a&b);added+=len(a)
    err.append(np.max(abs(np.array(scores)-row['loss'])))
    vals.setdefault(mode,[]).append(np.mean(scores,axis=0))
  if name=='confirm':
   with np.load(p/'live.npz') as z:div.append(int(sum(z['core.pre'][0]!=z['core.pre'][3])))
 assert max(err)<1e-10
 s={m:np.mean(a,axis=1) for m,a in vals.items()}
 return dict(error=max(err),kept=kept,added=added,twins=div,mean={m:x.mean() for m,x in s.items()},byDomain={m:np.mean(a,axis=0) for m,a in vals.items()},paired={m:summary(x-s['innovation']) for m,x in s.items() if m!='innovation'},raw=vals)
if __name__=='__main__':
 r={k:audit(k) for k in ['innovation','confirm']}
 for k,x in r.items():print(k,{a:b for a,b in x.items() if a!='raw'})
 f=DATA/'replication.json'
 if f.exists():assert json.loads(json.dumps(r,default=lambda x:x.tolist()))==read(f)
 else:dump(f,r)
