from run19 import *
from math import comb
def stats(x):
 x=np.array(x);assert x.shape==(32,) and np.isfinite(x).all()
 a=int(sum(x>1e-12));b=int(sum(x< -1e-12));n=a+b
 p=min(1.,4*sum(comb(n,i) for i in range(min(a,b)+1))/2**n)
 sd=x.std(ddof=1);m=x.mean();u=2.04*sd/np.sqrt(32)
 return dict(mean=m,sd=sd,ci=[m-u,m+u],wins=a,losses=b,p2=p,raw=x)
def assess(a):
 st=stats(a.mean(1));st['domains']=a.mean(0);st['pass']=bool(st['p2']<.05 and st['ci'][0]>0 and min(st['domains'])>0)
 return st
def q(a,s):
 # last three axes time,body,channel
 x=a[...,0];y=a[...,1];den=2*(x*x+y*y).sum(-2)
 return np.divide(((x+s*y)**2).sum(-2),den,out=np.full_like(den,.5),where=den>0)
def analyze():
 results={};probes=[];live=[];loss=[];cf=[];zero=0;onsets=[];sens=[];errs=[]
 for k in range(32):
  rows=[]
  for i in range(8):
   d=path(k,i)
   with np.load(d/'probe.npz') as z:a=z['A'].transpose(2,0,1,3,4)
   zero+=int(np.sum((a**2).sum((2,4))==0))
   rows.append(q(a[1:],1).reshape(2,2,3,3,3))
   g=[]
   for s in S:
    with np.load(d/f'{s}_192_log.npz') as z:
     g.append((z['a'],z['z']))
   assert np.array_equal(g[0][0][:2],g[1][0][:2]) or np.array_equal(g[0][0][0],g[1][0][0])
   onsets.append(np.linalg.norm(g[0][0][0,:,1]))
   sens.append(np.flatnonzero(np.any(g[0][1]!=g[1][1],axis=(1,2)))[0])
  probes.append(rows)
  d=path(k,k%8);u=k%3
  with np.load(d/'live.npz') as z:
   a=z['A'];v=z['B'][...,:3,2:4]
   speed=np.linalg.norm(v,axis=-1).mean((-1,-2))
   live.append([np.stack([q(a[j,j],s).mean(-1),q(a[1-j,j],s).mean(-1),speed[j,j],speed[1-j,j]]) for j,s in enumerate(S)])
  cl=[];lr=[]
  with np.load(d/'replace.npz') as z,np.load(d/'loss.npz') as y:
   for s in S:
    key=str(s);B=z[key+'body'];H=z[key+'h'];A=z[key+'a']
    cl.append([np.linalg.norm(B[0,0,u,2:4]-B[1,0,u,2:4]),np.max(abs(B[2]-B[3])),np.max(abs(H[2]-H[3])),np.linalg.norm(H[0,-1,u]-H[1,-1,u]),np.linalg.norm(A[0,-1,u]-A[1,-1,u]),np.max(abs(H[0,:2]-H[1,:2]))])
    errs.append(y[key+'initialMotorError'])
    with np.load(d/f'{s}_192_log.npz') as f:ref=f['a'][32:160,u,:2]
    act=y[key+'a'][:,u,:2]
    changes=[]
    for p in [slice(0,64),slice(64,128)]:
     def frac(x):return np.sum(x[:,1]**2)/max(1e-18,np.sum(x*x))
     def diff(x):return np.mean(np.diff(x[:,1])**2)
     changes.append([frac(act[p])-frac(ref[p]),diff(act[p])-diff(ref[p]),np.sqrt(np.mean((act[p]-ref[p])**2))])
    lr.append(changes)
  cf.extend(cl);loss.append(np.mean(lr,axis=0))
 x=np.array(probes);results['zero']=zero;results['onset']=[min(onsets),max(onsets),np.unique(sens)]
 for i,t in enumerate((192,256)):
  for j,m in enumerate(['full','weight','edges']):
   # Q minus is exactly 1-Q plus, with symmetric 0.5 convention
   deltas=x[:,:,i,1,j]-x[:,:,i,0,j]
   r=assess(deltas.mean((1,3)));r['match']=.5+.5*r['mean'];r['swap']=.5-.5*r['mean']
   results[m+str(t)]=r
 a=np.mean(live,axis=1)
 for j,name in [(0,'liveQ'),(2,'speed')]:
  r=assess(a[:,j]-a[:,j+1]);r.update(match=a[:,j].mean(),swap=a[:,j+1].mean());results[name]=r
 c=np.array(cf);results['fork']=dict(avg=c.mean(0),maximum=c.max(0),nonzero=(c>1e-12).sum(0),raw=c)
 results['earlyMotor']=dict(maximum=np.max(errs,0),count=(np.array(errs)>1e-12).sum(0))
 for i,v in enumerate(['disconnected','restored']):
  results[v]=[stats(np.array(loss)[:,i,j]) for j in range(3)]
 return results
if __name__=='__main__':
 r=analyze();p=P/'results.json'
 if not p.exists():dump(p,r)
 else:assert read(p)==json.loads(json.dumps(r,default=lambda a:a.tolist()))
 for k,v in r.items():
  if isinstance(v,dict):print(k,{a:b for a,b in v.items() if a!='raw'})
  elif isinstance(v,list):print(k,[(item['mean'],item['wins']) if isinstance(item,dict) else item for item in v])
  else:print(k,v)
