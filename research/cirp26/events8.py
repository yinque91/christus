"""Offline response streams; all latent fields are evaluator-only."""
from base8 import *
from meta8 import inputs,train,init,evidence
def training(seed,steps=80):
 g=np.random.default_rng([seed,882]);T,B=36,64
 for _ in range(steps):
  rate=g.uniform(.0,.15,B);dep=g.uniform(.0,.995,B)
  latent=g.integers(0,2,B);obs=g.integers(0,2,B);v=g.uniform(-1,1,(B,2));e=[];x=[];query=[]
  for j in range(T):
   latent=latent^(g.random(B)<rate)
   repeat=(g.random(B)<dep)&(j>0)
   v=np.where(repeat[:,None],v+g.normal(0,.025,(B,2)),g.uniform(-1,1,(B,2)))
   obs=np.where(repeat,obs,latent^(g.random(B)<.2))
   # next independent action reveals a noisy observable outcome; never the latent bit
   query.append(latent^(g.random(B)<.2));x.append(v);e.append((2*obs-1)*np.log(4))
  yield inputs(np.array(e),np.array(x)),np.array(query)
def fitmeta(n):
 initial=init(n);W={'initial':initial};trace={}
 for k in ('learn','plain'):
  W[k],curve,states=train(initial,training(n),k=='plain')
  trace[k]=dict(curve=curve,snapshots=states)
 return W,trace
def events(n,stage,cases,T,transfer):
 data=[]
 for r,k in enumerate(cases):
  g=np.random.default_rng([n,stage,r,9,transfer]);N=12
  # matched history and initial discrepancy in E23 (same random stream)
  h=np.random.default_rng([n,stage,117,transfer])
  theta=h.integers(2,size=N);s=np.broadcast_to(theta,(T,N)).copy()
  v=g.uniform(-1,1,(T,N,2));p=.8 if not transfer else .73
  if stage==21:
   if k=='F':s[90:]=1-theta
   if k=='D':v[:,:,0]+=np.arange(T)[:,None]%4
  else:
   v[:21]=h.uniform(-1,1,(21,N,2))
   if k in 'BDH':s[20:]=1-theta
   if k=='C':s[20:28]=1-theta
   if k=='E':s[20:]^=(v[20:,:,1]>0)
   if k=='G':s[20:]=g.integers(2,size=s[20:].shape)
   if k=='H':s[65:]=theta
  obs=s^(g.random((T,N))>p)
  if stage==21:
   if k in 'AFH':obs[:90 if k=='F' else T]=obs[0];v[:90 if k=='F' else T]=v[0]
   if k=='H':v[:,:,1]=np.where(np.arange(T)[:,None]%2,1,-1)
   if k=='C':
    for t in range(1,T):
     same=g.random(N)<.92;obs[t,same]=obs[t-1,same];v[t,same]=v[t-1,same]+g.normal(0,.03,(sum(same),2))
   if k=='E':obs[:10]=s[:10]^(g.random((10,N))>.96)
   if k=='F':obs[90:]=s[90:]^(g.random((10,N))>.96)
   if k=='G':obs[90]=1-theta
  else:
   obs[:20]=s[:20]^(h.random((20,N))>p)
   obs[20]=1-theta
   if k=='B':obs[21:26]=s[21:26]
   if k=='F':obs[21:38]=g.integers(2,size=(17,N))
  # two conditional outcome forecasts +2 and -2, observed +/-1.5. Robust VII cost difference.
  y=(2*obs-1)*1.5
  if stage==21 and k=='E':y[:10]*=1.33
  e=np.log1p((y+2)**2/2)-np.log1p((y-2)**2/2)
  probe=s^(g.random(s.shape)>.2)
  data.append(dict(case=k,e=e,v=v,truth=s,observations=y,next=probe))
 return data
def experiment(n,W):
 out={}
 for tag,stage,T,tr in [('evidence',21,100,0),('revision',23,90,0),('transfer',23,90,1)]:
  d=events(n,stage,'ABCDEFGH',T,tr)
  p=evidence(W,np.hstack([r['e'] for r in d]),np.concatenate([r['v'] for r in d],axis=1),n)
  for i,r in enumerate(d):r['posterior']={k:v[:,i*12:(i+1)*12] for k,v in p.items()}
  out[tag]=d
 return out
def score8(r,k):
 y=np.array(r['truth']);p=np.array(r['posterior'][k]);end=10 if len(y)==100 and r['case']=='E' else len(y)
 p=p[:end];y=y[:end];a=(p>=.5)==y
 b=(p-y)**2;correct=np.where(y,p,1-p);future=np.array(r['next'])[:end];pred=.2+.6*p
 t=90 if len(y)==100 and r['case'] in 'FG' else 65 if r['case']=='H' and len(y)==90 else 20 if len(y)==90 else 0
 stable=correct[t:]>.75
 speed=np.mean([next((j+2 for j in range(len(v)-1) if v[j] and v[j+1]),len(v)+1) for v in stable.T])
 return dict(brier=b.mean(),future=np.mean((pred-future)**2),confidence=np.maximum(p,1-p).mean(),final=np.maximum(p[-1],1-p[-1]).mean(),tail=b[-10:].mean(),correct=a.mean(),retention=a[t:].mean(),falseFlip=np.mean((correct[t:]<.25).any(0)),speed=speed,total=b.sum(0).mean(),ece=sum(abs(((p-y)*(np.minimum((p*10).astype(int),9)==j)).mean()) for j in range(10)),high=(correct<.1).mean(),initialMiss=b[t].mean(),after=b[t:].mean())
def metrics(data):
 result={}
 for tag,d in data.items():
  res={}
  for k in d[0]['posterior']:
   r={v['case']:score8(v,k) for v in d}
   for key,group in ([('echo','ACH'),('fresh','BD')] if tag=='evidence' else [('correct','BDH'),('preserve','AF'),('all','ABCDEFGH')]):
    r[key]={j:np.mean([r[a][j] for a in group]) for j in r['A']}
   res[k]=r
  result[tag]=res
 return result
