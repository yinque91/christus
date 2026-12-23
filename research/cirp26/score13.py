from run13 import *
from evaluate9 import stats
from itertools import groupby
ops='REST PAUSE CONTINUE RECALL REEVALUATE QUERY PROBE PRACTICE'.split()
def profile(e):return np.array([sum(x[0]==k for x in e)/len(e) for k in ops])
def metrics(data,a,y,ref):
 p,m,r,u,l,H,A=data;e=a['events'];N=len(e)
 picked=(u@a['W']).argmin(1);pre=(u@r.W).argmin(1)
 loss=lambda k:l[np.arange(len(k)),k].mean()
 last={};gaps=[];pauses=[];again=0;other=0;lag=0;linked=0;old=0;repeat=0;lastQ=None
 for t,x in enumerate(e):
  if not active(x):lag+=1;continue
  if lag:pauses.append(lag)
  if x[0]=='QUERY':lastQ=x[1]
  if mem(x):
   j=x[1]
   if lag and last:
    if j==max(last,key=last.get):again+=1
    else:other+=1
   if j in last:
    gaps.append(t-last[j])
    if t-last[j]>=32 and x[6]>0:repeat+=1
   if lastQ is not None:
    b,c=pairs[lastQ];linked+=int(l[j,b]!=l[j,c])
   last[j]=t;old+=int(j<184)
  lag=0
 dy=np.diff(y,axis=0);dn=np.linalg.norm(dy,axis=1)
 names=[x[0] for x in e]
 return dict(**Counter({k:names.count(k) for k in ops}),active=sum(map(active,e))/N,resume=len(resumes(e)),longResume=sum(j>=8 for j in pauses),maxPause=max(pauses+[lag]),same=again,other=other,
 distinct=len(last),old=old,short=sum(g<8 for g in gaps),medium=sum(8<=g<32 for g in gaps),late=sum(g>=32 for g in gaps),lateWrite=repeat,related=linked,
 revision=int(sum(pre!=picked)),risk=loss(picked),gain=loss(pre)-loss(picked),diff=sum(x[:2]!=b[:2] for x,b in zip(e,ref)),switch=sum(x[0]!=b[0] for x,b in zip(e[1:],e)),
 path=dn.sum(),tail=dn[-32:].mean(),jump=dn.max(),alignment=(dy[:-1]*dy[1:]).sum()/max(1e-20,(dn[:-1]*dn[1:]).sum()),movement=np.linalg.norm(y[-1]-y[0]),request=len(a['requests']),queryLink=sum(v[-1]!=None for v in a['requests']))
def practice(v):
 if v is None:return {}
 avg=lambda rows:np.mean([r['loss'] for r in rows])
 out={'before':avg(v['before'])}
 for k in ('own','random','fixed','assigned'):
  x=v[k];out[k]=avg(x['after']);out[k+'Gain']=out['before']-out[k]
  out[k+'Disagreement']=np.var(np.array(x['pred'])[:,x['action']],axis=0).sum()
  out[k+'Change']=sum(b['k']!=a['k'] for b,a in zip(v['before'],x['after']))
 return out
def summary(arr,mult=1):
 a=np.array(arr,float);sd=a.std(ddof=1)
 return dict(**stats(a,mult),sd=sd,dz=a.mean()/sd if sd>1e-14 else None)
def analyze():
 lock,cfg,parent=startup();rows=[];means=[];contrasts=[]
 for n,s in zip(cfg['parents'],cfg['seeds']):
  coreGuard();pop=subject(n,parent);rec=load13('rest',n)['logs'];test=load13('probe',n)
  group=[]
  for i,d in enumerate(pop):
   z=rec[i];e=z['A']['events'];m={}
   with np.load(Z13/f'track-{n}-{i}.npz') as h:
    for k in modes:m[k]=metrics(d,z[k],h[k].astype(float),e)
    for k in ('I','noReturn','core','G','decay'):m['A']['distance'+k]=np.linalg.norm(h['A_terminal']-h[k+'_terminal'])
   x=profile(e[:96]);dist=[np.linalg.norm(x-profile(q['A']['events'][96:])) for q in rec]
   m['A']['individual']=(sum(dist)-dist[i])/2-dist[i]
   t=practice(test[i]);m['A']['test']=t.get('random',0)-t.get('own',0)
   group.append(m);rows.append(dict(n=n,s=s,i=i,m=m,t=t))
  b={k:{f:np.mean([q[k][f] for q in group]) for f in group[0][k]} for k in modes}
  a=b['A'];means.append(b);contrasts.append([a['active']-b['B']['active'],a['resume']-b['B']['resume'],a['revision']-b['I']['revision'],b['E']['risk']-a['risk'],a['late']-b['F']['late'],a['test']])
 return dict(rows=rows,groups=means,contrasts=contrasts,primary=[summary(v,6) for v in zip(*contrasts)],byArm={k:{f:summary([g[k][f] for g in means]) for f in means[0][k]} for k in modes})
if __name__=='__main__':
 a=analyze();put('RESULTS_XIII.json',a);print(a['primary'])
