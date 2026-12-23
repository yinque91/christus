from base7 import *
from revision7.learner import soft
def audit(n):
 d=fetch('confirm',n);prev=[];keys=[];initial=np.r_[0.,np.full(22,np.log(145.))];q=initial.copy();allrows=[]
 for j,h in enumerate(d['rows']):
  assert np.allclose(soft(-q),h['d']['w'])
  a=h['chosen']['full'];x=np.array(h['x'][a]);y=np.array(h['outcome'])
  pred=np.array(h['d']['pred'][a]);e=np.log1p(((pred-y)**2).sum(1)/2);k=np.r_[x,y].round(8).tobytes()
  if h['pre'] and h['flags'][a]:
   hist=np.asarray(prev);f=.93**np.arange(j-1,-1,-1)
   base=initial*.93**j+f@hist;assert np.allclose(q,base-base.min())
   w=soft(-q);raw=q*.93+e;v=soft(-raw)
   def switch(cost):
    u=soft(-cost);return [u[0],u.argmax(),np.linalg.norm((u-w)@pred)]
   nxt=d['rows'][j+1] if j<47 else None
   future=None
   if nxt:
    assert np.allclose(v,nxt['d']['w'])
    P=np.array(nxt['d']['pred']);act=nxt['chosen']['full'];counts=np.bincount([t['chosen']['full'] for t in d['rows'][:j+1]],minlength=5)
    def pick(b):
     z=np.einsum('aij,i->aj',P,b)
     score=(((P-z[:,None])**2).sum(2)*b).sum(1)/(1+counts)
     return int(np.lexsort((nxt['tie'],score))[-1])
    assert pick(v)==act
    future=dict(actual=act,fixed=pick(w),prediction=v@P[act],prior=w@P[act],observed=nxt['outcome'])
   unique=np.array([keys.index(z)==i for i,z in enumerate(keys)])
   pattern=[(t['chosen']['full'],tuple(np.rint(t['outcome']).astype(int))) for t in d['rows'][:j]]
   coarse=np.array([pattern.index(z)==i for i,z in enumerate(pattern)])
   # Per-event counterfactuals hold earlier forecasts and chosen data fixed.
   cf=dict(noHistory=switch(e),noPrior=switch(raw-initial*.93**(j+1)),meanPast=switch((q*.93)/f.sum()+e),exact=switch(raw-.93*(f[~unique]@hist[~unique])),coarse=switch(raw-.93*(f[~coarse]@hist[~coarse])),window=switch(.93*(f[-5:]@hist[-5:])+e),noDecay=switch(initial+hist.sum(0)+e),faster=switch(.5*q+e),priorOnly=switch(.93*q),plainSquared=switch(.93*q+np.expm1(e)))
   noclip=np.exp(-(raw-raw.min()));noclip/=noclip.sum()
   allrows.append(dict(n=n,j=j,history=base,pre=q,energy=e,forecast=pred,y=y,action=a,weightedN=f.sum(),kish=f.sum()**2/(f@f),duplicates=int((~unique).sum()),coarse=int((~coarse).sum()),logBefore=q[1:]-q[0],logAfter=raw[1:]-raw[0],single=e[1:]-e[0],raw=raw,shift=raw.min(),denom=np.exp(np.clip(raw.min()-raw,-60,0)).sum(),w=w,v=v,clip=int(np.sum(raw-raw.min()>60)),precision=max(abs(v-noclip)),fp32=abs(float(soft(-raw.astype('float32'))[0])-v[0]),cf=cf,next=future))
  q=.93*q+e;q-=q.min();prev.append(e);keys.append(k)
 return allrows
if __name__=='__main__':
 a=sum([audit(n) for n in range(144000,144032)],[]);assert len(a)==82
 for u,r in zip(a,read('CREDIT_VII.json')['rows']):
  assert u['n']==r['seed'] and u['j']==r['j'] and abs(u['v'][0]-r['following'])<1e-12
 summary={k:[np.mean([v[k] for v in a]),np.max([v[k] for v in a])] for k in ('kish','weightedN','duplicates','coarse','clip','precision','fp32')}
 comp={k:dict(best=sum(int(r['cf'][k][1]==0) for r in a),mass=np.mean([r['cf'][k][0] for r in a])) for k in a[0]['cf']}
 case=a[0];print(summary,comp,case['n'],case['j'],case['w'][0],case['v'][0],case['energy'][0],min(case['logBefore']),min(case['logAfter']),sum(r['next'] is not None and r['next']['actual']!=r['next']['fixed'] for r in a))
 put('CIRP15-A/E20.json',dict(summary=summary,cf=comp,rows=a))
