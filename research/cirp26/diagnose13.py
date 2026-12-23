"""Exploratory, post-registration. Interventions on revision, not used by the formal arms."""
from run13 import *
def checkwrites(data,log):
 p,m,r,u,l,H,A=data
 weights=u@r.P.T;weights/=1+np.sum(weights*u,axis=1)[:,None]
 e=log['A']['events'];last={};late=set();slots=[]
 for t,x in enumerate(e):
  if mem(x):
   j=x[1]
   if t-last.get(j,t)>=32:late.add(t)
   last[j]=t
  if x[0]=='REEVALUATE':slots.append(t)
 def replay(drop):
  W=r.W.copy()
  for t in slots:
   if t in drop:continue
   j=e[t][1]
   W+=np.outer(weights[j],l[j]-u[j]@W)
  return W
 def choice(W):return (u@W).argmin(1)
 def loss(W):return l[np.arange(len(l)),choice(W)].mean()
 W=replay(set());assert np.array_equal(W,log['A']['W'])
 unique=list({e[t][1]:t for t in reversed(slots)}.values())
 first=replay(set(slots)-set(unique));delay=replay(late)
 q=[(t,x[1]) for t,x in enumerate(e) if x[0]=='QUERY']
 ids=[x[:2] for x in e]
 periodic=[k for k in range(1,17) if ids[-64:-k]==ids[-64+k:]]
 return dict(writes=len(slots),unique=len(unique),base=loss(r.W),own=loss(W),first=loss(first),dropLate=loss(delay),late=sorted(late),lateFlip=int(sum(choice(delay)!=choice(W))),period=min(periodic,default=0),query=q,queryImpact=int(sum(choice(W)!=choice(log['noQ']['W']))),requestsWithoutQ=len(log['noQ']['requests']),requestChanged=log['A']['requests']!=log['noReturn']['requests'],swap=log['A']['events']!=log['G']['events'],sameLossHistory=len(set(port[1] for port in e if mem(port))))
if __name__=='__main__':
 lock,cfg,parent=startup();out=[]
 for n in cfg['parents']:
  coreGuard()
  for i,(d,z) in enumerate(zip(subject(n,parent),load13('rest',n)['logs'])):
   out.append(dict(n=n,i=i,**checkwrites(d,z)))
 put('DIAGNOSIS_XIII.json',out)
