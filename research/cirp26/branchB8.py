from base8 import *
from minimal8 import Dynamics
def bench8(n,base,confirm):
 p=restore7(n,base);b=copy.deepcopy(p);m=old(n)
 b.bank.active[10:]=False;b.b.core.fill(0)
 source=[(np.asarray(x[:10]),a,np.asarray(y)) for x,a,y in zip(p.bank.x,p.bank.act,p.bank.y)]
 networks={k:Dynamics(n,'ordinary' if k=='F' else 'leaky') for k in 'CDEF'}
 for x,a,y in source:
  for k,h in networks.items():h.accept(x,a,y,k!='E')
 snapshots=[copy.deepcopy({k:vars(v) for k,v in networks.items()})]
 rows=[];g=np.random.default_rng([n,878]);last=p.bank.act[-1]
 reliability=np.ones(3);fusion=np.ones(2)
 for t in range(96):
  dom=(1+confirm) if t>=72 else 0
  lab=Bench(pairid(n),dom,n*123+t);pair=lab.sample()
  o=p.observe(pair,t>=72);other=b.observe(pair,t>=72)
  x=o[1][:10];a=o[5];h=options(x,last);f=lab.apply(a)
  # Every arm receives the same chosen action and the same observed feedback.
  pred={k:v.look(x)[0] for k,v in networks.items()}
  pred['A']=o[4]['pred'];pred['B']=other[4]['pred']
  stack=np.array([pred['C'],m.predict(h),pred['B']])
  pred['G1']=np.einsum('i,ijk->jk',soft(-fusion),stack[:2])
  pred['G']=np.einsum('i,ijk->jk',soft(-reliability),stack)
  # diagnostic proposal readout only; no network is granted control
  prop={k:int(np.argmax(((v-v.mean(0))**2).sum(1))) for k,v in pred.items()}
  truth=np.array([sight(lab.apply(j))[:2]-x[:2] for j in range(5)])
  y=truth[a]
  rows.append(dict(x=x,a=a,truth=truth,pred=pred,proposals=prop,core=p.b.core.copy(),support=o[6],native=o[4]['score'],noCore=other[5],weights=soft(-reliability),reg=p.b.reg.project(),h=networks['C'].h.copy()))
  if t<72:
   p.accept(o,a,f,str(t));b.accept(other,a,f,str(t));b.b.core.fill(0)
   errs=np.log1p(((stack[:,a]-y)**2).sum(1)/2)
   reliability=.93*reliability+errs;fusion=.93*fusion+errs[:2]
  else:
   for q in [p,b]:
    q.b.prepare(pair[1]/255.,learn=False);corestep(q.c,q.b)
   b.b.core.fill(0)
  for k,v in networks.items():v.accept(x,a,y,t<72 and k not in 'DE')
  last=a
  if t in (71,95):snapshots.append(copy.deepcopy({k:vars(v) for k,v in networks.items()}))
 return dict(rows=rows,snapshots=snapshots)
def scoreB(d):
 r=d['rows'];out={}
 for k in r[0]['pred']:
  mse=np.array([loss(np.array(z['pred'][k]),z['truth']) for z in r])
  chosen=[loss(np.array(z['pred'][k])[z['a']],np.array(z['truth'])[z['a']]) for z in r]
  out[k]=dict(early=mse[:24].mean(),late=mse[48:72].mean(),held=mse[72:].mean(),observed=np.mean(chosen[-24:]),proposalDiff=np.mean([z['proposals'][k]!=z['proposals']['A'] for z in r]),nativeCutDiff=np.mean([z['noCore']!=z['a'] for z in r]))
 return out
