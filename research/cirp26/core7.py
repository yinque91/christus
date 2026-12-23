"""Matched interventions on the inherited Phase VI practice interface."""
from base7 import *
from formation import menu
from mechanisms import pad
def batch7(n):
 rng=np.random.default_rng([n,70]);rows=[]
 for j in range(42):
  b=Bench(pairid(n),0 if j<30 else 2,n*1000+j)
  pair=b.sample()
  # independently drifting control relation, hidden from all policies
  effect=b.truth['effects']
  if j>=6:effect=b.table*(1 if b.truth['p'][0]>48 else -1)
  out=np.stack([draw(b.truth['p']+b.truth['free']+x,*b.args) for x in effect])
  rows.append([pair,out])
 return rows
def coretrial(n,base):
 start=restore7(n,base);donor=restore7(n+1,base);m=old(n)
 stream=batch7(n);runs={}
 for arm in 'ABCDEFGHIJ':
  p=copy.deepcopy(start);b=p.b;source=copy.deepcopy(donor)
  rng=np.random.default_rng([n,710]);noise=np.random.default_rng([n,711])
  init=b.core.copy();logs=[];hist=[];ys=[];last=p.bank.act[-1];design=[]
  if arm=='G':p.bank.active[10:]=False
  for i,(pair,out) in enumerate(stream):
   test=i>=30
   if i==30:
    frozen=b.core.copy();revised=Graph(np.vstack([m.x*m.scale+m.mu,hist]),np.vstack([m.y,ys]),n)
   if arm=='B' and test:b.core=frozen.copy()
   if arm=='C':b.core=init.copy()
   if arm in 'DG':b.core=np.zeros_like(init)
   if arm=='E':
    rv=noise.normal(size=8);b.core=rv*np.linalg.norm(b.core)/np.linalg.norm(rv)
   if arm=='F':b.core=source.b.core.copy()
   x=sense(pair[None])[0]
   actions=options(x,last);truth=np.stack([sight(v)[:2]-x[:2] for v in out])
   orig=m.predict(actions);estimate=revised.predict(actions) if test else orig
   # All arms get the same optional direct sensorimotor probe as a shadow.
   # H uses only SM-CTRN and common input adapter, with an action-indexed ridge head.
   c=copy.deepcopy(p.c);c.step(pad(np.r_[tiles(pair[1]/255.),x],69))
   h=np.r_[1,c.h];mat=(np.eye(5)[:,:,None]*h).reshape(5,-1)
   if design:
    X=np.array(design);inv=np.linalg.inv(np.eye(len(X))+X@X.T)
    prod=mat@X.T;direct=prod@inv@np.array(ys);variance=(mat*mat).sum(1)-(prod@inv*prod).sum(1)
   else:direct=np.zeros((5,2));variance=np.ones(5)
   obs=p.observe(pair,test);net,u,v,opts,ind,chosen,support=obs
   score=ind['score'];rnd=rng.random(5)
   if arm=='G':chosen=int(np.lexsort((rnd,score))[-1])
   if arm=='H':
    chosen=int(np.lexsort((rnd,variance))[-1]);estimate=direct;score=variance
   if arm=='I':chosen=int(np.argmax(rnd));score=rnd
   log=dict(x=x,chosen=chosen,truth=truth,pred=estimate,prior=orig,ind=ind['pred'],direct=direct,score=score,support=support,core=b.core.copy(),z=net.net.z.copy(),state=net.reg.project(),memory=net.retrieved,attention=net.attention,params=b.params(),menu=opts)
   logs.append(log)
   if not test:
    hist.append(actions[chosen]);ys.append(truth[chosen]);design.append(mat[chosen])
    p.accept(obs,chosen,out[chosen],str(i))
    if arm=='F':source.accept(source.observe(pair),chosen,out[chosen],str(i))
   else:
    # Unlabelled recurrent inference only, no outcome learning.
    prev=b.params();b.prepare(pair[1]/255.,learn=False);corestep(p.c,b)
    if arm=='F':source.b.prepare(pair[1]/255.,learn=False);corestep(source.c,source.b)
    assert prev==b.params()
   if arm=='H':p.c=c
   last=chosen
  runs[arm]=dict(rows=logs,nodes=revised.nodes if arm!='H' else [],head=revised.coef['full'] if arm!='H' else np.array(design),ys=ys)
 assert encode(runs['J'])==encode(runs['A'])
 return runs
def metric14(d):
 out={}
 for a,h in d.items():
  r=h['rows']
  def mse(k,start,end):
   return np.mean([(np.array(t[k])-np.array(t['truth']))**2 for t in r[start:end]])
  out[a]=dict(test=mse('pred',30,42),induction=mse('ind',30,42),before=mse('prior',30,42),gain=mse('prior',30,42)-mse('pred',30,42),direct=mse('direct',30,42),early=mse('ind',6,14),late=mse('ind',22,30),nodes=len(h['nodes']),changed=int(h['nodes']!=d['A']['nodes']),trainFlips=np.mean([t['chosen']!=u['chosen'] for t,u in zip(r[:30],d['A']['rows'])]),flips=np.mean([t['chosen']!=u['chosen'] for t,u in zip(r[30:],d['A']['rows'][30:])]))
 return out
if __name__=='__main__':
 file='core_protocol7.json';cal=[140003,140004]
 if 'freeze' in sys.argv:
  pil=[metric14(fetch('core',n)) for n in cal]
  freeze7(file,['core7.py','formation.py','practice6.py','units6.py','mechanisms.py','study.py','brain10.py'],dict(seeds=list(range(141024,141056)),pilot=cal,calibration=pil,arms='A full B inference freeze C train+inference freeze D zero E same norm random F other branch same original identity G sensory downstream H core plus generic ridge I no selection heuristic J original restored',primary='C-A held all-action MSE, positive full better. 30 new events (6 old,24 shifted), 12 frozen held. Freeze feedback port. Same 32 historical states, G raw channels; H direct probe from new observations.'))
 else:
  base=parents();pilot='pilot' in sys.argv
  runset('core',cal if pilot else verify7(file)['seeds'],lambda n:coretrial(n,base),None if pilot else file)

