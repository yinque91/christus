from base8 import *
from meta8 import step
from revision7.revise import menus
def initC(q):
 return dict(h=np.zeros((23,8)),last=np.zeros(2))
def update(q,c,W,d,a,y,uid,legacy=False):
 prior=q.loss.copy();energy=np.log1p(np.sum((d['pred'][a]-y)**2,1)/2)
 # Permutation-equivariant interface. All candidate models see the same mechanism.
 signal=energy.mean()-energy
 v=np.tanh(d['h'][a,1:3]);delta=v-c['last']
 x=np.column_stack((signal/2,abs(signal)/2,np.tile(np.r_[v,delta,np.mean(abs(delta))],(23,1))))
 h,z,t=step(W,x,c['h'],-prior)
 c.update(h=h,last=v);before=len(q.changes);q.feedback(d,a,y,uid)
 if not legacy:
  # remove the common normalizer before applying distinct gates
  carried=-prior+prior.mean()
  g=t[2];losses=-g[:,0]*carried-2*g[:,1]*signal
  q.loss=losses-losses.min()
  q.changes=q.changes[:before]
  if q.loss.argmin()!=prior.argmin():q.changes.append([q.t,int(prior.argmin()),int(q.loss.argmin()),uid])
 return t[2]
def preview(n,N,case,code):
 # Independent scene pool hidden from selector. Each proposal reveals only a current percept.
 x,o,y,latent=render(n,case,5*N,code)
 return x.reshape(N,5,10),y[np.arange(5*N),np.arange(5*N)%5].reshape(N,5,2),np.array(latent).reshape(N,5,2)
def scores(d,mode,q):
 p=d['pred'];w=d['w']
 if mode=='count':return -q.visits.copy()
 if mode=='dispersion':return np.var(p,axis=1).sum(1)
 if mode=='planner':
  # categorical likelihood approximation to expected information gain
  dist=np.sum((p[:,:,None]-p[:,None])**2,axis=3)
  sim=np.exp(-dist/4);sim/=sim.sum(-1,keepdims=True)
  avg=np.einsum('j,ijk->ik',w,sim)
  return np.einsum('j,ijk->i',w,sim*np.log((1.e-12+sim)/(1.e-12+avg[:,None])))
 if mode=='shuffle':
  b=np.roll(w,1);mu=np.einsum('ijk,j->ik',p,b)
  return (((p-mu[:,None])**2).sum(2)*b).sum(1)/(1+q.visits)
 return d['score']
def predicted(q,m,pack,change='full'):
 x,c,y,_=pack
 h=menus(x,np.arange(len(x))%5);o=menus(c,np.arange(len(x))%5)
 def get(z):
  u=z.reshape(-1,20);prior=m.predict(u,'removed' if change=='remove' else 'full').reshape(len(z),5,2)
  if change=='permute':prior=np.roll(prior,1,axis=1)
  return np.array([q.candidates(b,a)['result'] for b,a in zip(prior,z)])
 p=get(h);r=get(o)
 return dict(p=p,y=y,alt=r,mse=loss(p,y),dependence=loss(p,r))
def current(x,last):
 return np.column_stack([x,np.eye(5),np.tile(np.eye(5)[last],(5,1))])
def active(n,m,W,confirm):
 g=np.random.default_rng([n,88]);x,y,truth=preview(n,44,'C',951+confirm)
 # Maintain same length and motor budget. Select initial correlated previews and then variable alternatives.
 xx,yy,tt=preview(n,44,'A',752+confirm)
 mask=g.random((44,5))<(.42 if confirm else .32);mask[:16]=False
 X=np.where(mask[:,:,None],x,xx);Y=np.where(mask[:,:,None],y,yy)
 labels=np.where(mask[:,:,None],truth,tt);violate=labels[:,:,0]!=labels[:,:,1];violate[:,0]=False
 tie=g.random((44,5));paths={};held=render(n,'Z' if confirm else 'H',12,876)
 for mode in ('learn','random','count','dispersion','planner','shuffle','initial','noCore','passive','original'):
  q=Rival(m);c=initC(q);rows=[];first=None;last=0
  for t in range(44):
   h=current(X[t],last);d=q.candidates(m.predict(h),h);score=scores(d,mode,q)
   a=int(np.lexsort((tie[t],score))[-1])
   if mode=='random':a=int(tie[t].argmax())
   if mode=='passive':a=paths['learn']['rows'][t]['a']
   pre=bool(t>=16 and d['w'][0]>.75 and all(r['err']<4 for r in rows[-3:]))
   if mode=='learn' and pre and first is None:first=copy.deepcopy(dict(state=vars(q),rnn=c,t=t,d=d))
   # Matched observation, replace evidence history by flat initial statistics.
   if mode=='learn':
    initial=Rival(m);z=initial.candidates(m.predict(h),h)
    alt=int(np.lexsort((tie[t],z['score']/(1+q.visits)))[-1])
   else:alt=-1
   gates=update(q,c,W['initial' if mode=='initial' else 'learn'],d,a,Y[t,a],str(t),mode=='original')
   rows.append(dict(a=a,pre=pre,score=score,w=d['w'],p=d['result'],y=Y[t,a],err=loss(d['result'][a],Y[t,a]),post=soft(-q.loss),gate=gates.mean(0),alt=alt,hit=bool(violate[t,a])))
   last=a
  paths[mode]=dict(rows=rows,first=first,held=predicted(q,m,held),end=q.snapshot(),rnn=c)
 return dict(x=X,y=Y,labels=labels,tie=tie,paths=paths)
def metrics24(d):
 out={}
 for k,v in d['paths'].items():
  r=v['rows'][16:];eligible=[u for u in r if u['pre']];b=[u for u in eligible if u['hit']]
  out[k]=dict(pre=len(eligible),hits=len(b),rate=np.mean([u['hit'] for u in r]),qualifyingPerWindow=len(b)/28,subsequent=np.mean([u['err'] for u in r]),held=v['held']['mse'],downgrade=sum(u['post'][0]<.5 for u in b),weight=np.mean([u['w'][0] for u in r]),changed=sum(u['alt']>=0 and u['a']!=u['alt'] for u in r))
 return out
def longitudinal(n,m,W,confirm):
 phases='AACCFEDG' if not confirm else 'AACCHFDG'
 # Interference consists of a distinct observation/action coupling. Phase 5 reintroduces the old cue.
 series=[]
 for j,k in enumerate(phases):
  size=72 if j==4 else 24
  x,o,y,truth=render(n,k,size,654+j+confirm*211)
  if j==4:
   y=np.roll(y,1,axis=1)
  if j==5:
   x,o,y,truth=render(n,'A',size,454+confirm)
  series.append((x,y))
 scene=render(n,'C',9,255+confirm);oldscene=render(n,'A',9,267+confirm)
 source=readback(n,m);arms={}
 for arm in ('learn','original','initial'):
  q=copy.deepcopy(source);c=initC(q);rows=[];probes=[]
  for j,(x,y) in enumerate(series):
   for u,frame in enumerate(x):
    h=options(frame,q.last);d=q.candidates(m.predict(h),h)
    a=int(np.argmax(d['score']))
    g=update(q,c,W['initial' if arm=='initial' else 'learn'],d,a,y[u,a],str(q.t),arm=='original')
    rows.append(dict(t=q.t,x=frame,choice=a,p=d['result'],score=d['score'],y=y[u,a],w=d['w'],err=loss(d['result'][a],y[u,a]),gate=g.mean(0)))
    q.last=a
   tests={k:predicted(q,m,scene,k) for k in ('full','remove','permute','restore')}
   assert np.array_equal(tests['full']['p'],tests['restore']['p'])
   tests['old']=predicted(q,m,oldscene)
   probes.append(dict(t=q.t,tests=tests,confidence=soft(-q.loss).max(),mass=soft(-q.loss)[0],pair=q.pair,rnn=copy.deepcopy(c)))
  arms[arm]=dict(log=rows,probes=probes,end=q.snapshot())
 return arms
def metrics26(d):
 out={}
 for a,v in d.items():
  ps=v['probes'];r=[p['tests']['full']['dependence'] for p in ps]
  out[a]=dict(relapse=int(r[5]>r[3]),endRelapse=int(r[-1]>r[3]),loss=ps[-1]['tests']['full']['mse'],oldLoss=ps[-1]['tests']['old']['mse'],forget=int(ps[-1]['tests']['old']['mse']>1.1*ps[1]['tests']['old']['mse']),interference=r[4]-r[3],trajectory={str(i):dict(mass=p['mass'],confidence=p['confidence'],dep=r[i],old=p['tests']['old']['mse'],full=p['tests']['full']['mse'],remove=p['tests']['remove']['mse'],swap=p['tests']['permute']['mse']) for i,p in enumerate(ps)})
 return out
