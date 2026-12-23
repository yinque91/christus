"""Associative output port on the inherited SparseModularCTRN. No clock, task prompt or random variable enters the port."""
import experimentXII
from restXII import *
from pathlib import Path
Z13=root/'traces13';Z13.mkdir(exist_ok=True)
def codes(c):return c.h.reshape(8,-1).mean(1)
def projection(x,h):
 x=x-x.mean(0)
 return x@np.linalg.solve(x.T@x+np.eye(x.shape[1]),x.T@h)
def subject(n,p):
 a=get11(n);b=load12('wake',n)
 rows=[]
 for i,trial in enumerate(b['trials']):
  q=reload9((DX/f'end-{n}-{i}.zip').read_bytes(),p)
  assert q.c.step_index==5061 and len(q.bank.ids)==496
  w=trial['live']['active'];r=restoreRouter(w['router']);m=recover(w['predictor'],0)
  u,l=hist(a['branches'][i])
  u=np.vstack([u,vec(w['rows'],'u')]);l=np.vstack([l,vec(w['rows'],'loss')])
  assert r.n==len(u)==244
  H=np.asarray(q.bank.x)[-len(u):,10:18]
  A=np.array(q.bank.act[-len(u):])
  assert np.allclose(H[-1],w['rows'][-1]['x'][10:18])
  rows.append((q,m,r,u,l,H,A))
 return rows
pairs=[(0,1),(0,2),(1,2)]
class Port:
 def __init__(self,data,order=None):
  q,m,r,u,l,H,A=data
  self.u=u;self.l=l;self.h=H;self.actions=A
  delta=H-H.mean(0)
  observed=np.eye(5)[A]
  self.step=u@r.P.T;self.step/=1+np.sum(self.step*u,axis=1)[:,None]
  self.neutral=copy.deepcopy(q.c)
  for _ in range(256):self.neutral.step()
  self.base=codes(self.neutral)
  # Core-state dictionaries indexed only by observed numerical properties.
  ix=np.arange(len(u)) if order is None else order
  context=projection(u,delta)
  displacement=H[ix][1:]-H[ix][:-1]
  self.transition=np.linalg.solve(delta[ix][:-1].T@delta[ix][:-1]+np.eye(8)/len(u),delta[ix][:-1].T@displacement)
  self.keys=delta
  self.revise=projection(l-u@r.W,delta)
  self.contrast=np.stack([(l[:,j]-l[:,k]) for j,k in pairs],axis=1)
  self.ask=projection(self.contrast,delta)
  self.check=projection(np.column_stack((observed,self.contrast)),delta)
  self.act=np.array([delta[A==j].mean(0) if np.any(A==j) else np.zeros(8) for j in range(5)])
  self.context=context;self.mean=H.mean(0)
  # Compress the learned conflict associations into one address per pair.
  self.questions=np.array([np.linalg.lstsq(self.contrast[:,j:j+1],delta,rcond=None)[0][0] for j in range(3)])
  self.tags=['REST','PAUSE','CONTINUE']+['RECALL']*len(u)+['REEVALUATE']*len(u)+['QUERY']*3+['PROBE']*5+['PRACTICE']*5
  self.items=np.r_[[-1]*3,np.arange(len(u)),np.arange(len(u)),np.arange(3),np.arange(5),np.arange(5)]
  self.probes=np.stack([self.check[A==j].mean(0) if np.any(A==j) else np.zeros(8) for j in range(5)])
  self.dictionary=np.vstack((np.zeros((3,8)),self.keys,self.revise,self.questions,self.probes,self.act))
  self.norm=(self.dictionary**2).sum(1)
 def select(self,c,trace,query):
  x=codes(c)-self.base
  scores=2*self.dictionary@x-self.norm
  for j,key in enumerate((trace,trace+trace@self.transition),1):
   scores[j]=key@(2*x-key)
  if query is not None:
   # A sustained contrast participates in the same competition, without a target memory ID.
   drive=self.questions[query]
   scores+=2*self.dictionary@drive
  pick=int(scores.argmax())
  return self.tags[pick],int(self.items[pick]),scores
def feedback(c,key):
 # Adjoint of existing input projection. No pixels or external event.
 return c.U.T@np.repeat(key,25)
def setup(data,port):
 q,m,r,*_=data
 return copy.deepcopy(q.c),r.W.copy(),codes(q.c)-port.base,None,None
def roll(data,port,N,mode,seed,donor=None,mask=None,initial=None):
 c,W,trace,query,drive=setup(data,port) if initial is None else initial
 if mode=='G' and initial is None:
  c.h=donor.h.copy();c.c=donor.c.copy()
 g=np.random.default_rng(seed);counts=np.zeros(len(port.u),int);log=[];traj=[];requests=[];actions=[]
 for t in range(N):
  traj.append(np.r_[c.h,c.c])
  if mode=='decay':
   c.h+=c.dt/c.tau*(port.neutral.h-c.h);c.c+=c.dt/c.concept_tau*(port.neutral.c-c.c);c.step_index+=1
  elif mode not in ('B','H','off'):c.step(drive)
  drive=None
  if mode=='noise':c.h=g.permutation(c.h);c.c=g.permutation(c.c)
  op,j,s=port.select(c,trace,query)
  proposed=(op,j)
  if mode in ('off','H','core'):op,j='REST',-1
  if mode=='D' and op in ('RECALL','REEVALUATE'):op,j='PAUSE',-1
  if mode=='noQ' and op=='QUERY':op,j='PAUSE',-1
  if mask is not None:
   if not mask[t]:op,j='PAUSE',-1
   elif op in ('REST','PAUSE'):op,j='CONTINUE',-1
  key=None;delta=None
  if op in ('RECALL','REEVALUATE'):
   if mode=='E':j=int(g.integers(len(counts)))
   elif mode=='recent':j=len(counts)-1
   elif mode=='freq':j=int(np.argmax(counts))
   elif mode=='error':j=int(port.l.mean(1).argmax())
   counts[j]+=1;key=port.keys[j].copy()
   if op=='REEVALUATE':
    d=port.l[j]-port.u[j]@W
    delta=np.outer(port.step[j],d);W+=delta
  if op=='QUERY':
   query=j;key=port.questions[j]
  if op=='CONTINUE':key=trace+trace@port.transition
  if op in ('PRACTICE','PROBE'):requests.append([t,op,j,query])
  if key is not None:
   if mode!='C':trace=key.copy()
   if mode!='I' and mode!='B' and (mode!='noReturn' or op not in ('RECALL','REEVALUATE')):drive=feedback(c,key)
  if mode=='H':
   # independent legacy path handled separately
   pass
  actions.append((op,j))
  log.append([op,j,query,proposed[0],proposed[1],float(s.max()),float(np.linalg.norm(delta)) if delta is not None else 0.])
 traj.append(np.r_[c.h,c.c])
 return dict(events=log,requests=requests,trace=trace,W=W,query=query,drive=drive,step=c.step_index,faults=c.faults),np.array(traj)




