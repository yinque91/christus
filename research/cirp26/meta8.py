"""Numerical learned update and equally parameterized direct forecaster."""
import numpy as np
def sig(x):return 1/(1+np.exp(-np.clip(x,-45,45)))
def inputs(e,v):
 # Externally observable descriptor change only. No equality or mechanism labels.
 d=np.diff(v,axis=0,prepend=np.zeros_like(v[:1]))
 return np.concatenate([e[...,None]/2,np.abs(e[...,None])/2,v,d,np.abs(d).mean(-1,keepdims=True)],axis=2)
def init(seed):
 g=np.random.default_rng([seed,81])
 return [g.normal(size=(16,8))*.23,g.normal(size=(9,2))*.2]
def step(W,x,h,l,direct=False):
 a=np.column_stack((x,h,np.ones(len(h))))
 H=np.tanh(a@W[0]);b=np.column_stack((H,np.ones(len(H))))
 u=b@W[1];gate=sig(u)
 z=u[:,0]-u[:,1] if direct else gate[:,0]*l+2*gate[:,1]*x[:,0]*2
 return H,z,(a,b,gate)
def unroll(W,x,direct=False,shuffle=False):
 h=np.zeros((x.shape[1],8));l=np.zeros(len(h));log=[];cache=[]
 for j,u in enumerate(x):
  if shuffle:h=np.roll(h,1,axis=1)
  h,v,c=step(W,u,h,l,direct);cache.append((*c,l));log.append(v);l=v
 return np.array(log),cache
def objective(W,x,target,direct):
 log,c=unroll(W,x,direct);p=sig(log)
 # Future-sensor mixture. Gradient propagates across the entire update sequence.
 yhat=.2+.6*p
 grad=.6*(yhat-target)/(yhat*(1-yhat))*p*(1-p)/target.size
 loss=-np.mean(target*np.log(yhat)+(1-target)*np.log1p(-yhat))
 dh=np.zeros((len(p[0]),8));dl=0.;updates=[np.zeros_like(w) for w in W]
 for j in reversed(range(len(c))):
  a,b,g,l=c[j];dz=grad[j]+dl
  if direct:du=np.column_stack((dz,-dz))
  else:
   du=np.column_stack((dz*l,dz*4*x[j,:,0]))*g*(1-g)
   dl=dz*g[:,0]
  updates[1]+=b.T@du
  dh=(dh+du@W[1][:-1].T)*(1-b[:,:8]**2)
  updates[0]+=a.T@dh
  dh=dh@W[0][7:15].T
 return loss,updates
def train(W,source,direct=False):
 W=[a.copy() for a in W];m=[np.zeros_like(a) for a in W];v=[a.copy() for a in m];curve=[];states=[]
 for j,(x,y) in enumerate(source,1):
  err,grad=objective(W,x,y,direct);curve.append(err)
  for k,G in enumerate(grad):
   m[k]=.9*m[k]+.1*G;v[k]=.999*v[k]+.001*G*G
   W[k]-=.022*(m[k]/(1-.9**j))/(np.sqrt(v[k]/(1-.999**j))+1e-8)
  if j in (1,20,40,80):states.append([a.copy() for a in W])
 return W,curve,states
def evidence(W,e,v,seed):
 # e: signed difference in robust prediction loss of two competing forecasts
 x=inputs(e,v);n=e.shape[1];g=np.random.default_rng([seed,881])
 z={};u={k:np.zeros(n) for k in ['original','decay','bayes','change','random']}
 for k in u:z[k]=[]
 stats=[]
 for i,r in enumerate(e):
  u['original']=.93*u['original']+r
  u['decay']=.75*u['decay']+r
  u['bayes']+=r
  u['random']=u['random']*(g.random(n)>.09)+r
  prior=.05+.9*sig(u['change']);u['change']=np.log(prior/(1-prior))+r
  for k,y in u.items():z[k].append(y.copy())
  stats.append(e[max(i-9,0):i+1].sum(0))
 z['window']=stats
 for k,M in W.items():z[k]=unroll(M,x,k=='plain')[0]
 z['shuffle']=unroll(W['learn'],x,False,True)[0]
 z['short']=np.array([unroll(W['learn'],x[max(0,i-4):i+1])[0][-1] for i in range(len(x))])
 return {k:sig(np.asarray(a)) for k,a in z.items()}

