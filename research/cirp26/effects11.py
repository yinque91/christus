"""Model disagreement on action contrasts; numerical probes only."""
from runtime10 import *
from migrate10 import load as read_json
cfg=read_json(ROOT/'design11.json')
D11=ROOT/'runs'/'effects11'
def logged(folder):
 events=list(map(json.loads,(folder/'events.jsonl').read_bytes().splitlines()))
 if len(events)%2:raise ValueError('unpaired')
 for d,r in zip(events[::2],events[1::2]):
  assert d['id']==r['id'] and d['event']=='decision' and r['event']=='result'
  for f,h in [(d['image'],d['sha']),(r['after'],r['sha']),(d['state'],d['parameters']),(r['model'],r['parameters']),(d['packets'],d['wire'])]:
   assert sha(ROOT/f)==h
  yield d,r
class Variant(Cortex):
 def setup(self):
  self.models=np.zeros((12,64,40));self.precision=np.tile(np.eye(64),(12,1,1));self.n11=0
 def update(self,x,y):
  rng=np.random.default_rng(cfg['shuffle_seed']+self.n11)
  count=rng.poisson(1,12)
  z=self.precision@x
  residual=y-x@self.models
  gains=z*(count/(1+count*(z@x)))[:,None]
  self.models+=gains[:,:,None]*residual[:,None,:]
  self.precision-=gains[:,:,None]*z[:,None,:]
  self.n11+=1
 def learn(self,a,after,cost=0.,effort=0.):
  self.update(self.feature(a),tiles(after)-self.now)
  return super().learn(a,after,cost,effort)
 def design(self,options,models):
  x=np.array([self.feature(a) for a in options])
  projected=np.einsum('ai,mij->maj',x,models)
  contrasts=projected-projected.mean(axis=1,keepdims=True)
  return np.mean(np.var(contrasts,axis=0)*self.attention[None,:],axis=1)
 def select(self,options):
  scores=self.design(options,self.models)
  return int(scores.argmax()) if A not in self.off else 0,scores,np.array([self.predict(a)[0] for a in options])
def inherited():
 b=Variant.restore(ROOT/'runs/monitor20261216-233232/0009.after.npz')
 assert b.cycle==37
 b.setup()
 for folder in ['trial/201active','monitor20261216-233232']:
  for d,r in logged(ROOT/'runs'/folder):
   a=Cortex.restore(d['state']);a.prepare(pixels(d['image']))
   assert a.select(d['options'])[0]==d['choice']
   b.update(a.feature(d['options'][d['choice']]),tiles(pixels(r['after']))-a.now)
 assert b.n11==14
 return b
def trial():
 origin=inherited();frozen=Cortex.restore(ROOT/'runs/monitor20261216-233232/0009.after.npz')
 D11.mkdir(exist_ok=False)
 env=None
 try:
  env=vm(D11)
  for i,seed in enumerate(cfg['seeds']+cfg['holdout']):
   roles=['legacy','contrast','random']
   if i<len(cfg['seeds']):roles=roles[i%3:]+roles[:i%3]
   else:roles=['random']
   for role in roles:
    if (ROOT/'STOP').exists():raise InterruptedError()
    env.act('web','sample',seed)
    b=copy.deepcopy(origin if role=='contrast' else frozen)
    c=Control(env,D11/(str(seed)+role),b,role,seed)
    for n in range(cfg['holdout_length'] if seed in cfg['holdout'] else cfg['per_arm']):
     while (ROOT/'PAUSE').exists() and not (ROOT/'STOP').exists():time.sleep(.5)
     if (ROOT/'STOP').exists():raise InterruptedError()
     c.step()
 except BaseException:
  emit(D11/'failures.jsonl',error=traceback.format_exc());raise
 finally:
  if env:env.close()
if __name__=='__main__':trial()
