from base import *
from body import Bodies
from world import World
from plasticity import Development
class Habitat:
 def __init__(self,ids,seed,domain=0,mode='both',capacity=20,mirror=False):
  self.args=dict(ids=list(map(int,ids)),seed=int(seed),domain=domain,mode=mode,capacity=capacity,mirror=mirror)
  self.w=World(len(ids),int(seed),domain);self.b=Bodies(len(ids))
  self.d=Development(ids,0 if mode=='noMemory' else capacity,mode)
 def step(self):
  w,b,d=self.w,self.b,self.d
  x=b.observe(w,audio=d.mode!='noAudio',mirror=self.args['mirror'])
  if d.mode=='constant':x=np.zeros_like(x)
  voltage,events=d.update(x)
  a=b.motor(w,voltage,d.mode!='noBody')
  if d.mode=='noAudio':a[:,4:6]=0
  load=(np.abs(d.last).mean(1)+d.Wdelta+np.linalg.norm(d.core.v,axis=1)/200)
  t=time.perf_counter();w.step(a,load);cost=time.perf_counter()-t
  return dict(t=w.tick,z=d.core.lastZ,h=d.core.h,c=d.core.c,wire=d.core.v,v=voltage,a=a,body=np.column_stack((w.x,w.v,w.e,w.stock,w.temp,w.hp)),heat=w.air,field=w.field,
    mem=d.memory.book[:,(d.memory.i-1)%d.memory.k].copy() if d.memory.k else np.zeros((b.n,17)),err=d.readerr,plastic=d.Wdelta.copy(),edit=events,moves=w.moves,contact=w.contacts,
    ledger=np.r_[w.inflow,w.outflow,w.balance(),w.residual()],cost=w.lastCost,physics=cost)
 def parts(self):return {'w':self.w,'b':self.b,'d':self.d,'core':self.d.core,'memory':self.d.memory}
 def save(self,path):
  arrays={};meta={'cfg':self.args,'rng':self.w.rng.bit_generator.state,'links':sorted(self.w.links)}
  for p,obj in self.parts().items():
   for k,v in vars(obj).items():
    if isinstance(v,np.ndarray) and v.flags.writeable:arrays[p+'.'+k]=v
    elif isinstance(v,(int,float,str,np.floating)):meta[p+'.'+k]=v
  with Path(path).open('xb') as f:np.savez_compressed(f,meta=json.dumps(meta),**arrays)
 @classmethod
 def restore(cls,p):
  with np.load(p,allow_pickle=False) as f:
   m=json.loads(str(f['meta'].item()));h=cls(**m['cfg'])
   h.w.rng.bit_generator.state=m['rng'];h.w.links=set(map(tuple,m['links']))
   parts=h.parts()
   for key in list(f.files)+list(m):
    if '.' in key:
     o,k=key.split('.');setattr(parts[o],k,m[key] if key in m else f[key])
   return h
def metrics(frames):
 return {k:np.array([f[k] for f in frames]) for k in frames[0] if k not in ('edit','contact','moves','physics')}
def store(path,frames):
 special=[{k:f[k] for k in ('edit','moves','contact')} for f in frames]
 with Path(path).open('xb') as f:np.savez_compressed(f,extra=json.dumps(special,default=lambda x:x.tolist()),**metrics(frames))
def check6():
 guard();h=Habitat(list(range(16)),160021);w=h.w;frames=[]
 h.save(DATA/'initial6b.npz')
 for t in range(64):frames.append(h.step())
 store(DATA/'trace6b.npz',frames);h.save(DATA/'state6b.npz')
 assert abs(w.residual()).max()<1e-8 and not np.shares_memory(h.d.memory.book[0],h.d.memory.book[1])
 frames=[h.step() for _ in range(8)]
 store(DATA/'future6b.npz',frames)
 print('16',sum(len(f['contact']) for f in frames),abs(w.residual()).max())
def restore6():
 h=Habitat.restore(DATA/'state6b.npz');frames=[h.step() for _ in range(8)]
 with np.load(DATA/'future6b.npz') as z:
  for k,v in metrics(frames).items():assert np.array_equal(v,z[k]),k
 dump(DATA/'stage6.json',dict(n=16,t=h.w.tick,restore=True,edits=h.d.edits))
if __name__=='__main__':
 if 'resume' in sys.argv:restore6()
 else:check6()

