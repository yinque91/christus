from choice14 import *
from collections import Counter
base14=root/'runs14'
def pack(n,s,N,modes,folder,verify=False):
 pop=parents14(n);cells=list(scenes(s,N))
 initial=[prepare(d,'full',None) for d in pop]
 start=time.time()
 for i,d in enumerate(pop):
  cache={}
  def act(t,a):
   if t not in cache:cache[t]=encode_scene(d,cells[t])
   return outcome(cache[t],a)
  records={};tracks={}
  for j,mode in enumerate(modes):
   seed=[s,i,j,14]
   prep=prepare(d,mode,np.random.default_rng(seed)) if mode in ('shuffleTime','shuffleSource','noLong','meta','noSource') else initial[i]
   z,h=session(d,prep,initial[(i+1)%3][2],mode,seed,act,N)
   assert np.isfinite(h).all() and np.isfinite(z['W']).all() and not blocked
   records[mode]=z;tracks[mode]=h.astype('float32')
  f=folder/f'{n}-{i}.gz';p=f.with_suffix('.npz')
  if verify:
   assert json.loads(encode(records))==getgz(f)
   with np.load(p) as b:assert all(np.array_equal(b[k],v) for k,v in tracks.items())
  else:
   putgz(f,records)
   with p.open('xb') as file:np.savez_compressed(file,**tracks)
  if folder!=base14:print(i,Counter(e[0] for e in records['full']['events']))
 print(n,round(time.time()-start,2),flush=True)
if __name__=='__main__' and 'pilot' in sys.argv:
 f=root/'pilot14';f.mkdir();pack(161004,209001,48,arms14,f)
