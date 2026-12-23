from innovation import *
def run():
 lk=lock();root=DATA/'confirm';root.mkdir()
 dump(root/'protocol.json',dict(time=time.time(),hashes={f.name:digest(f) for f in ROOT.glob('*.py')},seeds=list(range(381600,381632)),design='Independent 32 innovation-driven worlds; E010 same test metric, sign x3 and CI. After identical training freeze and restore parent endpoints, parent slot weights or both. Functional retention not training ablation. Temporal shuffle exploratory.'))
 for k in range(32):
  guard();folder=root/str(k);folder.mkdir();ids=groups(k)[:3];bands=[]
  for j,N in enumerate([180,80,80,80,80]):
   h=Habitat(groups(k),381600+k+100000*j,max(0,j-1));h.d.__class__=Innovation
   frames=[h.step() for _ in range(N)];store(folder/f'world{j}.npz',frames)
   bands.append(np.stack([f['z'][:3,:52] for f in frames]))
   if not j:h.save(folder/'live.npz');real=h.d.core
  results={}
  for typ in ('innovation','shuffle'):
   d=Innovation(ids);c=d.core;events=[]
   for t,x in enumerate(bands[0] if typ=='innovation' else bands[0][np.random.default_rng(381600+k).permutation(180)]):
    a,ev=d.update(x);events.extend([[t,*i] for i in ev])
    if t==119:pre=c.pre.copy();early=c.weights.copy()
   if typ=='innovation':
    assert np.array_equal(c.pre,real.pre[:3]) and np.allclose(c.weights,real.weights[:3],rtol=0,atol=1e-12)
   w=c.weights.copy();e=c.pre.copy()
   for mode in (['innovation','resetEdges','resetW','frozen'] if typ=='innovation' else ['shuffle']):
    c.weights[:]=c.initial if mode in ('frozen','resetW') else w
    c.pre[:]=c.pre0 if mode in ('frozen','resetEdges') else e
    H,A,Z=map(np.stack,zip(*[probe(ids,c,x) for x in bands[1:]]))
    loss=[fitScore(H[:,:,i],[b[:,i] for b in bands[1:]]) for i in range(3)]
    results[mode]=dict(**structural(c,pre,early),loss=loss)
    with (folder/(mode+'.npz')).open('xb') as f:np.savez_compressed(f,testH=H,testA=A,begin=pre,early=early,pre=c.pre,W=c.weights,trainingEvents=events)
  dump(folder/'paired.json',results);print(k,flush=True)
if __name__=='__main__':run()
