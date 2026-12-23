from score import *
def run(k,r):
 d=loc(k,r);out=d/'controls.npz'
 if out.exists():return
 while not (d/'bank.npz').exists():
  safe();time.sleep(1)
 with np.load(d/'bank.npz') as z:X=z['X']
 src=ancestor(k,r);features=[];stat=[];matched=0;peak=0;counter=0;visual=[]
 for l in S:
  for b in S:
   nn=label(l,b);statrow=[];shuffled=[];inp=[]
   idx=(0 if l<0 else 2)+(b>0)
   verify=(k+int(r>0)*2)%4==idx
   if verify:passive=copy.deepcopy(src.d)
   obj=copy.deepcopy(src.d)
   for t in T:
    with np.load(d/f'{nn}_{t}_log.npz') as z:
     x=z['z'][:,:,:52];inp.append(x)
     peak=max(peak,abs(z['ledger'][:,-2:]).max())
     assert np.isfinite(x).all()
     if t==384:visual.append(x[:2])
     if verify:
      for j,row in enumerate(x):
       passive.update(row);counter+=1
      with np.load(d/f'{nn}_{t}.npz') as f:
       for key,a in [('core.h',passive.core.h),('core.c',passive.core.c),('core.weights',passive.core.weights),('core.pre',passive.core.pre),('d.slow',passive.slow),('memory.book',passive.memory.book)]:
        assert np.array_equal(a,f[key]),(k,r,t,key)
      matched+=1
     # Common permutation within each phase. No frames changed, no future data across boundaries.
     rng=np.random.default_rng([k,25018,t])
     for row in x[rng.permutation(len(x))]:obj.update(row)
     shuffled.append(feature(src,X,(obj.core.weights,obj.core.pre)))
     series=np.concatenate(inp);statrow.append(np.concatenate([series.mean(0),series.std(0)],axis=-1))
   features.append(shuffled);stat.append(statrow)
 assert np.array_equal(visual[0],visual[2]) and np.array_equal(visual[1],visual[3])
 npz(out,S=np.reshape(stat,(2,2,2,3,104)),F=np.reshape(features,(2,2,2,3,3,200)),peak=peak,matched=matched,ticks=counter,diff=np.linalg.norm(visual[0]-visual[1]))
 print(k,r,flush=True)
def controls():
 rows=[]
 for k in range(32):
  for r in S:
   with np.load(loc(k,r)/'controls.npz') as z:rows.append(dict(z))
 def arr(name):
  a=np.stack([o[name] for o in rows]);return a.reshape((32,2)+a.shape[1:])
 with np.load(D/'readout.npz') as z:Y=z['Y']
 r=dict(passiveTicks=arr('ticks').sum(),matched=arr('matched').sum(),peak=arr('peak').max(),different=int((arr('diff')>0).sum()))
 for i,t in enumerate(T):
  F=arr('F')[:,:,:,:,i]
  st=arr('S')[:,:,:,:,i]
  r[str(t)]=dict(shuffled=decode(F,Y),sensory=decode(np.repeat(st[:,:,:,:,None],3,axis=4),Y))
 record('controls.json',r)
if __name__=='__main__':
 if sys.argv[1]=='report':controls()
 else:
  i=int(sys.argv[1]);assert i in [0,1];lk=mutex('controls'+str(i))
  for k in range(i,32,2):
   for r in S:safe();run(k,r)
