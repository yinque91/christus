from test19 import *
def audit():
 assert hashes()==read(P/'freeze.json')['code']
 for name,code in [('testfreeze','test19'),('extra','loss'),('extra2','loss2')]:
  assert digest(P/(code+'.py'))==read(P/(name+'.json'))['code']
 ref=read(P/'results.json');deltas=[];peak=0;steps=0;rate=[];counts=0
 for k in range(32):
  safe();idx=k%8;source=src(k,idx);d=path(k,idx)
  m=fresh(k,source,-1);n=fresh(k,source,1)
  for t in range(32):
   act=np.zeros((3,7))
   if t>=16:act[:,0]=np.sin(t)
   for u in [m,n]:u.w.step(act,0)
   for a,b in [(m.w.x,n.w.x),(m.w.v,n.w.v),(m.b.sense(m.w),n.b.sense(n.w))]:assert np.array_equal(a,b)
   steps+=1
  for s in S:
   h=Env.restore(d/f'{s}_192.npz');h.w.gate=0
   with np.load(d/f'{s}_256_log.npz') as z:
    test={a:z[a][:4] for a in ('h','a','body','z','drive','ledger')}
    for j in range(4):
     f=h.step()
     for a in test:assert np.array_equal(f[a],test[a][j]),a
   with np.load(d/f'{s}_192_log.npz') as z:
    assert np.max(abs(z['ledger'][:,-2:]))<1e-7
    rate.append(np.sum(np.abs(z['a'][0,:,1])>1e-12))
  pieces=[]
  for i in range(8):
   with np.load(path(k,i)/'probe.npz') as z:
    x=z['A'];counts+=1
    # directly sum squared projections on both unit axes, explicit matching and swapping
    both=[]
    for slot in [1,7]:
     p=[]
     for sign in S:
      e=x[:,:,[slot,slot+3]]@np.array([1.,float(sign)])/np.sqrt(2)
      norm=np.sum(x[:,:,[slot,slot+3]]**2,axis=(1,4))
      y=(e**2).sum(1)/norm
      p.append(sign*(y[:,1]-y[:,0]).mean())
     both.append(np.mean(p))
    pieces.append(both)
  deltas.append(np.mean(pieces,axis=0))
  # scalar replay, one selected history, independent sensor memory and motor gain
  wp=endpoint(d,1,256);domain=k%3+1
  h=fresh(k,source,0,domain,wp)
  with np.load(d/'probe.npz') as z:
   a=z['A'][domain-1,:,10];x=z['Z'][domain-1];b=z['B'][domain-1]
   for j,row in enumerate(x):
    if j:
     h.w.e[:3]=b[j-1,:3,4];h.w.hp[:3]=b[j-1,:3,7];h.w.temp[:3]=b[j-1,:3,6]
    voltage,events=h.d.update(row[:,:52]);act=h.b.motor(h.w,voltage)
    peak=max(peak,np.max(abs(act[:,:2]-a[j])))
 err=np.max(abs(np.array(deltas).T-[ref['full192']['raw'],ref['full256']['raw']]))
 assert err<1e-12 and peak<1e-11,(err,peak)
 return dict(maxQ=err,scalar=peak,passiveTicks=steps,probeFiles=counts,resumes=64,nonzeroFirst=sum(rate),totalFirst=192)
if __name__=='__main__':
 out=audit();print(out)
 p=P/'validation.json'
 if not p.exists():dump(p,out)
 else:assert read(p)==out
