from run19 import *
T=(192,256)
def endpoint(d,s,t):
 with np.load(d/f'{s}_{t}.npz') as z:return z['core.weights'],z['core.pre']
def test(k,i):
 d=path(k,i)
 while not (d/'1_256.npz').exists():safe();time.sleep(1)
 safe();p=d/'probe.npz'
 if p.exists():return
 source=src(k,i);c=source.d.core;parentwp=(c.weights,c.pre)
 # Arms: inherited frozen, followed by full, only weights, only edges for each time/sign.
 sets=[parentwp]
 for t in T:
  for s in S:
   w,e=endpoint(d,s,t);sets.extend([(w,e),(w,c.pre),(c.weights,e)])
 core=CoreClass=type(c)
 batch=core(groups(k)[:3]*len(sets))
 batch.weights[:]=np.vstack([u for u,v in sets]);batch.pre[:]=np.vstack([v for u,v in sets])
 A=[];B=[];Z=[];Y=[]
 for j in (1,2,3):
  h=fresh(k,source,0,j,parentwp)
  batch.h[:]=np.tile(c.h,(len(sets),1));batch.c[:]=np.tile(c.c,(len(sets),1))
  actions=[];bodies=[];zs=[];real=[]
  for _ in range(48):
   w=h.w
   gain=w.hp[:3]*np.tanh(w.e[:3])*np.exp(-((w.temp[:3]-20)/12)**2)
   f=h.step();z=f['z']
   out=np.tanh(batch.forward(np.tile(z,(len(sets),1))).reshape(len(sets),3,7))*gain[None,:,None]
   assert np.max(abs(f['a']-out[0]))<1e-11
   actions.append(out[:,:,:2]);bodies.append(f['body']);zs.append(z);real.append(f['a'])
  A.append(actions);B.append(bodies);Z.append(zs);Y.append(real)
 npz(p,A=A,B=B,Z=Z,Y=Y)
def live(k):
 i=k%8;d=path(k,i);dest=d/'live.npz'
 if dest.exists():return
 src0=src(k,i);out=[];body=[];drive=[]
 for s in S:
  wp=endpoint(d,s,256)
  for actual in S:
   for j in (1,2,3):
    h=fresh(k,src0,actual,j,wp);f=[h.step() for _ in range(48)]
    assert np.array_equal(h.d.core.weights,wp[0]) and np.array_equal(h.d.core.pre,wp[1])
    out.append([v['a'] for v in f]);body.append([v['body'] for v in f]);drive.append([v['drive'] for v in f])
 npz(dest,A=np.reshape(out,(2,2,3,48,3,7)),B=np.reshape(body,(2,2,3,48,-1,8)),U=np.reshape(drive,(2,2,3,48,3,2)))
def check(k):
 i=k%8;d=path(k,i);dest=d/'replace.npz'
 if dest.exists():return
 source=src(k,i);data={};actor=k%3
 for s in S:
  h=fresh(k,source,s);h.w.bypass=actor
  with np.load(d/f'{s}_192_log.npz') as z:
   ref={key:z[key][:40] for key in ('drive','a','z','h','c','body','ledger','mem','cost')}
  records=[];checks=[]
  for j in range(32):
   h.w.external=ref['drive'][j,actor].copy()
   a=h.step()
   for key in ref:assert np.array_equal(ref[key][j],a[key]),(key,j,k)
   records.append(a)
  # pre-action snapshot at tick 32. Flip sign at physical interface only. No neural input or training command.
  for bypass in [-1,actor]:
   for flip in [1,-1]:
    branch=copy.deepcopy(h);branch.w.bypass=bypass
    prior=branch.w.step
    def perturb(action,load):
     a=action.copy();a[actor,1]*=flip;prior(a,load)
    branch.w.step=perturb;branch.w.external=ref['drive'][32,actor].copy()
    frames=[branch.step()];del branch.w.step
    for j in range(33,40):
     branch.w.external=ref['drive'][j,actor].copy()
     frames.append(branch.step())
    checks.append(frames)
  for key in ('body','h','a','z','drive','cost'):
   x=np.stack([[f[key] for f in row] for row in checks])
   assert np.array_equal(x[0],x[2]) and np.array_equal(x[2],x[3])
   data[str(s)+key]=x
  data[str(s)+'replayH']=np.stack([a['h'] for a in records])
 npz(dest,actor=actor,**data)
if __name__=='__main__':
 if sys.argv[1]=='seal':dump(P/'testfreeze.json',dict(code=digest(__file__),parent=digest(P/'freeze.json'),time=time.time()))
 else:
  f=read(P/'testfreeze.json');assert digest(__file__)==f['code'] and digest(P/'freeze.json')==f['parent']
  lane=int(sys.argv[1]);assert lane in (0,1);lk=lock19('test'+str(lane))
  for k in range(lane,32,2):
   for i in range(8):test(k,i)
   live(k);check(k);print(k,usage(),flush=True)
