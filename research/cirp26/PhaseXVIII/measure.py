from grow import *
T=(384,512)
def scene(k,src,j,law,skin,wp=None):
 h=Scene(groups(k)[:3],2501800+k+10000*j,domain=j,law=law,skin=skin,mode='frozen')
 h.d=copy.deepcopy(src.d);h.d.__class__=Development;h.d.mode='frozen'
 if wp is not None:h.d.core.weights[:],h.d.core.pre[:]=wp
 return h
def endpoint(d,a,b,t):
 with np.load(d/f'{label(a,b)}_{t}.npz') as f:return f['core.weights'],f['core.pre']
def bank(k,src,d):
 p=d/'bank.npz'
 if not p.exists():
  X=[];V=[];Y=[];A=[]
  for j in [1,2,3]:
   h=scene(k,src,j,0,0);x=[];v=[];y=[];a=[]
   for i in range(64):
    f=h.step();x.append(f['z'][:,:52]);v.append(f['body']);a.append(f['a'])
    if (i+1)%16==0:
     dy=[]
     for l in S:
      pairs=[]
      for u in range(3):
       vel=[]
       for sign in S:
        w=copy.deepcopy(h.w);w.law=l;act=f['a'].copy();act[u,0]=.5*sign
        w.step(act,np.zeros(3));vel.append(w.v[u].copy())
       pairs.append(vel)
      dy.append(pairs)
     y.append(dy)
   X.append(x);Y.append(y);V.append(v);A.append(a)
  npz(p,X=X,V=V,A=A,Y=Y)
 with np.load(p) as f:return f['X']
def feature(src,X,wp):
 feats=[]
 for x in X:
  obj=copy.deepcopy(src.d);c=obj.core;c.weights[:],c.pre[:]=wp;hs=[]
  for z in x:
   c.forward(np.column_stack((z,obj.memory.access(z)[0])));hs.append(c.h)
  feats.append(np.mean(hs,axis=0))
 return feats
def task(k,r):
 d=loc(k,r)
 while not (d/'L1V1_512.npz').exists():safe();time.sleep(1)
 safe()
 if (d/'behavior.npz').exists():return
 src=ancestor(k,r);X=bank(k,src,d)
 w0=src.d.core.weights;e0=src.d.core.pre
 if not (d/'features.npz').exists():
  F=[]
  for t in T:
   ft=[]
   for l in S:
    row=[]
    for b in S:
     w,e=endpoint(d,l,b,t)
     row.append([feature(src,X,pair) for pair in [(w,e),(w,e0),(w0,e)]])
    ft.append(row)
   F.append(ft)
  npz(d/'features.npz',F=F)
 B=[];A=[]
 for t in T:
  for l in S:
   for b in S:
    wp=endpoint(d,l,b,t)
    for j in (1,2,3):
     for actual in S:
      h=scene(k,src,j,actual,-b,wp)
      frames=[h.step() for _ in range(64)]
      assert np.array_equal(h.d.core.weights,wp[0]) and np.array_equal(h.d.core.pre,wp[1])
      B.append([f['body'][:3] for f in frames]);A.append([f['a'] for f in frames])
 shape=(2,2,2,3,2,64,3)
 npz(d/'behavior.npz',B=np.reshape(B,shape+(8,)),A=np.reshape(A,shape+(7,)))
 print(k,r,usage(),flush=True)
if __name__=='__main__':
 if sys.argv[1]=='seal':dump(P/'testfreeze.json',dict(code=digest(__file__),time=time.time(),parent=digest(P/'freeze.json')))
 else:
  f=read(P/'testfreeze.json');assert digest(__file__)==f['code'] and digest(P/'freeze.json')==f['parent']
  i=int(sys.argv[1]);assert i in (0,1);lk=mutex('test'+str(i))
  for k in range(i,32,2):
   for r in S:task(k,r)
