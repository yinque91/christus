from run13 import *
def compare(a,b):
 assert json.loads(encode(a))==b
def verify(n,s,parent,N):
 rec=load13('rest',n);pop=subject(n,parent);mid=[]
 for i,data in enumerate(pop):
  a=rec['logs'][i];port=Port(data)
  assert np.isfinite(port.h).all()
  with np.load(Z13/f'track-{n}-{i}.npz') as h:
   for j,k in enumerate(modes):
    r,y=trial(data,port,pop[(i+1)%3][0].c,k,N,case(s,i,j),a['A']['events'])
    compare(r,a[k])
    assert np.array_equal(y.astype('float32'),h[k]) and np.array_equal(y[-1],h[k+'_terminal'])
   q=reload9((Z13/f'rest-{n}-{i}.zip').read_bytes(),parent)
   assert q.c.step_index==5061+N and np.array_equal(np.r_[q.c.h,q.c.c],h['A_terminal'])
   assert q.bank.ids==data[0].bank.ids
  d,v=roll(data,port,N//2,'A',0)
  mid.append(dict(h=v[-1],state=d))
 save13('mid',n,mid,[])
if __name__=='__main__':
 lock,cfg,parent=startup()
 for n,s in zip(cfg['parents'],cfg['seeds']):
  coreGuard()
  if (Z13/f'mid-{n}.json').exists():load13('mid',n);continue
  verify(n,s,parent,cfg['slots']);print('replayed',n,flush=True)
