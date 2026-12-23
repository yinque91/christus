"""Read-only validator of committed blocks, including interrupted runs."""
from local import *
def check(folder):
 h=restore(folder);end=h.w.tick;last=None
 for p in sorted(folder.glob('log-*.npz'),key=lambda x:int(x.stem[4:])):
  start=int(p.stem[4:])
  if start>=end:print('uncommitted tail',p);continue
  if last is not None and start!=last:raise ValueError((last,p))
  with np.load(p,allow_pickle=False) as z:
   t=z['t'];last=int(t[-1])
   if not np.array_equal(t,np.arange(start+1,last+1)):raise ValueError(p)
   if not all(np.isfinite(z[k]).all() for k in z.files if k!='extra'):raise ValueError(p)
   if abs(z['ledger'][:,-2:]).max()>1e-7 or len(json.loads(z['extra'].item()))!=len(t):raise ValueError(p)
 if end and last!=end:raise ValueError('missing tail')
 print('PASS',folder,end)
if __name__=='__main__':
 from earth import Session
 import local
 local.Habitat=Session
 check(location())
