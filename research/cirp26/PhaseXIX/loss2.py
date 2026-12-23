"""Exploratory disconnection. Physical drive only. No change to policy."""
from run19 import *
def run(k):
 i=k%8;u=k%3;d=path(k,i);p=d/'loss.npz'
 if p.exists():return
 source=src(k,i);data={}
 for s in S:
  safe();orig=fresh(k,source,s)
  with np.load(d/f'{s}_192_log.npz') as z:
   ref={n:z[n] for n in ('a','h','z','body','drive')}
  for j in range(32):
   f=orig.step()
   assert np.array_equal(f['a'],ref['a'][j])
  # 64-tick external drive matched to the exact set of drives from the endogenous twin, different phase
  h=copy.deepcopy(orig);tape=np.roll(ref['drive'][32:96,u],32,axis=0)
  frames=[]
  for j in range(32,160):
   if j<96:h.w.bypass=u;h.w.external=tape[j-32].copy()
   else:h.w.bypass=-1
   frames.append(h.step())
  for n in ref:
   data[str(s)+n]=np.stack([f[n] for f in frames])
  assert np.array_equal(tape,data[str(s)+'drive'][:64,u])
  data[str(s)+'initialMotorError']=np.max(abs(ref['a'][32:34]-data[str(s)+'a'][:2]),axis=(1,2))
  for n in ('z','h'):assert np.array_equal(ref[n][32:34],data[str(s)+n][:2])
  data[str(s)+'pre']=h.d.core.pre;data[str(s)+'weights']=h.d.core.weights
 npz(p,**data)
 print(k,flush=True)
if __name__=='__main__':
 a=sys.argv[1]
 if a=='seal':
  dump(P/'extra2.json',dict(time=time.time(),code=digest(__file__),design='Exploratory, k%8 history and k%3 actor; external replay of ticks 33-96 rotated by 32; restore control ticks 97-160. Compare u2 power fraction, first differences, RMS motor difference against unbroken twin. No self-report or goal. All 32 groups.'))
 else:
  assert digest(__file__)==read(P/'extra2.json')['code']
  lk=lock19('loss')
  for k in range(32):
   while not (path(k,k%8)/'1_256.npz').exists():safe();time.sleep(1)
   run(k)
