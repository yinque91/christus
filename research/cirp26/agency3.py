from run3 import *
from forward2 import Fresh,adapted
from world2 import draw
from lock3 import write3,validate
from collections import Counter
from statistics import mean

def replicate(seed,base,z):
 p=copy.deepcopy(base);wind=Fresh(seed,0,57102)
 onset=int(np.random.default_rng([seed,10736]).integers(5,14))
 for j in range(48):
  if j==onset:wind.table=-wind.table
  frames=wind.sample();obs=p.observe(frames)
  selected,s,vs=adapted(p,obs,True);a=selected[-2]
  store(z,f'wind/{j}.before',dict(probes=selected[4]['pred'],scores=selected[4]['score'],support=obs[-1],wire=p.b.net.wire,frames=frames,action=a,split=s,alternatives=vs))
  post=wind.apply(a);y,errors,_=p.accept(selected,a,post,str(j))
  store(z,f'wind/{j}.after',dict(post=post,errors=errors,actual=wind.truth,params=p.b.params()))
 snap(z,'wind/end',p)
 w=Fresh(seed,0,57103);w.table=-w.table
 held=[]
 for _ in range(28):
  frames=w.sample();actual,_,_=adapted(p,p.observe(frames,True),True)
  held.append(dict(pair=frames,pred=actual[4]['pred'],truth=w.truth))
 store(z,'wind/test',held)
 return onset
def attribution(v,y,own):
 # Compare two competing physical explanations, using predicted action effect
 # and sensor motion only. External template includes no actuator contribution.
 a=-np.sum((y-v-own)**2)/2;b=-np.sum((y-v)**2)/2
 return float(np.exp(a-np.logaddexp(a,b)))
def cases(seed,p,z):
 tests=[];w=Bench(seed,0,52074)
 for trial in range(10):
  w.sample();r=w.truth['p'];a=trial%4+1;e=w.truth['effects'][a]
  ext=np.array([-e[1],e[0]])*.6
  for j,(issued,active,outside,visible) in enumerate([(a,1,0,0),(a,0,e,0),(a,1,ext,ext),(a,0,0,0),(0,0,e,0)]):
   pair=np.stack([draw(r-visible,*w.args),draw(r,*w.args)])
   obs=p.observe(pair,True);pred=obs[4]['pred']
   expected=pred[issued]-pred[0]
   after=draw(r+active*e+outside,*w.args)
   movement=sight(after)[:2]-obs[1][:2]
   score=attribution(obs[2],movement,expected)
   tests.append(dict(case=j,trial=trial,issued=issued,pair=pair,post=after,prior=expected,observed=movement,score=score,active=active,external=outside))
 store(z,'agency',tests)
def bench():
 validate();folder=ROOT/'agency3';folder.mkdir(exist_ok=True)
 f=(folder/'guard.lock').open('a+b');msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
 ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1),0x4000)
 if not (folder/'protocol.json').exists():
  write(folder/'protocol.json',dict(start=time.time(),script=digest3(Path(__file__)),design=digest3(ROOT/'design3.json'),claim='New draws not new parent. Compare original uncorrected split actor, balanced macro average on full set. Case attribution uses post-event likelihood, tie is indecision, no causal labels trained. Cases 1/2 have identical pixels and commands.'))
 assert read(folder/'protocol.json')['script']==digest3(Path(__file__))
 state=parents()
 for seed in read(ROOT/'design3.json')['seeds']:
  budget(folder);done=folder/f'{seed}.json'
  if done.exists():continue
  p=recover3(seed,state);path=folder/f'{seed}-{time.time_ns()}.zip'
  with zipfile.ZipFile(path,'x',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
   j=replicate(seed,p,z);cases(seed,p,z)
  assert not blocked
  write(done,dict(file=path.name,sha=digest3(path),onset=j,llm=len(blocked)))
if __name__=='__main__':bench()

