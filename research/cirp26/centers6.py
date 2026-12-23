from base6 import *
from perform4 import one,variants,Library
import perform4
import sys
arms=['full','noK','freezeK','permK','delayK','restoreK','noCore','freezeCore','coreOnly','downstream','history']
def tup(x):return tuple(tup(y) for y in x) if isinstance(x,list) else x
def experiment(n,base):
 parent=parent4(pairid(n),base);save_parent(pairid(n),parent)
 source=read(d5/f'channels5/{pairid(n)}.json')
 with zipfile.ZipFile(d5/'channels5'/source['file']) as z:bank=list(map(tup,json.loads(z.read('full/stages.json'))[-1]))
 train=variants(pairid(n),[(0,'AB',2)],n+400000)
 held=variants(pairid(n),[(1,'ABC',1),(2,'ABC',1),(3,'ABC',1)],n+500000)
 out={};ref=perform4.senses
 for arm in arms:
  p,s=copy.deepcopy(parent);b=p.b;lib=Library();gen=np.random.default_rng([n,8]);perm=gen.permutation(12)
  fixed=b.net.z[K].copy();core=b.core.copy();last=[fixed.copy()]
  net=b.net;send=net.event
  def event(*args,**kw):
   z=send(*args,**kw);fresh=z[K].copy()
   if arm=='freezeK':z[K]=fixed
   if arm=='permK':z[K]=fresh[perm]
   if arm=='delayK':z[K]=last[0]
   last[0]=fresh
   return z
  net.event=event
  if arm=='noK':b.off=(K,);b.net.z[K]=0
  if arm=='permK':b.net.z[K]=fixed[perm]
  def masked(*args):
   x,h=ref(*args)
   if arm in ('history','downstream'):x[:,6:]=0
   if arm=='coreOnly':x[:,7:]=0
   return x,h
  perform4.senses=masked
  records=[];states=[]
  for i,(pr,rsp,latent,truth) in enumerate(train+held):
   if arm=='noCore':b.core[:]=0
   if arm=='freezeCore':b.core[:]=core
   states.append([b.core.tolist(),net.z.tolist(),b.reg.project().tolist(),net.att.tolist(),b.cycle])
   # clamp feedback on both accepted actions, not only at block boundaries
   step=perform4.apply3
   def wrapped(*a):
    ans=step(*a)
    if arm=='noCore':b.core[:]=0
    if arm=='freezeCore':b.core[:]=core
    return ans
   perform4.apply3=wrapped
   try:r=one(p,s,lib,'A',pr,lambda j:rsp[j],i<len(train))
   finally:perform4.apply3=step
   records.append(r)
   if i+1==len(train):
    lib.develop('A',gen)
    if arm=='history':lib.bank=bank
  test=records[len(train):]
  ab=[(v['evidence'][-1]['p']-h[3]['role'])**2 for v,h in zip(test,held) if h[3]['kind']!='C']
  out[arm]=dict(rows=records,states=states,bank=lib.bank,brier=np.mean(ab),scores=lib.revisions[0]['validation'],actions=[a[0] for row in records for a in row['steps']])
  perform4.senses=ref
 assert encode(out['full'])==encode(out['restoreK'])
 return dict(n=n,parent=pairid(n),train=[r[3] for r in train],held=[r[3] for r in held],arms=out)
if __name__=='__main__':
 guard=lock6();name='centers_protocol6.json'
 if 'freeze' in sys.argv:
  pilot=get('centers',130099)
  freeze(['centers6.py','base6.py'],name,dict(seeds=list(range(131008,131040)),pilot=130099,arms=arms,primary='full vs noK held AB Brier; shadow computation shared; 8 training scenes * 2 choices, 18 held * 2; coreOnly = core plus common sensor, motor and readout; downstream = shared inherited motor estimate and sensor plus search; history = historical bank on those inputs. freeze clamps output; restore independent intact replay.',pilotDelta=pilot['arms']['noK']['brier']-pilot['arms']['full']['brier']))
 else:
  base=parents()
  for n in ([130099] if 'pilot' in sys.argv else verify(name)['seeds']):
   safe()
   if (root/f'raw6/centers-{n}.idx').exists():get('centers',n);continue
   start=time.time();d=experiment(n,base);archive('centers',n,d);print(n,round(time.time()-start,2),[round(v['brier'],4) for v in d['arms'].values()],flush=True)

