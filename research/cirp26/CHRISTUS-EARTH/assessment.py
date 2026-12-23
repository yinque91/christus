from base import *
from math import comb
def summary(x):
 x=np.asarray(x);m=x.mean();sd=x.std(ddof=1);a=int(sum(x>1e-12));b=int(sum(x< -1e-12))
 p=min(1.,6*sum(comb(a+b,k) for k in range(min(a,b)+1))/2**(a+b))
 return dict(mean=m,var=sd**2,sd=sd,ci=[m-2.04*sd/np.sqrt(len(x)),m+2.04*sd/np.sqrt(len(x))],dz=m/sd if sd else None,positive=a,negative=b,ties=len(x)-a-b,p3=p)
def colony():
 rows=[];contacts=set();allmoves=0;power=0;repeat=0;gaps=set();previous=set()
 for path in sorted((DATA/'colony').glob('log-*.npz'),key=lambda p:int(p.stem[4:])):
  with np.load(path,allow_pickle=False) as z:
   a=z['a'];b=z['body'][:,:128];signals=z['z'][:,:,:52]
   pairs=0
   for event in json.loads(z['extra'].item()):
    now={tuple(x) for x in event['contact'] if x[1]<128}
    gaps.update((now-previous)&contacts);pairs+=len(now);repeat+=len(now&contacts);previous=now;contacts.update(now)
    for i,j,u,v,k in event['moves']:
     if i<128 and j<128:allmoves+=1;power+=v
   rows.append(dict(t=int(z['t'][-1]),energy=b[:,:,4].mean(),speed=np.linalg.norm(b[:,:,2:4],axis=2).mean(),sound=np.mean(abs(signals[:,:,40:42])),motion=np.mean(abs(a[:,:,:2])),sat=np.mean(abs(z['h'])>.95),contacts=pairs,maxResidual=abs(z['ledger'][:,-2:]).max(),temp=b[:,:,6].mean(),change=z['plastic'].mean()))
 return dict(windows=rows,unique=len(contacts),recontact=len(gaps),pairs=sum(x['contacts'] for x in rows),transfers=allmoves,energyTransfer=power)
def external(f):
 # Observer-only decoder for distinguishing the body's next delayed velocity vs a peer.
 a=f['a'][:,:3,:2];z=f['z'][:,:3,42:44];p=[]
 for gap in (2,8,16):
  delta=z[gap:]-z[gap-1:-1]
  fit=(a[:-gap]*delta).sum(2);other=(a[:-gap]*np.roll(delta,1,1)).sum(2)
  p.append((np.mean(fit>other)+.5*np.mean(fit==other)))
 return p
def analyze():
 g=DATA/'paired';rows=[read(g/f'{i}.json') for i in range(32)]
 values={};seeds={};aux=[];selfObs=[]
 for mode in rows[0]['arms']:
  arms=[r['arms'][mode] for r in rows]
  seeds[mode]=np.array([np.mean(r['score']) for r in arms])
  values[mode]=dict(mean=seeds[mode].mean(),sd=seeds[mode].std(ddof=1),domains=np.array([a['score'] for a in arms]).mean((0,1)),keep=sum(sum(a['kept']) for a in arms),added=sum(sum(a['added']) for a in arms),net=np.mean([a['net'] for a in arms]),diff=np.mean([a['diff'] for a in arms]),drift=np.mean([a['weightDelta'] for a in arms]),cos=np.mean([a['slotCos'] for a in arms]),count=sum(sum(int(u>0) for u in a['kept']) for a in arms))
 for k in range(32):
  obs=[]
  for j in (1,3,4):
   with np.load(g/str(k)/f'live{j}.npz') as f:obs.append(external(f))
  selfObs.append(obs)
  with np.load(g/str(k)/'live0.npz') as f:
   aux.append([np.corrcoef(f['body'][:,i,4],np.linalg.norm(f['a'][:,i,:2],axis=1))[0,1] for i in range(3)])
 return dict(values=values,paired={k:summary(seeds[k]-seeds['both']) for k in ('frozen','weight','structure','shuffle')},scores=seeds,twins=[r['live']['twins'] for r in rows],powerMovement=aux,observer=selfObs,observerMean=np.mean(selfObs,axis=0))
if __name__=='__main__':
 assert (DATA/'aux9.json').exists()
 r=analyze();r['ecology']=colony();dump(DATA/'assessment.json',r)
 print(r['values']['both'],r['observerMean'])
