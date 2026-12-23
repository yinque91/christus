from events8 import *
from agency8 import active,longitudinal,metrics24,metrics26
from branchB8 import bench8,scoreB
pilots=[150001,150002,150003]
def study(n,confirm):
 m=old(n);W,trace=fitmeta(n)
 return dict(params=W,training=trace,streams=experiment(n,W),active=active(n,m,W,confirm),continued=longitudinal(n,m,W,confirm),llm=len(blocked))
def execute(k,t,numbers,fun,stamp):
 for n in numbers:
  guard8();f=folder(k)/f'{t}-{n}.idx'
  if f.exists():load8(k,t,n);continue
  start=time.time()
  try:
   d=fun(n);save(k,t,n,d,stamp);print(k,t,n,round(time.time()-start,2),flush=True)
  except Exception:
   (folder(k)/f'{t}-{n}-{time.time_ns()}.failure').write_text(traceback.format_exc(),'utf8');raise
def scoreA(d):
 x=metrics(d['streams'])
 x['active']=metrics24(d['active']);x['long']=metrics26(d['continued'])
 x['training']={k:dict(first=np.mean(v['curve'][:10]),last=np.mean(v['curve'][-10:])) for k,v in d['training'].items()}
 return x
def endpoints(q,b):
 e,t,r,a,v=[q[k] for k in ('evidence','transfer','revision','active','long')]
 return dict(E21=e['original']['echo']['brier']-e['learn']['echo']['brier'],E22=t['initial']['all']['future']-t['learn']['all']['future'],E23correction=r['original']['correct']['after']-r['learn']['correct']['after'],E23retention=r['original']['preserve']['after']-r['learn']['preserve']['after'],E24=a['learn']['qualifyingPerWindow']-a['count']['qualifyingPerWindow'],E25=b['D']['held']-b['C']['held'],E26=v['original']['relapse']-v['learn']['relapse'])
if __name__=='__main__':
 guard=(root/'guard8.lock').open('a+b');msvcrt.locking(guard.fileno(),msvcrt.LK_NBLCK,1)
 if 'pilot' in sys.argv:
  base=parents();execute('B','pilot',pilots,lambda n:bench8(n,base,False),None)
  execute('A','pilot',pilots,lambda n:study(n,False),None)
 else:
  protocol=check8();stamp=sha(root/'PROTOCOL_VIII.json')
  if 'confirm' in sys.argv:
   seeds=protocol['confirmation'];base=parents()
   execute('C','core',seeds,lambda n:bench8(n,base,True),stamp)
   execute('C','study',seeds,lambda n:study(n,True),stamp)
  else:
   seeds=protocol['discovery'];base=parents()
   execute('B','core',seeds,lambda n:bench8(n,base,False),stamp)
   execute('A','study',seeds,lambda n:study(n,False),stamp)

