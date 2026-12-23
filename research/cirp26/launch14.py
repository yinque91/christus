"""Reconstruct one branch from sealed pre-XIV state without making changes."""
from formal14 import *
def launch(n,i,mode):
 cfg=cfg14()
 assert __debug__ and n in cfg['parents'] and i in range(3) and mode in cfg['arms']
 check();verifyIndex(n)
 s=cfg['seeds'][cfg['parents'].index(n)];N=cfg['N']
 pop=parents14(n);d=pop[i];seed=[s,i,cfg['arms'].index(mode),14]
 prep=prepare(d,mode,np.random.default_rng(seed))
 donor=prepare(pop[(i+1)%3],'full',None)[2]
 cells=list(scenes(s,N))
 def observe(t,a):return outcome(encode_scene(d,cells[t]),a)
 trial,h=session(d,prep,donor,mode,seed,observe,N)
 assert json.loads(encode(trial))==getgz(base14/f'{n}-{i}.gz')[mode]
 with np.load(base14/f'{n}-{i}.npz') as z:assert np.array_equal(h.astype('float32'),z[mode])
 assert not blocked
 print('CIRP21 | read-only |',n,i,mode,'| step',d[0].c.step_index,'to',trial['end']['step'])
 print('slot  operation    address  activeQ  forecast gain   observed risk  feedback count')
 for t,e in enumerate(trial['events']):
  name,j,q,post,info,ob,credit,forecast=e[:8]
  label=str(q['id']) if q and q['active'] else '-'
  val=f'{ob[4][ob[6]]:.6f}' if ob else '-'
  print(f'{t:4}  {name:12} {j:7} {label:>8} {forecast[0]:14.7f} {val:>14} {len(credit):8}')
 print('Verified all 60 choices, forecasts, feedback and states. No background task.')
if __name__=='__main__':
 args=sys.argv[1:];launch(int(args[0]) if args else 161004,int(args[1]) if len(args)>1 else 2,args[2] if len(args)>2 else 'full')
