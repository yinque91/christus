"""Post hoc isolation: remove external continuity AND all fast-state differences."""
from evaluate import *
if __name__=='__main__':
 path=R/'equal';path.mkdir(exist_ok=True);lk=lease('equal')
 if not (path/'plan.json').exists():
  dump(path/'plan.json',dict(code=digest(__file__),time=time.time(),design='Exploratory. Transplant W,pre alone at 1536. Equal new 384-step inputs from neutral frozen world seed +50000. Paired relative direction decoding, same original transfer score, 32 pairs.'))
 assert read(path/'plan.json')['code']==digest(__file__)
 for k in range(32):
  guard();p=path/f'{k}.npz'
  if p.exists():continue
  ids=groups(k)[:3];h=Life(ids,2451700+k,mode='frozen')
  tape=np.stack([h.step()['z'][:,:52] for _ in range(384)])
  x,v=bank(k,R/f'probe{k:02}');scores=[];W=[];E=[]
  for s in signs:
   d=Innovation(ids);c=d.core;w,e=resident(k,s,1536)
   c.weights[:]=w;c.pre[:]=e
   for obs in tape:d.update(obs)
   W.append(c.weights);E.append(c.pre);scores.append(assess(k,x,v,c.weights,c.pre))
  save(p,tape=tape,W=W,E=E,scores=scores)
  print(k,flush=True)
