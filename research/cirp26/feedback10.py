"""Matched histories only, no counterfactual environment simulation.
Replay logged actions on their original observations. Do the computed NEXT
choices change if we block residual feedback, retaining covariate updates?"""
from runtime10 import *
from migrate10 import load as read_json
def replay():
 rows=read_json(data/'paired.json')['samples'];out=[]
 for seed in protocol['pairs']:
  full=baseline();blocked=baseline()
  for x in rows:
   if x['role']!='active' or x['seed']!=seed:continue
   d=x['decision'];r=x['result'];p=pixels(d['image']);after=pixels(r['after'])
   for b in [full,blocked]:b.prepare(p)
   i,sc,_=full.select(d['options']);j,bc,_=blocked.select(d['options'])
   assert d['choice']==i
   out.append(dict(id=r['id'],seed=seed,order=d['index'],actual=i,omitted=j,max_score_delta=float(max(abs(bc-sc)))))
   action=d['options'][i]
   full.learn(action,after,r['seconds'],r['cpu'])
   # Remove outcome errors from readout fitting, regulation and next incoming channel.
   feat=blocked.feature(action)
   av=1/(1+np.linalg.norm(blocked.net.z[R]));v=blocked.world.cov@feat
   blocked.world.cov-=np.outer(v/(1/av+feat@v),v)
   blocked.body=effector(action);blocked.cost=r['seconds'];blocked.effort=r['cpu'];blocked.cycle+=1
   blocked.error=np.zeros(40)
   blocked.reg.observe(blocked.error,r['seconds'],r['cpu'],blocked.net.z[K])
 print(sum(x['actual']!=x['omitted'] for x in out),'different out of 16 subsequent choices',max(x['max_score_delta'] for x in out))
 with (data/'feedback.json').open('x') as f:json.dump(out,f,indent=1)
if __name__=='__main__':replay()
