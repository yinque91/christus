"""Exploratory shadow only. No command execution. Uniform measure over distinct
motor families, then over each family's distinct possible movements."""
from effects11 import *
class Balanced(Variant):
 def design(self,options,models):
  actions=np.array([self.feature(a) for a in options])
  pred=np.einsum('ai,mij->maj',actions,models)
  groups={}
  for i,a in enumerate(options):
   groups.setdefault(a[0],{}).setdefault(tuple(a),i)
  center=np.mean([pred[:,list(g.values())].mean(axis=1) for g in groups.values()],axis=0)
  return np.mean(np.var(pred-center[:,None],axis=0)*self.attention,axis=1)
def replay():
 diagnostics=read_json(ROOT/'data/diagnosis11.json')
 seen={v['id']:v for v in diagnostics['scores']}
 rows=[]
 for seed in cfg['seeds']:
  for d,r in logged(D11/(str(seed)+'contrast')):
   b=Balanced.restore(d['state']);b.prepare(pixels(d['image']));opts=d['options']
   scores=b.design(opts,b.models)
   ix=int(np.argmax(scores))
   assert opts[ix][0]==seen[r['id']]['equal_group']
   duplicates=opts+[opts[0]]*7+[opts[2]]*5
   assert np.allclose(scores,b.design(duplicates,b.models)[:len(opts)])
   assert np.allclose(scores,b.design(opts[::-1],b.models)[::-1])
   assert not b.design(opts,np.zeros_like(b.models)).any()
   rows.append(dict(id=r['id'],old=opts[d['choice']],shadow=opts[ix],scores=scores.tolist(),invariant=True))
 with (ROOT/'data/shadow11.json').open('x') as f:json.dump(rows,f,indent=1)
 print(len(rows),'candidate multiplicity and permutation checks')
if __name__=='__main__':replay()
