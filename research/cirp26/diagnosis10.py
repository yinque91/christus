"""Exploratory controls, separate from locked E01–E10."""
from runtime10 import *
from migrate10 import load as read_json
def study():
 out=[]
 for x in read_json(data/'paired.json')['samples']:
  if x['role']!='active':continue
  d=x['decision'];b=Cortex.restore(d['state']);b.prepare(pixels(d['image']))
  opts=d['options'];pick,score,p=b.select(opts)
  var=[np.log1p(b.predict(a)[1]) for a in opts]
  delta=score-np.array(var)
  base=baseline();b.world=base.world
  out.append(dict(id=d['id'],choice=pick,variance_only=int(np.argmax(var)),change_only=int(np.argmax(delta)),before_practice=b.select(opts)[0]))
 measurements={k:sum(e[k]!=e['choice'] for e in out) for k in ('variance_only','change_only','before_practice')}
 lang=read_json(data/'E08.json');grid=np.array(lang['input']['grid3x3']).reshape(3,3)
 assessment=dict(rowmeans=grid.mean(1).tolist(),center=float(grid[1,1]),maximum=float(grid.max()),
   center_is_brightest=bool(grid[1,1]==grid.max()),model_output=lang.get('parsed'))
 payload=dict(disagreement=measurements,details=out,E08_semantics=assessment)
 with (data/'exploratory.json').open('x',encoding='utf8') as f:json.dump(payload,f,indent=1,ensure_ascii=False)
 print(measurements,assessment['rowmeans'])
if __name__=='__main__':study()

