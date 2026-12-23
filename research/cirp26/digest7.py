from analyze7 import *
def avg(q):
 if isinstance(q,dict):
  if 'ci' in q:return round(q['mean'],5)
  return {k:avg(v) for k,v in q.items()}
 return q
def summary(n):return avg(read(n+'_VII.json')['summary'])
def port():
 v=[fetch('port',n) for n in read('port_protocol7.json')['seeds']]
 return {str(k):stat([t[i]['metrics'] for t in v]) for i,k in enumerate((144,174))}
if __name__=='__main__':
 if not Path('REPRESENTATION_VII.json').exists():put('REPRESENTATION_VII.json',port())
 print('port',avg(read('REPRESENTATION_VII.json')))
 print('replay',avg(read('RESULTS_VII.json')['replay']))
 for a,v in summary('BELIEF_REVISION').items():print(a,v['shift'])
 for k,v in summary('BELIEF_REVISION')['full'].items():print(k,[v[t] for t in ('test','hidden','old','kept','dependence','recovery','priorMass')])
 for k,v in summary('MODEL_INADEQUACY').items():print(k,v)
 print(summary('ACTIVE_EXPERIMENT'));print(summary('STRUCTURE_TRANSFER'))
 for k,v in summary('CONTINUAL_LEARNING').items():print(k,v)
 print('diagnostic',read('RESULTS_VII.json')['diagnostic'])
 print('core',summary('CORE_DEPENDENCY')['A'])

