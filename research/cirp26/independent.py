"""Read stored predictions and evaluator twins using only the Python standard library.
No imports from training, primary analysis, environment or subject code."""
from pathlib import Path
import math,zipfile,hashlib,json,statistics
root=Path(__file__).parent.resolve()
def read(p):return json.loads(p.read_bytes())
def digest(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def measure(z,arm,step,oracle):
 source=arm if arm in 'ABCDEFG' else 'A'
 entries=json.loads(z.read(f'{source}/exam{step}.json'))['records']
 square=[];orient=[];dominance=[];moving=[];background=[]
 for domain,i,pred in entries:
  if domain==0:continue
  truth=oracle[domain][i]['truth'];vec=pred[arm][0];f=truth['free']
  inferred=vec[0];background.append(math.dist(inferred,f))
  for j,(x,y) in enumerate(vec):
   a,b=truth['effects'][j];dest=(a+f[0],b+f[1])
   if any(dest):moving.append(math.dist((x,y),dest))
   if j==0:continue
   du=x-inferred[0];dv=y-inferred[1]
   square.append((du-a)**2+(dv-b)**2);orient.append(du*a+dv*b>0)
   dominance.append((math.hypot(du,dv)>math.hypot(*inferred))==(math.hypot(a,b)>math.hypot(*f)))
 assert len(square)==72
 return dict(rmse=math.sqrt(math.fsum(square)/len(square)),direction=statistics.mean(orient),attribution=statistics.mean(dominance),free=statistics.mean(background))
def main():
 primary=read(root/'paired_scores.json');cfg=read(root/'design2.json')
 diff=[];audit=[];scores={}
 for seed in cfg['seeds']:
  info=read(root/f'paired2/{seed}.json');file=root/'paired2'/info['file'];assert digest(file)==info['sha']
  with zipfile.ZipFile(file) as z:
   oracle=[json.loads(z.read(f'probes/{k}.json')) for k in range(4)]
   for arm in 'ABCDEFGHI':
    r=measure(z,arm,48,oracle);r['pre']=measure(z,arm,12,oracle)['rmse']
    expect=primary[str(seed)][arm];diff.extend(abs(r[k]-expect[k]) for k in r)
    scores.setdefault(arm,[]).append(r['rmse'])
   for j in range(cfg['steps']):
    def entry(k,tag):return json.loads(z.read(f'{k}/{j}.{tag}.json'))
    a=entry('A','pre');actual=entry('A','post')
    assert a['LLM']==0 and a['chosen']==a['proposed'] and len(a['history'])==j
    assert a['chosen']==max(range(5),key=lambda i:(a['hypotheses']['score'][i],a['support'][i],i))
    for k in 'BDEFG':
     d=entry(k,'pre');q=entry(k,'post')
     assert d['chosen']==a['chosen'] and d['pair']==a['pair'] and q['frame']==actual['frame']
     assert d['LLM']==0 and q['actual']==actual['actual']
     if k=='D':assert d['params']==q['params']
    d=entry('C','pre');assert d['pair']==a['pair'] and d['LLM']==0
    assert entry('C','post')['actual']==actual['actual']
   audit.append(seed)
 assert max(diff)<1e-10 and len(audit)==32
 report=dict(seeds=audit,values=len(diff),largest_error=max(diff),means={k:statistics.mean(v) for k,v in scores.items()},matched_contexts=48*len(audit),decisions_checked=len(audit)*48)
 with (root/'independent.json').open('x') as f:json.dump(report,f,indent=1)
 print(report['values'],report['largest_error'])
if __name__=='__main__':main()

