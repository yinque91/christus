"""Independent streaming endpoint calculation; no learner, scene or scoring import."""
import sys,os,io,zipfile,math,statistics,json,hashlib
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='1'
sys.path.append(str(Path.home()/'workspace/WPHR/.venv/Lib/site-packages'))
import numpy as np
root=Path(__file__).parent.resolve()
def read(path):return json.loads(path.read_bytes())
def main():
 ref=read(root/'outcome3.json');errs=[];cnt=0;paired=[]
 for j,seed in enumerate(read(root/'design3.json')['seeds']):
  loc=root/'formal3';item=read(loc/f'{seed}.json');p=loc/item['file']
  with p.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==item['sha']
  with zipfile.ZipFile(p) as z:
   sums={arm:[] for arm in 'ABCDEFGHI'}
   for kind in 'ABCDEF':
    def get(name):
     return np.load(io.BytesIO(z.read(kind+'/'+name+'.npz')),allow_pickle=False)
    with get('truth') as t:
     effects=t['effects'][12:]
     for arm in sums:
      with get(arm+'/trace') as a:
       for row,truth in zip(a['final'][12:],effects):
        for act in range(1,5):
         d=math.dist(row[2*act:2*act+2],truth[act])
         sums[arm].append(d*d)
       if arm=='A':
        for step,chosen in enumerate(a['chosen']):
         values=a['scores'][step].flatten().tolist()
         supports=a['support'][step].flatten().tolist()
         assert chosen==max(range(20),key=lambda i:(values[i],supports[i],i))
         cnt+=1
   scores={arm:math.sqrt(math.fsum(x)/len(x)) for arm,x in sums.items()}
   errs.extend(abs(scores[k]-ref['endpoints'][k][j]) for k in scores)
   paired.append(scores)
 assert max(errs)<1.e-10
 out=dict(values=len(errs),max_abs=max(errs),recomputed_choices=cnt,means={k:statistics.mean(x[k] for x in paired) for k in paired[0]})
 print(out)
 with (root/'recalculated3.json').open('x') as f:json.dump(out,f,indent=1)
if __name__=='__main__':main()

