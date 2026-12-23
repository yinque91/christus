"""Standalone Python replay from recorded numerical observations; no learner imports."""
import math,statistics,json,hashlib,random,time,zipfile,os,sys,ctypes
from pathlib import Path
DIR=Path('RESEARCH_ROOT/CHRISTUS_AMD01_20261221_evidence')
def read(p):return json.loads(p.read_bytes())
def zread(z,k):return json.loads(z.read(k+'.json'))
def pair(v,w,op):return [op(a,b) for a,b in zip(v,w)]
def ev(t,x):
 if type(t)==int:return x[t]
 j,a,b=t
 return pair(ev(a,x),ev(b,x),[lambda s,e:s+e,lambda s,e:s-e,lambda s,e:(s+e)/2,max,min][j])
def dot(v,w):return math.fsum(a*b for a,b in zip(v,w))
def residual_energy(x):
 # Orthogonal projection, independent of the original least squares implementation.
 cols=[[u for row in x for u in row[j]] for j in range(10)]
 basis=[]
 def remove(v):
  for _ in range(2):
   for b in basis:
    c=dot(v,b);v=[a-c*d for a,d in zip(v,b)]
  return v
 for v in cols[1:]:
  r=remove(v);length=math.sqrt(dot(r,r))
  if length>1e-6:basis.append([c/length for c in r])
 r=remove(cols[0]);return dot(r,r)
def check(entry,trees):
 x=entry['inputs']
 values=[[ev(t,row) for t in trees] for row in x]
 prefix={0:entry['y0']}
 for step in entry['steps']:prefix[step[0]]=step[3]
 w=[];err=[];dep=[]
 for j,t in enumerate(trees):
  dz=[math.dist(values[i][j],y)**2 for i,y in prefix.items()]
  w.append(math.prod((1+v/2)**(-2) for v in dz))
  err.append(statistics.mean(dz))
  dep.append(math.dist(values[0][j],ev(t,[[0.,0.]]+x[0][1:]))>.5)
 unscaled=sum(a for a,b in zip(w,dep) if b)/sum(w)
 q=residual_energy(x)
 return .5+(unscaled-.5)*q/(1+q)*math.exp(-min(err)/8)
def signature(t,samples):
 vals=[round(v,6) for row in samples for v in ev(t,row)]
 return hashlib.sha256(str(vals).encode()).hexdigest()
def main():
 ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1),0x40)
 design=read(Path('protocol4.json'));deadline=time.time()+1400
 seedwise=[];labels={};diff=[];checks=0
 gen=random.Random(932);samples=[[[gen.randint(-18,18) for _ in range(2)] for _ in range(10)] for i in range(128)]
 primitives=[signature(j,samples) for j in range(10)]
 prior=signature([0,[1,2,1],0],samples)
 for n in design['seeds']:
  p=DIR/'formal4'/f'{n}.json'
  while not p.is_file():
   if time.time()>deadline:raise TimeoutError()
   time.sleep(2)
  idx=read(p);packet=p.parent/idx['file']
  with packet.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==idx['sha']
  with zipfile.ZipFile(packet) as z:
   assert z.testzip() is None
   truth=zread(z,'novel/oracle');row={}
   for a in design['arms']:
    path='arms/'+a;entries=zread(z,path+'/test');b=zread(z,path+'/final')['bank']
    if a=='A':
     for t in b:
      code=signature(t,samples);labels[str(t)]=dict(signature=code,leaf=code in primitives,old_prediction=code==prior)
    score=[]
    for d,o in zip(entries,truth):
     v=d['evidence'][-1]['p']
     if a=='A':
      actual=check(d,b);diff.append(abs(v-actual));v=actual
     assert len(d['steps'])==2 and len(set(s[0] for s in d['steps']))==2 and not d['llm']
     checks+=1
     if o['kind']!='C':score.append((v-o['role'])**2)
    row[a]=statistics.mean(score)
   seedwise.append(row)
 rep=read(DIR/'results4.json') if (DIR/'results4.json').exists() else None
 report=dict(seedwise=seedwise,checks=checks,max_posterior_difference=max(diff),programs=labels,distinct=len(set(v['signature'] for v in labels.values())))
 if rep:report['endpoint_difference']=max(abs(row[a]-rep['losses'][a][i]) for i,row in enumerate(seedwise) for a in design['arms'])
 with (DIR/'independent4.json').open('x') as f:json.dump(report,f,indent=1)
 print(checks,max(diff))
if __name__=='__main__':main()

