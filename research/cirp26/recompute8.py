"""Independent endpoints. Standard library only, no subject imports or target labels fed to inference."""
import json,gzip,statistics as st,math,hashlib,sys
from pathlib import Path
def read(path):return json.loads(Path(path).read_bytes())
def trace(k,t,n):
 d=Path('CIRP15-'+k);idx=read(d/f'{t}-{n}.idx')
 p=d/idx['file']
 assert hashlib.sha256(p.read_bytes()).hexdigest()==idx['sha'] and idx['llm']==0
 with gzip.open(p) as f:return json.load(f)
def flat(x):
 if isinstance(x,list):
  for a in x:yield from flat(a)
 else:yield x
def mse(x,y):return st.fmean((a-b)**2 for a,b in zip(flat(x),flat(y),strict=True))
def prob(v):return 1/(1+math.exp(-min(45,max(-45,v))))
def project(x,w):return [sum(a*b for a,b in zip(x,c)) for c in zip(*w)]
def forward(d,n):
 W=d['params']['learn'];P=d['streams']['transfer'][n%8];i=n%12
 h=[0.]*8;v=[0.,0.];state=0.;largest=0.
 for j,y in enumerate(P['e']):
  z=P['v'][j][i];delta=[x-u for x,u in zip(z,v)];v=z
  u=[y[i]/2,abs(y[i])/2,*z,*delta,st.fmean(map(abs,delta)),*h,1.]
  h=list(map(math.tanh,project(u,W[0])))
  r,g=map(prob,project(h+[1.],W[1]));state=r*state+2*g*y[i]
  largest=max(largest,abs(prob(state)-P['posterior']['learn'][j][i]))
 return largest
def coreforward(d):
 x=d['snapshots'][1]['C'];h=x['h'];last=x['prev'];largest=0.
 for r in d['rows'][72:]:
  z=[max(-3,min(3,(u-m)/math.sqrt(s))) for u,m,s in zip(r['x'],x['avg'],x['sq'])]
  for a in range(5):
   f=z+[float(j==a) for j in range(5)]+last+[1.]+h
   state=[.35*q+.65*math.tanh(v) for v,q in zip(project(f,x['w']),h)]
   p=[5*v for v in project(state+[1.],x['v'])]
   largest=max(largest,max(abs(v-w) for v,w in zip(p,r['pred']['C'][a])))
   if a==r['a']:new=state
  h=new;last=[v/5 for v in r['truth'][r['a']]]
 return largest
def scores(d,c):
 def err(stage,k,classes):
  e=[]
  for r in d['streams'][stage]:
   if r['case'] not in classes:continue
   p=r['posterior'][k]
   if stage=='transfer':e.append(st.fmean((.2+.6*x-y)**2 for x,y in zip(flat(p),flat(r['next']))))
   else:
    j=0 if stage=='evidence' else (65 if r['case']=='H' else 20)
    e.append(mse(p[j:],r['truth'][j:]))
  return st.fmean(e)
 def delta(k,cls):return err(k,'initial' if k=='transfer' else 'original',cls)-err(k,'learn',cls)
 def hits(k):
  r=d['active']['paths'][k]['rows'];truth=d['active']['labels'];total=0
  for i in range(16,44):
   a=r[i]['a'];flag=r[i]['w'][0]>.75 and max(mse(t['p'][t['a']],t['y']) for t in r[i-3:i])<4
   assert flag==r[i]['pre']
   total+=int(flag and a>0 and truth[i][a][0]!=truth[i][a][1])
  return total/28
 def loss(k):return st.fmean(mse(z['pred'][k],z['truth']) for z in c['rows'][72:])
 def relapse(k):
  def dep(j):
   q=d['continued'][k]['probes'][j]['tests']['full'];return mse(q['p'],q['alt'])
  return int(dep(5)>dep(3))
 return dict(E21=delta('evidence','ACH'),E22=delta('transfer','ABCDEFGH'),E23correction=delta('revision','BDH'),E23retention=delta('revision','AF'),E24=hits('learn')-hits('count'),E25=loss('D')-loss('C'),E26=relapse('original')-relapse('learn'))
def verify(group):
 s='A' if group=='discovery' else 'C';b='B' if s=='A' else 'C'
 with gzip.open(Path('CIRP15-'+s)/(group+'-stats.gz')) as f:r=json.load(f)
 discrepancies=[];pairs=[]
 for n,row in zip(r['seeds'],r['rows'],strict=True):
  d=trace(s,'study',n);c=trace(b,'core',n)
  observed=scores(d,c);pairs.append(observed)
  discrepancies.extend(abs(u-row['primary'][k]) for k,u in observed.items())
  discrepancies.extend([forward(d,n),coreforward(c)])
 for k,v in r['primary'].items():
  a=[u[k] for u in pairs];m=sum(u!=0 for u in a);w=sum(u>0 for u in a)
  p=sum(math.comb(m,j) for j in range(m+1) if abs(2*j-m)>=abs(2*w-m))/2**m
  discrepancies.extend((abs(st.fmean(a)-v['mean']),abs(v['p']-p)))
 assert max(discrepancies)<1e-8,max(discrepancies)
 print(group,len(pairs),'pairs 7 endpoints, gate probes and all held minimal-core predictions. maximum error',max(discrepancies))
if __name__=='__main__':verify(sys.argv[1])
