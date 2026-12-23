"""Independent recomputation of all seven primary effects using Python standard library."""
from verify9 import read9,sha9,st,Path,json,gzip,sys
from itertools import permutations
from math import comb
def load(folder,n):
 base=Path('phaseX')/folder;idx=read9(base/f'{n}.json')
 assert idx['stamp']==sha9('PROTOCOL_X.json') and idx['llm']==0
 for f,h in idx['files'].items():assert sha9(base/f)==h
 with gzip.open(base/f'{n}.gz') as r:return json.load(r)
def means(r):
 return [st.fmean(v['pred'][j][l]-v['y'][j][l] for v in r) for j in range(5) for l in range(2)]
def mse(x,y):return st.fmean((a-b)**2 for u,v in zip(x,y) for a,b in zip(u,v))
def verify(n):
 x=load('',n);f=load('fork',n);paths=load('paths',n)['rows']
 for k in ['stats','other','challenge']:load(k,n)
 with gzip.open(f'ix/{n}.gz') as g:d=json.load(g)
 a=[means(v['probes'][0]) for v in d['data']];b=[means(v) for v in x['probes'][-1]]
 cost=[mse(a,[b[z] for z in p]) for p in permutations(range(3))]
 # centering subtracts the same constant for every permutation
 q=dict(blind256=int(cost[0]+1e-12<min(cost[1:])))
 logs=x['log'];rows=sum(logs,[])
 assert len(rows)==552 and x['llm']==0
 for k,i in zip(['env','pool','peer'],[1,2,3]):
  q[k]=st.fmean((r['est'][i][0]-int(r['error']<=1))**2-(r['est'][0][0]-int(r['error']<=1))**2 for r in rows)
 votes=[]
 for trial in zip(*logs):
  for r in trial:
   pr=r['est'][0][2:7];values=[pr[z['a']] for z in trial]
   votes.append(int(pr[r['a']]==max(values))/values.count(max(values)))
 q['social']=st.fmean(votes)-1/3
 def loss(k):return st.fmean(mse(r['p'],r['y']) for v in f['log'] for r in v['arms'][k]['rows'])
 q['regulate']=loss('removed')-loss('full')
 z=[v for v in paths if sorted(v['full'][0]['score'])[-2]<max(v['full'][0]['score'])]
 q['nonTie']=sum(v['full'][0]['a']!=v['reg'][0]['a'] for v in z)/max(len(z),1)
 return q
if __name__=='__main__':
 if not __debug__:raise RuntimeError()
 p=read9('PROTOCOL_X.json')
 for f,h in p['hash'].items():assert sha9(f)==h,f
 res=read9('RESULTS_X.json')
 for k,v in read9('inheritX.json')['check'].items():
  seal=Path('..')/k/('SHA256SUMS_'+('VIII' if k=='CIRP15' else 'IX')+'.txt')
  assert sha9(seal)==v[1]
  for line in seal.read_text('utf8').splitlines():
   h,f=line.split('  ',1);assert sha9(seal.parent/f)==h,f
 err=0
 for n,row in zip(p['parents'],res['rows'],strict=True):
  q=verify(n);err=max(err,max(abs(q[k]-row[k]) for k in p['primary']))
 assert err<1e-12
 print('32 blocks 7 endpoints maximum error',err)
 seal=Path('SHA256SUMS_X.txt')
 if '--seal' in sys.argv:
  with seal.open('x',encoding='utf8') as z:
   for f in sorted(Path('.').rglob('*')):
    if f.is_file() and f!=seal and not f.name.endswith(('.lock','.pyc','-shm','-wal')):z.write(sha9(f)+'  '+f.as_posix()+'\n')
 if seal.exists():
  lines=seal.read_text('utf8').splitlines()
  for row in lines:
   h,k=row.split('  ',1);assert sha9(k)==h,k
  print(len(lines),sha9(seal))

