from pathlib import Path
import json,gzip,statistics as st,hashlib,sys
def sha9(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read9(p):return json.loads(Path(p).read_bytes())
def flat(a):
 if isinstance(a,list):
  for b in a:yield from flat(b)
 else:yield a
def cov(a,b):
 return st.fmean((x-st.fmean(a))*y for x,y in zip(a,b))
def metrics(d):
 p=[v['probes'] for v in d]
 def persistence(k,js):
  values=[]
  for j in js:
   def f(q,t):
    z=q[t][j][k]
    return [int(z==i) for i in range(5)] if k=='a' else list(flat(z))
   a,b=[list(zip(*(f(q,t) for q in p))) for t in (0,2)]
   values.extend(cov(x,y) for x,y in zip(a,b))
  return st.fmean(values)
 def error(r):return [st.fmean((x-y)**2 for x,y in zip(a,b)) for a,b in zip(r['pred'],r['y'])]
 def avg(t):return st.fmean(x for q in p for r in q[t] for x in error(r))
 return dict(prednovel=persistence('pred',range(6,12)),anovel=persistence('a',range(6,12)),regseen=persistence('reg',range(6)),recovery=avg(0)-avg(2),insight=st.fmean(cov(r['score'],error(r)) for q in p for r in q[2]))
if __name__=='__main__':
 assert __debug__
 cfg=read9('protocol9.json')
 for k,h in cfg['hash'].items():assert sha9(k)==h,k
 assert cfg['parent']==sha9('../CIRP15/SHA256SUMS_VIII.txt')
 rows=read9('RESULTS_IX.json')['rows'];largest=0
 for n,s in zip(cfg['seeds'],rows,strict=True):
  f=read9(f'ix/{n}.json');assert f['protocol']==sha9('protocol9.json')
  for k,h in f['files'].items():assert sha9('ix/'+k)==h
  with gzip.open(f'ix/{n}.gz') as z:d=json.load(z)
  assert d['sham'] and not d['llm'] and len(d['data'])==3
  for v in d['data']:
   assert len(v['log'])==108
   for j,r in enumerate(v['log']):assert r['t']==j and r['score'][r['a']]==max(r['score'])
  c=metrics(d['data'])
  largest=max(largest,max(abs(s[k]-c[k]) for k in cfg['primary']))
 print(len(rows),'seeds max primary difference',largest)
 assert largest<1e-12
 seal=Path('SHA256SUMS_IX.txt')
 if '--seal' in sys.argv:
  with seal.open('x',encoding='utf8') as z:
   for p in sorted(Path('.').rglob('*')):
    if p.is_file() and p!=seal and not p.name.endswith(('.lock','.pyc','-shm','-wal')):
     z.write(sha9(p)+'  '+p.as_posix()+'\n')
 if seal.exists():
  lines=seal.read_text('utf8').splitlines()
  for l in lines:
   h,f=l.split('  ',1);assert sha9(f)==h,f
  print(len(lines),sha9(seal))

