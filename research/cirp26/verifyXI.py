"""Independent endpoint and selection audit, standard library only, does not import the agent."""
from pathlib import Path
import hashlib,json,gzip,statistics,math,sys,zipfile
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def loss(p,y):
 m=sum((a-b)**2 for a,b in zip(p,y))/2
 return m/(1+m)
def calculate(d):
 results={}
 for arm in ['full','mean','native','passive','frozen']:
  z={k:[] for k in ['all','stable','changed']}
  for branch in d['branches']:
   rows=branch['arms'][arm]['rows']
   assert len(rows)==36
   for row in rows:
    k=row['k'];a=row['a'];f=row['f']
    assert k==(0 if arm=='native' else f.index(min(f)))
    s=row['orig'] if arm=='passive' else row['score']
    assert a==max(range(5),key=lambda i:(s[i],row['support'][i],i))
    assert row['y']==row['yAll'][a]
    assert abs(loss(row['p'][a],row['y'])-row['loss'][k])<1e-11
    v=statistics.fmean(loss(p,y) for p,y in zip(row['p'],row['yAll'],strict=True))
    z['all'].append(v)
    if row['tag'] in z:z[row['tag']].append(v)
  results[arm]={k:statistics.fmean(v) for k,v in z.items()}
 def diff(k,t='all'):return results[k][t]-results['full'][t]
 return dict(correct=diff('native','changed'),retain=diff('native','stable'),agency=diff('passive'),context=diff('mean'),online=diff('frozen'))
def verify():
 cfg=read('PROTOCOL_XI.json')
 for k,h in cfg['hash'].items():assert sha(k)==h,k
 assert sha('CHRISTUS长期研究总纲.md')==sha('../../CHRISTUS长期研究总纲.md')
 assert sha('transferXI.py')==read('transfer_protocolXI.json')['code']
 old=Path('../CIRP17')
 assert sha(old/'SHA256SUMS_X.txt')==sha('SHA256SUMS_X.txt')
 for line in (old/'SHA256SUMS_X.txt').read_text('utf8').splitlines():
  h,k=line.split('  ',1);assert sha(old/k)==h,k
  if k.startswith(('ix/','phaseX/')):assert sha(k)==h,k
 r=read('RESULTS_XI.json');err=0;allrows=[]
 for idx,n in enumerate(cfg['parents']):
  folder=Path('phaseXI');meta=read(folder/f'{n}.json')
  assert meta['protocol']==sha('PROTOCOL_XI.json')
  for name,h in meta['hash'].items():assert sha(folder/name)==h
  for i in range(3):
   with zipfile.ZipFile(folder/f'{n}-{i}.zip') as z:assert z.testzip() is None and len(json.loads(z.read('bank'))['act'])==472
  with gzip.open(folder/f'{n}.gz') as f:d=json.load(f)
  assert d['parent']==n and d['seed']==cfg['seeds'][idx] and d['llm']==0
  calc=calculate(d);allrows.append(calc)
  err=max(err,max(abs(calc[k]-r['paired'][idx][k]) for k in calc))
  with gzip.open(f'blindXI/{n}.gz') as f:panels=json.load(f)
  assert len(panels)==3 and all(len(v)==12 for v in panels)
  assert all(v['options']['full']==v['options']['restore'] for u in panels for v in u)
 for k in cfg['primary']:
  a=[v[k] for v in allrows];w=sum(x>1e-12 for x in a);l=sum(x< -1e-12 for x in a)
  p=min(1.,10*sum(math.comb(w+l,i) for i in range(min(w,l)+1))/2**(w+l))
  assert abs(p-r['summary'][k]['p'])<1e-12
  err=max(err,abs(statistics.fmean(a)-r['summary'][k]['mean']))
 assert err<1e-11
 print('32 blocks, 96 branches, 17280 decisions, maximum difference',err,flush=True)
if __name__=='__main__':
 if not __debug__:raise RuntimeError()
 verify()
 seal=Path('SHA256SUMS_XI.txt')
 if '--seal' in sys.argv:
  with seal.open('x',encoding='utf8') as h:
   for p in sorted(Path('.').rglob('*')):
    if p.is_file() and p!=seal and not p.name.endswith(('.lock','.pyc','-wal','-shm')):h.write(sha(p)+'  '+p.as_posix()+'\n')
 if seal.exists():
  lines=seal.read_text('utf8').splitlines()
  for row in lines:
   h,p=row.split('  ',1);assert sha(p)==h,p
  print('files',len(lines),sha(seal))

