"""Read-only verifier. Only Python standard library."""
from pathlib import Path
import hashlib,math,gzip,statistics as st,sys,json,zipfile
def digest(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def obj(p):return json.loads(Path(p).read_bytes())
def data(k,n):
 f=Path('phaseXII')/f'{k}-{n}.gz'
 d=obj(f.with_suffix('.json'))
 for name,h in d['hash'].items():assert digest(f.parent/name)==h
 assert not d['llm'] and d['protocol']==digest('PROTOCOL_XII.json')
 with gzip.open(f) as v:return json.load(v),d['time']
def score(p,y):
 return st.fmean(1-2/(2+(u-x)**2+(v-z)**2) for (u,v),(x,z) in zip(p,y,strict=True))
def verify(n):
 a,t=data('quiet',n);b,s=data('wake',n);r=[]
 for i,(q,w) in enumerate(zip(a['rows'],b['trials'],strict=True)):
  assert q['pre'][1:3]==[5037,472]
  for arm in ['active','conservative']:
   run=q['runs'][arm]
   for j,v in enumerate(run['logs']):
    values=[0]+v['g']
    assert values.index(max(values))-1==v['index']==run['ix'][j]
    assert run['W'][j]==v['pre']
    if v['index']<0:assert run['W'][j]==run['W'][j+1]
  assert sum(k>=0 for k in q['runs']['random']['ix'])==sum(k>=0 for k in q['runs']['active']['ix'])
  h={}
  for k in ['active','wait','shuffled']:
   vals=[]
   for z in w['probes']:
    u=z['u'];m=q['runs'][k]['W'][-1]
    v=[sum(x*y for x,y in zip(u,c)) for c in zip(*m)]
    j=v.index(min(v));assert j==z['opts'][k]['method']
    vals.append(score(z['forecasts'][j],z['y']))
   h[k]=st.fmean(vals)
  def measure(k,block):
   rows=w['live'][k]['rows']
   assert len(rows)==24
   return st.fmean(score(v['p'],v['yAll']) for v in rows[block])
  def gain(k,block=slice(None)):return measure(k,block)-measure('active',block)
  r.append(dict(held=h['wait']-h['active'],ordered=h['shuffled']-h['active'],practice=gain('wait'),selective=gain('random'),adapt=gain('wait',slice(8,16)),retain=gain('wait',slice(16,24))))
  with zipfile.ZipFile(f'phaseXII/end-{n}-{i}.zip') as f:assert f.testzip() is None and len(json.loads(f.read('bank'))['ids'])==496
 return {k:st.fmean(v[k] for v in r) for k in r[0]},t,s
def check():
 cfg=obj('PROTOCOL_XII.json');res=obj('RESULTS_XII.json')
 for f,h in cfg['code'].items():assert digest(f)==h,f
 old=Path('../CIRP18')
 assert digest(old/'SHA256SUMS_XI.txt')==digest('SHA256SUMS_XI.txt')
 for row in (old/'SHA256SUMS_XI.txt').read_text('utf8').splitlines():
  h,f=row.split('  ',1);assert digest(old/f)==h,f
  if f.startswith(('phaseXI/','phaseX/','ix/')):assert digest(f)==h,f
 mx=0;qs=[];ws=[];rows=[]
 for n,z in zip(cfg['parents'],res['paired'],strict=True):
  e,t,s=verify(n);qs.append(t);ws.append(s);rows.append(e)
  mx=max(mx,max(abs(e[k]-z[k]) for k in e))
 assert max(qs)<min(ws) and mx<1e-11
 for k,e in res['primary'].items():
  x=[r[k] for r in rows];w=sum(v>1e-12 for v in x);l=sum(v< -1e-12 for v in x)
  p=min(1,12*sum(math.comb(w+l,i) for i in range(min(w,l)+1))/2**(w+l))
  assert abs(e['p']-p)<1e-12 and abs(e['mean']-st.fmean(x))<1e-11
 print('32 pairs, 96 branches, six endpoints, maximum discrepancy',mx,flush=True)
if __name__=='__main__':
 if not __debug__:raise RuntimeError()
 check();seal=Path('SHA256SUMS_XII.txt')
 if '--seal' in sys.argv:
  with seal.open('x',encoding='utf8') as h:
   for p in sorted(Path('.').rglob('*')):
    if p.is_file() and p!=seal and not p.name.endswith(('.lock','.pyc','-wal','-shm')):h.write(digest(p)+'  '+p.as_posix()+'\n')
 if seal.exists():
  rows=seal.read_text('utf8').splitlines()
  for row in rows:
   h,f=row.split('  ',1);assert digest(f)==h,f
  print('verified',len(rows),digest(seal))

