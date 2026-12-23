from analysis17 import *
assert seal()==read(P/'design.json')['files']
assert digest(P/'evaluate.py')==read(P/'testfreeze.json')['code']
assert digest(P/'equal.py')==read(R/'equal'/'plan.json')['code']
assert len(list(R.glob('??_*/state*.npz')))==320 and len(list(R.glob('??_*/log*.npz')))==320
assert len(list(R.glob('probe*/other.npz')))==32
res=read(P/'results.json');r=read(P/'verified.json')
assert np.max(abs(np.array(r['delta'])-np.stack([res[str(t)]['delta']['raw'] for t in times[1:]],1)))<1e-12
for t in [1536,1920]:
 assert len(res[str(t)]['personal']['raw'])==16
for s in signs:
 h=Life([0,1,2],12345,spin=s)
 b=Life([0,1,2],12345,spin=0)
 h.w.nature();b.w.nature()
 assert np.allclose(np.linalg.norm(h.w.v,axis=1),np.linalg.norm(b.w.v,axis=1))
 assert np.array_equal(h.w.force,b.w.force)
 assert np.array_equal(h.d.core.h,b.d.core.h)
 assert not np.array_equal(h.w.v,b.w.v)
assert not any(R.rglob('*.tmp*'))
manifest=P/'SHA256SUMS_XVII.txt'
def lines():
 for f in sorted(P.rglob('*')):
  if f.is_file() and f!=manifest and f.suffix not in ['.lock','.pyc'] and f.name not in ['STOP','PAUSE']:
   yield digest(f)+'  '+f.relative_to(P).as_posix()
if '--seal' in sys.argv:
 with manifest.open('x',encoding='utf8',newline='\n') as f:
  for line in lines():f.write(line+'\n')
x=manifest.read_text().splitlines()
assert list(lines())==x
print('PASS',len(x),digest(manifest))
