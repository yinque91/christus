from grow import *
assert fingerprints()==read(P/'freeze.json')['files']
assert read(P/'testfreeze.json')['code']==digest(P/'measure.py')
assert len(list(D.glob('??_*/L*.npz')))==1024
for f in ('controls','features','behavior','bank','equal'):assert len(list(D.glob('??_*/'+f+'.npz')))==64
assert not list(D.rglob('*.tmp'))
q=P/'SHA256SUMS_XVIII.txt'
def build():
 return [digest(p)+'  '+p.relative_to(P).as_posix() for p in sorted(P.rglob('*')) if p.is_file() and p!=q and p.suffix not in ('.lock','.pyc') and p.name not in ('PAUSE','STOP')]
if '--seal' in sys.argv:
 with q.open('x',encoding='utf8',newline='\n') as f:f.write('\n'.join(build())+'\n')
z=build();assert q.read_text().splitlines()==z
print('PASS',len(z),digest(q))

