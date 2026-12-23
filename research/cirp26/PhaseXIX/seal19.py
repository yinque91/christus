from run19 import *
assert hashes()==read(P/'freeze.json')['code']
for name,code in [('testfreeze','test19'),('extra','loss'),('extra2','loss2')]:
 assert read(P/(name+'.json'))['code']==digest(P/(code+'.py'))
assert not list(D.rglob('*.tmp'))
for k in range(32):
 for i in range(8):
  p=path(k,i)
  assert (p/'probe.npz').is_file()
  for t in (192,256):
   for s in S:
    for suffix in ('','_log'):assert (p/f'{s}_{t}{suffix}.npz').is_file()
 for label in ['replace','loss','live']:assert (path(k,k%8)/(label+'.npz')).is_file()
manifest=P/'SHA256SUMS_XIX.txt'
def entries():
 return [digest(p)+'  '+p.relative_to(P).as_posix() for p in sorted(P.rglob('*')) if p.is_file() and p!=manifest and p.suffix not in ['.lock','.pyc'] and p.name not in ['STOP','PAUSE']]
if '--seal' in sys.argv:
 with manifest.open('x',encoding='utf8',newline='\n') as f:f.write('\n'.join(entries())+'\n')
rows=entries();assert rows==manifest.read_text().splitlines()
print('PASS',len(rows),digest(manifest))
