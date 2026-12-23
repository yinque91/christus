from migrate10 import *
from view10 import render
def make():
 render()
 h=load(R/'monitor.json');step=h['step']
 assert load(R/'live/unified_subject.json')['step']==step
 assert not any(p.stat().st_size for p in (R/'live').rglob('*-wal'))
 files=[p for p in R.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name not in ('admission.json','admission11.log','admission11.err') and p.suffix not in ('.lock','.tmp','.img') and not p.name.endswith(('-wal','-shm'))]
 files.sort(key=lambda p:p.relative_to(R).parts[0]!='live')
 manifest={p.relative_to(R).as_posix():sha(p) for p in files}
 arc=H/('CIRP11-'+str(step)+'.zip')
 with zipfile.ZipFile(arc,'x',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
  for name,digest in manifest.items():
   b=(R/name).read_bytes();assert hashlib.sha256(b).hexdigest()==digest
   z.writestr('CIRP11/'+name,b)
  assert sha(R/'monitor.json')==manifest['monitor.json'] and sha(R/'live/unified_subject.json')==manifest['live/unified_subject.json']
  z.writestr('CIRP11/archive.json',json.dumps(manifest,indent=1))
  extra={}
  def add(p,n):
   if n in extra:return
   b=p.read_bytes();extra[n]=hashlib.sha256(b).hexdigest();z.writestr(n,b)
  for name in load(R/'data/offline.json')['sources']:
   p=(R/name).resolve();add(p,p.relative_to(H).as_posix())
  for name in load(R/'lock10.json'):
   p=Path(name)
   if p.is_absolute() and p.is_relative_to(H) and p.suffix in ('.py','.sh'):add(p,p.relative_to(H).as_posix())
  for p in (H/'Sight07/public').glob('*.html'):add(p,p.relative_to(H).as_posix())
  src=Path('RESEARCH_ROOT/CHRISTUS_Sight02/runtime/CHRISTUS')
  for p in src.rglob('*.py'):add(p,'runtime-source/'+p.relative_to(src).as_posix())
  z.writestr('external-source.json',json.dumps(extra,indent=1))
 with zipfile.ZipFile(arc) as z:
  assert all(hashlib.sha256(z.read('CIRP11/'+p)).hexdigest()==d for p,d in manifest.items())
  assert all(hashlib.sha256(z.read(p)).hexdigest()==d for p,d in extra.items())
 print(arc.name,len(manifest),len(extra),arc.stat().st_size,sha(arc))
 arc.with_suffix('.sha256').write_text(sha(arc)+'  '+arc.name+'\n','ascii')
if __name__=='__main__':make()
