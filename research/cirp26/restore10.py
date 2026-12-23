"""Restore exclusively to a new sibling. Does not start any experiment."""
from migrate10 import *
import os
def create(mode):
 assert mode in ('origin','trial','snapshot')
 q=H/('CIRP10_'+mode+'_'+str(time.time_ns()))
 q.mkdir()
 for p in R.iterdir():
  if not p.is_file() or p.suffix not in ('.py','.bat','.html','.json'):continue
  if p.name in ('monitor.json','archive.json'):continue
  shutil.copyfile(p,q/p.name)
 shutil.copytree(R/'christus_hybrid_local',q/'christus_hybrid_local',ignore=shutil.ignore_patterns('__pycache__'))
 if mode!='origin':
  shutil.copytree(R/'data',q/'data')
  shutil.copytree(R/'runs',q/'runs',ignore=shutil.ignore_patterns('*.img','*.lock','*.tmp'))
  if (R/'frames.js').exists():shutil.copyfile(R/'frames.js',q/'frames.js')
 if mode=='snapshot':
  # Recover only from a packaged point-in-time snapshot, never copy a changing live DB.
  index=load(R/'archive.json')
  for path,h in index.items():
   if not path.startswith(('live/','runs/')):continue
   assert not Path(path).is_absolute() and '..' not in Path(path).parts
   assert sha(R/path)==h
   if path.startswith('live/'):
    (q/path).parent.mkdir(exist_ok=True,parents=True);shutil.copyfile(R/path,q/path)
 else:
  with zipfile.ZipFile(R/'phases'/('P1.zip' if mode=='origin' else 'P8.zip')) as z:
   index=json.loads(z.read('manifest10.json'))
   for n in z.namelist():
    if not n.startswith('live/'):continue
    assert '..' not in Path(n).parts
    p=q/n;p.parent.mkdir(exist_ok=True,parents=True)
    p.write_bytes(z.read(n));assert sha(p)==index[n]
 with sqlite3.connect(q/'live/subject/storage/wphr.db') as db:
  assert db.execute('pragma quick_check').fetchone()[0]=='ok'
  for key,path,h in db.execute('select checkpoint_id,path,sha256 from checkpoints').fetchall():
   p=q/'live/subject/storage/checkpoints'/Path(path).name
   if p.is_file():
    assert sha(p)==h
    db.execute('update checkpoints set path=? where checkpoint_id=?',(str(p),key))
 u=load(q/'live/unified_subject.json')
 if mode!='origin':
  m=u['self_state']['self_model']['cirp10']
  assert sha(q/m['path'])==m['sha']
 print('New independent copy',q,u['step'])
if __name__=='__main__':create(sys.argv[1])
