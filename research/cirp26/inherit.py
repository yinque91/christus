from pathlib import Path
import json,shutil,sqlite3,hashlib
R=Path(__file__).resolve().parent
S=R.parent/'MFSC11'
def hashfile(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def copy():
 h=json.loads((S/'source_manifest.json').read_bytes())['entries']
 for f in [*S.glob('*.py'), S/'runtime-source',S/'christus_hybrid_local',S/'live',S/'runs',S/'parent.json',S/'protocol10.json',S/'design11.json']:
  if f.is_dir():shutil.copytree(f,R/f.name,ignore=shutil.ignore_patterns('*.lock','*-shm','*-wal','__pycache__'))
  else:shutil.copyfile(f,R/f.name)
 for p in R.rglob('*'):
  if p.is_file() and p.name!='inherit.py':assert hashfile(p)==h[p.relative_to(R).as_posix()]
 with sqlite3.connect(R/'live/subject/storage/wphr.db') as a:
  a.execute('update checkpoints set path=replace(path,?,?)',(str(S),str(R)))
  assert a.execute('pragma quick_check').fetchone()[0]=='ok'
 with sqlite3.connect((R/'live/long02.db').as_uri()+'?mode=ro&immutable=1',uri=True) as a:
  assert a.execute('pragma quick_check').fetchone()[0]=='ok'
  ids=[json.loads(x[0])['id'] for x in a.execute('select data from observed')]
  assert len(set(ids))==len(ids)==3596
 with (R/'lineage.json').open('x') as f:json.dump(dict(source=hashfile(S/'source_manifest.json'),ledger=hashfile(R/'live/long02.db'),ids=len(ids),step=4549),f)
if __name__=='__main__':copy()

