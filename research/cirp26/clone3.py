from pathlib import Path
import json,sqlite3,shutil,hashlib
R=Path(__file__).resolve().parent
SRC=R.parent/'CKF01'
def digest3(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read3(f):return json.loads(f.read_bytes())
def make():
 h=read3(SRC/'manifest2.json')['SHA256']
 assert digest3(SRC/'manifest2.json')==(SRC/'manifest2.sha256').read_text().split()[0]
 for p in [*SRC.glob('*.py'),SRC/'runtime-source',SRC/'christus_hybrid_local',SRC/'live',SRC/'runs',*(SRC/k for k in ('protocol10.json','design11.json','parent.json','lineage.json','design2.json','seal2.json'))]:
  if p.is_dir():shutil.copytree(p,R/p.name,ignore=shutil.ignore_patterns('*.lock','*-shm','*-wal','__pycache__'))
  else:shutil.copyfile(p,R/p.name)
 for q in R.rglob('*'):
  if q.is_file() and q.name!='clone3.py':assert digest3(q)==h[q.relative_to(R).as_posix()]
 with sqlite3.connect(R/'live/subject/storage/wphr.db') as db:
  db.execute('update checkpoints set path=replace(path,?,?)',(str(SRC),str(R)))
  assert db.execute('pragma quick_check').fetchone()[0]=='ok'
 with sqlite3.connect((R/'live/long02.db').as_uri()+'?mode=ro&immutable=1',uri=True) as db:
  events=[json.loads(q[0]) for q in db.execute('select data from observed order by seq')]
  assert len(events)==len({x['id'] for x in events})==3596 and events[-1]['step']==4549
 source={}
 for seed in read3(SRC/'design2.json')['seeds']:
  f=SRC/'paired2';row=read3(f/f'{seed}.json');assert digest3(f/row['file'])==row['sha']
  source[seed]=[row['file'],row['sha']]
 with (R/'heritage3.json').open('x') as f:json.dump(dict(seeds=source,parent=digest3(SRC/'manifest2.json'),ledger=digest3(R/'live/long02.db'),step=4549,n=len(events)),f,indent=1)
 print(len(source),'A48 parents',len(events))
if __name__=='__main__':make()

