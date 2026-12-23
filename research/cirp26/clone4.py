from pathlib import Path
import json,sqlite3,shutil,hashlib
ROOT4=Path(__file__).resolve().parent
P3=ROOT4.parent/'ECI01'
def sha4(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read4(p):return json.loads(p.read_bytes())
def write4(p,x):
 with p.open('x',encoding='utf8') as f:json.dump(x,f,ensure_ascii=False,indent=1,allow_nan=False)
def inherit():
 h=read4(P3/'manifest3.json')['sha256']
 assert sha4(P3/'manifest3.json')==(P3/'manifest3.sha256').read_text().split()[0]
 for f in [*P3.glob('*.py'),P3/'runtime-source',P3/'christus_hybrid_local',P3/'live',P3/'runs',*(P3/k for k in ['protocol10.json','design11.json','parent.json','lineage.json','design2.json','seal2.json','heritage3.json','design3.json','seal3.json'])]:
  if f.is_dir():shutil.copytree(f,ROOT4/f.name,ignore=shutil.ignore_patterns('*.lock','*-shm','*-wal','__pycache__'))
  else:shutil.copyfile(f,ROOT4/f.name)
 for q in ROOT4.rglob('*'):
  if q.is_file() and q.name!='clone4.py':assert sha4(q)==h[q.relative_to(ROOT4).as_posix()]
 with sqlite3.connect(ROOT4/'live/subject/storage/wphr.db') as db:
  db.execute('update checkpoints set path=replace(path,?,?)',(str(P3),str(ROOT4)))
  assert db.execute('pragma quick_check').fetchone()[0]=='ok'
 with sqlite3.connect((ROOT4/'live/long02.db').as_uri()+'?mode=ro&immutable=1',uri=True) as db:
  events=[json.loads(q[0]) for q in db.execute('select data from observed order by seq')]
  assert len(events)==len({x['id'] for x in events})==3596 and events[-1]['step']==4549
 parents={}
 for n in read4(P3/'design3.json')['seeds']:
  parents[n]={}
  for src in ('formal3','agency3'):
   row=read4(P3/src/f'{n}.json');assert sha4(P3/src/row['file'])==row['sha']
   parents[n][src]=[row['file'],row['sha']]
 write4(ROOT4/'inheritance4.json',dict(subject=read4(P3/'parent.json')['subject'],sources=parents,version=sha4(P3/'manifest3.json'),ledger=sha4(ROOT4/'live/long02.db'),entries=len(events),step=4549))
 print(len(parents),len(events))
if __name__=='__main__':inherit()

