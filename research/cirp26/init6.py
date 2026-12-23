from pathlib import Path
import json,sqlite3,hashlib
root=Path(__file__).resolve().parent
prev=root.parent/'CIRP12'
d5=Path('RESEARCH_ROOT/CHRISTUS_CIRP12_20261221_evidence')
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def put(p,obj):
 with Path(p).open('x',encoding='utf8') as f:json.dump(obj,f,ensure_ascii=False,indent=1,allow_nan=False,default=lambda x:x.tolist())
def verify5():
 err=[];rows=(prev/'SHA256SUMS_V.txt').read_text('utf-8-sig').splitlines()
 for row in rows:
  h,f=row.split('  ',1);top,rel=f.split('/',1);p=(prev if top=='branch' else d5)/rel
  if not p.exists() or sha(p)!=h:err.append(f)
 return dict(total=len(rows),errors=err,seal=sha(prev/'SHA256SUMS_V.txt'))
if __name__=='__main__':
 v=verify5();print(v)
 for f in prev.glob('*_V.json'):print(f.name,list(read(f))[:13]);assert sha(root/f.name)==sha(f)
 with sqlite3.connect(root/'live/subject/storage/wphr.db') as db:
  db.execute('update checkpoints set path=replace(path,?,?)',(str(prev),str(root)))
  assert db.execute('pragma quick_check').fetchone()[0]=='ok'
 f=root/'live/unified_subject.json';u=read(f);k=u['self_state']['self_model']['cirp10'];k['path']=k['path'].replace(str(prev),str(root))
 assert sha(Path(k['path']))==k['sha'] and Path(k['path']).resolve().is_relative_to(root)
 f.write_text(json.dumps(u,ensure_ascii=False,indent=1),'utf8')
 with sqlite3.connect((root/'live/long02.db').as_uri()+'?immutable=1',uri=True) as db:
  a=[json.loads(r[0]) for r in db.execute('select data from observed order by seq')]
  assert len(a)==len(set(i['id'] for i in a))==3596 and a[-1]['step']==4549
 put('origin6.json',dict(parent=str(prev),verify=v,step=a[-1]['step'],subject=u['subject_id'],ledger=sha(root/'live/long02.db'),history=[i['id'] for i in a],core=k))
 print(k['path'])

