import json,sqlite3,zipfile,shutil,hashlib,os,sys
from pathlib import Path
R=Path(__file__).resolve().parent;V=R.parent;P=V/'CIRP11'
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_bytes())
def db(p):return sqlite3.connect(p.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)
def write(p,d):
 with p.open('x',encoding='utf8') as f:json.dump(d,f,ensure_ascii=False,indent=1)
def main():
 h=read(P/'monitor.json');assert h['mode']=='COMPLETE' and h['step']==4549
 z=V/'CIRP11-4505.zip';assert sha(z)==(V/'CIRP11-4505.sha256').read_text().split()[0]
 (R/'origin').mkdir()
 with zipfile.ZipFile(z) as f:
  for n,hsh in json.loads(f.read('external-source.json')).items():
   if not n.startswith('runtime-source/'):continue
   target=R/n;assert target.resolve().is_relative_to(R/'runtime-source')
   b=f.read(n);assert hashlib.sha256(b).hexdigest()==hsh
   target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(b)
 (R/'runtime-source/configs').mkdir(exist_ok=True)
 shutil.copyfile(V.parent/'Affect09/CHRISTUS/configs/default.json',R/'runtime-source/configs/default.json')
 u=read(P/'live/unified_subject.json');m=u['self_state']['self_model']['cirp10']
 assert u['step']==m['step']==4549 and sha(P/m['path'])==m['sha']
 assert not any(q.stat().st_size for q in (P/'live').rglob('*-wal'))
 sources=[*P.glob('*.py'),*(P/'christus_hybrid_local').glob('*.py'),*(P/'live').rglob('*'),P/m['path'],P/'monitor.json',P/'access_restrictions.json',P/'protocol10.json',P/'design11.json',P/'lock11.json',P/'lock10.json']
 hashes={}
 for p in sources:
  if not p.is_file() or p.suffix=='.lock' or p.name.endswith(('-shm','-wal')):continue
  k=p.relative_to(P).as_posix();q=R/k;q.parent.mkdir(exist_ok=True,parents=True)
  shutil.copyfile(p,q);hashes[k]=sha(p);assert sha(q)==hashes[k]
 with db(P/'live/long02.db') as a:
  assert a.execute('pragma quick_check').fetchone()[0]=='ok'
  count=a.execute('select count(*) from observed').fetchone()[0]
  assert json.loads(a.execute('select data from observed order by seq desc limit 1').fetchone()[0])['step']==4549
 with sqlite3.connect(R/'live/subject/storage/wphr.db') as a:
  assert a.execute('pragma quick_check').fetchone()[0]=='ok'
  for key,path,d,step in a.execute('select checkpoint_id,path,sha256,step from checkpoints').fetchall():
   q=R/'live/subject/storage/checkpoints'/Path(path).name
   if step==4549:assert q.is_file()
   if q.is_file():
    assert sha(q)==d
    a.execute('update checkpoints set path=? where checkpoint_id=?',(str(q),key))
 for n in ['branch.py','brain10.py','cirp.py','sensing.py','runtime10.py','monitor11.py']:shutil.copyfile(P/n,R/'origin'/n)
 b=R/'branch.py';src=b.read_text('utf-8-sig').replace("CODE=Q/'runtime/CHRISTUS'","CODE=ROOT/'runtime-source'").replace("Q/'runtime/deps'","ROOT.parent.parent/'Affect09/deps'")
 b.write_text(src,'utf8')
 write(R/'parent.json',dict(step=u['step'],subject=h.get('subject',u['subject_id']),memory=count,hashes=hashes,model=m,archive=sha(z)))
 print(count,u['step'],u['subject_id'])
if __name__=='__main__':main()

