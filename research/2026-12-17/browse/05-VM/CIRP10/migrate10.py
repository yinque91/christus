import json,hashlib,zipfile,sqlite3,shutil,time,sys
from pathlib import Path
R=Path(__file__).parent.resolve();H=R.parent;P=H/'Inquiry09B'
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(p):return json.loads(p.read_bytes())
def backup(step):
 f=R/'phases';f.mkdir(exist_ok=True)
 with zipfile.ZipFile(f/(step+'.zip'),'x',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
  manifest={}
  for p in R.rglob('*'):
   if not p.is_file() or p.relative_to(R).parts[0] in ('phases','runs','controls','data') or '__pycache__' in p.parts or p.suffix in ('.lock','.zip'):continue
   name=p.relative_to(R).as_posix()
   if not name.startswith('live/') or step in ('P1','P7','P8'):z.write(p,name)
   manifest[name]=sha(p)
  z.writestr('manifest10.json',json.dumps(manifest,indent=1))
 print(step,len(manifest))
def migrate():
 archive=H/'Inquiry09-4493.zip'
 assert sha(archive)==(H/'Inquiry09-4493.sha256').read_text().split()[0]
 assert not (R/'live').exists()
 with zipfile.ZipFile(archive) as z:
  src=json.loads(z.read('SHA256.json'))
  for k,d in src.items():
   if not k.startswith('Inquiry09B/'):continue
   assert sha(H/k)==d
   name=k.split('/',1)[1]
   if name.startswith(('live/','christus_hybrid_local/')) or name in ('branch.py','effects03.py','network01.py','world01.py','video09.py','access_restrictions.json'):
    f=R/name;f.parent.mkdir(exist_ok=True,parents=True);shutil.copyfile(H/k,f)
 u=load(R/'live/unified_subject.json')
 assert u['step']==4493
 with sqlite3.connect(R/'live/subject/storage/wphr.db') as db:
  assert db.execute('pragma quick_check').fetchone()[0]=='ok'
  for key,path,h,step in db.execute('select checkpoint_id,path,sha256,step from checkpoints').fetchall():
   q=R/'live/subject/storage/checkpoints'/Path(path).name
   if step==4493:assert q.exists()
   if q.exists():
    assert sha(q)==h
    db.execute('update checkpoints set path=? where checkpoint_id=?',(str(q),key))
 with sqlite3.connect(R/'live/long02.db') as db:
  assert db.execute('pragma quick_check').fetchone()[0]=='ok'
  n=db.execute('select count(*) from observed').fetchone()[0]
  assert json.loads(db.execute('select data from observed order by seq desc limit 1').fetchone()[0])['step']==4493
 info=dict(identity=u['subject_id'],step=u['step'],records=n,archive=sha(archive),python=sys.version,source={k:v for k,v in src.items() if k.startswith('Inquiry09B/')})
 print(info['identity'],n)
 (R/'origin10.json').write_text(json.dumps(info,indent=1))
if __name__=='__main__':
 if sys.argv[1]=='P0':migrate()
 else:backup(sys.argv[1])
