from base7 import *
import ast,sqlite3
prior=root.parent/'CIRP14'
def behavior(x):
 # support absent, empty or populated ancillary diagnostics; all observations, actions and posterior fields retained
 y=x.copy();cuts=y.pop('cuts',{})
 if not isinstance(cuts,dict):raise ValueError('cuts')
 return y,cuts
def validate():
 f=prior/'SHA256SUMS_VII.txt';assert sha(f)=='f076c9340167675c7f03b119c1a4228b0db6fcf941a0f6cf7568f12ba1c554b1'
 entries=f.read_text('utf8').splitlines()
 for row in entries:
  h,path=row.split('  ',1);assert sha(prior/path)==h,path
 return len(entries)
if __name__=='__main__':
 N=validate();scripts={};reports={}
 for line in (prior/'SHA256SUMS_VII.txt').read_text('utf8').splitlines():
  h,s=line.split('  ',1);p=root/s
  if p.suffix=='.py':
   src=p.read_text('utf-8-sig');scripts[s]=len(src.splitlines())
  if s.startswith(('raw6/','raw7/')):assert sha(p)==h
  if s.startswith('raw7/') and s.endswith('.gz'):
   with gzip.open(p) as f:json.load(f)
  if s.endswith('VII.json'):reports[s]=len(read(p))
  elif s.endswith('VII.md'):reports[s]=len(p.read_text('utf8'))
 with sqlite3.connect(root/'live/subject/storage/wphr.db') as db:
  db.execute('update checkpoints set path=replace(path,?,?)',(str(prior),str(root)))
  assert db.execute('pragma quick_check').fetchone()[0]=='ok'
  paths=[Path(r[0]) for r in db.execute('select path from checkpoints order by rowid desc')]
  assert paths[0].is_relative_to(root) and paths[0].is_file()
 with sqlite3.connect((root/'live/long02.db').as_uri()+'?immutable=1',uri=True) as db:
  ids=[json.loads(v[0]) for v in db.execute('select data from observed order by seq')]
 assert [v['id'] for v in ids]==read('origin6.json')['history'] and ids[-1]['step']==4549
 obs=0;frozen=0;vis=0;hit=0;before=0
 for i in range(32):
  d=fetch('study',142016+i);c=fetch('core',141024+i);b=fetch('confirm',144000+i)
  frozen+=len(c['C']['rows'][30:])
  vis+=sum(t['pre'] for t in b['rows'])
  hit+=sum(t['pre'] and t['flags'][t['chosen']['full']] for t in b['rows'])
  for r in d['E17']:
   for a,z in zip(r['paths']['full'],r['paths']['noCore'],strict=True):
    assert behavior(a)[0]==behavior(z)[0];obs+=1
  h=d['E19']['full']['phases'];assert h[-1]['state']['t']==288
  before+=h[5]['probes']['C']['depend']>h[1]['probes']['C']['depend']
 assert (vis,hit,obs,frozen,before)==(337,82,3840,384,22)
 assert len(read('STRUCTURE_TRANSFER_VII.json')['dossiers'])==40
 v=dict(parent=str(prior),seal=sha(prior/'SHA256SUMS_VII.txt'),verified=N,entries=len(ids),step=4549,ledger=sha(root/'live/long02.db'),subject=read('origin6.json')['subject'],observed=vis,hits=hit,records=obs,held=frozen,relapse=before,priorRegression=sha(prior/'regression7.log'))
 put('ORIGIN_VIII.json',dict(**v,scripts=scripts,docs=reports));print(v)
