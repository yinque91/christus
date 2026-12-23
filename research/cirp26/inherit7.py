from init6 import *
import gzip,zipfile,ast
prior=root.parent/'CIRP13'
def validate():
 lines=(prior/'SHA256SUMS_VI.txt').read_text('utf8').splitlines()
 for row in lines:
  h,f=row.split('  ',1)
  assert sha(prior/f)==h,f
 return len(lines)
if __name__=='__main__':
 dest=root/'raw7';dest.mkdir(exist_ok=True)
 docs={}
 for p in prior.glob('*_VI.*'):
  if p.suffix=='.json':docs[p.name]=list(read(p))
  else:docs[p.name]=len(p.read_text('utf8'))
 sources={p.name:len(list(ast.walk(ast.parse(p.read_text('utf-8-sig'))))) for p in prior.glob('*.py')}
 assert validate()==1618
 for p in (prior/'raw6').iterdir():
  assert sha(root/'raw6'/p.name)==sha(p)
  if p.suffix=='.gz':
   with gzip.open(p) as f:json.load(f)
  if p.suffix in ('.zip','.npz'):
   with zipfile.ZipFile(p) as z:assert z.testzip()==None
 db=root/'live/subject/storage/wphr.db'
 with sqlite3.connect(db) as c:
  c.execute('update checkpoints set path=replace(path,?,?)',(str(prior),str(root)))
  assert c.execute('pragma quick_check').fetchone()[0]=='ok'
  paths=[Path(r[0]) for r in c.execute('select path from checkpoints order by rowid desc')]
  assert paths[0].is_relative_to(root) and paths[0].is_file() and sum(p.is_relative_to(root) for p in paths)==90
 origin=read('origin6.json')
 with sqlite3.connect((root/'live/long02.db').as_uri()+'?immutable=1',uri=True) as db:
  a=[json.loads(x[0]) for x in db.execute('select data from observed order by seq')]
 assert len(a)==3596 and a[-1]['step']==4549 and origin['history']==[x['id'] for x in a]
 assert sha(root/'live/long02.db')==origin['ledger']
 q=read('STRUCTURE_FORMATION_VI.json');snap={}
 for n,u in zip(q['seeds'],q['nodes']):
  with gzip.open(f'raw6/main-{n}.gz') as f:d=json.load(f)
  g=d['training']['graph']
  assert len(g['nodes'])==len(u)
  with gzip.open(f'raw6/appearance-{n}.gz') as f:assert len(json.load(f))==48
  with zipfile.ZipFile(f'raw6/pixels-{n}.zip') as z:assert 'at_birth.npz' in z.namelist()
  snap[n]=dict(file=f'raw6/main-{n}.gz',sha=sha(Path(f'raw6/main-{n}.gz')),state=f'raw6/pixels-{n}.zip#at_birth.npz',nodes=len(u),selected=[j for j,v in enumerate(u) if v['passes']],ambiguous=sum(v['kind'].startswith('G') for v in d['agency']))
 assert sum(v['nodes'] for v in snap.values())==178 and sum(len(v['selected']) for v in snap.values())==40
 put('ORIGIN_VII.json',dict(prev=str(prior),seal=sha(prior/'SHA256SUMS_VI.txt'),historicPointers=len(paths)-90,docs=docs,sources=sources,step=4549,ledger=origin['ledger'],entries=len(a),subject=origin['subject'],snap=snap))
 print(len(sources),len(docs),len(snap),'ok')

