"""Integrity only. Never imports production code or starts a subject."""
from pathlib import Path
import sys,json,hashlib,csv,collections,re
root=Path(__file__).resolve().parent
def load(k):return json.loads((root/k).read_bytes())
def hashfile(p):
 with p.open('rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()
def verify(base,name):
 lines=(base/name).read_text(encoding='utf8').splitlines()
 for s in lines:
  h,f=s.split('  ',1);p=base/f
  assert p.resolve().is_relative_to(base.resolve()) and hashfile(p)==h,p
 return len(lines)
def checks():
 assert __debug__
 d=load('audit15/branches.json');g=load('audit15/graph_verified.json')
 v=d['rows'];assert len(v)==96 and len(set((b['n'],b['i']) for b in v))==96
 assert len(g['rows'])==178 and len(g['inputs'])==64
 assert not load('audit15/inventory.json')['errors'] and not load('audit15/archive.json')['errors']
 assert all(r['endN']-r['startN']==r['experienceUpdates'] for r in v)
 assert len({p['path'] for b in v for p in b['snapshots']})==647
 assert all(sum(b['ops'].values())==60 and sum(b['allops'].values())==1560 and not b['outside'] for b in v)
 assert sum(x['ok'] for x in g['rows'])==40 and sum(x['nested'] for x in g['rows'])==38
 assert sum(r['experienceUpdates']==0 for r in v)==29
 assert len(load('audit15/ledger.json')['reflect'])==21
 assert load('audit15/ledger.json')['rows']==3596
 assert d['summary']['maxima']==[0,0]
 assert verify(root,'SHA256SUMS_XIV.txt')==3654
 print('PASS 96 branches / 647 snapshots / 178 graph instances / 3596 unique IDs / 3654 inherited hashes')
def export():
 d=load('audit15/branches.json')
 with open(root/'audit15/branches.csv','x',encoding='utf-8-sig',newline='') as f:
  w=csv.writer(f);w.writerow(['历史组','分支','快照数','末步','实践数','重估数','新反馈更新项','可检索地址数','自身历史Brier','同组历史Brier','打乱后果Brier','零更新Brier','末步前最新快照'])
  for r in d['rows']:
   w.writerow([r['n'],r['i'],len(r['snapshots']),r['slotEnd'],sum(r['ops'].get(k,0) for k in ('PROBE','PRACTICE')),r['ops'].get('REEVALUATE',0),r['experienceUpdates'],r['idScope'],*[z[0] for z in r['models']],r['snapshots'][-1]['path']])
 old=load('audit15/inventory.json');src=Path(old['origin'])
 with (root/'audit15/report_index.md').open('x',encoding='utf8') as f:
  f.write('# 历史文档位置与内容指纹\n\n同哈希为相同内容，不能重复计证据。\n\n')
  for line in (root/'audit15/files.jsonl').read_text('utf8').splitlines():
   k,b,h,kind=json.loads(line)
   if kind!='report':continue
   x=k.split('/',1);p=(src if x[0]=='outputs' else root)/x[1]
   f.write(f"- [{k}]({p.as_posix().replace(' ','%20')})　{h[:16]}\n")
def seal():
 files=[p for p in root.iterdir() if p.is_file() and (p.name.endswith(('15.py','_XV.md','_XV.bat')))]
 files+=list((root/'audit15').glob('*'))+[root/'SHA256SUMS_XIV.txt']
 with (root/'SHA256SUMS_XV.txt').open('x',encoding='utf8') as f:
  for p in sorted(files):f.write(hashfile(p)+'  '+p.relative_to(root).as_posix()+'\n')
if __name__=='__main__':
 if 'export' in sys.argv:export()
 elif 'origin' in sys.argv:
  base=Path('RESEARCH_ROOT/CHRISTUS-CIRP21')
  assert hashfile(base/'SHA256SUMS_XIV.txt')==hashfile(root/'SHA256SUMS_XIV.txt')
  print('Parent',verify(base,'SHA256SUMS_XIV.txt'))
 else:
  checks()
  if 'seal' in sys.argv:seal()
  if (root/'SHA256SUMS_XV.txt').exists():print('Phase XV',verify(root,'SHA256SUMS_XV.txt'))
