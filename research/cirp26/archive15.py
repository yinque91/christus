import json,hashlib,ast,zipfile,collections
from pathlib import Path
base=Path('audit15')
def get(p):return json.loads((base/p).read_bytes())
sources=[json.loads(x) for x in (base/'files.jsonl').read_text('utf8').splitlines()]
seen={v[2] for v in sources if v[2]}
home=Path(get('inventory.json')['origin'])
getSkip=get("inventory.json")["exclude"]
tot=collections.Counter();skip=[];found=set()
with (base/'archive_sources.jsonl').open('x',encoding='utf8') as f:
 for rel,s,_,k in sources:
  if not rel.startswith('outputs/') or not rel.lower().endswith('.zip'):continue
  p=home/rel[8:]
  if 'VMDesktop' in p.parts and p.parent.name in ('ix','raw6','phaseX','phaseXI','phaseXII','traces13','revision7','fork','blindXI','runs'):continue
  try:
   with zipfile.ZipFile(p) as z:
    tot['archives']+=1
    for v in z.infolist():
     n=v.filename
     if not n.endswith(('.py','.md','.ps1','.bat','.js')) or set(Path(n).parts)&set(getSkip):continue
     if v.file_size>4000000:skip.append([rel,n,'size']);continue
     b=z.read(v);h=hashlib.sha256(b).hexdigest();novel=h not in seen
     kind=Path(n).suffix
     if novel and h not in found:
      if n.endswith('.py'):ast.parse(b)
      tot['archive_only'+kind]+=1;found.add(h)
     tot[kind]+=1;f.write(json.dumps([rel,n,h,novel],ensure_ascii=False)+'\n')
  except Exception as e:skip.append([rel,str(e)])
(base/'archive.json').write_text(json.dumps(dict(count=tot,errors=skip)),encoding='utf8')
print(tot,len(skip))
