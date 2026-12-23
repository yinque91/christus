"""Read-only source and evidence census. No import of any subject or launcher."""
from pathlib import Path
import os,ast,hashlib,sys,json,collections,tokenize,io,re
out=Path('audit15');out.mkdir(exist_ok=True)
home=Path(sys.argv[1]);here=Path.cwd()
skip={'.git','.venv','venv','node_modules','deps','site-packages','__pycache__','.pytest_cache','audit15'}
exts=set('.py .pyw .js .jsx .ts .tsx .c .cpp .cs .rs .java .go .sh .bat .cmd .ps1 .html .css .lua'.split())
seen={};count=collections.Counter();errs=[]
def log(f,obj):f.write(json.dumps(obj,ensure_ascii=False)+'\n')
def analyze(data,k,name):
 try:tree=ast.parse(data,filename=name)
 except Exception as e:errs.append([name,str(e)[:160]]);return
 for v in ast.walk(tree):
  if not isinstance(v,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)):continue
  signals=collections.defaultdict(list)
  for x in ast.walk(v):
   if isinstance(x,ast.Call):
    n=ast.unparse(x.func)[:100]
    if re.search(r'(choose|select|predict|recall|observe|update|learn|propose|generate|reward|train|score|reflect|mutate|step|random|infer|argmax|argmin|chat|complete|evolve|revise|append|sample)',n,re.I):signals[n].append(x.lineno)
   if isinstance(x,(ast.Assign,ast.AugAssign)) and isinstance(x.targets[0] if hasattr(x,'targets') else x.target,(ast.Attribute,ast.Subscript)):signals['writes'].append(x.lineno)
  log(symbols,[k,v.name,v.lineno,v.end_lineno,signals])
  count['symbols']+=1
def err(e):errs.append([str(e.filename),str(e)])
with (out/'files.jsonl').open('x',encoding='utf8') as files,(out/'symbols.jsonl').open('x',encoding='utf8') as symbols,(out/'documents.jsonl').open('x',encoding='utf8') as docs:
 for tag,folder in [('XIV',here),('outputs',home),('AMD',Path('RESEARCH_ROOT/CHRISTUS_AMD01_20261221_evidence')),('V',Path('RESEARCH_ROOT/CHRISTUS_CIRP12_20261221_evidence'))]:
  for root,dirs,fs in os.walk(folder,onerror=err):
   root=Path(root)
   dirs[:]=[k for k in dirs if k.lower() not in skip and not (root/k).is_junction() and not (root/k).is_symlink()]
   for file in fs:
    p=root/file;ext=p.suffix.lower();rel=tag+'/'+p.relative_to(folder).as_posix()
    if tag=='XIV' and (file.endswith('15.py') or file.endswith('_XV.md') or file=='study14.lock' or file=='replay14.lock') and p.parent==here:continue
    try:
     if p.is_symlink():continue
     size=p.stat().st_size
     if ext not in exts and ext!='.md':
      if ext in ('.json','.jsonl','.zip','.gz','.npz','.csv','.db','.sqlite','.parquet','.txt','.log'):log(files,[rel,size,None,'archive']);count['archive']+=1
      continue
     data=p.read_bytes();k=hashlib.sha256(data).hexdigest()
     kind='report' if ext=='.md' else 'source'
     count[kind]+=1;log(files,[rel,size,k,kind])
     if k in seen:continue
     seen[k]=rel;count['distinct_'+kind]+=1
     if ext in ('.py','.pyw'):count['python']+=1;analyze(data,k,rel)
     if ext=='.md':
      for i,line in enumerate(data.decode('utf-8-sig','replace').splitlines(),1):
       if re.search('自主|预设|形成|迁移|验证|偏差|未通过|限制|未测|局限|退化|反例|能力|因果|失败|判据|未证|不支持|学习|实验结果|不显著|反思|通过率|结论|LLM|主体|autonom|limitation|evidence',line,re.I):
        log(docs,[k,rel,i,line[:800]]);count['extracts']+=1
    except OSError as e:err(e)
  print(tag,count,flush=True)
(out/'inventory.json').write_text(json.dumps(dict(count=count,errors=errs,exclude=sorted(skip),origin=str(home)),ensure_ascii=False,indent=1),encoding='utf8')
