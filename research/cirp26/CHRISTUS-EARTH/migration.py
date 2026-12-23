from base import *
import ast
def audit():
 guard()
 deps={};unique={};lineage=[]
 for f in parent.rglob('*.py'):
  if ROOT in f.parents or '.git' in f.parts:continue
  buf=f.read_bytes();k=hashlib.sha256(buf).hexdigest()
  if k not in unique:
   tree=ast.parse(buf)
   unique[k]=sorted({v.module or '.' for v in ast.walk(tree) if isinstance(v,ast.ImportFrom)}|{a.name for v in ast.walk(tree) if isinstance(v,ast.Import) for a in v.names})
  deps[f.relative_to(parent).as_posix()]=k
 dump(DATA/'dependencies.json',dict(files=deps,imports=unique))
 print('source',len(deps),len(unique),flush=True)
 core=template();time0=time.perf_counter();S=[];T=[]
 for b in read(parent/'audit15/branches.json')['rows']:
  n,i=b['n'],b['i'];p=parent/'runs14'/f'{n}-{i}.gz'
  assert digest(p)==read(parent/f'runs14/{n}.json')['files'][p.name]
  with gzip.open(p) as f:e=json.load(f)['full']['end']
  z=parent/b['snapshots'][-1]['path']
  with zipfile.ZipFile(z) as archive,np.load(io.BytesIO(archive.read('p.npz')),allow_pickle=False) as f:
   arrays={k[5:]:f[k] for k in f if k.startswith('core_')}
  if not S:initial=arrays
  for k in arrays.keys()-{'h','c','_meta'}:assert np.array_equal(arrays[k],initial[k]),k
  assert len(e['h'])==264 and e['step']==b['slotEnd'] and np.isfinite(e['h']).all()
  S.append(e['h']);T.append(e['step']);lineage.append([n,i,e['step'],digest(z),digest(p)])
 core.load_state_arrays(initial)
 assert np.all(core.W[~core.mask]==0)
 with (DATA/'genesis.npz').open('xb') as f:np.savez_compressed(f,**initial,S=S,T=T)
 assert len(S)==96
 t=time.perf_counter()
 for i in range(1000):core.step()
 assert core.faults==0
 dump(DATA/'stage1.json',dict(sources=len(deps),unique=len(unique),baseline_ms=time.perf_counter()-t,load_s=t-time0,rows=lineage,edges=core.mask.sum(),genes=digest(DATA/'genesis.npz'),version=np.__version__,python=sys.version))
 print(len(T),core.mask.sum(),core.mask.sum(1).max(),time.perf_counter()-t)
if __name__=='__main__':audit()
