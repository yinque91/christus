from branch import *
from fork import *
import ast,zipfile,struct
from cirp import Packet,np
from collections import Counter
def audit():
 base=V/'CIRP10';paths=read(R/'manifest_audit.json')['sha256']
 out={};edges=Counter();pairs=0
 for k,h in paths.items():
  if not k.startswith('VMDesktop/CIRP10/'):continue
  p=V.parent/k
  assert sha(p)==h
  try:
   if p.suffix=='.py':
    t=ast.parse(p.read_text('utf-8-sig'))
    out[k]=[x.name for x in ast.walk(t) if isinstance(x,(ast.ClassDef,ast.FunctionDef))]
   if p.suffix=='.npz':
    with np.load(p,allow_pickle=False) as f:
     out[k]={n:list(a.shape) for n,a in f.items()}
   if p.suffix=='.zip':
    with zipfile.ZipFile(p) as z:out[k]=[len(z.namelist()),z.testzip()]
   if p.suffix=='.cirp':
    b=p.read_bytes();i=0;rows=[]
    while i<len(b):
     n=struct.unpack('<I',b[i:i+4])[0];i+=4
     a=Packet.decode(b[i:i+n]);i+=n;edges[(a.source,a.target,a.tag)]+=1
     rows.append([a.tick,a.source,a.target,a.tag,a.generation,float(np.linalg.norm(a.body))])
    assert i==len(b);out[k]=rows
   if p.name=='events.jsonl':
    events=list(map(json.loads,p.read_bytes().splitlines()))
    for d,r in zip(events[::2],events[1::2]):
     assert d['id']==r['id']
     for name,hsh in [(d['image'],d['sha']),(d['state'],d['parameters']),(d['packets'],d['wire']),(r['after'],r['sha']),(r['model'],r['parameters'])]:assert sha(base/name)==hsh
     pairs+=1
   if p.suffix=='.json':out[k]=list(read(p))[:30] if isinstance(read(p),dict) else len(read(p))
  except Exception as e:out[k]={'error':str(e)}
 errors=[k for k,v in out.items() if isinstance(v,dict) and isinstance(v.get('error'),str)]
 write(R/'deep_checked.json',dict(pairs=pairs,files=out,packet_count=sum(edges.values()),routes=[[list(k),v] for k,v in edges.items()],errors=errors))
 print(pairs,sum(edges.values()),len(errors),errors[:3])
if __name__=='__main__':audit()


