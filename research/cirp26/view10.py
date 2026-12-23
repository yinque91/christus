from pathlib import Path
import json,time,sys,os,struct,math
root=Path(__file__).resolve().parent
def inspect_wire(f):
 data=f.read_bytes();p=0;out=[[0]*10 for _ in range(10)]
 while p<len(data):
  n=struct.unpack_from('<I',data,p)[0];p+=4
  r=struct.unpack_from('<'+'d'*(n//8),data,p);p+=n
  if r[0]!=1:raise ValueError('unknown CIRP')
  if not r[4]:out[int(r[2])][int(r[3])]=round(math.sqrt(sum(x*x for x in r[8+int(r[7]):])),5)
 return out
def render():
 rows=[]
 for d in sorted((root/'runs').rglob('events.jsonl')):
  events=d.read_bytes().splitlines(keepends=True);c=None
  for raw in events:
   if not raw.endswith(b'\n'):continue
   r=json.loads(raw)
   if r['event']=='decision':c=r;continue
   if not c or r['id']!=c['id']:raise ValueError(d)
   rows.append(dict(timestamp=r['time'],group=d.parent.name,role=c['role'],id=r['id'],index=r['index'],step=r['step'],before=c['image'],
     after=r['after'],at=time.strftime('%H:%M:%S',time.localtime(r['time'])),action=c['options'][c['choice']],
     change=r['change'],mae=r['mae'],token=c['token'],recall=c['retrieval'],wire=inspect_wire(root/c['packets'])))
 rows.sort(key=lambda x:x['timestamp'])
 status=json.loads((root/'monitor.json').read_bytes()) if (root/'monitor.json').exists() else {}
 if (root/'admission.json').exists():
  gate=json.loads((root/'admission.json').read_bytes())
  if gate['at']>status.get('at',''):status=dict(gate,step=status.get('step',4505))
 f=root/('frames-'+str(os.getpid())+'.tmp')
 f.write_text('window.update('+json.dumps([status,rows])+');','utf8')
 f.replace(root/'frames.js')
 return len(rows)
if __name__=='__main__':
 print(render(),'verified frames')
 if '--watch' in sys.argv:
  os.startfile(str(root/'CIRP.html'))
  while True:
   time.sleep(10)
   try:render()
   except PermissionError:continue

