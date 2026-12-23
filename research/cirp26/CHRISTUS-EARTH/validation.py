from earth import Session,Updated
from habitat import *
import tempfile
for f in ['protocol8.json','protocol9.json','confirm/protocol.json']:
 r=read(DATA/f)
 for k,x in r['hashes'].items():assert digest(ROOT/k)==x,k
 if 'genesis' in r:assert r['genesis']==digest(DATA/'genesis.npz')
assert digest(ROOT/'innovation.py')==read(DATA/'innovation/protocol.json')['code']
with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
 h=Updated([0,2,3],9686)
 for _ in range(72):h.step()
 p=Path(tmp)/'test.npz';h.save(p);u=Session.restore(p)
 for _ in range(16):
  a,b=h.step(),u.step()
  for k in metrics([a]):assert np.array_equal(a[k],b[k]),k
  assert a['edit']==b['edit']
with np.load(DATA/'mem0.npz') as z:
 x=z['z'];print('memory0',np.mean(np.concatenate([x[:,:,:40:5],x[:,:,40:46],x[:,:,48:51]],axis=-1)**2))
table=['# 短程 CPU 基准','每列为本次进程实测。CPU 为计算阶段进程时间占全机逻辑核容量估计，不含独立压缩，内存为采样工作集。物理包含在计算内，写盘额外计时。','人数|步数|计算 ms/步|物理 ms/步|个体更新/秒|压缩写盘 ms/步|MiB|CPU %|日志 MiB','---|---|---|---|---|---|---|---|---']
for n in [16,32,64,128,256,512,1024]:
 q=read(DATA/f'bench{n}.json')
 table.append('|'.join(str(round(v,3)) for v in [n,q['N'],q['ms'],q['physics'],q['updates'],q['log'],q['ram'],q['cpu_host'],q['bytes']/2**20]))
table.append('数据见 data/bench*.json。没有测 GPU、长时峰值或实时游戏共存。不要将压力规模用作日常默认。')
r=ROOT/'PERFORMANCE.md';text='\n'.join(table)
if r.exists():assert r.read_text('utf8')==text
else:r.write_text(text,'utf8')
for root in [DATA/'colony',DATA/'innovation/live']:
 t=0;q=read(root/'latest.json');assert digest(root/q['path'])==q['sha']
 for path in sorted(root.glob('log-*.npz'),key=lambda s:int(s.stem[4:])):
  with np.load(path) as z:
   assert np.array_equal(z['t'],np.arange(t+1,t+len(z['t'])+1))
   for k in z.files:
    if k!='extra':assert np.isfinite(z[k]).all(),k
   assert len(json.loads(z['extra'].item()))==len(z['t'])
   t+=len(z['t'])
 assert t==1120
print('PASS protocols, restore, 2 x 1120 logs')
