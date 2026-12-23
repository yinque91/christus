"""Independent matched-input probes on completed copies; no updates or category inputs."""
from scoreXI import *
T=root/'blindXI';T.mkdir(exist_ok=True)
def restoreRouter(x):
 m=Router()
 for k,v in x.items():setattr(m,k,np.array(v) if isinstance(v,list) else v)
 return m
def test(n,s,parent):
 d=get11(n);ps=[reload9((D11/f'{n}-{i}.zip').read_bytes(),parent) for i in range(3)]
 routers=[restoreRouter(v['arms']['full']['router']) for v in d['branches']]
 ms=[recover(v['arms']['full']['predictor'],0) for v in d['branches']]
 allTrials=[]
 for i,p in enumerate(ps):
  initial=restoreRouter(d['branches'][i]['initial']);end=routers[i]
  modes=dict(full=end,ownBefore=initial,peer=routers[(i+1)%3],mean=end,restore=copy.deepcopy(end))
  trials=[]
  for j in range(12):
   lab,pair=world(s,j+850,j%4)
   o=p.observe(pair,True);base=o[4]['pred'];x=o[1]
   z=ms[i].predict(x,o[0].reg.project(),base)
   candidates=np.stack([base,alternative(p.bank,x,o[2]),base+z[1]])
   opts={}
   for label,r in modes.items():
    # isolate learned weights, preserving the current residual memory and state
    u=end.input(x,o[0].reg.project(),z[0])
    k,f=r.decision(u,'mean' if label=='mean' else 'full')
    sc=o[4]['score']+.25*np.sum((candidates[k]-base)**2,1)
    opts[label]=[k,int(np.lexsort((o[6],sc))[-1]),f]
   assert encode(opts['full'])==encode(opts['restore'])
   y=np.stack([sight(lab.apply(a))[:2]-x[:2] for a in range(5)])
   trials.append(dict(options=opts,candidates=candidates,y=y,u=u,support=o[6],score=o[4]['score']))
  allTrials.append(trials)
 return allTrials
def analyze(trials):
 vals=[]
 for v in sum(trials,[]):
  l=risk(v['candidates'],np.array(v['y'])).mean(1)
  k,a,f=v['options']['full']
  vals.append(dict(benefit=l[0]-l[k],loss=l[k],possible=l[0]-l.min(),foregone=l[k]-l.min(),kept=k==0,optimal=k==l.argmin(),**{label:dict(routing=j!=k,action=b!=a,gain=l[j]-l[k]) for label,(j,b,z) in v['options'].items()}))
 return reduce11(vals,np.mean)
if __name__=='__main__':
 if 'freeze' in sys.argv:
  put('transfer_protocolXI.json',dict(code=sha(root/'transferXI.py'),design='Additional matched fresh observations. No training. Compare 3 candidates at identical current endogenous state via all-action risk. Post hoc only; no primary substitution.',seeds=list(range(182000,182032))))
 else:
  cfg=read('transfer_protocolXI.json')
  assert sha(root/'transferXI.py')==cfg['code']
  p=origin();r=[]
  for n,s in zip(read('PROTOCOL_XI.json')['parents'],cfg['seeds']):
   check();target=T/f'{n}.gz'
   if target.exists():
    with gzip.open(target) as f:trials=json.load(f)
   else:
    trials=test(n,s,p)
    with gzip.open(target,'xb') as f:f.write(encode(trials))
   r.append(analyze(trials))
  put('TRANSFER_XI.json',dict(summary=reduce11(r,stats),rows=r))

