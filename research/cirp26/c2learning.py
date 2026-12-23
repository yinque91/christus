"""Post hoc fixed probe comparison across historical learning checkpoints.
No action source labels are available when building the readouts."""
from agency3 import *
from verify11 import load as hydrate
def load12(z,base):
 b,c=hydrate(z,'A/ck',12,*base)
 p=Probe(b,c,'A');bank=json.loads(z.read('A/ck12.bank.json'))
 for key,v in bank.items():setattr(p.bank,key,np.array(v) if key in ('loss','cut','active') else v)
 return p
def main():
 validate();state=parents();out=[];summaries=[]
 for seed in read(ROOT/'design3.json')['seeds']:
  check();p48=recover3(seed,state);name,h=read(ROOT/'heritage3.json')['seeds'][str(seed)]
  with zipfile.ZipFile(SRC/'paired2'/name) as z:p12=load12(z,state)
  folder=ROOT/'agency3';idx=read(folder/f'{seed}.json')
  with zipfile.ZipFile(folder/idx['file']) as z:
   wind=json.loads(z.read('wind/test.json'))
   cases=json.loads(z.read('agency.json'))
   base=[];tests=[]
   for q in wind:
    o=p48.observe(np.asarray(q['pair'],dtype='uint8'),True)
    y=adapted(p48,o,True)[0][4]['pred']
    base.append(y.tolist())
    tests.extend([(int(np.linalg.norm(q['truth']['effects'][a])>np.linalg.norm(q['truth']['free'])),int(np.linalg.norm(y[a]-y[0])>np.linalg.norm(y[0]))) for a in range(1,5)])
   paired=[]
   for q in cases:
    obs=p12.observe(np.array(q['pair'],dtype='uint8'),True)
    pred=obs[4]['pred'];eff=pred[q['issued']]-pred[0]
    p=attribution(obs[2],np.array(q['observed']),eff)
    paired.append([q['case'],p,q['score']])
   out.append(dict(seed=seed,before=base,paired=paired,tests=tests))
 t=np.array([u for r in out for u in r['tests']])
 c=np.array([u for r in out for u in r['paired']])
 summary=dict(pre_wind_balanced=mean([float((t[t[:,0]==v,1]==v).mean()) for v in (0,1)]),likelihood=[c[c[:,0]==j,1:].mean(0).tolist() for j in range(5)])
 assert not blocked;print(summary);write(ROOT/'c2learning.json',dict(summary=summary,rows=out))
if __name__=='__main__':main()

